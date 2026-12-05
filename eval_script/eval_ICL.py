"""Evaluate visual ICL on whole volumes or run the bundled Liver example."""

import hashlib
import json
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from eval_script.config import get_parser
from eval_script.dataloader import (
    ICLVolumes,
    icl_record_key,
    load_icl_manifest,
)
from UniMedSeg.checkpoints import resolve_checkpoint
from UniMedSeg.lightning_model import LightningModel


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dice(intersection, predicted, reference):
    denominator = predicted + reference
    return 2 * intersection / denominator if denominator else 1.0


def summarize(rows, records, cases, mode):
    """Score complete scans, average scans within subjects, then average tasks."""
    expected = {icl_record_key(record) for record in records}
    scans = defaultdict(list)
    for row in rows:
        key = icl_record_key(row)
        if key not in expected:
            raise ValueError(f"Duplicated or unexpected prediction {key}.")
        expected.remove(key)
        intersection, predicted, reference = (
            row[k] for k in ("intersection", "predicted", "reference")
        )
        if not all(
            type(n) is int for n in (intersection, predicted, reference)
        ) or not 0 <= intersection <= min(predicted, reference):
            raise ValueError("Invalid foreground counts.")
        scans[row["case"]].append((intersection, predicted, reference))
    if expected or not scans:
        raise ValueError("Predictions do not cover the selected schedule.")
    subjects = defaultdict(lambda: defaultdict(list))
    for case_id, counts in scans.items():
        if mode == "2d":
            score = dice(*map(sum, zip(*counts)))
        else:
            score = mean(dice(*values) for values in counts)
        case = cases[case_id]
        subjects[case["task"]][case["subject"]].append(score)
    task_dice = {
        task: mean(mean(v) for v in people.values())
        for task, people in subjects.items()
    }
    return {
        "predictions": len(rows),
        "task_scans": len(scans),
        "task_dice": task_dice,
        "macro_dice": mean(task_dice.values()),
    }


@torch.inference_mode()
def predict(model, volumes, record, select_slices):
    case, supports = record["case"], record["supports"]
    image, label = volumes.load(case)
    context = [volumes.load(i) for i in supports]
    result = {"case": case, "draw": record["draw"], "supports": supports}
    if select_slices is not None:
        image, label, context, indices = select_slices(
            volumes, record, image, label, context
        )
        result.update(indices)

    x = image[None, None].to(model.device)
    images, masks = (
        torch.stack(items)[None, :, None].to(model.device) for items in zip(*context)
    )
    output = model(x, images, masks)
    if output.shape != x.shape or not torch.isfinite(output).all():
        raise ValueError("Invalid model output.")
    prediction = output[0, 0] > 0.5
    reference = label.to(model.device) > 0.5
    result.update(
        intersection=int((prediction & reference).sum()),
        predicted=int(prediction.sum()),
        reference=int(reference.sum()),
    )
    return result


def benchmark(args, model, path, mode, select_slices):
    default_draws = (
        "icl_draws.json.gz" if args.data_dir is not None else "liver_example.json.gz"
    )
    manifest_path = args.manifest or ROOT / "splits" / default_draws
    manifest = load_icl_manifest(manifest_path)
    eligible = set(map(int, manifest["tasks"]))
    tasks = set(args.tasks or eligible)
    if not tasks <= eligible:
        raise ValueError(f"Eligible tasks: {sorted(eligible)}")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20261018)
    model.eval().float().to(args.device)
    cases = manifest["cases"]
    records = [
        r
        for r in manifest["records"]
        if r["mode"] == mode and cases[r["case"]]["task"] in tasks
    ]
    rows = []
    for task in sorted(tasks):
        volumes = ICLVolumes(args.data_dir or ROOT, manifest, task)
        rows.extend(
            predict(model, volumes, r, select_slices)
            for r in records
            if cases[r["case"]]["task"] == task
        )
        volumes.load.cache_clear()
        volumes.foreground_slices.cache_clear()
        print(f"Completed task {task}", flush=True)
    return {
        "mode": mode,
        "manifest_sha256": file_digest(manifest_path),
        "checkpoint_sha256": file_digest(path),
        "summary": summarize(rows, records, cases, mode),
        "records": rows,
    }


def main(select_slices=None):
    mode = "2d" if select_slices is not None else "3d"
    parser = get_parser(fixed_icl=True)
    parser.description = f"Evaluate {mode.upper()} visual ICL on the benchmark or the bundled Liver example."
    group = parser.add_argument_group("subject-disjoint ICL evaluation")
    group.add_argument(
        "--data_dir",
        type=Path,
        help="Preprocessed benchmark root. Defaults to the bundled five-case Liver example.",
    )
    group.add_argument(
        "--manifest", type=Path, help="Override the draw schedule for the selected data root."
    )
    group.add_argument(
        "--tasks",
        nargs="+",
        type=int,
        help="Evaluate selected task IDs (default: all tasks in the selected manifest).",
    )
    parser.add_argument("--output", type=Path, help="Output JSON path.")
    args = parser.parse_args()
    path = resolve_checkpoint(args.checkpoint_path, args.checkpoint_index)
    model = LightningModel.load_from_checkpoint(path, map_location="cpu", strict=True)
    result = benchmark(args, model, path, mode, select_slices)
    if args.output is not None:
        output = args.output
    elif args.data_dir is not None:
        output = Path(f"results/icl_{mode}.json")
    else:
        name = f"{path.stem}_Liver_{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
        output = ROOT / "opensource_eval_results" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=output.parent, delete=False, encoding="utf-8"
    ) as handle:
        json.dump(result, handle, allow_nan=False)
    Path(handle.name).replace(output)
    print(json.dumps(result["summary"], indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
