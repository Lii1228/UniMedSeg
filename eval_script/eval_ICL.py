"""Evaluate visual ICL on whole volumes or run the bundled Liver example."""

import hashlib
import json
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from types import MethodType

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from eval_script.config import evaluation_trainer, get_parser
from eval_script.dataloader import (
    ICLVolumes,
    MetaDataset_Multi_Extended,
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
    result = {"case": case, "draw": record["draw"]}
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
    manifest_path = args.manifest or ROOT / "splits" / "icl_draws.json.gz"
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
        volumes = ICLVolumes(args.data_dir, manifest, task)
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


def liver_sample(args, model, mode, extract_slices):
    config = json.loads((ROOT / "Liver" / "Liver.json").read_text(encoding="utf-8"))
    dataset = MetaDataset_Multi_Extended(
        dataset_dir=str(ROOT),
        data_loading_config=config,
        train_or_val="val",
        skip_resize=args.skip_resize,
        train_or_val_split_rate=args.train_or_val_split_rate,
        group_size=args.context_size + 1,
        DDPM="_DDPM" in args.model_name,
        len_divid=4,
        cut_length=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    model.prob_2d = int(mode == "2d")
    model.num_slices = 1
    model._sample_strategy = lambda dataset_name: 0
    model.prompt_types_2d = model.prompt_types_3d = ["dense"]
    model.visualize_results = lambda *args, **kwargs: None
    if extract_slices is not None:
        model._extract_multi_context_slices = MethodType(extract_slices, model)
    trainer = evaluation_trainer(args.device)
    trainer.validate(model, dataloaders=loader)
    return {
        "dense": {
            k: v.item()
            for k, v in trainer.callback_metrics.items()
            if isinstance(v, torch.Tensor)
        }
    }


def main(select_slices=None, sample_slice_extractor=None):
    mode = "2d" if select_slices is not None else "3d"
    parser = get_parser()
    parser.description = f"Evaluate {mode.upper()} visual ICL on the benchmark or the bundled Liver example."
    group = parser.add_argument_group("subject-disjoint benchmark")
    group.add_argument(
        "--data_dir",
        type=Path,
        help="Preprocessed benchmark root. Omit to run the Liver sample.",
    )
    group.add_argument(
        "--manifest", type=Path, help="Override the frozen ICL draw file."
    )
    group.add_argument(
        "--tasks",
        nargs="+",
        type=int,
        help="Evaluate selected task IDs (default: all 16).",
    )
    parser.add_argument("--output", type=Path, help="Output JSON path.")
    args = parser.parse_args()
    if (args.manifest or args.tasks) and args.data_dir is None:
        parser.error("--manifest and --tasks require --data_dir")
    path = resolve_checkpoint(args.checkpoint_path, args.checkpoint_index)
    model = LightningModel.load_from_checkpoint(path, map_location="cpu", strict=True)
    if args.data_dir is not None:
        result = benchmark(args, model, path, mode, select_slices)
        output = args.output or Path(f"results/icl_{mode}.json")
    else:
        result = liver_sample(args, model, mode, sample_slice_extractor)
        tag = "Random_Retrieval" if mode == "2d" else "random_context"
        name = f"{path.stem}_FLARE22_Sample_context{args.context_size}_{mode.upper()}_{tag}_{datetime.now():%H%M%S}_ICL.json"
        output = args.output or ROOT / "opensource_eval_results" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=output.parent, delete=False, encoding="utf-8"
    ) as handle:
        json.dump(result, handle, allow_nan=False)
    Path(handle.name).replace(output)
    print(json.dumps(result.get("summary", result), indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
