"""Evaluate a UniMedSeg checkpoint on the subject-disjoint 2D or 3D ICL schedule."""

import argparse
import hashlib
import json
import random
import tempfile
from functools import lru_cache
from pathlib import Path

import torch
from eval_script.dataloader import MetaDataset_Multi_Extended
from eval_script.icl_protocol import MANIFEST, load_manifest, summarize
from UniMedSeg.checkpoints import resolve_checkpoint
from UniMedSeg.lightning_model import LightningModel


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TaskVolumes:
    def __init__(self, data_root, manifest, task):
        configs = manifest["tasks"][str(task)]["configs"]
        self.dataset = MetaDataset_Multi_Extended(
            dataset_dir=str(data_root),
            data_loading_config=configs,
            train_or_val="val",
            train_or_val_split_rate=1.0,
            skip_resize=True,
        )
        self.configs = {
            c.get("directory", c["name"]): c["task_config"] for c in configs
        }
        lookup = {}
        for index, sample in enumerate(self.dataset.data_samples):
            path = Path(sample["sample"])
            key = hashlib.sha256(path.name.encode()).hexdigest()
            lookup[path.parent.parent.name, key] = index
        self.cases = {}
        for i, case in enumerate(manifest["cases"]):
            if case["task"] == task:
                directory = case["dataset"]
                self.cases[i] = (lookup[directory, case["case_key"]], directory)
        self.load = lru_cache(maxsize=24)(self._load)
        self.foreground_slices = lru_cache(maxsize=None)(self._foreground_slices)

    def _foreground_slices(self, case, axis):
        _, label = self.load(case)
        other_axes = tuple(i for i in range(3) if i != axis)
        valid = torch.where(label.sum(dim=other_axes) > 0)[0].tolist()
        if not valid:
            raise ValueError(f"No foreground slices for case {case} along axis {axis}.")
        return valid

    def _load(self, case):
        index, directory = self.cases[case]
        item = self.dataset.get_single_item(index)
        image = self.dataset.normalize_3d_volume(
            torch.as_tensor(item["image"], dtype=torch.float32)
        )
        label = self.dataset.set_foreground_background(
            item["label"], self.configs[directory]
        )
        label = self.dataset.normalize_3d_volume(
            torch.as_tensor(label, dtype=torch.float32)
        )
        if image.shape != (128, 128, 128) or label.shape != image.shape:
            raise ValueError("Expected aligned 128 x 128 x 128 inputs.")
        if not torch.isfinite(image).all() or not ((label == 0) | (label == 1)).all():
            raise ValueError(
                "Expected finite image intensities and binary reference labels."
            )
        return image, label


@torch.inference_mode()
def predict(model, volumes, record):
    case, supports = record["case"], record["supports"]
    image, label = volumes.load(case)
    context = [volumes.load(i) for i in supports]
    result = {"case": case, "draw": record["draw"]}
    if record["mode"] == "2d":
        axis = record["axis"]
        rng = random.Random(record["slice_seed"])
        target_slice = rng.choice(volumes.foreground_slices(case, axis))
        support_slices = [
            rng.choice(volumes.foreground_slices(i, axis)) for i in supports
        ]
        image, label = (
            image.select(axis, target_slice),
            label.select(axis, target_slice),
        )
        context = [
            (x.select(axis, j), y.select(axis, j))
            for (x, y), j in zip(context, support_slices)
        ]
        result.update(
            axis=axis, target_slice=target_slice, support_slices=support_slices
        )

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--mode", choices=("2d", "3d"), required=True)
    parser.add_argument("--tasks", nargs="+", type=int, help="Default: all 16 tasks.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    eligible = set(map(int, manifest["tasks"]))
    tasks = set(args.tasks or eligible)
    if not tasks <= eligible:
        parser.error(f"Eligible tasks: {sorted(eligible)}")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20261018)
    path = resolve_checkpoint(args.checkpoint_path)
    model = LightningModel.load_from_checkpoint(path, map_location="cpu", strict=True)
    model.eval().float().to(args.device)
    cases = manifest["cases"]
    records = [
        r
        for r in manifest["records"]
        if r["mode"] == args.mode and cases[r["case"]]["task"] in tasks
    ]
    rows = []
    for task in sorted(tasks):
        volumes = TaskVolumes(args.data_dir, manifest, task)
        rows.extend(
            predict(model, volumes, r)
            for r in records
            if cases[r["case"]]["task"] == task
        )
        volumes.load.cache_clear()
        volumes.foreground_slices.cache_clear()
        print(f"Completed task {task}", flush=True)
    result = {
        "mode": args.mode,
        "manifest_sha256": file_digest(args.manifest),
        "checkpoint_sha256": file_digest(path),
        "summary": summarize(rows, records, cases, args.mode),
        "records": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=args.output.parent, delete=False, encoding="utf-8"
    ) as handle:
        json.dump(result, handle, allow_nan=False)
    Path(handle.name).replace(args.output)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
