"""Evaluate visual ICL on the three orthogonal planes of a volume."""

import random
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_script.eval_ICL import main


def select_slices(volumes, record, image, label, context):
    """Draw one foreground query and 16 same-axis supports in manifest order."""
    case = record["case"]
    axis = record["axis"]
    rng = random.Random(record["slice_seed"])
    target_slice = rng.choice(volumes.foreground_slices(case, axis))
    support_slices = [
        rng.choice(volumes.foreground_slices(i, axis)) for i in record["supports"]
    ]
    image, label = (
        image.select(axis, target_slice),
        label.select(axis, target_slice),
    )
    context = [
        (x.select(axis, j), y.select(axis, j))
        for (x, y), j in zip(context, support_slices)
    ]
    return (
        image,
        label,
        context,
        {"axis": axis, "target_slice": target_slice, "support_slices": support_slices},
    )


def random_extract_slices(
    self, images, masks, axis, num_samples, context_multiplier, target_g
):
    """Sample each case independently and uniformly among foreground slices."""
    spatial_axis = axis + 1
    reduce_dims = tuple(i for i in range(4) if i != spatial_axis)

    def draw(case, count):
        valid = (masks[case].sum(dim=reduce_dims) > 0).nonzero().flatten()
        if not valid.numel():
            valid = torch.arange(masks[case].shape[spatial_axis], device=masks.device)
        indices = valid[torch.randint(len(valid), (count,), device=valid.device)]
        return tuple(
            x[case].index_select(spatial_axis, indices).movedim(spatial_axis, 0)
            for x in (images, masks)
        )

    target, label = draw(target_g, num_samples)
    supports = [
        draw(g, num_samples * context_multiplier)
        for g in range(len(images))
        if g != target_g
    ]
    contexts = [
        torch.cat(
            [
                item.reshape(num_samples, context_multiplier, *item.shape[1:])
                for item in group
            ],
            dim=1,
        )
        for group in zip(*supports)
    ]
    return target, label, *contexts


if __name__ == "__main__":
    main(select_slices, random_extract_slices)
