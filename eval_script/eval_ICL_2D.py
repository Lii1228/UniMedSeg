"""Evaluate visual ICL on the three orthogonal planes of a volume."""

import random
import sys
from pathlib import Path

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


if __name__ == "__main__":
    main(select_slices)
