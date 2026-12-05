"""Frozen 2D and 3D ICL schedules and subject-level Dice aggregation."""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

MANIFEST = Path(__file__).with_name("icl_draws.json.gz")


def record_key(record):
    return record["case"], record["draw"], record.get("axis")


def load_manifest(path=MANIFEST):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        manifest = json.load(handle)
    cases = manifest["cases"]
    roles = defaultdict(set)
    identities = {}
    pools = defaultdict(set)
    for case in cases:
        subject, role = case["subject"], case["role"]
        if (
            role not in {"target", "support"}
            or str(case["task"]) not in manifest["tasks"]
        ):
            raise ValueError("Invalid case assignment.")
        identity = case["dataset"], case["case_key"]
        if identities.setdefault(identity, subject) != subject:
            raise ValueError("The same scan has conflicting subject IDs.")
        roles[subject].add(role)
        if role == "support":
            pools[case["task"], case["dataset"]].add(subject)
    if any(len(role) != 1 for role in roles.values()):
        raise ValueError("A subject appears in both the target and support pools.")

    expected = {
        (mode, i, draw, axis)
        for i, case in enumerate(cases)
        if case["role"] == "target"
        for draw in range(8)
        for mode, axes in (("3d", (None,)), ("2d", range(3)))
        for axis in axes
    }
    for record in manifest["records"]:
        mode = record["mode"]
        key = (mode, *record_key(record))
        if key not in expected:
            raise ValueError(f"Duplicated or unexpected query {key}.")
        expected.remove(key)
        case = cases[record["case"]]
        indices = record["supports"]
        if any(type(i) is not int or not 0 <= i < len(cases) for i in indices):
            raise ValueError("Invalid support scan index.")
        context = [cases[i] for i in indices]
        if any(
            s["role"] != "support"
            or s["task"] != case["task"]
            or s["dataset"] != case["dataset"]
            for s in context
        ):
            raise ValueError(
                "Support scan outside the assigned task or representation."
            )
        subjects = Counter(s["subject"] for s in context)
        if mode == "3d":
            if len(context) != 4 or len(subjects) != 4:
                raise ValueError("A 3D draw requires four distinct support subjects.")
        else:
            pool = pools[case["task"], case["dataset"]]
            if (
                len(context) != 16
                or set(subjects) != pool
                or max(subjects.values()) - min(subjects.values()) > 1
            ):
                raise ValueError(
                    "A 2D draw requires 16 supports balanced across its subject pool."
                )
            if type(record.get("slice_seed")) is not int:
                raise ValueError("Missing 2D slice seed.")
    if expected:
        raise ValueError("The manifest is missing required queries.")
    return manifest


def dice(intersection, predicted, reference):
    denominator = predicted + reference
    return 2 * intersection / denominator if denominator else 1.0


def summarize(rows, records, cases, mode):
    """Score complete scans, average scans within subjects, then average tasks."""
    expected = {record_key(record) for record in records}
    scans = defaultdict(list)
    for row in rows:
        key = record_key(row)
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
