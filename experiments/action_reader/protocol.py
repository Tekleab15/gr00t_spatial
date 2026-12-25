"""Limit a development screen to task 3 and keep its training normalization independent."""

import csv
import random
import statistics
from collections import defaultdict

import torch

PHASES = ("approach", "grasp", "placement")


def task3(data):
    """Restrict the predefined split before constructing the processor and sampling windows."""
    data.train = [e for e in data.train if data.labels[e] == 3]
    data.valid = [e for e in data.valid if data.labels[e] == 3]
    if not data.train or not data.valid or set(data.train) & set(data.valid):
        raise ValueError("Expected disjoint training and development episodes for task 3")
    data.windows = [(e, f) for e, f in data.windows if e in data.valid]
    data.indexes = [(e, f) for e, f in data.indexes if e in data.train]
    for key, values in data.values.items():
        x = torch.cat(
            [torch.as_tensor(values[data.starts[e] : data.starts[e] + data.lengths[e]]) for e in data.train]
        )
        lo, hi = x.amin(0), x.amax(0)
        if not (hi > lo).all():
            raise ValueError(f"Constant channel on task 3 in {key}")
        data.stats[key] = dict(min=lo, max=hi, mean=x.mean(0), std=x.std(0, correction=0))
    data.meta.update(
        split="task 3 episode development split",
        train=data.train,
        eval=data.valid,
        training_windows=len(data.indexes),
        valid_windows=data.windows,
        task_counts={"train": {3: len(data.train)}, "eval": {3: len(data.valid)}},
        stats={k: {op: v.tolist() for op, v in stats.items()} for k, stats in data.stats.items()},
    )
    print(
        "Task 3 only.", len(data.train), "train and", len(data.valid), "development episodes.", flush=True
    )


def annotated_windows(data, path):
    """Rows must be reviewed training windows. Never infer a grasp from a timestamp alone."""
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            e, f, phase = int(row["episode"]), int(row["frame"]), row["phase"].strip()
            if e not in data.train or phase not in PHASES or not 0 <= f <= data.lengths[e] - 40:
                raise ValueError("Expected a valid 40-action training window and a known phase")
            if (e, phase) in rows or (e, f) in rows.values():
                raise ValueError("Repeated phase or start frame in an episode")
            rows[e, phase] = (e, f)
    if not rows:
        raise ValueError("Empty training phase file")
    missing = {str(e): [phase for phase in PHASES if (e, phase) not in rows] for e in data.train}
    data.meta["missing_phases"] = missing
    data.meta["phases"] = [[e, p, f] for (e, p), (_, f) in sorted(rows.items())]
    return sorted(rows.values())


def training_schedule(data, seed, steps, scope, phases):
    if scope == "all":
        if phases is not None:
            raise ValueError("Use phases with task3 only")
        return data.training_samples(seed, steps)
    task3(data)
    rng = random.Random(seed)
    order = annotated_windows(data, phases) if phases is not None else list(data.train)
    schedule = []
    while len(schedule) < steps:
        rng.shuffle(order)
        for item in order:
            if len(schedule) >= steps:
                break
            schedule.append(item if phases is not None else (item, rng.randrange(data.lengths[item] - 39)))
    return schedule


def hold_error(data, episode, frame, target):
    """Repeat the measured state in raw units and scale it with training ACTION statistics."""
    state = torch.as_tensor(data.values["observation.state"][data.starts[episode] + frame])
    stats = data.stats["action"]
    held = 2 * (state - stats["min"]) / (stats["max"] - stats["min"]) - 1
    if held.shape != (6,) or target.shape[-1] != 6 or not torch.isfinite(held).all():
        raise ValueError("Invalid state baseline")
    return float((target - held.double()).abs().mean())


def summarize_hold(rows):
    by_ep = defaultdict(list)
    for e, _f, error in rows:
        by_ep[e].append(error)
    episodes = {str(e): statistics.fmean(v) for e, v in by_ep.items()}
    return dict(
        episode_weighted=statistics.fmean(episodes.values()),
        per_episode=episodes,
        convention="Raw state repeated in absolute action units, scaled without clipping.",
    )
