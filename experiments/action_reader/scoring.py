"""Paired, episode-level scoring for the three ARM100 development runs."""

import math
import random
import statistics
from collections import defaultdict

ARMS = ("control", "pooled", "full")
KEY = ("episode", "frame", "task", "draw", "noise_seed")
CONTRASTS = ("full_minus_control", "full_minus_pooled")
BOOTSTRAPS = 20_000
BOOTSTRAP_SEED = 42


def _index(windows, labels, draws):
    if type(draws) is not int or draws < 1 or not windows:
        raise ValueError("Expected positive draws and nonempty evaluation windows")
    starts = defaultdict(list)
    expected = set()
    for j, window in enumerate(windows):
        if not isinstance(window, (tuple, list)) or len(window) != 2:
            raise ValueError("Each window requires an episode and a start frame")
        e, f = window
        if type(e) is not int or not 0 <= e < len(labels) or type(f) is not int or f < 0:
            raise ValueError("Invalid evaluation episode or frame")
        if type(labels[e]) is not int or labels[e] < 0:
            raise ValueError("Invalid evaluation task")
        starts[e].append(f)
        for d in range(draws):
            expected.add((e, f, labels[e], d, 1_000_000 + d * 10_000 + 2 * e + j % 2))
    if any(len(fs) != 2 or abs(fs[0] - fs[1]) < 40 for fs in starts.values()):
        raise ValueError("Need two disjoint 40-frame windows per evaluation episode")
    return expected


def _read(arm, rows, expected):
    values = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{arm} requires one dictionary per prediction")
        key = tuple(row.get(k) for k in KEY)
        if any(type(i) is not int for i in key) or key not in expected or key in values:
            raise ValueError(f"{arm} has an invalid or duplicate prediction key {key}")
        mae = row.get("mae")
        if type(mae) not in (int, float) or not math.isfinite(mae) or mae < 0:
            raise ValueError(f"Invalid {arm} MAE for {key}")
        values[key] = mae
    if values.keys() != expected:
        raise ValueError(f"Missing {arm} predictions")
    return values


def _average(rows):
    return {k: statistics.fmean(r[k] for r in rows) for k in (*ARMS, *CONTRASTS)}


def _intervals(episodes):
    if len(episodes) < 2:
        return {k: None for k in CONTRASTS}
    rng = random.Random(BOOTSTRAP_SEED)
    samples = {k: [] for k in CONTRASTS}
    for _ in range(BOOTSTRAPS):
        paired = rng.choices(episodes, k=len(episodes))
        for k in CONTRASTS:
            samples[k].append(statistics.fmean(r[k] for r in paired))
    result = {}
    for k, values in samples.items():
        cuts = statistics.quantiles(values, n=40, method="inclusive")
        result[k] = [cuts[0], cuts[-1]]
    return result


def compare(scores, windows, labels, draws):
    """Score the same targets and noise in each arm. Negative differences favor full."""
    if set(scores) != set(ARMS):
        raise ValueError("Expected exactly control, pooled and full")
    expected = _index(windows, labels, draws)
    values = {a: _read(a, scores[a], expected) for a in ARMS}
    by_episode = defaultdict(list)
    for key in sorted(expected):
        row = {a: values[a][key] for a in ARMS}
        for a in ("control", "pooled"):
            row[f"full_minus_{a}"] = row["full"] - row[a]
        by_episode[key[0]].append(row)

    episodes = {str(e): dict(task=labels[e], **_average(rs)) for e, rs in by_episode.items()}
    rows = list(episodes.values())
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)
    tasks = {str(t): dict(n=len(rs), **_average(rs)) for t, rs in by_task.items()}
    return {
        "episode_count": len(rows),
        "windows": len(windows),
        "draws": draws,
        "rows_per_arm": len(expected),
        "episode_weighted": _average(rows),
        "equal_task": _average(tasks.values()),
        "per_task": tasks,
        "per_episode": episodes,
        "lower": {k: sum(r[k] < 0 for r in rows) for k in CONTRASTS},
        "bootstrap": {"unit": "episode", "replicates": BOOTSTRAPS, "seed": BOOTSTRAP_SEED},
        "percentile_95": _intervals(rows),
        "scope": "Processed six-joint MAE. Negative favors full. Intervals assume independent "
        "episodes and are conditional on the fitted models. Robot success is unmeasured.",
    }
