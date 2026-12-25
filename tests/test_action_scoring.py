"""Tests for the matched ARM100 comparison, using only synthetic numbers."""

import json

import pytest

from experiments.action_reader.scoring import compare

LABELS = [5, 5, 3]
WINDOWS = [(e, f) for e in range(3) for f in (0, 40)]
DRAWS = 2


def example():
    scores = {"control": [], "pooled": [], "full": []}
    for j, (episode, frame) in enumerate(WINDOWS):
        for draw in range(DRAWS):
            full = 10 + episode + draw + j % 2
            for arm, delta in (("control", (1, 1, -2)[episode]), ("pooled", 2), ("full", 0)):
                scores[arm].append(
                    dict(
                        episode=episode,
                        frame=frame,
                        draw=draw,
                        task=LABELS[episode],
                        noise_seed=1_000_000 + draw * 10_000 + 2 * episode + j % 2,
                        mae=float(full + delta),
                    )
                )
    return scores


def test_matched_scores():
    scores = example()
    result = compare(scores, WINDOWS, LABELS, DRAWS)
    assert result["episode_count"] == 3 and result["rows_per_arm"] == 12
    assert result["episode_weighted"] == dict(
        control=12,
        pooled=14,
        full=12,
        full_minus_control=0,
        full_minus_pooled=-2,
    )
    assert result["equal_task"]["full_minus_control"] == 0.5
    assert result["per_task"]["5"]["n"] == 2
    assert result["per_episode"]["0"]["full"] == 11
    assert result["lower"] == {"full_minus_control": 2, "full_minus_pooled": 3}
    assert result["percentile_95"]["full_minus_pooled"] == [-2, -2]
    assert result["percentile_95"]["full_minus_control"] == [-1, 2]
    scores["pooled"].reverse()
    assert compare(scores, WINDOWS, LABELS, DRAWS) == result
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_single_episode_interval_unavailable():
    scores = {a: rs[:4] for a, rs in example().items()}
    assert all(v is None for v in compare(scores, WINDOWS[:2], LABELS, DRAWS)["percentile_95"].values())


@pytest.mark.parametrize(
    "key,value",
    [
        ("episode", -1),
        ("frame", 1),
        ("task", 0),
        ("draw", 2),
        ("noise_seed", 42),
        ("episode", False),
        ("mae", None),
        ("mae", True),
        ("mae", -1),
        ("mae", float("nan")),
        ("mae", float("inf")),
    ],
)
def test_invalid_prediction(key, value):
    scores = example()
    scores["pooled"][0][key] = value
    with pytest.raises(ValueError):
        compare(scores, WINDOWS, LABELS, DRAWS)


def test_missing_duplicate_or_wrong_arm():
    scores = example()
    scores["full"].pop()
    with pytest.raises(ValueError, match="Missing"):
        compare(scores, WINDOWS, LABELS, DRAWS)
    scores["full"].append(scores["full"][0])
    with pytest.raises(ValueError, match="duplicate"):
        compare(scores, WINDOWS, LABELS, DRAWS)
    scores.pop("control")
    with pytest.raises(ValueError, match="exactly"):
        compare(scores, WINDOWS, LABELS, DRAWS)


@pytest.mark.parametrize("windows", [[], [(0, 0)], [(0, 0), (0, 39)], [(0, -1), (0, 40)]])
def test_bad_window_plan(windows):
    with pytest.raises(ValueError):
        compare(example(), windows, LABELS, DRAWS)
