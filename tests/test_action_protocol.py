"""Synthetic coverage of normalization, episode splitting and phase schedules."""

from types import SimpleNamespace

import pytest
import torch

from experiments.action_reader.protocol import hold_error, training_schedule


def fake():
    # Evaluation values are deliberately outside the training range.
    x = torch.arange(400, dtype=torch.float32)[:, None].expand(400, 6)
    return SimpleNamespace(
        train=[0, 1, 2],
        valid=[3, 4],
        labels=[3, 3, 4, 3, 2],
        lengths=[80] * 5,
        starts=[0, 80, 160, 240, 320],
        values={"observation.state": x + 1, "action": x},
        stats={},
        meta={},
        windows=[(e, f) for e in (3, 4) for f in (0, 40)],
        indexes=[(e, 0) for e in (0, 1, 2)],
    )


def test_task3_training_only_scaling_and_balanced_schedule():
    data = fake()
    order = training_schedule(data, 42, 20, "task3", None)
    assert order == training_schedule(fake(), 42, 20, "task3", None)
    assert [order[0]] == training_schedule(fake(), 42, 1, "task3", None)
    assert all(0 <= f <= 40 for _, f in order)
    assert all({e for e, _ in order[i : i + 2]} == {0, 1} for i in range(0, 20, 2))
    assert data.train == [0, 1] and data.valid == [3] and data.windows == [(3, 0), (3, 40)]
    assert data.stats["action"]["max"].tolist() == [159] * 6
    assert hold_error(data, 3, 0, torch.ones(1, 40, 6)) == pytest.approx(2 * 241 / 159 - 2)


def test_phases_training_only(tmp_path):
    data = fake()
    path = tmp_path / "phases.csv"
    path.write_text("episode,frame,phase\n0,0,approach\n1,40,placement\n")
    schedule = training_schedule(data, 42, 4, "task3", path)
    assert set(schedule) == {(0, 0), (1, 40)}
    assert data.meta["missing_phases"]["0"] == ["grasp", "placement"]
    for row in ("3,0,grasp", "2,0,grasp", "1,41,grasp", "0,0,grasp", "0,10,approach", "1,0,other"):
        path.write_text(f"episode,frame,phase\n0,0,approach\n{row}\n")
        with pytest.raises(ValueError):
            training_schedule(fake(), 42, 4, "task3", path)


def test_all_keeps_original_schedule():
    data = fake()
    data.training_samples = lambda seed, steps: [(2, seed)] * steps
    assert training_schedule(data, 23, 2, "all", None) == [(2, 23), (2, 23)]
    assert data.train == [0, 1, 2]
