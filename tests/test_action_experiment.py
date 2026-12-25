"""Real runner and LeRobot calls, with the pretrained model and ARM100 data replaced by tiny fixtures."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_action_reader import toy

from experiments.action_reader import experiment as ex
from experiments.action_reader.__main__ import load_modules, parse_args
from groot_spatial import LoRAConfig, install_qwen_lora, lora_state_dict
from groot_spatial.interface import install_action_interface, interface_state_dict


def test_invalid_runner(tmp_path):
    wrong = tmp_path / "other.zip"
    wrong.write_bytes(b"invalid")
    with pytest.raises(RuntimeError, match="verified"):
        load_modules(wrong)


def test_compare_must_select_smoke_and_steps():
    args = ["compare", "--root", "a", "--work", "b", "--runner", "c"]
    with pytest.raises(SystemExit):
        parse_args(args + ["--steps", "2"])
    with pytest.raises(SystemExit):
        parse_args(args + ["--smoke", "d", "--steps", "1"])


@pytest.fixture
def experiment(monkeypatch, tmp_path):
    if not os.getenv("ARM100_RUNNER"):
        pytest.skip("Set ARM100_RUNNER to the pinned ARM100_N17.zip to exercise the optional runner")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    _, _, nm = load_modules(Path(os.environ["ARM100_RUNNER"]).resolve())
    monkeypatch.setattr(nm, "H", 4)
    monkeypatch.setattr(nm, "D", 6)
    monkeypatch.setattr(ex, "READER", dict(width=8, heads=2))
    data = SimpleNamespace(
        windows=[(e, f) for e in [1, 2] for f in [0, 40]],
        labels=[0, 0, 1],
        starts=[0, 80, 160],
        values={"observation.state": torch.zeros(240, 6)},
        stats={"action": {"min": -torch.ones(6), "max": torch.ones(6)}},
        raw=lambda *_: dict.fromkeys(nm.CAM),
    )

    def new_model(data, base, cosmos, device, seed, spatial, index):
        assert not spatial and device == "cpu"
        p, _, t = toy()
        p.config.chunk_size = p.config.n_action_steps = 4
        p.config.use_relative_actions = False
        p.config.output_features = {"action": SimpleNamespace(shape=(6,))}
        p.config.embodiment_tag = "new_embodiment"
        p.config.base_model_path = str(tmp_path)
        p._groot_version = "n1.7"
        ad = p._groot_model.backbone
        nm.seed_all(seed)
        install_qwen_lora(ad, LoRAConfig(layer_indices=(0,), rank=2))
        interface = install_action_interface(p, 0)
        shared = nm.tensors_hash({**lora_state_dict(ad), **interface_state_dict(interface)})
        groups = [
            dict(name=k, params=[v for v in m.parameters() if v.requires_grad])
            for k, m in (("lora", ad), ("interface", p._groot_model.action_head))
        ]
        sizes = {g["name"]: sum(v.numel() for v in g["params"]) for g in groups}
        opt = torch.optim.AdamW(groups, lr=1e-4, weight_decay=1e-5)
        proc = SimpleNamespace(steps=[nm.GrootN17PackInputsStep()], batch=t)
        return p, proc, ad, interface, opt, dict(shared_init=shared, base_params=123, trainable=sizes)

    def synthetic_batch(data, proc, index):
        b = {k: v.clone() for k, v in proc.batch.items()}
        b["state"] += index[0] * 0.1
        b["action"] += index[1] * 0.001
        return b

    monkeypatch.setattr(nm, "build", new_model)
    monkeypatch.setattr(nm, "processed", synthetic_batch)
    return nm, data


def test_two_reader_updates(experiment):
    nm, data = experiment
    check = ex.smoke(nm, data, None, None, 42, (0, 0))
    assert check["routing"]["calls"] == 4 and check["shifts"]["disabled"] > 0
    assert len(check["updates"]) == 2
    json.dumps(check, allow_nan=False)


def test_three_fresh_fits_and_reloads(experiment, tmp_path):
    nm, data = experiment
    result = ex.run_comparison(nm, data, None, None, 42, [(0, 0), (0, 40)], 2, tmp_path)
    assert result["rows_per_arm"] == 8
    for name, meta in result["arms"].items():
        assert meta["replay"]
        assert bool(meta["reader_config"]) == (name != "control")
        rows = (tmp_path / name / "train.jsonl").read_text().splitlines()
        assert len(rows) == 2
        if name != "control":
            assert json.loads(rows[-1])["grad_norm_action_reader"] > 0
    json.dumps(result, allow_nan=False)


def test_offline_smoke_identity_and_reference(monkeypatch, tmp_path):
    """Exercise the command boundary using fake asset paths and metadata, never a network client."""
    from experiments.action_reader import __main__ as cli

    monkeypatch.setattr(cli.os, "environ", os.environ.copy())
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(cli, "version", lambda k: "test")
    work = tmp_path / "work"
    for d in ("runs", "hub", "xet", "datasets", "tmp", "assets"):
        (work / d).mkdir(parents=True)
    asset = dict(
        base_revision="123",
        cosmos_revision="789",
        shards_sha256={"weights": "abc"},
        metadata_sha256={"test": "xyz"},
    )
    marker = work / "runs" / "assets.json"
    marker.write_text(json.dumps(asset))

    def resolve(home):
        assert home == work / "runs"
        return tuple(
            work / "hub" / ("models--" + name) / "snapshots" / rev
            for name, rev in [("base", "123"), ("processor", "789")]
        )

    fake = SimpleNamespace(
        BASE_REV="123",
        COSMOS_REV="789",
        BASE="base",
        COSMOS="processor",
        SHARDS=asset["shards_sha256"],
        resolve=resolve,
    )
    data = SimpleNamespace(
        meta=dict(train=[1], eval=[2]),
        fingerprint=lambda: "verified",
        training_samples=lambda seed, n: [(1, 0)] * n,
    )
    monkeypatch.setattr(
        cli, "load_modules", lambda _: (fake, SimpleNamespace(Dataset=lambda _: data), None)
    )
    plan = tmp_path / "pilot.json"
    plan.write_text(
        json.dumps(
            dict(
                source_sha256=cli.SOURCE,
                runner_sha256=cli.RUNNER,
                dataset_sha256="verified",
                data=data.meta,
                shards=fake.SHARDS,
                config_hashes=asset["metadata_sha256"],
            )
        )
    )
    common = [
        "--scope",
        "all",
        "--root",
        str(tmp_path / "data"),
        "--work",
        str(work),
        "--runner",
        "test.zip",
    ]
    smoke = parse_args(["smoke", "--reference-plan", str(plan), *common])
    _, _, _, _, _, identity, schedule = cli.prepare(smoke)
    assert schedule == [(1, 0)]
    (tmp_path / "smoke.json").write_text(json.dumps(dict(passed=True, identity=identity)))
    compare = parse_args(["compare", "--steps", "2", "--smoke", str(tmp_path), *common])
    assert cli.prepare(compare)[-1] == [(1, 0), (1, 0)]
    data.fingerprint = lambda: "changed"
    with pytest.raises(RuntimeError, match="Reference mismatch"):
        cli.prepare(smoke)
    with pytest.raises(RuntimeError, match="Run smoke again"):
        cli.prepare(compare)
    marker.write_text(json.dumps(dict(asset, base_revision="unverified")))
    with pytest.raises(RuntimeError, match="pinned revisions"):
        cli.prepare(compare)
