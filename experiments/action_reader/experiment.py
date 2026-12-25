"""Offline, single-process research runs using the pinned ARM100 preprocessing and policy."""

import csv
import gc
import hashlib
import json
import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch

from groot_spatial import load_lora_state_dict, lora_state_dict
from groot_spatial.interface import interface_state_dict, load_interface_state_dict

from .protocol import hold_error, summarize_hold
from .reader import ActionReader, locate
from .scoring import ARMS, KEY, compare

READER = dict(width=128, heads=4)
FORMAT = "action-reader-v1"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


@dataclass
class Fit:
    policy: torch.nn.Module
    processor: object
    wrapper: torch.nn.Module
    interface: dict
    optimizer: torch.optim.Optimizer
    reader: ActionReader | None
    meta: dict

    def bind(self, batch):
        if self.reader is None:
            return nullcontext()
        return self.reader.bind(self.policy, batch, mode=self.meta["arm"])

    def predict(self, nm, batch, seed):
        with self.bind(batch) as routing:
            result = nm.predict(self.policy, batch, seed)
        if routing is not None:
            expected = self.policy._groot_model.action_head.num_inference_timesteps
            require(routing["calls"] == expected, "Expected one injection per denoising iteration")
        return result

    def snapshot(self):
        return dict(
            format=FORMAT,
            meta=self.meta,
            lora=lora_state_dict(self.wrapper),
            interface=interface_state_dict(self.interface),
            reader=self.reader.state_dict() if self.reader is not None else {},
        )

    def restore(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        require(
            saved["format"] == FORMAT and saved["meta"] == self.meta, "Incorrect sidecar or architecture"
        )
        load_lora_state_dict(self.wrapper, saved["lora"])
        load_interface_state_dict(self.interface, saved["interface"])
        if self.reader is not None:
            self.reader.load_state_dict(saved["reader"], strict=True)
        else:
            require(not saved["reader"], "Control checkpoint contains reader tensors")


def build(nm, data, base, cosmos, seed, first, arm):
    require(arm in ARMS, "Unknown training arm")
    p, proc, ad, interface, opt, meta = nm.build(data, base, cosmos, "cpu", seed, False, first)
    require(
        ad.enabled is False and not any(v.requires_grad for v in ad.readers.parameters()),
        "Original Qwen readers must be disabled and frozen",
    )
    pack = next(s for s in proc.steps if isinstance(s, nm.GrootN17PackInputsStep))
    keys = list(pack._ordered_image_keys(data.raw(*first)))
    require(keys == list(nm.CAM), "Expected front and wrist in the original processor order")
    meta.update(arm=arm, seed=seed, cameras=keys, lora=ad.lora_config, reader_config=None)
    reader = None
    if arm != "control":
        nm.seed_all(seed + 700)
        reader = ActionReader.for_policy(p, **READER)
        opt.add_param_group(dict(name="action_reader", params=list(reader.parameters())))
        meta["reader_config"] = dict(
            **READER, block=locate(p)[-1], init=nm.tensors_hash(reader.state_dict())
        )
        meta["trainable"]["action_reader"] = sum(q.numel() for q in reader.parameters())
    return Fit(p, proc, ad, interface, opt, reader, meta)


def smoke(nm, data, base, cosmos, seed, index):
    """Freeze everything except the reader, and check that the first two updates reach the expected weights."""
    arm = build(nm, data, base, cosmos, seed, index, "full")
    p, r = arm.policy, arm.reader
    p.requires_grad_(False)
    b = nm.processed(data, arm.processor, index)
    baseline = nm.predict(p, b, 9209)
    with r.bind(p, b) as routing:
        initial = nm.predict(p, b, 9209)
    require(routing["calls"] == p._groot_model.action_head.num_inference_timesteps, "Check denoising calls")
    torch.testing.assert_close(initial, baseline, atol=0, rtol=0)
    print("PASS zero-init parity. Cameras", arm.meta["cameras"], "routing", routing, flush=True)
    opt = torch.optim.AdamW(
        [dict(name="action_reader", params=list(r.parameters()))], lr=1e-4, weight_decay=0.0
    )
    updates = []
    for i in (1, 2):
        with r.bind(p, b) as st:
            metrics = nm.measure(p, b, opt, seed + 1999 + i)
        require(st["calls"] == 1, "Expected one training injection")
        grads = {k: float(v.grad.norm()) for k, v in r.named_parameters() if v.grad is not None}
        require(
            len(grads) == len(list(r.parameters())) and all(map(math.isfinite, grads.values())),
            "Missing or invalid gradients",
        )
        require(grads["out.weight"] > 0, "Disconnected output")
        if i == 1:
            require(
                all(x == 0 for k, x in grads.items() if k != "out.weight"),
                "Check zero output initialization",
            )
        else:
            require(
                all(grads[k] > 0 for k in ("project_q.weight", "project_k.weight", "project_v.weight")),
                "Missing query, key or value gradient",
            )
        require(all(v.grad is None for v in p.parameters()), "Unexpected gradient on the underlying policy")
        updates.append(dict(**metrics, post_clip=grads))
        print("Update", i, "post-clip gradients", grads, flush=True)
    trained = arm.predict(nm, b, 9209)
    shifts = {"disabled": float((trained - baseline).abs().mean())}
    require(shifts["disabled"] > 0, "No action shift after two updates")
    for mode in ("pooled", "no_xy", "shuffle_xy"):
        with r.bind(p, b, mode, shuffle_seed=88515):
            shifts[mode] = float((trained - nm.predict(p, b, 9209)).abs().mean())
    torch.testing.assert_close(nm.predict(p, b, 9209), baseline, atol=0, rtol=0)
    print("Mean absolute output shifts relative to trained reader", shifts, flush=True)
    return dict(
        window=index,
        routing=routing,
        cameras=arm.meta["cameras"],
        config=arm.meta["reader_config"],
        parameters=arm.meta["trainable"]["action_reader"],
        updates=updates,
        shifts=shifts,
    )


def train(nm, data, fit, schedule, folder):
    """Fingerprint processed demonstrations and the realized noisy flow inputs."""
    batches, flow = hashlib.sha256(), hashlib.sha256()
    calls = 0

    def record(module, inputs):
        nonlocal calls
        trajectory, timestep = inputs[:2]
        require(tuple(trajectory.shape) == (1, nm.H, nm.D), "Unexpected flow shape")
        flow.update(nm.tensors_hash(dict(trajectory=trajectory, timestep=timestep)).encode())
        calls += 1

    hook = fit.policy._groot_model.action_head.action_encoder.register_forward_pre_hook(record)
    try:
        with (folder / "train.jsonl").open("x") as stream:
            for i, index in enumerate(schedule, 1):
                batch = nm.processed(data, fit.processor, index)
                batches.update(nm.tensors_hash(batch).encode())
                with fit.bind(batch) as routing:
                    metrics = nm.measure(fit.policy, batch, fit.optimizer, fit.meta["seed"] + 1999 + i)
                require(
                    calls == i and (routing is None or routing["calls"] == 1), "Unexpected training route"
                )
                row = dict(step=i, episode=index[0], frame=index[1], **metrics)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                if i == 1 or i % 10 == 0 or i == len(schedule):
                    print(folder.name, row, flush=True)
    finally:
        hook.remove()
    return dict(training_batches=batches.hexdigest(), training_flow=flow.hexdigest())


def evaluate(nm, data, fit, draws, folder):
    batches = hashlib.sha256()
    rows, held = [], []
    with (folder / "errors.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*KEY, "mae"))
        writer.writeheader()
        for j, (e, f) in enumerate(data.windows):
            b = nm.processed(data, fit.processor, (e, f))
            batches.update(nm.tensors_hash(b).encode())
            target = b["action"][:, :, :6].detach().cpu().double()
            held.append((e, f, hold_error(data, e, f, target)))
            for draw in range(draws):
                seed = 1_000_000 + draw * 10000 + 2 * e + j % 2
                pred = fit.predict(nm, b, seed)
                require(pred.shape == target.shape, "Unexpected action shape")
                row = dict(
                    episode=e,
                    frame=f,
                    task=data.labels[e],
                    draw=draw,
                    noise_seed=seed,
                    mae=float((pred - target).abs().mean()),
                )
                rows.append(row)
                writer.writerow(row)
            stream.flush()
            if (j + 1) % 10 == 0 or j + 1 == len(data.windows):
                print(folder.name, "scored", j + 1, "windows", flush=True)
    return rows, batches.hexdigest(), summarize_hold(held)


def run_comparison(nm, data, base, cosmos, seed, schedule, draws, out: Path):
    """Start each fit from the same base and evaluate only after a fresh-model round trip."""
    scores, meta = {}, {}
    for name in ARMS:
        folder = out / name
        folder.mkdir()
        first = schedule[0]
        arm = build(nm, data, base, cosmos, seed, first, name)
        if name != "control":
            for key in ("base_params", "shared_init", "cameras", "lora"):
                require(arm.meta[key] == meta["control"][key], f"Unmatched {key}")
        if name == "full":
            require(
                arm.meta["reader_config"] == meta["pooled"]["reader_config"],
                "Reader initialization changed",
            )
        fingerprints = train(nm, data, arm, schedule, folder)
        if name != "control":
            for k, v in fingerprints.items():
                require(v == meta["control"][k], f"Pairing failed for {k}")
        before = arm.predict(nm, nm.processed(data, arm.processor, first), 9209)
        with (folder / "sidecar.pt").open("xb") as stream:
            torch.save(arm.snapshot(), stream)
        del arm
        gc.collect()
        arm = build(nm, data, base, cosmos, seed, first, name)
        arm.restore(folder / "sidecar.pt")
        after = arm.predict(nm, nm.processed(data, arm.processor, first), 9209)
        torch.testing.assert_close(after, before, atol=0, rtol=0)
        print(name, "PASS exact action replay from fresh base plus trained sidecar", flush=True)
        scores[name], digest, hold = evaluate(nm, data, arm, draws, folder)
        if name != "control":
            require(digest == meta["control"]["eval_batches"], "Evaluation inputs changed")
        meta[name] = dict(**arm.meta, **fingerprints, eval_batches=digest, replay=True)
        nm.write(folder / "complete.json", meta[name])
        del arm
        gc.collect()
    result = compare(scores, data.windows, data.labels, draws)
    return dict(seed=seed, steps=len(schedule), arms=meta, hold=hold, **result)
