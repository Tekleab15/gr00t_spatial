"""Offline ARM100 connectivity test and independently fitted action-reader comparison."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

SOURCE = "338de58de83e813723b085ecd6492296d71f7411b67c1e5a5e5b17dd49e2620c"
RUNNER = "c63acfc1ed8f0324399df0fc784a5ab423b309a6094e15758a63500a174e3bca"
REPO = Path(__file__).resolve().parents[2]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["smoke", "compare"])
    p.add_argument("--runner", type=Path, default=os.getenv("ARM100_RUNNER"), help="Pinned ARM100_N17.zip")
    p.add_argument("--root", type=Path, default=os.getenv("ARM100_TEST_ROOT"), help="ARM100 v3.0 dataset")
    p.add_argument(
        "--work",
        type=Path,
        default=os.getenv("ARM100_WORK"),
        help="Private folder containing runs/assets.json",
    )
    p.add_argument("--threads", type=int, default=8)
    p.add_argument(
        "--scope",
        choices=["task3", "all"],
        default="task3",
        help="Task 3 by default, or the original all-task protocol",
    )
    p.add_argument("--phases", type=Path, help="Optional task 3 training CSV with episode,frame,phase")

    p.add_argument(
        "--reference-plan", type=Path, help="Optional original pilot plan.json to verify during smoke"
    )
    p.add_argument("--smoke", type=Path, help="Passed smoke directory for compare")
    p.add_argument("--steps", type=int, help="Updates per independent fit, required for compare")
    p.add_argument("--seed", type=int, default=42, help="Training seed. The development split is fixed.")
    p.add_argument(
        "--draws", type=int, default=4, help="Prediction noise draws per evaluation window for compare"
    )
    a = p.parse_args(argv)
    for k in ("work", "runner", "root", "smoke", "reference_plan", "phases"):
        v = getattr(a, k)
        if v is not None:
            setattr(a, k, v.expanduser().resolve())
        elif k in ("work", "runner", "root"):
            p.error(f"Missing --{k} or corresponding environment variable")
    if not (1 <= a.threads <= 256 and 1 <= a.draws <= 32 and 0 <= a.seed < 2**31):
        p.error("Invalid thread, draw or seed value")
    if a.stage == "compare":
        if a.smoke is None or a.steps is None or a.steps < 2 or a.reference_plan:
            p.error("compare needs --smoke DIR and --steps >= 2. Use --reference-plan only with smoke.")
    elif a.steps is not None or a.smoke is not None or a.draws != 4:
        p.error("Use --steps, --smoke and --draws only with compare")
    return a


def load_modules(runner):
    require(
        runner.is_file() and hashlib.sha256(runner.read_bytes()).hexdigest() == RUNNER,
        "Use the original verified ARM100_N17.zip",
    )
    sys.path.insert(0, str(runner))
    import assets
    import n17data
    import n17model

    for module in (assets, n17data, n17model):
        require(Path(module.__file__).parent == runner, "Unexpected module outside the runner")
    from groot_spatial import train

    require(
        Path(train.__file__).resolve().parent == REPO / "groot_spatial"
        and train.fingerprint_source() == SOURCE,
        "Use the unmodified groot_spatial core from eb20158",
    )
    return assets, n17data, n17model


def prepare(a):
    work = a.work
    home = work / "runs"
    for d in ("runs", "hub", "xet", "datasets", "tmp"):
        path = work / d
        require(
            path.is_dir() and path.resolve().is_relative_to(work),
            f"Missing or unsafe work subdirectory {d}",
        )
        require(
            not any(path.resolve().is_relative_to(p) for p in (REPO, a.root)),
            "Keep experiment artifacts outside the source tree and dataset",
        )
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS=str(a.threads),
        MKL_NUM_THREADS=str(a.threads),
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_CACHE=str(work / "hub"),
        HF_ASSETS_CACHE=str(work / "assets"),
        HF_XET_CACHE=str(work / "xet"),
        HF_DATASETS_CACHE=str(work / "datasets"),
        TMPDIR=str(work / "tmp"),
    )
    for k in ("N17_BASE", "N17_COSMOS", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(k, None)
    assets, nd, nm = load_modules(a.runner)
    import cv2
    import torch

    torch.set_num_threads(a.threads)
    cv2.setNumThreads(1)
    marker = read(home / "assets.json")
    require(
        marker.get("base_revision") == assets.BASE_REV
        and marker.get("cosmos_revision") == assets.COSMOS_REV
        and marker.get("shards_sha256") == assets.SHARDS,
        "Check pinned revisions and weight hashes",
    )
    print("Verifying local snapshots and ARM100 data...", flush=True)
    base, cosmos = assets.resolve(home)
    for folder, repo, revision in [
        (base, assets.BASE, assets.BASE_REV),
        (cosmos, assets.COSMOS, assets.COSMOS_REV),
    ]:
        require(
            folder == work / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision,
            "Snapshot path differs from pinned cache",
        )
    data = nd.Dataset(a.root)
    files = sorted(Path(__file__).parent.glob("*.py"))
    identity = dict(
        runner_sha256=RUNNER,
        source_sha256=SOURCE,
        dataset_sha256=data.fingerprint(),
        code={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        data=data.meta,
        assets=marker,
        threads=a.threads,
        seed=a.seed,
        software={
            k: version(k)
            for k in ("torch", "transformers", "lerobot", "numpy", "pyarrow", "av", "safetensors")
        },
    )
    # Normalize tuples and integer dictionary keys once, just as the JSON file does.
    identity = json.loads(json.dumps(identity, allow_nan=False))
    if a.reference_plan:
        previous = read(a.reference_plan)
        for k in ("runner_sha256", "source_sha256", "dataset_sha256"):
            require(previous[k] == identity[k], f"Reference mismatch in {k}")
        require(
            all(previous["data"][k] == identity["data"][k] for k in ("train", "eval"))
            and previous["config_hashes"] == marker["metadata_sha256"]
            and previous["shards"] == assets.SHARDS,
            "Reference split or pretrained assets changed",
        )
    from .protocol import training_schedule

    schedule = training_schedule(data, a.seed, a.steps or 1, a.scope, a.phases)
    identity["scope"] = a.scope
    identity["data"] = json.loads(json.dumps(data.meta, allow_nan=False))
    if a.stage == "compare":
        passed = read(a.smoke / "smoke.json")
        require(
            passed.get("passed") is True and passed["identity"] == identity,
            "Run smoke again using the same code, environment, assets, data, threads and seed",
        )
    return nd, nm, data, base, cosmos, identity, schedule


def main():
    os.umask(0o077)
    sys.dont_write_bytecode = True
    args = parse_args()
    nd, nm, data, base, cosmos, identity, schedule = prepare(args)
    from .experiment import run_comparison, smoke

    out = Path(tempfile.mkdtemp(dir=args.work / "runs", prefix=f"action-{args.stage}-"))
    print("Output", out, flush=True)
    require(
        all(e in data.train and e not in data.valid for e, _ in schedule),
        "Evaluation episode leaked into training",
    )
    nd.write(
        out / "plan.json",
        dict(
            stage=args.stage,
            identity=identity,
            training_order=schedule,
            draws=args.draws if args.stage == "compare" else None,
            device="cpu",
            reference_plan=str(args.reference_plan or ""),
            reader_only=args.stage == "smoke",
            lr=1e-4,
            weight_decay=0.0 if args.stage == "smoke" else 1e-5,
            grad_clip=1.0,
            horizon=40,
            embodiment_id=10,
            absolute_actions=True,
            update_seed_start=args.seed + 2000,
            inference_seed_rule="1000000 + 10000 * draw + 2 * episode + (window_index % 2)"
            if args.stage == "compare"
            else "9209",
        ),
    )
    if args.stage == "smoke":
        result = smoke(nm, data, base, cosmos, args.seed, schedule[0])
        nd.write(out / "smoke.json", dict(passed=True, identity=identity, **result))
        print("PASS two reader-only updates and control restoration. No accuracy claim.")
    else:
        result = run_comparison(nm, data, base, cosmos, args.seed, schedule, args.draws, out)
        nd.write(out / "comparison.json", result)
        print("PASS matched comparison. Episode-weighted MAE", result["episode_weighted"])
    print("Completed", out, flush=True)


if __name__ == "__main__":
    main()
