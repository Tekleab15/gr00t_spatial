# Does action-conditioned access to fine patches help ARM100?

The original [Qwen reader](../../groot_spatial/README.md) stays available. This experiment adds a separate visual path to the GR00T N1.7 action head. The goal is to measure the value of fine within-camera content when predicting demonstrated joint commands. This code reads recorded demonstrations only. It has no hardware or deployment interface.

## How the reader works

1. Read the final visual transformer block before patch merging. Restore the two camera grids using the existing packing logic. Each action query can read every valid patch from both current views. No future images are used.
2. Choose the lower middle image cross-attention block of the alternating DiT, after a state-mixing block. In the 32-block configuration with image attention at indices 2, 6, 10 and so on, this is block 14 (zero-based). Check the printed routing rather than assuming a particular configuration.
3. Project normalized action tokens into four query heads of width 32 each. Add row, column and camera embeddings to keys. Values contain visual features. Reuse keys and values only within that policy call. Inject the residual into action tokens, leaving the state token unchanged at that injection.
4. The output projection starts at zero. Predictions must initially match the control for identical noise. Only the output projection can learn on the first update. Query, key and value projections should receive gradients on the second.

The old image-query visibility histogram in the smoke output is a calculation from the causal mask. For two 16 by 22 grids with merge 2 the histogram is 87 queries with zero fine keys, 88 with 352, and one with 704. It describes the original added path only. The original visual tokens and later text queries can carry information from the scene. The new path reads all 704 patches in this example.

## 1. Check the implementation locally

Use the source checkout as the working directory. The experimental package lives outside the installed core so its source hash remains unchanged. Use an environment with the GR00T dependencies. The CPU tests were developed with Python 3.12, PyTorch 2.15, LeRobot 0.7.1 and Transformers 5.27.1. The experiment relies on private LeRobot interfaces.

```bash
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -B -m pytest -q -rs --tb=short -p no:cacheprovider tests/test_action_*.py
python -B -m experiments.action_reader --help
```

Tests use synthetic inputs, including a tiny random N1.7 policy and a separate full-width reader. Two tests require the existing ARM100 pilot runner. They skip when ARM100_RUNNER is unset. To include them, set the variable before running pytest.

## 2. Check the pretrained path offline

Real runs reuse the pilot's local `ARM100_N17.zip` for the exact preprocessing, training step and noise conventions. This external file is required for both commands below. Its SHA256 must be `c63acfc1ed8f0324399df0fc784a5ab423b309a6094e15758a63500a174e3bca`. No archive, credentials, trained weights or robot data are bundled in this repository. The checks also pin the original core Python sources at `eb20158`. The runner's existing pair command targets the old Qwen readers.

Use an allocated private work directory with the original `runs/assets.json`, local pinned hub snapshots, and cache folders from the pilot. Replace the example paths.

```bash
export ARM100_RUNNER="$HOME/ARM100_N17.zip"
export ARM100_TEST_ROOT="/path/to/arm100-merged"
export ARM100_WORK="/path/to/private/arm100-n17"
python -B -u -m experiments.action_reader smoke --scope task3 --threads 8 --seed 42
```

To verify against an earlier pilot, also pass `--reference-plan /path/to/original/plan.json` to smoke. It checks the old split and data before narrowing to task 3. Each invocation creates a new private output directory under the work folder's runs directory. The previous pilot remains separate.

Inspect these checks before spending time on a comparison.

- The CPU run must verify local assets and data, confirm the processed camera key order, load pretrained weights, and match the control exactly at initialization. Confirm the **physical** camera assignments and observation timing separately from their labels.
- Two reader-only updates use the same training example. Look for finite gradients with the pattern above and any measurable change in actions. The ablations replace patch content with pooled content, remove explicit coordinates or shuffle coordinates within each view. The resulting differences measure sensitivity.
- The final disabled prediction must equal the original prediction. A successful run writes `smoke.json`. Keep the printed directory. No trained smoke weights are reused.

## 3. Compare independent fits

Use the same scope, seed, number of threads, software, data and experiment code that passed smoke. Run the next command only when ready for three independent CPU fits and three fresh model reloads. This example gives each arm 132 updates, equivalent to three passes through 44 training episodes under the default task 3 sampler. It is a development budget, not a convergence criterion.

```bash
python -B -u -m experiments.action_reader compare \
    --smoke "/path/to/the/passed/action-smoke-XXXXXXXX" \
    --scope task3 --threads 8 --seed 42 --steps 132 --draws 4
```

| Fit | Additional path | Interpretation |
| --- | --- | --- |
| control | None | Pretrained visual pathway plus LoRA and the embodiment interface |
| pooled | Repeat each camera's mean normalized feature over its grid | Tests a per-view summary with the same extra parameter shapes |
| full | Individual patches on their own grids | Tests access to fine within-view content |

All three disable the early Qwen readers. For a fair comparison the code checks common trainable initialization, identical processed examples, noisy action trajectories, flow timesteps, evaluation inputs and prediction seeds. The two readers also start with identical weights. Every arm is optimized independently from the original base with AdamW, learning rate 0.0001, weight decay 0.00001 and global norm clipping at 1. Each update uses one 40-step chunk. The reader is explicitly included in clipping and checkpoint export. Each trained sidecar must reproduce a fixed prediction after reload on a fresh base before evaluation.

### Sampling

- `--scope task3` uses the existing episode split restricted to task index 3. In the pilot export this is green cube onto orange cube, with 44 training and six development episodes. Scaling is refit on those training episodes alone. Each pass shuffles the episodes and selects one valid start per episode. Uniform starts can include idle periods.
- For manually checked training windows pass the same `--phases FILE.csv` to both commands. The columns are `episode,frame,phase`. Use episode-relative zero-based starts. Allowed phase labels are `approach`, `grasp`, and `placement`. Include at most one start per phase per training episode. Missing phases are recorded. Each pass shuffles the supplied rows. Windows can overlap across phases. The code cannot verify a phase label visually.
- `--scope all` preserves the original all-task episode split, training normalization and window sampling. Long demonstrations receive more exposure. It does not accept a phase file. Keep scope fixed when comparing fitted arms. Direct comparisons to the old Qwen design require rerunning it with the same protocol or verifying every matching condition on equivalent runs.
- Both scopes use the two fixed, disjoint windows per development episode. These windows need not cover contact. At four draws task 3 yields 48 scores per arm and six episode units. Do not count noise draws as independent episodes.

### Reading results

Use the final `comparison.json` only after the command succeeds. A partial run may leave a plan, per-arm training logs, sidecars and prediction errors. The sidecars support offline replay with the original base. They omit optimizer state and cannot resume training.

1. Check `hold.episode_weighted`. This baseline repeats the raw current joint state using the training **action** scale without clipping the copied state. Confirm that measured states and absolute commands use compatible units. If this simple predictor matches the learned models, investigate timing, motion and label conventions first.
2. The primary mechanism contrast is `episode_weighted.full_minus_pooled`. The practical contrast is `episode_weighted.full_minus_control`. Negative differences favor full. Check per-episode results and the paired bootstrap intervals in `percentile_95`. Pooled features may still encode location implicitly, and identical grids can make the explicit position term cancel after pooling. The model sizes match but the effective capacity can differ.
3. These are six-channel normalized imitation errors conditional on a training seed. Six episodes give a limited screen. Repeat with fresh training seeds, verify camera and instruction dependence, and reserve independent scenes and sessions before making a spatial generalization claim. Actual task success needs separate supervised robot evaluation.

The implementation is for a single CPU process in eager FP32 mode with two views, one state token and no gradient checkpointing. It uses temporary hooks and rejects mismatched camera metadata or repeated backbone calls. Avoid concurrent use of the same policy instance.
