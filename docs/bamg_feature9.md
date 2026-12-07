# Nine-channel input feature experiment

A dedicated runner enables two new representations of the matrix. The original
files, including the code under `src`, and the source hashes of existing
experiments remain intact.

| Configuration | Matrix features | Purpose |
|---|---|---|
| Original runner | 1 log-diagonal channel + 9 row-normalized stencil entries, including the center = 10 | Original control |
| `row9` | 1 log-diagonal channel + 8 neighboring entries `A_ij / d_i` = 9 | Measure the effect of removing the center channel |
| `symmetric9` | 1 log-diagonal channel + 8 neighboring entries `A_ij / sqrt(d_i*d_j)` = 9 | Remove the center and use symmetric normalization |

Here `d_i = max(A_ii, 1e-14)`, and the log-diagonal channel is
`log(d_i / median(d) + 1e-12)`. The extractor checks every diagonal entry for
positivity before applying the floor. This check alone cannot establish that
the matrix is symmetric positive definite (SPD). The features preserve the sign
of each coupling and use zero for missing or out-of-grid neighbors. After the
log-diagonal channel, the offsets appear in this order:
`(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)`.
Both modes compute features from the actual matrix at each level, preserve
gradients through the Galerkin matrices, and leave the linear system itself
unchanged.

The 3 geometry channels and 16 support-mask channels bring the first layer to
**28 input channels**. The network retains five 3×3 convolutions, width 8,
ReLU, and 16 output slots. Fixed bilinear support permits at most 4 connections
per row. The injection, boundary row sums, and L1 bound are the same as in the
original study. The experiment uses all 16 mask channels without compressing
them to 4, and uses the original candidate selection. As with the original
representation, the features cannot encode all coarse-grid fill-in outside the
eight neighbor directions. Reducing arithmetic in the first convolution does
not guarantee a shorter time to convergence.

## Run settings and comparisons

Each mode provides smoke, 560-case, and 1,120-case configurations in
`configs/v6_7_bamg_energy_cnn_feature9_{row9|symmetric9}_{q1|1120_q1|smoke_q1}.json`.
Each differs from its corresponding original configuration only in
`models.weight.feature_mode`. Each research configuration therefore specifies
**18 training runs per mode** across three λ values (10, 30, 50), two
initialization methods (scratch and warm), and 3 seeds. It uses 15 supervised epochs, 8 fine-tuning epochs, and 280 validation
cases. It retains the original routing protocol, numerical baselines, and
10-channel CNN control.

Separate output directories alone do not guarantee identical TRAIN and
validation cases. The original generator excludes duplicates from nearby
experiments. To compare the feature modes, **pass the same existing routing
study to `--development-study`**, as shown below. The new adapter allows the
feature mode to differ and checks that the data seed, training budgets,
remaining model architecture, validation protocol, teacher, and source match.
It reads the reference study without modifying its files. The reference study
must have finished data preparation and must still have an unopened final/OOD
claim. A study in progress can serve as the reference, although timing
measurements should ideally run separately from other training jobs.

If a study has already opened its final/OOD evaluation, create a new development
cohort and share it across all three input representations. A new directory
cannot restore the independence of a holdout whose results have already been
seen.

## WSL example

Create a new worktree to keep the existing training checkout intact. Start in
the parent directory of the `adaptive-multigrid-bamg` checkout.

```bash
cd adaptive-multigrid-bamg &&
git fetch origin cnn-prolongation-bamg-energy-teacher &&
git worktree add --detach ../adaptive-multigrid-feature9 FETCH_HEAD
cd ../adaptive-multigrid-feature9
source ../adaptive-multigrid-bamg/.venv-bamg/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
```

Run the first experiment with `row9`.

```bash
python -u scripts/run_v6_7_bamg_energy_cnn_feature9.py run \
  --config configs/v6_7_bamg_energy_cnn_feature9_row9_q1.json \
  --source-study ../adaptive-multigrid-bamg/artifacts/initial_weights/mac_bamg \
  --teacher-comparison ../adaptive-multigrid-bamg/artifacts/bamg_energy_teacher_lambda_sweep_q1 \
  --development-study ../adaptive-multigrid-cnn-routing/artifacts/bamg_energy_cnn_routing_560_q1 \
  --output artifacts/bamg_feature9_row9_560_q1
```

For the second experiment, set the config to
`configs/v6_7_bamg_energy_cnn_feature9_symmetric9_q1.json` and the output to
`artifacts/bamg_feature9_symmetric9_560_q1`. Use the same paths for all other
arguments. After an interruption, **add `--resume` to the same full command**.
Each feature mode needs its own output directory, separate from the original
10-channel training directory. In both modes, the new runner uses the existing
memory-saving loader to read teacher labels one case at a time.

Once development evaluation finishes for each experiment, use that experiment's
output directory for the following commands.

```bash
python scripts/run_v6_7_bamg_energy_cnn_feature9.py report \
  --output artifacts/bamg_feature9_row9_560_q1
python scripts/run_v6_7_bamg_energy_cnn_feature9.py freeze \
  --output artifacts/bamg_feature9_row9_560_q1
python -u scripts/run_v6_7_bamg_energy_cnn_feature9.py evaluate-final \
  --output artifacts/bamg_feature9_row9_560_q1
python scripts/run_v6_7_bamg_energy_cnn_feature9.py report-final \
  --output artifacts/bamg_feature9_row9_560_q1
```

After an interrupted final evaluation, add `--resume` to `evaluate-final`.
Use `report-final --group ood_grid` to inspect results for the grid OOD split.
Finish selecting the feature mode on development validation before viewing
final/OOD results, and keep that choice fixed. For a 1,120-case study, use the
corresponding `1120_q1.json` config, a new output directory, and the 560-case
development reference for the same feature mode.

## Warm initialization and reproducibility

To initialize from the original 29-input checkpoint, the loader drops input
index 1 of the first convolution, which corresponds to the normalized center
channel, and copies the remaining weights. It preserves the order of the
log-diagonal, neighboring coupling, geometry, and mask channels. It starts a
new optimizer, resets training progress, and trains all layers. Dropping the
center channel also removes its interaction with zero padding, so the
conversion **changes the function computed by the model**. In `symmetric9`, the
coupling inputs also have a different meaning. The transfer initializes a new experiment, whose results should be compared
with training from scratch. Resuming the original 10-channel experiment
requires its original setup.
`initialization.json` records the source and target specifications, the transfer
rule, and `function_preserving: false`.

New checkpoints identify their input mode in `weight_spec.feature_mode`. The
dedicated runner uses that mode throughout training, resume, validation,
freezing, and final evaluation. The `old_cnn` control uses the original
10-channel features and checkpoint loader. The new study manifest includes
hashes for the feature code, adapter, runner, and memory adapter. A code or
configuration mismatch makes resume and final verification fail. The original
runner retains its source hashes. The `report` command reads saved results
without recomputing them.

The new APIs are `direct_features9` and `Feature9WeightCNN` in
`scripts/bamg_feature9.py`. Use the dedicated CLI for a full study. For direct
Python integration, use the `source_reader(), memory_mode(), feature9_mode()`
contexts. Run one study per process because the adapters replace function
bindings shared by all threads. The contexts restore the original bindings on
exit, including after an exception.

## Verification commands

```bash
python -m pytest tests/test_bamg_feature9.py tests/test_bamg_feature9_study.py
python -m pytest
```

The tests check the formulas, signs, boundary padding, autograd, checkpoints,
restoration of the original execution path, and shared development cohorts.
They also run small studies for both modes through training, resume,
validation, freeze, and final/OOD evaluation. Passing these small tests does
not establish a performance improvement on the 560- or 1,120-case studies.
