# BAMG teacher and Weight CNN with fixed bilinear support

With `support_mode: "fixed_bilinear"`, **teacher label generation, supervised training, residual fine-tuning, and deployment** all use the same geometric connections. Each row has one, two, or four connections, depending on its position. A top-k mask with `k=4` selects connections by rank. In fixed-support mode, geometry determines the connections independently of k. Both modes preserve the boundary row sums, identity injection, and signed-row L1 cap.

The teacher uses the existing BAMG least-squares fit to relaxed test vectors and bootstrap enrichment. It optimizes only the weights on the prescribed neighboring connections. The Weight CNN predicts the weights directly on the same mask, without adding a learned correction to bilinear weights. The comparison uses the same classical `line_alt` smoother, pre- and post-smoothing sweeps, full coarsening, Galerkin operators built from each level's prolongation, and coarse-grid LU solve.

If the initial Q1 matrix A has a nine-point stencil and every level uses this support, each coarse matrix also fits within a nine-point stencil. This avoids distant coarse connections that would disable the batched line solve. Convergence failures and warm solve times relative to EM5 still need to be measured.

## Retraining the CNN and using existing checkpoints

- The `teacher` command and the `bootstrap_C` comparison evaluate the numerical teacher without training a CNN.
- A CNN trained with a freely selected mask needs a new evaluation on the fixed mask. Keep the new results separate from the earlier `benchmark.json`.
- This mode uses a single Weight CNN for supervised training and fine-tuning. It does not use a Mask CNN.
- Supply `--init-weight` to start a new training run from a compatible BAMG Weight CNN. Further training is still required.
- Supported sources of weight tensors are `supervised_models.pt`, `deployment_uniform.pt`, `deployment_terminal.pt`, `pretrain.pt`, and `finetune_*.pt`. The model specification must match exactly. There is no automatic conversion for older residual CNNs with a different architecture.
- Initialization imports only the weights. It excludes the optimizer, prior update count, Mask CNN, and previous mask. The run records the original file's SHA-256 in `weight_initialization.json` and leaves the source file intact.
- Use `--resume` to continue **the same interrupted run already started in the new mode**. The command rejects the combination of `--resume` and `--init-weight`.

The geometric mask is independent of both A and the reference Weight CNN, so mask generation needs neither CNN inference nor a reference Galerkin hierarchy. Masks and candidate indices for the same grid share a cache, which also reduces duplication in checkpoints. The student hierarchy is rebuilt from the current Weight CNN's values.

## Running the study

Run the following commands from the repository root with the existing Python environment active. Use **a new output directory** to preserve the original study's source manifest. To reproduce earlier results, keep a separate checkout at the earlier commit.

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONUNBUFFERED=1

# Smoke-test the pipeline, training, and benchmarking on seven PDE families at Q1 n=15
python scripts/run_v6_7_bamg_study.py run \
  --config configs/v6_7_bamg_compact_smoke_q1.json \
  --output artifacts/bamg_compact_smoke_q1

# Start a new Weight CNN with 6- then 12-cycle rollouts and intermediate warm checkpoint selection
python scripts/run_v6_7_bamg_study.py run \
  --config configs/v6_7_bamg_compact_research_q1.json \
  --output artifacts/bamg_compact_warm612_q1

# Resume the interrupted run without passing init-weight
python scripts/run_v6_7_bamg_study.py run \
  --config configs/v6_7_bamg_compact_research_q1.json \
  --output artifacts/bamg_compact_warm612_q1 \
  --resume

```

The loader rejects a checkpoint if fields such as `hidden`, `depth`, `activation`, `geometry`, or `mask_mode` differ from the new configuration. Match the configuration to the source model specification before preparing the new study. Omit `--init-weight` to train from scratch. The configured update count specifies the amount of new training, including for a warm start. To initialize from existing weights, add `--init-weight artifacts/bamg_research_q1/deployment_terminal.pt` to the first `run` command.

### Freezing the checkpoint for subsequent CNN studies

Once validation has finished and a model has met the selection criteria, run the following command on the same output directory.

```bash
python scripts/run_v6_7_bamg_study.py freeze --output artifacts/bamg_compact_warm612_q1
```

This creates `data/research_freeze.json` in the output directory. Subsequent CNN studies require this file.

## Residual fine-tuning and intermediate checkpoint selection by warm solve time

In the research configuration, the uniform and terminal runs start independently from the same supervised model. Each run trains only the Weight CNN for 1,000 updates, using the residual loss over 6 V-cycles for updates 1–500 and 12 V-cycles for updates 501–1,000. The mask, smoother, and convergence tolerance are fixed. The smoke test uses two updates, one at each rollout length, to check the pipeline. Research performance requires a longer training run.

`warm_validation` selects checkpoints on development data using a criterion separate from the training loss.

- The research configuration evaluates at update 0 (the supervised initialization), every 100 updates, and the final update. Setting `every: 200` is also supported. The final update is evaluated even if it falls between scheduled evaluations.
- In case-ID order, the study selects **one validation operator per PDE family and grid size**. Two grids (n=31 and 63) and seven families yield 14 cases. The uniform and terminal runs use the same matrices A and right-hand sides (RHS). Cases or operators overlapping TRAIN are rejected. Final and OOD cases are held out.
- Each evaluation builds the current P, its Galerkin matrices, and their factorizations before timing. After one untimed warmup cycle, the benchmark solves the same RHS three times, starting from x=0 each time. The score excludes setup time.
- Each measurement continues to `||r|| <= max(1e-12, 1e-8*||r0||)`, even when this takes more than the 6 or 12 cycles used in training. Reaching `mg.max_cycles=150` or the 120-second limit per measurement counts as a failure. The code checks the time limit between cycles and allows a factorization or cycle already in progress to finish.
- **Fewer failed measurements take precedence.** For an equal number of failures, the comparison uses the arithmetic mean across cases of each case's median warm solve time. Each failed measurement receives a penalty of at least 120 seconds. The incumbent wins an exact tie. A solve recovered by fallback does not count as a raw success.
- If every candidate has failures, the candidate with the fewest failures is saved with `eligible=false`. The full validation set has a separate failure-rate eligibility check.
- Evaluation uses `eval()` and `no_grad()` and restores the training RNG state. Backpropagation uses residuals from the longer rollouts. Measured warm solve time is used for selection and is never differentiated.

| File (uniform run shown, with corresponding files for the terminal run) | Contents and use |
| --- | --- |
| `finetune_uniform.pt` | The **latest** checkpoint holds the model, Adam optimizer state, RNG state, and training history at the last saved update. Resume always starts here. |
| `finetune_uniform_best_warm.pt` | The **best_warm** checkpoint holds the weights from the selected update, its performance, and evaluation conditions. It excludes the optimizer. |
| `deployment_uniform.pt` | The deployment model exports the **best_warm weights** when training finishes. The final benchmark uses this model. |
| `finetune_uniform_warm_validation.json` | A compact report of the intermediate evaluations and the selected update, available after fine-tuning. |

The latest checkpoint also holds the best weights and evaluation history, so it can restore the best checkpoint if execution stops between the two file writes. Resume retains the previous best and skips completed evaluations. The latest checkpoint is saved every 10 updates and after each evaluation. Update 0 can win. To avoid duplicating large arrays, intermediate evaluation records omit full residual histories, solution vectors, and hierarchy matrices. During the run, summaries appear as `Warm validation update=... best_update=...`.

The longer rollouts and intermediate evaluations increase **offline training time**. This cost is excluded from the final warm solve time. A faster result on the 14 cases used for checkpoint selection still needs to be evaluated on full validation and final/OOD. Use the existing full validation set for the final development comparison and the separately held-out final/OOD sets to check the research conclusions.

Older runs have different source or configuration manifests. Start a new output directory and use `--init-weight` to transfer compatible weights. Direct `--resume` is inappropriate across these runs. Older free-mask configurations retain their original last-update selection when `warm_validation` is omitted.

To generate compact teacher labels before training a CNN, run these commands.

```bash
python scripts/run_v6_7_bamg_study.py prepare \
  --config configs/v6_7_bamg_compact_smoke_q1.json \
  --output artifacts/bamg_compact_teacher_probe
python scripts/run_v6_7_bamg_study.py teacher \
  --output artifacts/bamg_compact_teacher_probe
```

## Evaluation and scope

The study retains the seven comparison methods. The CNNs in the new mode are `bootstrap_weight_cnn_supervised`, `bootstrap_weight_cnn_finetuned_uniform`, and `bootstrap_weight_cnn_finetuned_terminal`. In this mode, `ls_once_C` and `bootstrap_C` also refer to **compact-support teachers**. Use the configuration and manifest to distinguish them from earlier free-mask results with matching method names.

Model selection retains the existing policy based on raw warm solves to tolerance and failure rate. A solve recovered by fallback is excluded from raw successes. A new CNN needs fresh validation even when it starts from an existing checkpoint.

This experiment isolates the effect of fixing the support throughout the pipeline. The teacher uses the existing least-squares-plus-ridge objective and selects bootstrap candidates using residuals from short rollouts. The separately proposed joint least-squares-plus-energy objective, additional EM5-based test vectors, and selection of teacher candidates by solve time to full tolerance are outside this experiment.

## Verification

```bash
python -m pytest tests/test_bamg_compact.py tests/test_bamg_teacher.py \
  tests/test_bamg_transfer.py tests/test_bamg_solver.py \
  tests/test_bamg_training.py tests/test_bamg_study.py \
  tests/test_bamg_warm_validation.py -ra
```

Tests cover support, the nine-point stencil, and line batching for Q1 bootstrap on n=31 and 63. They also cover the model-free geometric reference, weight-only training and exact resume, weight-only initialization from an older checkpoint, CLI execution and resume across the 6- to 12-cycle schedule, prioritization by failure count, and independence of the training RNG. Checkpoint tests cover initial, intermediate, and final evaluations, separate best and latest checkpoints, and deployment of the selected weights. These tests do not measure research-scale speedup.
