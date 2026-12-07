# Direct prolongation with a BAMG teacher and two CNNs

This P-only experiment complements the existing experiments on
`cnn-prolongation-bamg-energy-teacher`. A numerical algorithm generates connection masks and
interpolation weights to supervise two independent networks, the Mask CNN and the Weight CNN.
The second stage freezes the reference models and each problem's level-specific masks, then
fine-tunes the Weight CNN using the residuals from several V-cycles.

The solver retains full coarsening, coarse-point locations, classical `line_alt` relaxation,
pre- and post-smoothing sweeps, `R=P.T`, the Galerkin product `Ac=P.T@A@P`, and a direct solve
on the coarsest grid. Training adjusts the CNN parameters. The CNN outputs the interpolation
weights of `P`. The smoother stays classical, and the model parameters are fixed throughout a
solve.

## How the teacher generates labels

The teacher is a numerical algorithm. It applies line smoothing to random initial errors in the
homogeneous problem to obtain samples of the errors that smoothing struggles to remove.

\[
z_j=S_{\mathrm{line}}^{\nu_j}\xi_j.
\]

For a symmetric positive definite (SPD) matrix, the homogeneous system `Az=0` has the unique
exact solution zero. Each surviving nonzero `z_j` is an error remaining after smoothing. By
default, the teacher mixes smoothing budgets from `{2,4,8}`. It finds local connections and
signed weights that reconstruct the normalized samples from their coarse values.

\[
\min_{P\in\mathcal C}\frac1m\sum_{j=1}^{m}
\|z_j-Pz_{c,j}\|_2^2+\mu\|P\|_F^2.
\]

`mu` is the ridge coefficient on **the sum of squared entries of the teacher's P**. It penalizes
neither the distance to bilinear interpolation nor the magnitude of the CNN parameters. The
sample weights sum to 1 so that changing the sample count does not inadvertently change the
relative strength of the ridge term. The comparison can include `mu=0`. When many samples are
similar, the local least-squares problem may be rank deficient. Check the sample count, the rank
and condition number of the design matrix for the free variables, and the held-out error
together.

For example, if the coarse values in every fit sample are `(1,1)`, both `(0.5,0.5)` and `(3,-2)`
reconstruct 1. Given new coarse values `(1,1.01)`, the two pairs return 1.005 and 0.98,
respectively. Their squared weights sum to 0.5 and 13. Ridge regularization discourages large
weights that cancel one another. Convergence of the full multigrid solver still requires
separate evaluation.

The teacher searches greedily over a limited set of local connections, so it does not establish
a globally optimal P. The labels consist of **a binary mask and the corresponding P entries**
indexed by coarse column. No scalar reward serves as the target P.

Bootstrap here means building an initial least-squares (LS) hierarchy, improving the error
samples, and rebuilding the hierarchy. `setup_passes=2` means one initial construction and one
refinement. This count is independent of the number of smoothing sweeps and the number of
V-cycles used in training. The multilevel low modes come from the following generalized
eigenproblem.

\[
H_0=I,\quad H_{l+1}=P_l^TH_lP_l,\quad
A_{l+1}=P_l^TA_lP_l,\quad A_Lv=\lambda H_Lv.
\]

The teacher interpolates the modes back to finer levels and refines them to reduce the
eigenproblem residual. It can also add difficult error components left by the current multigrid
hierarchy. The fit, teacher-candidate selection, and independent audit each use separate
samples. The teacher retains the best valid candidate on the TRAIN selection probes. Additional
bootstrap passes do not by themselves demonstrate improvement. Disabling eigenvector enrichment
gives an adaptive LS variant. This fixed-coarsening, P-only experiment implements part of BAMG
and offers no guarantee of minimum solve time.

## The two CNNs and their outputs

The networks have separate parameters and mutable state. Each network is reused across grid
levels. The Mask CNN takes matrix features and returns one logit per candidate. A classification
loss compares the logits with the teacher mask at valid, non-injection candidates, so training
does not require derivatives through hard top-k selection. The Weight CNN takes the matrix
features and the selected mask and directly predicts signed interpolation weights.

Each model has five 3×3 convolutions with hidden width 8 and a separate 1×1 output head. Thus
`depth=5` specifies six convolutions in total. The Mask CNN takes 13 channels, comprising 10
matrix features and three geometric features for the x and y coarse-grid phases and the boundary
row-sum target. With the default `mask_mode=early`, the Weight CNN takes an additional 16 mask
channels, for a total of 29. Each network outputs 16 candidate slots. The Mask CNN has 3,424
parameters and the Weight CNN has 4,576. Stage 1 trains all 8,000 parameters. Stage 2 trains
only the 4,576 Weight CNN parameters. Counting the frozen reference copy of the Weight CNN,
deployment stores 12,576 parameters across the model copies.

\[
P_l=\operatorname{Project}_{\mathcal C(S_l)}
\bigl(S_l\odot g_\theta(X(A_l),S_l)\bigr).
\]

The 16 local candidates include valid connections whose bilinear weight would be zero. The
default connection budget is `k=4`, with `k=8` available for comparison. Boundary rows are
limited to their valid candidates, and coincident coarse points use exact identity injection.
The CNN predicts the weights directly, without adding a correction to bilinear values. Geometry
determines boundary row sums after Dirichlet elimination, so some row sums are below 1. The
final weights obey a row-L1 cap. A selected connection remains in the support even when its
weight is zero. `Project` is a radial feasibility retraction. It preserves the row sum and
shrinks the zero-sum component toward a uniform feasible row. It does not compute the Euclidean
nearest-point projection. The constrained LS teacher and the CNN decoder satisfy the same
feasibility constraints using different algorithms.

The matrix features summarize a local stencil and may omit distant couplings in a coarse matrix.
The solver uses the entire sparse matrix for residuals, Galerkin products, and classical
smoothing. For each level, `hierarchy.feature_coverage` records how many couplings outside the
nine-point stencil are stored, how many are numerically nonzero, and their relative Frobenius
norm.

## Reference and working hierarchies

After stage 1, the algorithm freezes complete copies of the Mask CNN (`phi_ref`) and Weight CNN
(`theta_ref`). For a given root matrix A, it determines each level's mask once using the
following reference hierarchy.

\[
S_l=\operatorname{topk}(f_{\phi_{ref}}(X(A_{ref,l}))),\quad
P_{ref,l}=\operatorname{Project}(S_l\odot
g_{\theta_{ref}}(X(A_{ref,l}),S_l)),\quad
A_{ref,l+1}=P_{ref,l}^TA_{ref,l}P_{ref,l}.
\]

Stage 2 builds a new working hierarchy from the stored `S_l` and the current trainable `theta`.

\[
A_0=A,\qquad
P_l=\operatorname{Project}(S_l\odot g_\theta(X(A_l),S_l)),\qquad
A_{l+1}=P_l^TA_lP_l.
\]

When `theta` changes, the working coarse operators and their line and coarsest-grid
factorizations change as well. The mask for a given root A and level stays fixed. Different
problems or levels can have different masks. The solver reuses a constructed hierarchy
throughout a rollout of K cycles and across multiple cycles or right-hand sides (RHS) in a
solve.

For a new A, the same frozen reference pass produces the masks, and the final Weight CNN builds
the working hierarchy. Deployment requires `phi_ref`, `theta_ref`, the final `theta`, and the
hierarchy-construction rules. It requires no teacher labels for the new A. `theta_ref` is a
frozen copy used to reproduce the reference pass. Only two models are trained.

## Residual-based training

Stage 2 differentiates through the actual solver without target P labels. Gradients pass through
P, the Galerkin products, the Weight CNN at coarser levels, the classical line operations, and
the coarsest solve. Only the mask-generation path is frozen. For a probe with `b=0, x0=e`, the
initial residual is `r0=-Ae`. Its norm supplies the normalization denominator, which differs
from the initial error norm.

\[
q_k=\frac{\|r_k\|_2}{\|r_0\|_2},\qquad
\mathcal L_{res}=\mathbb E\left[\sum_{k=1}^K
\omega_k\log(\max(q_k,\epsilon))\right].
\]

The default `uniform` weighting sets `omega_k=1/K`, giving each cycle weight 1/3 for `K=3` and
1/6 for `K=6`. The required `terminal` comparison gives only the final term weight 1. Gradients
from the final residual still pass through every preceding cycle. `omega` is a user-specified
cycle-loss weight, distinct from the teacher's sample weights and the entries of P. Both runs
use the same initial model, reference masks, data, and training budget. Selection uses the
measured warm time to convergence on validation, since the numerical scales of the two losses
can differ.

The training schedule `K=3→6` is an initial rollout budget. Check for stagnation and divergence
on longer rollouts and solves to tolerance. The implementation handles already-converged probes
before dividing by the initial residual. NaNs, divergence, and failures stay in the results. The
fixed masks give the same connection count for every `theta`, so the default loss omits a
connection-count cost.

## Timing and interpretation

The primary selection metric is **warm RHS=1 time** to `||r|| <= max(1e-12, 1e-8*||r0||)` with a
prepared hierarchy. Warm timing includes the cycles, RHS-dependent work, residual calculations,
and stopping checks. Setup includes the reference pass, CNN inference, P and Ac assembly, and
line and coarsest-grid factorizations. Cold timing adds setup and solve time with no mask or
hierarchy cached for A. The run report specifies whether timing includes model loading and
first-use process overhead.

Solving successive right-hand sides for one A costs `setup + sum(solve_j)`. A batched RHS=4/16
experiment solves multiple right-hand sides simultaneously. When the numerical teacher itself is
benchmarked as a solver, its construction time counts toward that method's cold/setup time.
Offline training and label generation are accounted for separately from online setup of the
learned solver.

\[
\rho_k=\frac{\|r_{k+1}\|}{\|r_k\|},\qquad
v_k=\frac{1-\rho_k}{\Delta t_k},\qquad
G_k=\frac{-\log\rho_k}{\Delta t_k}.
\]

`rho` is the residual ratio between consecutive cycles. `q` is the residual ratio relative to
the initial residual. When `rho>1`, the progress rate is negative. The log rate over the
trajectory is `log(||r0||/||rK||)/sum(dt_k)`. Logging a rate does not imply that the rate was
the training objective. A time-weighted loss that uses measured times as constants does not
differentiate wall-clock time.

For example, a cycle with `rho=0.8` that takes 1 ms has a relative reduction rate of 0.2/ms.
Reaching a relative tolerance of 1e-8 takes 83 cycles, or 83 ms. A cycle with `rho=0.25` that
takes 4 ms achieves 0.1875/ms and reaches the same tolerance in 14 cycles, or 56 ms. Per-cycle
progress rates can therefore rank the solvers differently from measured time to tolerance.
Report the full cohort, including failures, alongside the success rate. A speed advantage
measured only on successful cases does not establish an advantage for the full cohort.

## Validation scope and additional experiments

The comparison includes bilinear interpolation, EM5, one-pass LS, the bootstrap teacher,
supervised training of both CNNs, and uniform or terminal fine-tuning on the same masks. Model
selection uses development data and excludes final/OOD results. Report raw convergence and
deployment convergence with fallback separately, so that a successful fallback is attributed to
the fallback solver.

The sizes of the Mask and Weight CNNs are independently configurable. Compare reductions in the
Mask CNN alone, the Weight CNN alone, and both networks as separate experiments. The default
Weight CNN consumes the mask, so the Mask→Weight evaluations on a given level must run in order.
Parallel inference requires a separate architecture and backend experiment. Timing both networks
requires measurement. Architecture changes primarily affect setup.

Small numerical tests and smoke runs check the mathematical requirements and exercise the
execution path. They cannot establish convergence for every A or a speed advantage over EM5 or
bilinear interpolation. Report performance for large-scale teacher generation, long training
runs, final/OOD tests, architecture sweeps, and parallel inference only after running the
corresponding experiment.

## Running the study

Run the commands from the repository root. The default CLI uses the CPU CSR/FP64 path with
`coarsest_n=3`. GPU performance and other terminal grid sizes require separate validation. The
thread settings below limit competition for CPU resources between BLAS and Torch. The JSON
configuration also specifies the number of Torch threads.

```bash
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
python scripts/build_native_stencil.py --no-openmp

python scripts/run_v6_7_bamg_study.py run \
  --config configs/v6_7_bamg_smoke.json --output artifacts/bamg_smoke
```

`run` prepares the data, generates teacher labels, pretrains the CNNs, freezes the masks,
fine-tunes with uniform and terminal losses, runs diagnostics, and benchmarks on validation.
Final/OOD evaluation is a separate invocation. To run the stages individually, use the commands
below.

```bash
python scripts/run_v6_7_bamg_study.py prepare \
  --config configs/v6_7_bamg_smoke.json --output artifacts/bamg_smoke
python scripts/run_v6_7_bamg_study.py teacher --output artifacts/bamg_smoke
python scripts/run_v6_7_bamg_study.py pretrain --output artifacts/bamg_smoke
python scripts/run_v6_7_bamg_study.py freeze-masks --output artifacts/bamg_smoke
python scripts/run_v6_7_bamg_study.py finetune --output artifacts/bamg_smoke --weighting both
python scripts/run_v6_7_bamg_study.py diagnose --output artifacts/bamg_smoke
python scripts/run_v6_7_bamg_study.py benchmark --output artifacts/bamg_smoke
```

Choose either the full command or the individual stages for each run. Add `--resume` to continue
an interrupted stage. `diagnose` and `freeze` (which locks the final selection) do not accept
this option. Use a fresh output directory if the source, environment, configuration, labels, or
reference models have changed. A failed checkpoint cannot automatically resume as a successful
run. Training checkpoints store the models, optimizer, update count, RNG state, and provenance.
Fine-tuning checkpoints also include the reference models and frozen masks.

| Setting | Smoke | Research P1 / Q1 |
| --- | --- | --- |
| TRAIN | n=7, 7 families × 1 | n=15/31/63/127, 7 families × 10 = 280 A |
| Validation | n=7, 7 families × 1 | n=31/63, 7 families × 4 = 56 A |
| Fit / selection / audit vectors | 16 each | 32 each |
| Teacher setup passes / μ | 2 / 1e-6 | 2 / 1e-6 |
| Supervised updates | 2 | 2,000 |
| Updates per fine-tuning run | 2 | 1,000 |
| K schedule | K=3 on the first update, then K=6 | K=3 for the first 500 updates, then K=6 |
| Supervised loss α_mask / α_weight / α_action | 1 / 1 / 0.1 | 1 / 1 / 0.1 |
| Benchmark repetitions | 1 | 3 |
| Solve timeout / time penalty for failure | 30 s / 30 s | 120 s / 120 s |
| Permitted failure rate for model selection | 0 | 0 |

The supervised loss gives each level equal weight and weights all learnable rows equally within
a level. Binary cross-entropy (BCE) averages over valid candidates in a row. The P mean squared
error (MSE) averages over selected candidates after scaling each error by the larger of 1 and
the teacher row's L1 norm. The action term measures the difference in interpolation on teacher
test vectors. Fine-tuning uses one random, one smoothed, and one detached hard-error probe per
update. The Adam learning rate is 1e-4 for fine-tuning and 1e-3 for supervised training.

```bash
python scripts/run_v6_7_bamg_study.py run \
  --config configs/v6_7_bamg_research_p1.json --output artifacts/bamg_research_p1
python scripts/run_v6_7_bamg_study.py run \
  --config configs/v6_7_bamg_research_q1.json --output artifacts/bamg_research_q1
```

P1 and Q1 run separately and use the same seven families. Before a research run, measure teacher
time and sparse storage per case on small grids, as well as update time for each K. To estimate
offline time, multiply the number of cases at each size by its average teacher time, then add
the costs of 2,000 supervised updates and 1,000 updates per fine-tuning run. Validation covers
56 A × 7 methods × 3 repetitions and rebuilds the numerical teacher, so include that cost. A
linear extrapolation from a small smoke run is insufficient to estimate the cost at n=127/255.
The implementation explicitly checks the budgets for sparse nonzeros (nnz), operator complexity,
and storage bytes. Track process memory separately. Sparse storage bytes measure only part of
peak process memory.

Run the following commands after validation-based selection is complete, and only when final/OOD
results are needed.

```bash
python scripts/run_v6_7_bamg_study.py freeze --output artifacts/bamg_research_p1
python scripts/run_v6_7_bamg_study.py evaluate-final --output artifacts/bamg_research_p1
```

The existing study's holdout claim and freeze rules apply. Training and model selection end
before final/OOD evaluation. If no learned candidate satisfies the permitted failure rate, the
freeze cannot be reported as successful.

## Output files and implementation scope

| File | Purpose |
| --- | --- |
| `configuration.json`, `study_manifest.json`, `fixed_classical.json` | Configuration, source, environment, and fixed comparison baseline |
| `data/development_manifest.json` | Operator-level TRAIN/validation split |
| `teacher/train/*.pt`, `teacher/index.json` | Numerical teacher hierarchies, labels, diagnostics, and digests |
| `pretrain.pt`, `supervised_models.pt` | Resumable supervised training state and the two CNNs |
| `reference.pt`, `frozen_masks.json` | Frozen reference models, masks for each problem, and digests |
| `finetune_uniform.pt`, `finetune_terminal.pt` | Resumable fine-tuning state for both losses using the same masks |
| `deployment_uniform.pt`, `deployment_terminal.pt` | Deployment packages for new A without teacher labels |
| `benchmark.json` | Raw and deployed results, setup/warm/cold timing, sequential RHS, and validation-based selection |
| `diagnostics.json` | Model sizes, μ/ω, and comparisons of synthetic losses and progress rates |

The benchmark assumes the models are already in memory. Cold setup includes a fresh reference
pass and excludes loading the model files. RHS=1/4/16 results measure **sequential reuse** of
one hierarchy. Simultaneous batched solves require a separate measurement. Failures receive a
predefined time penalty. The benchmark takes the median across repetitions within each case,
then averages those medians across the full cohort. Among candidates meeting the required raw
success rate, it selects by warm RHS=1 time. The deployed path records the separate cost of
preparing the bilinear fallback and the actual costs incurred when a residual increase triggers
rejection or stagnation triggers a fallback for the remaining cycles.

Separate configurations and runs can compare `mask_mode=late|none`, changes in each CNN's depth
or hidden width, k=8, μ=0, and different vector budgets. The low-level API supports refitting LS
labels on frozen masks, warming up the Weight CNN, custom cycle weights, and losses based on
relative or logarithmic progress divided by detached deployment times. The main CLI experiment
compares uniform and terminal weighting. The time-weighted option checks `time_profile` for a
snapshot ID, `measurement=deployment_cycle`, `backend=scipy_fp64_cpu`, `dtype=torch.float64`, k,
both model specifications, the hardware used for measurement, cycle durations in seconds, and
the update budget for which the profile is valid. It rejects mismatches. The default run does
not train on a progress rate.

`support_mode=fixed_bilinear` is a separate control. It restricts the Weight CNN to geometric
bilinear connections and trains it to predict the interpolation weights directly. Supervision
still uses the teacher, and building the reference hierarchy bypasses Mask CNN selection. The
default is `learned`. Compare the two settings in separate new runs. The fixed-bilinear setting
also predicts weights directly, without adding a correction to bilinear values.

The default CLI comparisons exclude refreshing teacher labels on the stage 1 student
distribution, parallel GPU execution, and automatic architecture sweeps. The availability of
`late|none` models alone provides no measurement of parallel performance. The research commands
in this document specify budgets for reproducibility. Actual long-run training and final/OOD
scores require completed runs.

## Regression checks

```bash
python -m pytest -ra
```

The existing source-provenance tests detect additions of Python files as source changes. Keep
the source fixed during the full regression suite and smoke runs. Record the observed results in
a separate run report.

## Primary sources

- Brandt, Brannick, Kahl, Livshits, *Bootstrap AMG*: https://doi.org/10.1137/090752973
- *Bootstrap Algebraic Multigrid: Status Report, Open Problems, and Outlook*: https://arxiv.org/abs/1406.1819
- Kahl & Rottmann, *Least Angle Regression Coarsening in Bootstrap Algebraic Multigrid*: https://arxiv.org/abs/1802.00595
- Greenfeld et al., *Learning to Optimize Multigrid PDE Solvers*: https://proceedings.mlr.press/v97/greenfeld19a.html

This implementation uses selected principles from the works above. It retains the existing
coarsening scheme. Its scope does not include reproducing the full experiments or performance
reported in those papers.
