# Experiment guides

The `cnn-prolongation-bamg-energy-teacher` branch trains CNNs to predict multigrid prolongation weights from numerical teacher labels. The teacher combines bootstrap algebraic multigrid (BAMG) with energy minimization. The workflow trains models at λ = 10, 30 and 50, selects a model for each finest grid size on development validation, freezes the selection, and evaluates it on the final and out-of-distribution (OOD) problems.

Start with the [project README](../README.md) for setup and commands. The research presets train **18 models per feature mode and dataset size** (two initialization methods × three λ values × three seeds). The repository also retains the original ten-channel representation for comparison with the newer `row9` and `symmetric9` features. A locally modified scratch-only run uses a different configuration.

## Guides

| Guide | What it covers |
| --- | --- |
| [Nine-channel matrix features](bamg_feature9.md) | The `row9` and `symmetric9` formulas, all 28 CNN input channels, warm initialization from a legacy model, shared development data, and the feature-specific launcher. |
| [Grid-based model selection](bamg_energy_cnn_grid_routing.md) | The 18 training runs at λ = 10, 30 and 50, 560- and 1,120-operator training sets, 280 validation operators including 56 for checkpoint selection, grid-specific and global λ choices, and final/OOD evaluation. |
| [Low-memory training and recovery](bamg_cnn_low_memory_recovery.md) | Recovering a ten-channel routing run after exhausting memory, loading one teacher label at a time, recording how a run was launched, and resuming it. |
| [Source freeze compatibility](bamg_source_freeze_compatibility.md) | Compatibility with existing source freeze files and the hashes that identify the source study, teacher comparison, and training run. |
| [Scratch and warm initialization](bamg_energy_cnn_initialization_comparison.md) | A single selected λ, shuffling operators each epoch, stratified development data, and the shared 1,270-operator holdout design. |
| [Numerical teacher comparison](bamg_energy_teacher_comparison.md) | The normalized objective, the λ sweep (0, 0.01, 0.1, 1, 5, 10, 30 and 50), and the earlier pilot results. This study uses numerical methods only. |
| [Fixed-support Weight CNN source study](bamg_compact_weight_study.md) | Training and validating a Weight CNN on fixed bilinear support, warm initialization, and freezing the source study for later experiments. |
| [BAMG teacher and two-CNN study](bamg_two_cnn_study.md) | Numerical teacher labels and comparison models for learning interpolation support and weights. |
| [Q1 finite-element discretization](Q1_FEM_KR.md) | The element, boundary conditions, quadrature, and the distinction between a discrete manufactured right-hand side and an integrated finite-element load. |

## What each command does

| Command | Role in the routing and feature studies |
| --- | --- |
| `run` | Generate labels, train the CNNs, evaluate on development validation, and select a model for each grid size. |
| `freeze` | Verify training and validation evidence, then record the models, selection rule, data, and source files for the final evaluation. |
| `evaluate-final` | Evaluate the frozen study on the final split and all OOD splits. Use `--resume` only when continuing an interrupted evaluation. |
| `report`, `report-final` | Read saved development or final results. |

Use the same launcher throughout the life of each output directory. The feature9 launcher already loads one teacher label at a time. For the original ten-channel routing launcher and its low-memory adapter, see [low-memory training and recovery](bamg_cnn_low_memory_recovery.md). Choose dataset size, feature mode, and training budget on development validation before opening the final or OOD results.
