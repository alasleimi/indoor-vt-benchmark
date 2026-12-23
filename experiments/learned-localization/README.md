# Learned receiver localization

This directory contains the models, training code and reproducibility instructions for the 21-slide localisation presentation. The [checkpoint directory](../../models/learned-localization/) includes the selected weights, their initialization checkpoints, the simulated training data, and the inputs for both evaluation panels. The files are ordinary Git objects. A standard clone includes them even if Git LFS is disabled for older parts of the repository.

## Reproduce the results

Use Python 3.11 in a fresh environment. From the repository root, install the benchmark and PyTorch. For training, install a CUDA build of PyTorch compatible with your GPU.

```sh
python -m pip install -e . torch
cd experiments/learned-localization
python check_bundle.py
python evaluate_models.py --classical
```

[The loader](localization_bundle.py) verifies the [SHA-256 manifest](../../models/learned-localization/manifest.json) and uses PyTorch's restricted `weights_only=True` loader. The evaluation and training commands automatically unpack their inputs to the ignored `.replay/` folder. They do not read external experiment directories. The benchmark simulation and reconstruction steps do not need to be rerun.

[The quick check](check_bundle.py) verifies every model, its recorded selection and the first batch of each panel on CPU. The reference predictions came from CUDA. Floating-point kernels can give slightly different results. The check allows a mean absolute difference of 0.01 cm per column and a maximum individual difference of 0.1 cm.

[Evaluation](evaluate_models.py) reports mean and 90th-percentile 3D error in centimetres. The output files `.replay/scores/validation.csv` and `.replay/scores/rectangle.csv` include one row per query. Use `--panel validation` or `--panel rectangle` for one panel, and `--device cpu` or `--device cuda` to choose a device. Omitting `--classical` skips the extra baseline computations. The [reference files](reference/) are read only after inference. The script checks query identities and compares the predictions with the recorded measurements, allowing 0.01 cm mean absolute numerical deviation per column. For the ablation validation results it checks the saved mean, P90 and mean drift.

- **Known rooms** use 576 validation queries. Each of R1, R2 and L contributes eight queries for each combination of six noise levels and four obstacle counts. The validation positions are disjoint from training positions. DirectXYZ uses the original fixed rotations and translations.
- **New rectangle** uses 520 observations at seven noise levels in the empty room and 1,280 observations across the 32 noiseless obstacle layouts. Each panel has its own 40 query positions. The rectangle was excluded from neural training and checkpoint selection. It was used for earlier classical calibration.
- **Classical controls** use [MPUrge-MAP and SMART-LEA](../../src/indoor_vt/execution/presets.py) with their frozen parameters. [The replay](replay_classical.py) checks recomputed MPUrge-MAP starts and evaluates SMART-LEA with standard MPUrge, the Star map, true VTs, and true VTs with known correspondences. The rectangle uses saved standard MPUrge maps. All learned rows use the empty-survey [MPUrge-star + image-likelihood map](../../docs/vt-localisation/v11/reconstruction.json). The exact-start diagnostic measures displacement from the true receiver position after five updates. Oracle inputs are separate from ordinary inference.

## Selected networks

| Experiment | Model key | Training update | Training code |
|---|---|---:|---|
| MPUrge-MAP → uniform radial | `uniform` | 599,904 | [Three-block W24](recurrent_geometry_models.py) |
| MPUrge-MAP → sparsemax | `sparse` | 425,664 | [Transfer from uniform](extended_overnight_arms.py) |
| Random cube → uniform radial | `random` | 587,520 | [Random starts](cube_start_arm.py) |
| DirectXYZ alone | `xyz` | 194,112 | [Joint initializer](archive_xyz_model.py) |
| Joint DirectXYZ → sparsemax | `joint` | 194,112 | [Joint loss](train_joint_xyz_sparse.py) |
| Frozen DirectXYZ → sparsemax | `frozen` | 154,080 | [Frozen initializer](train_frozen_sparse_xyz.py) |

The DirectXYZ row uses the initializer from the joint checkpoint. Its weights are identical in the frozen experiment. The older six-input [standalone DirectXYZ](train_archive_xyz.py) at 755,712 updates is available as `xyz-parent`. Joint training copied only its three Cartesian input columns and started a new optimizer. Every weight in a model is loaded strictly.

```python
from localization_bundle import model

refiner = model("A")
initializer = model("xyz")
joint = model("joint")
```

The [inference path](evaluate_models.py) takes padded ranges of shape `[batch, 2, peaks]`, VT coordinates of shape `[batch, 2, VTs, 3]` and boolean masks marking valid entries. The two APs share model weights. A refiner also takes an initial 3D position. All refiners apply five position updates. The random-start model draws one point per query from a 10 m cube centred on the room bounds.

## Sparsemax loss experiments

All branches start at sparsemax update 425,664, including the AdamW state. For position error `e[t]` in metres, the step loss is `e[t] + penalty × max(0, e[t] − e[t−1])`. Average over five steps and the two map types. Combine the exact-start and MPUrge-MAP-start losses with weights `p` and `1 − p`. [The CUDA study](sparse_start_study.py) implements the original paired comparison. [The sampler](sparse_start_inputs.py) checks the training surveys and source maps.

| Key | Exact-start weight p | Penalty | Survey draws per positive noise level | Selected update |
|---|---:|---:|---:|---:|
| `ctrl` | 50% | 1 | 1 | 431,424 |
| `A` | 10% | 1 | 1 | 427,680 |
| `B` | 50% | 0 | 1 | 429,408 |
| `C` | 10% | 0 | 1 | 432,576 |
| `D` | 0% | 0 | 1 | 430,848 |
| `E` | 50% | 1 | 4 | 431,136 |

[Selection history](reference/selection.csv) covers every 288-update check from the fork through 432,576. The criterion is minimum final mean 3D error on known-room validation queries starting at MPUrge-MAP with reconstructed VTs. E is the companion survey experiment, outside slides 15–21.

## Run training from the original parents

[train_models.py](train_models.py) runs one stage at a time on CUDA. It uses the original model and loss functions in eager mode. The [original overnight worker](run_overnight_architectures.py) and [CUDA graph updates](overnight_gpu_steps.py) are also included. The short commands below check each training path once and run one fresh block of A.

```sh
python train_models.py smoke
python train_models.py A --steps 288
python train_models.py A --steps 288 --resume
```

By default, the per-stage runner writes `.replay/training/<stage>.pt` after every 72 updates and at the requested endpoint. Use `--output DIR` to keep independent runs. `--resume` restores this runner's saved model, optimizer and update counter. A fresh stage uses the published parent even if another local stage has just finished. Published checkpoints remain unchanged. The step counts below reproduce the training horizons, with possible numerical variation from GPU kernels, hardware and software versions.

| Stage | Starting point | Additional updates to selected checkpoint |
|---|---|---:|
| `pretrain` | Fresh W24 × 3, original one-step training | 3,200 total, selected at 3,168 |
| `uniform` | Selected one-step weights, new AdamW | 599,904 |
| `sparse` | Uniform at 215,424. Add a confidence head with zero logits and retain other AdamW moments. | 210,240 |
| `random` | Uniform at 351,648 with optimizer state | 235,872 |
| `direct` | Fresh six-input W64 DirectXYZ | 755,712 |
| `joint` | DirectXYZ at 755,712 and sparsemax at 392,832 | 194,112 |
| `frozen` | Joint initializer at 194,112 and sparsemax at 425,664 | 154,080 |
| `ctrl`, `A`, `B`, `C`, `D`, `E` | Sparsemax at 425,664 | 5,760 / 2,016 / 3,744 / 6,912 / 5,184 / 5,472 |

Run `python train_models.py pretrain` without `--steps` for the original one-step protocol. Its selected file goes under `.replay/lea-geometry-ablations/archive-pretraining/`. The recurrent uniform and random-start runs use 0.001. The sparsemax transfer uses 0.001 through update 331,776 and 0.00025 thereafter for the reported results. Standalone DirectXYZ switches from 0.001 to 0.00025 after 682,560 updates. Joint, frozen and all loss experiments use 0.00025 to their respective selected updates. The joint rate increase in later work occurred after the selected checkpoint.

[Training queries](recurrent_archive_data.py) come only from the three simulated archive rooms. Each block contains 72 batches of eight queries, one batch per room, obstacle count (0, 1, 3, 5) and noise level (0, 0.1, 0.2, 0.3, 0.4, 0.5 m). The four passes share the noisy query sample and use different orders and rotations. Each query contributes equally with true and reconstructed maps. [DirectXYZ augmentation](archive_xyz_data.py) also translates the coordinate frame. Joint and frozen runs use ±5 m per axis and the [recorded activation times](joint_survey_maps.py) for the 45 extra survey maps.

## Earlier experiments and diagnostics

### Paired diagnostic methods

| Starting position | Five position updates | Code |
|---|---|---|
| A uniform draw in a 10 m cube centered on the room's bounding box | The model trained on random and exact starts uses uniform weights across valid VTs. | [Random starts](cube_start_arm.py) Â· [Radial updates](recurrent_geometry_models.py) |
| MPUrge-MAP computes a dissimilarity to each survey fingerprint, averages over APs and interpolates three neighbors. | The standalone sparsemax model learns how much weight to give each VT. | [Frozen settings](archive_cases.py) Â· [Optimized dissimilarity](branch_map_scores.py) Â· [Sparsemax](recurrent_geometry_models.py) |
| DirectXYZ reads VT coordinates and peak ranges using three attention blocks of width 64. | The coordinate-only initializer is frozen at joint update 194,112. The refiner starts at standalone update 425,664 and learns from the final error after five steps. | [DirectXYZ](archive_xyz_model.py) Â· [Frozen training](train_frozen_sparse_xyz.py) |

The two refiner variants predict signed corrections along VT bearings and share their parameters across all five steps. Sparsemax projects learned logits onto the probability simplex, allowing some VTs to receive exactly zero weight. The [paired comparison](paired-starts-20261220/compare.py) also applies the original sparsemax weights to DirectXYZ and random starts.

### Check the code without data

From the repository root, use a Python 3.11 environment with the benchmark dependencies and PyTorch. The CPU checks run on synthetic inputs and do not start a training worker.

```sh
python -m pip install -e . torch
python experiments/learned-localization/smoke.py
```

### Use external research folders

The older diagnostic scripts below use the original experiment directory layout. The self-contained replay and stage runner above do not require it. The [path configuration](archive_paths.py) accepts the following environment variables.

| Variable | Default relative to repository root | Contents |
|---|---|---|
| `VT_FINGERPRINT_DIR` | `runs/pointnet-vt-matching/noise_obstacles_R1_R2_L_from1m_v1` | `fingerprints.npz`, `groups.json` and `label_catalogues.json` |
| `VT_LOCALIZATION_DIR` | `runs/geometry-conditioned-localization-20261207` | Survey maps, episodes, checkpoints and run state |
| `VT_SCENARIO_DIR` | `data/development/scenarios` | Room surface manifests for generating random starts |

Under the localization directory, the comparison reads the following files.

- `lea-recurrent-rotated/episodes/` holds `truth.npz`, `training-000000.npz` and `validation.npz`. The first training block checks data alignment.
- `archive-supplier/` contains the AP-specific VT maps for the three rooms and six noise levels. [Map preparation](recurrent_archive_maps.py) uses the [published reconstruction settings](../../docs/vt-localisation/v11/reconstruction.json). Obstacle queries use empty-survey maps.
- `lea-geometry-ablations/overnight-architecture-search/arms/depth3-random-cube/` holds `best.pt` and `fixed-random-starts.npy`.
- `archive-frozen-xyz-sparsemax/` holds `best.pt` and `parents/sparsemax-425664.pt`. The timing script reads `parents/joint-194112.pt`.

Use trusted checkpoints only. For reproducible comparisons, point the scripts at a fixed copy of the run directory. The training worker can replace a live `best.pt`. Each comparison records checkpoint hashes and update numbers in `checkpoints.json`.

```sh
python experiments/learned-localization/paired-starts-20261220/compare.py
python experiments/learned-localization/paired-starts-20261220/paired_intervals.py
python experiments/learned-localization/paired-starts-20261220/time_cpu.py
python experiments/learned-localization/paired-starts-20261220/timing_summary.py
```

The panel contains 576 validation queries from three training rooms, with distinct validation positions. Each combination of room, noise level (0 to 0.5 m in 0.1 m steps) and obstacle count (0, 1, 3 or 5) contributes eight queries. The comparison reports mean 3D distance in centimetres for true and reconstructed maps at steps zero through five. The interval calculation resamples receiver positions within rooms. It does not measure transfer to unseen rooms.

The timing script uses one CPU thread after warm-up. It measures the two initializers with data already in memory, excluding survey reconstruction, training and the five refinement steps. It checks every MPUrge-MAP estimate against the archived position. The CSV files are written alongside the scripts.

### Original training worker

[Standalone DirectXYZ](train_archive_xyz.py), [joint training](train_joint_xyz_sparse.py) and [both frozen training directions](train_frozen_sparse_xyz.py) share the [archive sampler](archive_xyz_data.py). The [CUDA worker](run_overnight_architectures.py) schedules them alongside the [random-start](cube_start_arm.py) and [sparsemax transfer](extended_overnight_arms.py) experiments. The worker expects prepared episodes, initialization checkpoints and per-run control files. It can resume and overwrite training state. Use an isolated run directory for new training.

The [crossed comparison](archive-joint-xyz-sparsemax/crossed-20261220/compare.py) separates initializer and refiner changes. The [direction](diagnose_sparsemax_direction.py), [axis](diagnose_sparsemax_axes.py) and [repeat-query](diagnose_sparsemax_repeat_query.py) scripts use diagnostic controls, including starts constructed from the true position. Those controls are excluded from the deployable comparison.
