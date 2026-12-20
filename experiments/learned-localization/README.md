# Learned receiver localization

This directory contains a source snapshot of the R1, R2 and L experiments. The goal is to predict a receiver's 3D position from the measured peak ranges at two access points (APs). A virtual transmitter (VT) map provides a separate coordinate set for each AP.

## Methods

| Starting position | Five position updates | Code |
|---|---|---|
| A uniform draw in a 10 m cube centered on the room's bounding box | The model trained on random and exact starts uses uniform weights across valid VTs. | [Random starts](cube_start_arm.py) Â· [Radial updates](recurrent_geometry_models.py) |
| MPUrge-MAP computes a dissimilarity to each survey fingerprint, averages over APs and interpolates three neighbors. | The standalone sparsemax model learns how much weight to give each VT. | [Frozen settings](archive_cases.py) Â· [Optimized dissimilarity](branch_map_scores.py) Â· [Sparsemax](recurrent_geometry_models.py) |
| DirectXYZ reads VT coordinates and peak ranges using three attention blocks of width 64. | The coordinate-only initializer is frozen at joint update 194,112. The refiner starts at standalone update 425,664 and learns from the final error after five steps. | [DirectXYZ](archive_xyz_model.py) Â· [Frozen training](train_frozen_sparse_xyz.py) |

The two refiner variants predict signed corrections along VT bearings and share their parameters across all five steps. Sparsemax projects learned logits onto the probability simplex, allowing some VTs to receive exactly zero weight. The [paired comparison](paired-starts-20261220/compare.py) also applies the original sparsemax weights to DirectXYZ and random starts.

## Check the code without data

From the repository root, use a Python 3.11 environment with the benchmark dependencies and PyTorch. The CPU checks run on synthetic inputs and do not start a training worker.

```sh
python -m pip install -e . torch
python experiments/learned-localization/smoke.py
```

## Replay the archive experiments

The archival measurements, optimizer states and learned weights are external inputs. This source release excludes them. The [path configuration](archive_paths.py) accepts the following environment variables.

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

## Training code

[Standalone DirectXYZ](train_archive_xyz.py), [joint training](train_joint_xyz_sparse.py) and [both frozen training directions](train_frozen_sparse_xyz.py) share the [archive sampler](archive_xyz_data.py). The [CUDA worker](run_overnight_architectures.py) schedules them alongside the [random-start](cube_start_arm.py) and [sparsemax transfer](extended_overnight_arms.py) experiments. The worker expects prepared episodes, initialization checkpoints and per-run control files. It can resume and overwrite training state. Use an isolated run directory for new training.

The [crossed comparison](archive-joint-xyz-sparsemax/crossed-20261220/compare.py) separates initializer and refiner changes. The [direction](diagnose_sparsemax_direction.py), [axis](diagnose_sparsemax_axes.py) and [repeat-query](diagnose_sparsemax_repeat_query.py) scripts use diagnostic controls, including starts constructed from the true position. Those controls are excluded from the deployable comparison.
