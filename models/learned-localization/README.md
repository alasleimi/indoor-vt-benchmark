# Learned receiver localisation

[Training, verification and evaluation guide](../../experiments/learned-localization/README.md) · [SHA-256 manifest](manifest.json) · [Recorded results](../../experiments/learned-localization/reference/)

The numbered PyTorch checkpoints are the selected models and their initialization states. Each filename ends with the run's update counter. The DirectXYZ row uses the `xyz` submodule of [joint-194112.pt](joint-194112.pt). The [frozen model](frozen-154080.pt) contains that same initializer with a separately trained sparsemax refiner. [Sparsemax at 425,664](sparse-425664.pt) is the common parent of the control and variants A through E.

- [archive.zip](archive.zip) contains simulated R1, R2 and L fingerprints, source catalogues, training and validation splits, surface vertices for cube starts, the paired VT maps, 45 extra survey reconstructions with their activation schedule and the frozen validation inputs. The training scripts regenerate subsequent batches from the fingerprints and seeds.
- [rectangle.zip](rectangle.zip) contains the evaluation surveys, queries, starts and VT maps for 13 noise cases and 32 obstacle layouts. The known source correspondences are reserved for the oracle comparator. Training only unpacks the archive inputs.
- [The loader](../../experiments/learned-localization/localization_bundle.py) reads these files directly from a checkout. The bundles and weights in this directory do not require Git LFS, an external download, MATLAB or access to the original experiment directories.
