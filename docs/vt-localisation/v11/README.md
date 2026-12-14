# Indoor localisation with virtual transmitters

[15-slide presentation](VT-localisation-v11-talk.pdf) · [Presentation with annex](VT-localisation-v11-with-annex.pdf) · [LaTeX source and data](VT-localisation-v11-LaTeX.zip)

Slides 13 and 14 compare eight methods under range noise and across obstacle layouts. Slide 15 pools 40 query positions across 32 layouts. The source archive includes the plotted means and all 1,280 paired obstacle errors. To compile, extract the archive and run pdfLaTeX twice on `main-only.tex` or `localisation.tex`.

## Image-source finisher

The [frozen settings](reconstruction.json) specify the MPUrge-star generator and the [shared-image likelihood finisher](../../../scripts/shared_image_likelihood_finisher.py). The [reconstructor](../../../scripts/star_ral_pipeline.py) creates the proposals from the empty-room survey and runs the finisher. The obstacle experiments reuse the empty-room map.

To construct this reconstructor, run the following from the repository root with the package installed. The recorded execution settings use a GPU for the reconstruction.

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from star_ral_pipeline import star_likelihood_reconstructor

settings = json.loads(Path("docs/vt-localisation/v11/reconstruction.json").read_text())
reconstructor = star_likelihood_reconstructor(**settings)
```

## W24 radial refinement

The attention experiment uses the [W24 checkpoint at 53,856 updates](../../../models/w24/radial-53856.pt). The network applies three attention blocks per step and repeats the position update five times. The [checkpoint metadata](../../../models/w24/checkpoint.json) records the architecture, range scale and SHA-256 digest.

Git LFS stores the original PyTorch checkpoint, including the optimiser and training state. To read the model weights from the repository root, run `git lfs pull --include="models/w24/radial-53856.pt"` and then use PyTorch.

```python
import hashlib
import json
from pathlib import Path

import torch

folder = Path("models/w24")
metadata = json.loads((folder / "checkpoint.json").read_text())
path = folder / metadata["checkpoint"]
assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["sha256"]
checkpoint = torch.load(path, map_location="cpu", weights_only=True)
assert checkpoint["state"]["updates"] == metadata["updates"]
weights = checkpoint["model"]
```

The checkpoint contains a state dictionary. Running inference requires the W24 radial network definition described on slides 10 and 11.
