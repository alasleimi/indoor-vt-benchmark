"""Read the pinned release without touching any live runs or personal directory."""

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[1] / "models" / "learned-localization"
INDEX = json.loads((MODELS / "manifest.json").read_text())
CACHE = HERE / ".replay"
REFERENCE = HERE / "reference"
ARMS = {
    "ctrl": "control",
    "A": "A-exact10",
    "B": "B-no-penalty",
    "C": "C-exact10-no-penalty",
    "D": "D-map-only",
    "E": "E-four-surveys",
}


def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Different or incomplete file: {path}")
    return path


def checkpoint(name):
    meta = INDEX["checkpoints"][name]
    return check(MODELS / meta["file"], meta["sha256"])


def load(name):
    import torch

    ck = torch.load(checkpoint(name), map_location="cpu", weights_only=True)
    update = ck.get("updates", ck.get("state", {}).get("updates"))
    if update != INDEX["checkpoints"][name]["updates"]:
        raise ValueError(name)
    return ck


def prepare(*, rectangle=False):
    """Call before importing the historical training modules, which bind paths at import."""
    for name, digest in INDEX["inputs"].items():
        if name == "rectangle.zip" and not rectangle:
            continue
        with zipfile.ZipFile(check(MODELS / name, digest)) as z:
            for info in z.infolist():
                dst = CACHE / info.filename
                if not dst.resolve().is_relative_to(CACHE.resolve()):
                    raise ValueError(info.filename)
                blob = z.read(info)
                if dst.exists():
                    if dst.read_bytes() != blob:
                        raise ValueError(
                            f"Modified replay input: {dst}. Move .replay aside and retry."
                        )
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(blob)
    prefix = "lea-geometry-ablations/overnight-architecture-search/"
    # Use the original filenames where the published training code enforces parent hashes.
    targets = {
        "sparse-parent": prefix + "initializations/depth3-validation-best-215424.pt",
        "random-parent": prefix + "initializations/depth3-validation-best-351648.pt",
        "xyz-parent": "archive-joint-xyz-sparsemax/parents/xyz-755712.pt",
        "joint-sparse-parent": "archive-joint-xyz-sparsemax/parents/sparsemax-392832.pt",
        "sparse": "sparsemax-start-loss-20261223/parent-425664.pt",
        "joint": "archive-frozen-xyz-sparsemax/parents/joint-194112.pt",
    }
    for key, rel in targets.items():
        dst = CACHE / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_file():
            shutil.copyfile(checkpoint(key), dst)
        check(dst, INDEX["checkpoints"][key]["sha256"])
    os.environ.update(
        VT_LOCALIZATION_DIR=str(CACHE),
        VT_FINGERPRINT_DIR=str(CACHE / "fingerprints"),
        VT_SCENARIO_DIR=str(CACHE / "scenarios"),
    )
    return CACHE


def model(name):
    """Return a CPU module with the exact selected weights. xyz is the joint initializer."""
    from archive_xyz_model import DirectXYZ
    from recurrent_geometry_models import Config, Updater
    from train_joint_xyz_sparse import Joint

    ck = load("joint" if name == "xyz" else name)
    cfg = ck.get("config")
    if name in ("joint", "frozen", "xyz"):
        net = Joint(DirectXYZ(**cfg["xyz"]), Updater(Config(**cfg["refiner"])))
    elif name == "pretrain":
        net = Updater(Config(depth=3))
    elif name == "xyz-parent":
        net = DirectXYZ()
    else:
        net = Updater(Config(**cfg))
    net.load_state_dict(ck["model"], strict=True)
    return (net.xyz if name == "xyz" else net).eval()


if __name__ == "__main__":
    prepare(rectangle=True)
    for name in INDEX["checkpoints"]:
        ck = load(name)
        print(name, INDEX["checkpoints"][name]["updates"], "OK")
