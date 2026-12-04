"""Read explicitly exported studies without replaying or relabelling their data."""

import re
from pathlib import Path
from ..acquisition.records import read_json


class RegisteredStudyView:
    def __init__(self, root):
        self.run_root = Path(root)
        self.config = read_json(self.run_root / "viewer-config.json")

    def overview(self):
        value = read_json(self.run_root / "viewer-overview.json")
        status = self.run_root / "status.json"
        if status.exists():
            value["status"] = read_json(status)
        return value

    def receipt(self, key):
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise KeyError("Invalid registered result")
        path = self.run_root / "viewer-results" / f"{key}.json"
        if not path.exists():
            raise KeyError("Unknown registered result")
        return read_json(path)["receipt"]

    def result(self, key):
        self.receipt(key)
        return read_json(self.run_root / "viewer-results" / f"{key}.json")

    def artifact(self, key, trial, field="", start=0):
        return self.result(trial)

    def match(self, *args):
        raise ValueError(
            "Use the saved map and the documented RAL range-assignment objective for this study."
        )
