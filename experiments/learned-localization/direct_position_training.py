"""Reader for archived localization episodes."""

import numpy as np


class StoredExamples:
    def __init__(self, folder):
        self.folder = folder
        self.shard = None
        self.rows = []
        self.maps = {}

    def batches(self, name):
        if self.shard != name:
            with np.load(self.folder / (name + ".npz")) as file:
                rows = [{} for _ in range(int(file["length"]))]
                for key in file.files:
                    if key == "length":
                        continue
                    i, field = key.split("_", 1)
                    rows[int(i)][field] = file[key]
            self.rows = rows
            self.shard = name
        return self.rows
