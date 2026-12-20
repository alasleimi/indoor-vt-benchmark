"""Build each requested empty-survey map once, in its own GPU process."""

import os
from pathlib import Path
import subprocess
import sys

from archive_paths import HERE, REPO

LEVELS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def main():
    os.chdir(REPO)
    if len(sys.argv) > 1:
        from archive_cases import Cases

        room, sigma, training = int(sys.argv[1]), float(sys.argv[2]), bool(int(sys.argv[3]))
        survey = Cases().survey(room, sigma, training=training)
        sources = Cases.supplier(room, sigma, survey, True, training=training)
        print("ready", room, sigma, training, [len(v) for v in sources.values()], flush=True)
        return
    for training in (True, False):
        for sigma in LEVELS:
            for room in range(3):
                train_noise = training and sigma != 0
                name = ("training-" if train_noise else "") + f"r{room}_s{sigma:g}.npz"
                if (HERE / "archive-supplier" / name).exists():
                    continue
                print("building", name, flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        str(room),
                        str(sigma),
                        str(int(train_noise)),
                    ],
                    check=True,
                )


if __name__ == "__main__":
    main()
