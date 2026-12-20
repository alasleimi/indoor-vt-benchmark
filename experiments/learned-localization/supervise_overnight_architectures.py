"""Local, detached supervisor; every worker resumes its last complete turn."""

from pathlib import Path
import subprocess
import sys
import time

from archive_worker_lock import worker_lock

from archive_paths import HERE, REPO as ROOT

CODE = Path(__file__).resolve().parent
OUT = HERE / "lea-geometry-ablations" / "overnight-architecture-search"
JOBS = {
    "pretraining": "overnight_architectures.py",
    "extended-pretraining": "extended_overnight_arms.py",
    "worker": "run_overnight_architectures.py",
}
COMPLETION = {
    "pretraining": "pretraining-complete.json",
    "extended-pretraining": "extended-pretraining-complete.json",
}


def main():
    children = {}
    after = {k: 0 for k in JOBS}
    failures = {k: 0 for k in JOBS}
    started = {}
    while True:
        stopping = (OUT / "STOP").exists()
        for key, script in JOBS.items():
            if key in children:
                status = children[key].poll()
                if status is None:
                    continue
                del children[key]
                if status:
                    failures[key] = (
                        1 if time.monotonic() - started[key] > 600 else failures[key] + 1
                    )
                    after[key] = time.monotonic() + min(300, 10 * 2 ** min(5, failures[key] - 1))
                print(key, "exit", status, flush=True)
            if stopping or (key in COMPLETION and (OUT / COMPLETION[key]).exists()):
                continue
            if time.monotonic() < after[key]:
                continue
            with (OUT / (key + ".log")).open("ab") as log, (OUT / (key + ".err")).open("ab") as err:
                python = (
                    HERE / ".venv-cpu-benchmark/Scripts/python.exe"
                    if key == "extended-pretraining"
                    and (HERE / ".venv-cpu-benchmark/Scripts/python.exe").exists()
                    else Path(sys.executable)
                )
                children[key] = subprocess.Popen(
                    [str(python), "-u", str(CODE / script)],
                    cwd=ROOT,
                    stdout=log,
                    stderr=err,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                started[key] = time.monotonic()
                print(key, "started", children[key].pid, flush=True)
        if stopping and not children:
            break
        time.sleep(4)


if __name__ == "__main__":
    with worker_lock(OUT / "supervisor.lock"):
        main()
