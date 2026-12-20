"""Summarize warm single-thread timings in milliseconds per query."""

import csv
import statistics
from pathlib import Path


def summarize(label, rows):
    def mean(column):
        return statistics.fmean(row[column] for row in rows)

    xyz = mean("xyz_ms")
    mpurge = mean("mpurge_map_ms")
    return {
        "group": label,
        "batches": len(rows),
        "mean_xyz_ms": xyz,
        "mean_map_ms": mpurge,
        "speedup": mpurge / xyz,
        "matching_pct": 100 * mean("matching_ms") / mpurge,
        "knn_ms": mean("knn_ms"),
        **{
            f"median_{method}_ms": statistics.median(row[field] for row in rows)
            for method, field in (("xyz", "xyz_ms"), ("map", "mpurge_map_ms"))
        },
        **{
            f"p90_{method}_ms": statistics.quantiles([row[field] for row in rows], n=10)[-1]
            for method, field in (("xyz", "xyz_ms"), ("map", "mpurge_map_ms"))
        },
    }


def main():
    source = Path(__file__).with_name("time_cpu.csv")
    with source.open(newline="") as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    singles = [r for r in rows if r["batch"] == 1]
    batches = [r for r in rows if r["batch"] == 8]
    if len(singles) != 3 * 576 or len(batches) != 72:
        raise ValueError("Wait for all three single-query passes and the batch pass to finish")
    results = [summarize("single", singles)]
    for i, name in enumerate(("R1", "R2", "L")):
        results.append(summarize(name, [r for r in singles if r["room"] == i]))
    for i in range(3):
        results.append(summarize(f"pass{i}", [r for r in singles if r["pass"] == i]))
    results.append(summarize("batch8", batches))
    with source.with_name("timing_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        for result in results:
            writer.writerow(
                {k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()}
            )


if __name__ == "__main__":
    main()
