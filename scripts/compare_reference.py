"""Reject different references before comparing complete gate times."""

import json
import math
from pathlib import Path
import statistics as stats
import sys


def compare(root):
    groups = [[], []]
    commits = ["a62930be526f9cc9ae3c51e0442110a216290565", "4940f99aea6cedbf5dd221d49d51763593ee9ace"]
    cases = [(case, layout)
             for case in ("decode-m8", "decode-m32", "tail", "square")
             for layout in ("contiguous", "strided")]
    for seed in range(1729, 1735):
        runs = [json.loads((root / f"{name}{seed}.json").read_text()) for name in ("before", "after")]
        for field in ("digest", "seed", "threads", "platform", "python", "torch"):
            if runs[0][field] != runs[1][field]:
                raise SystemExit(f"different {field} on seed {seed}")
        if runs[0]["seed"] != seed:
            raise SystemExit("mismatched seed")
        for i, run in enumerate(runs):
            if run["git"] != commits[i] or run["threads"] != 2:
                raise SystemExit("unexpected revision or thread count")
            samples = run["samples"]
            if [(s["case"], s["layout"]) for s in samples] != cases * 3:
                raise SystemExit("incomplete or reordered replay")
            if any(s["check_ms"] is not None or not 0 < s["wall_ms"] < math.inf for s in samples):
                raise SystemExit("invalid timed sample")
            groups[i].append(run)
    rates = []
    for runs in groups:
        values = sorted(s["wall_ms"] for r in runs for s in r["samples"])
        quantiles = [round(values[math.ceil(q * len(values)) - 1], 3)
                     for q in (0.5, 0.95, 0.99, 0.999)]
        print(runs[0]["git"], len(values), "matrices, ms", quantiles)
        rate = [24000 / sum(s["wall_ms"] for s in run["samples"]) for run in runs]
        rates.append(rate)
        print("pooled matrices/s", round(1000 * len(values) / sum(values), 4))
        for case, layout in cases:
            times = [s["wall_ms"] for r in runs for s in r["samples"]
                     if (s["case"], s["layout"]) == (case, layout)]
            print("median ms", case, layout, round(stats.median(times), 3))
        for name, measurements in (("matrices/s", rate), ("peak KiB", [r["peak_kib"] for r in runs]),
                                   ("CPU ms/matrix", [s["cpu_ms"] for r in runs for s in r["samples"]])):
            print(name, round(stats.mean(measurements), 3), "+/-", round(stats.stdev(measurements), 3))
    print("paired rates", [round(b / a, 2) for a, b in zip(*rates)])


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
