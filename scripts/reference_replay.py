"""Benchmark the FP64 qualification gate, including its independent dot checks."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import qualification as q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    q.MANIFEST["seed"] = args.seed
    cases = [(shape["id"], layout, *q.inputs(shape, layout=layout))
             for shape in q.MANIFEST["benchmark"] for layout in q.MANIFEST["layouts"]]
    digest = hashlib.sha256()
    samples = []
    crosscheck = q.crosscheck_reference
    durations = []

    def timed_check(*a, **kw):
        begin = time.perf_counter_ns()
        crosscheck(*a, **kw)
        durations.append(time.perf_counter_ns() - begin)

    def replay(measure):
        for case, layout, a, b in cases:
            start_cpu = time.process_time_ns()
            begin = time.perf_counter_ns()
            result = q.reference(a, b)
            wall = time.perf_counter_ns() - begin
            cpu = time.process_time_ns() - start_cpu
            digest.update(result.numpy().tobytes())
            if measure:
                samples.append(dict(case=case, layout=layout, wall_ms=wall / 1e6, cpu_ms=cpu / 1e6,
                                    check_ms=durations[-1] / 1e6 if durations else None))

    replay(False)
    if args.profile:
        with patch.object(q, "crosscheck_reference", timed_check):
            replay(True)
    else:
        for _ in range(3):
            replay(True)
    replay(False)
    result = dict(git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  platform=platform.platform(), python=platform.python_version(), torch=torch.__version__,
                  threads=torch.get_num_threads(), seed=args.seed, digest=digest.hexdigest(),
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, samples=samples)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.seed, sum(r["wall_ms"] for r in samples), sum(durations) / 1e6, flush=True)


if __name__ == "__main__":
    main()
