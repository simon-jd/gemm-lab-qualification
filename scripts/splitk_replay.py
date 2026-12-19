"""Replay rotating decode projections on the real split-K path, including reduction."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

import torch
import triton

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernels import TritonSplitKPlan
from qualification import compare, reference


def replay(m, seed, profile):
    n = k = 4096
    gen = torch.Generator().manual_seed(seed)
    plans, refs, errors = [], [], []
    for _ in range(4):
        a = (torch.randn((m, k), generator=gen) * 0.2).half()
        b = (torch.randn((k, n), generator=gen) * 0.2).half()
        expected = reference(a, b)
        op = TritonSplitKPlan(a.cuda(), b.cuda(), split_k=8)
        errors.append(compare(op(), expected))
        refs.append(expected)
        plans.append(op)

    def burst(count):
        for i in range(count):
            plans[i % len(plans)]()
        torch.cuda.synchronize()

    burst(100)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = []
    for i in range(512):
        op = plans[i % len(plans)]
        t = perf_counter_ns()
        start.record()
        op()
        end.record()
        end.synchronize()
        samples.append([(perf_counter_ns() - t) / 1000, start.elapsed_time(end) * 1000])
    begin = perf_counter_ns()
    burst(1024)
    per_second = 1024 * 1e9 / (perf_counter_ns() - begin)
    burst(40)
    kernels = defaultdict(float)
    if profile:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            burst(40)
        for event in prof.events():
            if event.device_type.name == "CUDA":
                kernels[event.name] += event.device_time_total / 40
        if not kernels:
            raise RuntimeError("no CUDA activity recorded")
    digest = hashlib.sha256()
    for op, expected in zip(plans, refs):
        compare(op.output, expected)
        digest.update(op.output.cpu().numpy().tobytes())
        digest.update(op.partial.cpu().numpy().tobytes())
    print(m, round(per_second), dict(kernels), flush=True)
    return dict(m=m, n=n, k=k, seed=seed, samples_us=samples, per_second=per_second,
                profile_us=kernels, workspace_bytes=plans[0].workspace_bytes(),
                max_scaled_error=max(x["max_scaled_error"] for x in errors),
                digest=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    rows = [replay(m, args.seed, args.profile) for m in (8, 32)]
    info = dict(git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                torch=torch.__version__, triton=triton.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), python=platform.python_version(),
                platform=platform.platform(), rows=rows)
    args.output.write_text(json.dumps(info, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
