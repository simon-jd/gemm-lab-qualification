"""Screen launch geometry while holding split count, inputs and FP32 partials fixed."""

import itertools
from pathlib import Path
from statistics import median
import sys

import torch
import triton
from triton.runtime.errors import OutOfResources

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernels import _splitk_matmul_kernel, TritonSplitKPlan


def screen(m):
    n = k = 4096
    matrix = lambda rows: torch.randn(rows, k, device="cuda", dtype=torch.float16)
    plans = [TritonSplitKPlan(matrix(m), matrix(k), 8) for _ in range(4)]
    references = []
    for op in plans:
        op()
        references.append(op.partial.clone())
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    tile_m = 16 if m == 8 else 32
    grid = itertools.product([tile_m], [64, 128, 256], [32, 64], [3, 4], [2, 4])
    for bm, bn, bk, stages, warps in itertools.chain([(tile_m, 128, 32, 4, 4)], grid):
        shape = (triton.cdiv(m, bm) * triton.cdiv(n, bn), 8)

        def launch(op):
            return _splitk_matmul_kernel[shape](
                op.a, op.b, op.partial, m, n, k, k, 1, n, 1, 8, bm, bn, bk,
                num_stages=stages, num_warps=warps,
            )

        try:
            for op, expected in zip(plans, references):
                compiled = launch(op)
                if not torch.equal(op.partial, expected):
                    raise ValueError("split-K partials changed")
            times = []
            for _ in range(4):
                start.record()
                for index in range(128):
                    launch(plans[index % 4])
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) * 1000 / 128)
            print(m, bm, bn, bk, stages, warps, round(median(times[1:]), 3),
                  compiled.n_regs, compiled.n_spills, compiled.metadata.shared)
        except OutOfResources as exc:
            print(m, bm, bn, bk, stages, warps, "rejected", str(exc))


if __name__ == "__main__":
    torch.manual_seed(6213)
    for rows in (8, 32):
        screen(rows)
