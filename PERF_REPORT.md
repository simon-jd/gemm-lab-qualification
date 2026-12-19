# Independent numerical qualification of FP16 GEMM

Qualification computes the entire matrix in CPU FP64 and checks a
deterministic set of 64 dot products with scalar Python arithmetic. The
change targets the wall time of that validation gate.

- Control `a62930be526f9cc9ae3c51e0442110a216290565`
- Candidate `4940f99aea6cedbf5dd221d49d51763593ee9ace`

## Full FP64 reference calls

Each arm ran six fresh processes for seeds 1729–1734, alternating AB/BA.
One pass warms up, three are timed and one cools down. Each pass covers
the four benchmark shapes in both contiguous and NaN-padded strided
layouts. In M×N×K order these are 8×4096×4096, 32×4096×4096, 17×257×131
and 512×512×512. Inputs are seeded Gaussian samples scaled by 0.2 and converted
to FP16 before timing. All 144 timed results per arm include finite
checks, FP64 matmul, 64 independent dot products and the overflow check.
Input creation and output hashing are outside the clock.

Pooled rates divide the total count by the sum of timed calls. Run rates
summarize per-process throughput. SD denotes sample standard deviation.
The percentiles use nearest ranks across all eight cases. With 144
observations p99.9 equals the maximum and p99 is the second-largest.
The workload is heterogeneous, so each case also has its own median below.

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Wall p50 (ms) | 1644.00 | 83.62 | -94.9% |
| Wall p95 (ms) | 4992.62 | 573.89 | -88.5% |
| Wall p99 (ms) | 6586.28 | 869.43 | -86.8% |
| Wall p99.9 (ms) | 11089.63 | 870.79 | -92.1% |
| Wall mean ± SD (ms) | 1959.75 ± 1891.85 | 154.45 ± 188.29 | -92.1% |
| Pooled matrices/s | 0.510 | 6.475 | +1168.9% |
| Run rate ± SD (matrices/s) | 0.524 ± 0.089 | 7.262 ± 2.222 | +1286.5% |
| Mean process CPU (ms) | 1958.55 | 154.42 | -92.1% |
| Maximum RSS (MiB) | 832.1 | 832.5 | +0.0% |

After/before rates by matched pair were 14.54×, 7.00×, 18.89×, 13.43×, 14.35×, 15.29×.
The candidate was faster in 6 of 6 pairs (two-sided exact sign test, p = 0.03125).
This test treats pairs as independent. Shared-host conditions can correlate
neighboring trials, and the estimate applies to this workload.

Per-case median wall times include 18 samples each.

| Shape and layout | Before (ms) | After (ms) |
|---|---:|---:|
| decode-m8 contiguous | 3052.23 | 188.16 |
| decode-m8 strided | 3240.51 | 204.05 |
| decode-m32 contiguous | 3209.19 | 222.19 |
| decode-m32 strided | 3189.96 | 235.74 |
| tail contiguous | 88.56 | 1.89 |
| tail strided | 88.95 | 1.87 |
| square contiguous | 352.40 | 17.23 |
| square strided | 357.22 | 17.27 |

## Bottleneck and decision

A separate two-core diagnostic on seed 1729 attributed 14.678 of 15.186
seconds to the scalar checks, 96.7% of the eight-matrix pass. At K=4096
the original implementation dispatched 524,288 tensor-indexing calls to
fetch the 64 pairs of vectors one scalar at a time. The candidate extracts
one row and column per dot, preserving logical order on strided inputs.
FP16 values widen exactly to Python floats. Multiplication, `math.fsum`,
sample locations, independent FP64 matmul, tolerances and finite-input
checks are unchanged. The same diagnostic then took 0.328 seconds for
those checks in a 1.500-second pass. Thermal and scheduling variability
make these separate profiles unsuitable for estimating a speedup.

Every dot temporarily needs two K-element lists. The full FP64 GEMM and
finite checks still touch all inputs, and unaligned columns still read
with a large stride. CI tests verify every product against the original
scalar indexing for contiguous and NaN-padded views under random, zero
and cancellation inputs. A mutation in the final sampled output must
still fail. The benchmark hashes all FP64 outputs, including warmup and
cooldown, and rejects any difference across revisions.

## GPU measurements

The initial CUDA profile at `b028bd1c338d4220450653aea2633ef22a039a13`
rotated four 4096×4096 FP16 weight matrices
(128 MiB) to avoid studying only resident weights. With eight fixed K
partitions, the multiply occupied 38.58 of 39.89 µs at M=8 and 42.15 of
44.20 µs at M=32. At M=8 the nominal weight read alone works out to
870 GB/s. A [launch-geometry sweep](results/reference-replay/geometry.txt) moved the M=8 point estimate by
less than 1% and gave no repeatable improvement at M=32. All CUDA and
Triton launch policies remain unchanged. This qualification speedup
does not imply a faster model or faster GPU kernel.

The full post-change CUDA gate passed 76 evaluations with guard checks,
FP32 accumulation, TF32 disabled, no reduced-precision reduction, FP16
output and the manifest bounds of 0.003 absolute plus 0.005 relative.
All four GPU timing cases then ran under their fresh gate. At
M=32, N=K=4096, CUDA-event p50 was 34.5 µs for preallocated Triton and
22.8 µs for preallocated torch. The native CUDA suite passed 86/86
cases and Python passed 65/65. See the [gate and paired results](results/reference-replay/).
The checked-in gate summaries omit host-specific paths and GPU IDs.
Generate fresh local gates for the runtime's source and device checks.

## Reproduce

Use a full clone and the project dependencies. This run used Linux
7.0.0-48-generic x86_64, glibc 2.43, i9-13900K, 123.2 GiB RAM,
CPython 3.12.15, torch 2.13.0+cu130, Triton 3.7.1, RTX 4090 24 GB,
driver 595.112.07, NVCC 13.2.86, GCC 15.2 and a Release sm_89 native
build. Other background work and intermittent CPU thermal throttling
were present. The paired CPU runs used logical CPU 20 and the same
`OMP_NUM_THREADS=2` setting in both arms. Diagnostic profiles used
20,21. The serialized GPU experiments used 14,15 and unlocked clocks.

```bash
REF_PROFILE_CPUS=20,21 taskset -c 20 bash scripts/compare_reference.sh build/reference
python scripts/compare_reference.py results/reference-replay
python -m pytest -q
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j1 && ctest --test-dir build --output-on-failure
export OMP_NUM_THREADS=2
taskset -c 14,15 python scripts/splitk_replay.py build/splitk.json --profile
taskset -c 14,15 python scripts/probe_splitk.py
taskset -c 14,15 python qualification.py check --output build/gate.json
taskset -c 14,15 python qualification.py bench --gate build/gate.json --output build/gpu.json
```
