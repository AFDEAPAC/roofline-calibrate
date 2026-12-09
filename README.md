# roofline-calibrate

ISA-optimised GPU memory bandwidth benchmark for AMD Instinct GPUs.

Uses 128-bit (`v4f`) non-temporal loads/stores and automatically sweeps
Thread Block Size (TB) × Memory-Level Parallelism (MLP) to find peak
bandwidth for each operation on any platform.

## Operations

| Operation | Formula | Data moved |
|-----------|---------|------------|
| Read | `sink += a[i]` | 1R = 1× array |
| Write | `c[i] = 0` | 1W = 1× array |
| Copy | `c[i] = a[i]` | 1R+1W = 2× array |
| Mul | `c[i] = scalar * a[i]` | 1R+1W = 2× array |
| Add | `c[i] = a[i] + b[i]` | 2R+1W = 3× array |
| Triad | `c[i] = a[i] + scalar*b[i]` | 2R+1W = 3× array |
| Dot | `sum += a[i] * b[i]` | 2R = 2× array |

Plus reference measurements using `hipMemsetAsync` and `hipMemcpyAsync`.

## Build

Requires ROCm / HIP toolchain (`hipcc`).

```bash
make                                    # default: gfx942 (MI300X/MI308X)
make ARCHFLAG=--offload-arch=gfx950     # MI350X/MI355X
make ARCHFLAG=--offload-arch=gfx90a     # MI210/MI250X
make ARCHFLAG=--offload-arch=gfx1100    # RDNA3
```

## Run

```bash
HIP_FORCE_DEV_KERNARG=1 ./build/stream_ops
```

Custom array size (number of floats, default auto-detects ≥ 2 GB):

```bash
HIP_FORCE_DEV_KERNARG=1 ./build/stream_ops 671088640
```

## How it works

1. **Sweep** — Each operation is swept independently across 20 configs
   (TB ∈ {64, 128, 256, 512, 1024} × MLP ∈ {1, 2, 4, 8}), with a 3-second
   GPU cooldown between operations to eliminate thermal cross-contamination.

2. **Validate** — The best config per operation is re-measured with a
   5-second cooldown beforehand:
   - **Burst**: 50 iterations (captures peak before any thermal throttle)
   - **Sustained**: 200 iterations (represents continuous workload)

3. **Report** — Final table with burst, sustained, p95, max, min for all
   7 operations plus `hipMemsetAsync` / `hipMemcpyAsync` references.

## Example output

```
========================================
  Final Report  (GB/s)
========================================

Op       Config           Burst   Sust.       p95     max     min
-------------------------------------------------------------------
Read     TB=128  MLP=2   3930.0  3967.8    4026.3  4045.5  3663.4
Write    TB=512  MLP=2   2827.8  2829.2    2846.0  2850.0  2724.6
Copy     TB=64   MLP=2   3565.9  3581.3    3588.6  3591.7  3519.3
Mul      TB=64   MLP=2   3494.6  3528.8    3540.6  3545.2  3450.1
Add      TB=64   MLP=1   3795.7  3803.1    3864.1  3912.5  3715.4
Triad    TB=64   MLP=1   3770.9  3759.6    3822.1  3843.3  3667.6
Dot      TB=64   MLP=2   3749.0  3719.9    3831.9  3888.9  3534.8

References:
memset                   2800.5  2803.7    2814.4  2818.3  2723.1
memcpy                   1828.5  1829.6    1835.1  1837.8  1821.5
```

*(AMD Instinct MI308X, ROCm 7.2, array = 2.15 GB)*

## MFMA Peak Benchmark (`benchmarks/mfma_peak.py`)

Hand-written-assembly matrix-core throughput sweep for gfx94x (CDNA3) and gfx950 (CDNA4). Drives
each `v_mfma_*` instruction in a tight unrolled loop with no dependency chain
(one workgroup per CU, occupancy = 1), then back-computes the implied sclk
required to deliver the measured TFLOPS at 100 % pipeline efficiency and
compares it against the **actual sclk read from sysfs** (`hwmon/freq1_input`)
during the kernel run. This sidesteps the chicken-and-egg of "I need to know
sclk to compute peak, but sclk is firmware-throttled and varies per workload".

### Requirements

- ROCm container (needs `/opt/rocm/llvm/bin/clang++` for `.s` → `.co` and
  `/opt/rocm/bin/hipcc` for the host launcher, or `clang++` / `hipcc` on `PATH`)
- Python 3.6+

### Usage

```bash
# Inside a ROCm container, on a gfx942 or gfx950 host (arch auto-detected):
python3 benchmarks/mfma_peak.py                       # full catalogue
python3 benchmarks/mfma_peak.py --dtype bf16          # filter by dtype
python3 benchmarks/mfma_peak.py --instructions 16x16x16_bf16
python3 benchmarks/mfma_peak.py --with-exp            # also test softmax fast-path overlay
python3 benchmarks/mfma_peak.py --csv > mfma.csv

# gfx950 (MI350X/MI355X) only: f8f6f4 ops (FP8/FP6/FP4), plain and block-scaled (MXFP)
python3 benchmarks/mfma_peak.py --dtype fp6,fp4
python3 benchmarks/mfma_peak.py --instructions scale
```

The kernels run on HIP device 0 (select a GPU with `HIP_VISIBLE_DEVICES`); sclk
is read from that GPU's `/sys/class/drm/cardN` (`--card N` overrides).

### Example output (MI308X OAM, ROCm 7.2)

```
CU  instruction                            TFLOPS  ...
80  v_mfma_f32_16x16x4_4b_bf16             112.6  implied=1374MHz  peak=1406  p90=1405  pipe_eff= 97.7%
80  v_mfma_f32_16x16x16_bf16               216.4  implied=1321MHz  peak=1363  p90=1249  pipe_eff= 96.9%
80  v_mfma_f32_32x32x4_2b_bf16             114.4  implied=1396MHz  peak=1406  p90=1405  pipe_eff= 99.3%
80  v_mfma_f32_32x32x8_bf16                225.9  implied=1379MHz  peak=1401  p90=1375  pipe_eff= 98.4%
```

Interpretation:
- **`TFLOPS`** — measured throughput across `--trials` runs (median)
- **`implied`** — sclk required for that throughput if MFMA pipeline were 100 % saturated (back-computed from M·N·K·blocks·CUs·cycles)
- **`peak`** — max sclk observed during the kernel via sysfs (`hwmon/freq1_input` if available, else `pp_dpm_sclk` DPM marker); a trailing `*` means the sensor under-reported and the highest `pp_dpm_sclk` level is shown instead
- **`p90`** — 90th percentile of sclk samples (filters out between-launch idle dips)
- **`pipe_eff`** — `implied / peak`; close to 100 % means the MFMA pipeline ran at full speed for the entire timed window

The example above happens to show ~226 TFLOPS BF16 deliverable peak,
against the analytical ceiling of `80 × 2048 × peak_sclk_GHz`. The gap
between a GPU's published DPM ceiling sclk and the sclk actually
selected under sustained compute varies by board, firmware revision,
partition mode (CPX / NPS / SR-IOV), and thermal headroom — so
absolute TFLOPS will differ across platforms. Run `mfma_peak.py` on
your own hardware to characterize. The `pipe_eff` column tells you
whether the MFMA pipeline was actually saturated during the run, which
is the platform-independent metric.

## Project structure

```
roofline-calibrate/
├── Makefile                 # Auto-discovers benchmarks/*.hip
├── include/
│   ├── bench_common.h       # Shared: HIP_CHECK, Stats, bench helpers, GPU info
│   └── types.h              # v4f, v2f, v2d, v4d vector types
└── benchmarks/
    ├── stream_ops.hip       # 7-op HBM bandwidth benchmark
    ├── gemm_roofline.hip    # hipBLASLt GEMM sweep across shapes × dtypes
    └── mfma_peak.py         # raw MFMA throughput per gfx94x / gfx950 instruction (self-contained, generates .s + .cpp)
```

To add a new benchmark, drop a `.hip` file into `benchmarks/` and run `make`.
