#!/usr/bin/env python3
"""
mfma_peak.py — Hand-written-assembly MFMA throughput benchmark.

Measures deliverable MFMA peak (TFLOPS) for each gfx94x (CDNA3) / gfx950
(CDNA4) matrix instruction by running a tight unrolled loop with no
dependency chain, one workgroup per CU (occupancy=1).

Design notes (this is a 2026-05-27 rewrite of an earlier 2022 carlus/haocong
MFMA_bench.py + MEXP_bench_2.py pair, both since removed):
  * sclk is measured at runtime via sysfs polling (no need to pass MHz)
  * inst_iter underflow guarded
  * CSV output via --csv
  * Multiple trials per instruction, reports min/median/max
  * --with-exp folds in the old MEXP softmax-fast-path mode (MFMA + fmac/exp/cvt)
  * --dtype filter (bf16,fp16,int8,fp8,fp32,fp64,xf32; gfx950: also fp6,fp4)
  * --instructions filter (substring match)
  * Arch auto-detected from rocminfo

Output (stdout, human-readable by default):

  CU  instruction                            TFLOPS  ...
  80  v_mfma_f32_16x16x16_bf16               216.4  implied=1320MHz  peak=1363  p90=1249  pipe_eff= 96.9%  (var 216.4-216.5)
  80  v_mfma_f32_32x32x8_bf16                225.9  implied=1379MHz  peak=1401  p90=1375  pipe_eff= 98.4%  (var 223.8-226.0)
  ...

  TFLOPS    : measured (median across trials)
  implied   : back-computed sclk if MFMA pipeline were 100% saturated
  peak      : max sclk observed via hwmon during the run
  p90       : 90th percentile sclk (filters between-launch idle dips)
  pipe_eff  : implied / peak — close to 100% means the pipeline ran flat-out

CSV (with --csv):
  arch,cu,instruction,reserved,sclk_pre,sclk_p90,sclk_peak,sclk_post,
       sclk_spread,trials,tflops_med,tflops_min,tflops_max,
       implied_sclk_mhz,pipe_eff,gflop_per_call
"""

from __future__ import print_function
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys

# -------------------------------------------------------------------------
# Data type tokens (kept identical to the original so the asm naming works)
# -------------------------------------------------------------------------
FP64, FP32, FP16, BF16, INT8, FP8, BF8, XF32 = [(i << 20) for i in range(8)]

_DTYPE_STR = {FP64: "fp64", FP32: "fp32", FP16: "fp16", BF16: "bf16",
              INT8: "int8", FP8: "fp8", BF8: "bf8", XF32: "xf32"}
_DTYPE_ASM = {"fp64": "f64", "fp32": "f32", "fp16": "f16", "bf16": "bf16",
              "int8": "i8", "fp8": "fp8", "bf8": "bf8", "xf32": "xf32"}


def dtype_to_str(dt):
    if isinstance(dt, (list, tuple)):
        return _DTYPE_STR[dt[0]] + "_" + _DTYPE_STR[dt[1]]
    return _DTYPE_STR[dt]


def primary_dtype(dt):
    """Return the canonical dtype tag used for filtering."""
    if isinstance(dt, (list, tuple)):
        # Both FP8 and BF8 fall under the FP8 family for filtering
        return "fp8"
    return _DTYPE_STR[dt]


# -------------------------------------------------------------------------
# gfx950 (CDNA4) f8f6f4 MFMA — v_mfma[_scale]_f32_{16x16x128,32x32x64}_f8f6f4
#
# One instruction handles fp8/fp6/fp4 operands; the operand's VGPR-tuple
# size and the CBSZ (SrcA) / BLGP (SrcB) selector encode the element format.
# 32 elements/lane → tuple bytes = 32 * bits/8 → VGPR count below.
# The number of MACs (hence FLOPs = 2*M*N*K) is identical across formats;
# only the pipeline cycle count differs (2x if either operand is fp8/bf8),
# so measured TFLOPS is the honest per-format deliverable peak. The
# v_mfma_scale_* form adds one E8M0 block scale per operand (MXFP).
# -------------------------------------------------------------------------
F8F6F4_VGPR = {0: 8, 1: 8, 2: 6, 3: 6, 4: 4}   # cbsz/blgp code -> operand VGPRs
F8F6F4_NAME = {0: "fp8", 1: "bf8", 2: "fp6", 3: "bf6", 4: "fp4"}


# -------------------------------------------------------------------------
# Instruction descriptor
# -------------------------------------------------------------------------
class Mfma(object):
    def __init__(self, m, n, k, dtype, cycle, v_a, v_b, a_c, blocks,
                 cdna3=False, bf16_1k=False, sparse=False, name=None,
                 f8f6f4=False, scaled=False, cbsz=0, blgp=0):
        self.m = m
        self.n = n
        self.k = k
        self.dtype = dtype
        self.cycle = cycle
        self.v_a = v_a
        self.v_b = v_b
        self.a_c = a_c
        self.blocks = blocks
        self.cdna3 = cdna3
        self.bf16_1k = bf16_1k
        self.sparse = sparse
        self._custom_name = name
        self.accvgpr_unified = False
        # gfx950 f8f6f4 support (scaled = the block-scaled v_mfma_scale_* form)
        self.f8f6f4 = f8f6f4 or scaled
        self.scaled = scaled
        self.cbsz = cbsz
        self.blgp = blgp
        if self.f8f6f4:
            # SrcA/SrcB tuple width derives from the operand format
            self.v_a = F8F6F4_VGPR[cbsz]
            self.v_b = F8F6F4_VGPR[blgp]

    def asm_mnemonic(self):
        """The mnemonic actually emitted into the .s (no format suffix)."""
        if self.f8f6f4:
            return "v_mfma{}_f32_{}x{}x{}_f8f6f4".format(
                "_scale" if self.scaled else "", self.m, self.n, self.k)
        return self.name()

    def filter_tag(self):
        """Tag used by the --dtype filter."""
        if self.f8f6f4:
            # widest operand: fp8/bf8 -> "fp8", fp6/bf6 -> "fp6", fp4 -> "fp4"
            return "fp{}".format(max(self.v_a, self.v_b))
        return primary_dtype(self.dtype)

    def acc_type(self):
        if isinstance(self.dtype, (list, tuple)):
            a, b = self.dtype
            assert a in (FP8, BF8) and b in (FP8, BF8)
            return "f32"
        if self.dtype == INT8:
            return "i32"
        if self.dtype == FP64:
            return "f64"
        return "f32"

    def src_type(self):
        if isinstance(self.dtype, (list, tuple)):
            return _DTYPE_ASM[_DTYPE_STR[self.dtype[0]]] + "_" + \
                   _DTYPE_ASM[_DTYPE_STR[self.dtype[1]]]
        return _DTYPE_ASM[_DTYPE_STR[self.dtype]]

    def name(self):
        if self._custom_name:
            return self._custom_name
        if self.f8f6f4:
            # display/tag name carries the per-operand format combo
            return "{}_{}_{}".format(
                self.asm_mnemonic(),
                F8F6F4_NAME[self.cbsz], F8F6F4_NAME[self.blgp])
        acc = self.acc_type()
        if self.cdna3:
            trait = "{}x{}x{}_{}{}".format(
                self.m, self.n, self.k,
                ("{}b_".format(self.blocks) if self.blocks > 1 else ""),
                self.src_type())
        else:
            trait = "{}x{}x{}{}".format(self.m, self.n, self.k, self.src_type())
        prefix = "v_smfmac" if self.sparse else "v_mfma"
        s = "{}_{}_{}".format(prefix, acc, trait)
        if self.bf16_1k and self.dtype == BF16:
            s += "_1k"
        return s

    def render(self, reg_d, reg_a, reg_b, reg_c):
        n = self.name()
        if self.accvgpr_unified:
            return "{} v[{}], v[{}], v[{}], v[{}]".format(n, reg_d, reg_a, reg_b, reg_c)
        return "{} a[{}], v[{}], v[{}], a[{}]".format(n, reg_d, reg_a, reg_b, reg_c)


# -------------------------------------------------------------------------
# Instruction catalogues (kept consistent with MFMA_bench.py / MEXP_bench_2.py)
# -------------------------------------------------------------------------
# CDNA3 (gfx94x) instructions
CATALOG_GFX94X = [
    # FP64
    Mfma(16, 16, 4,  FP64, 32, 2, 2,  8, 1, cdna3=True),
    Mfma( 4,  4, 4,  FP64, 16, 2, 2,  2, 4, cdna3=True),
    # FP32
    Mfma(16, 16, 1,  FP32, 32, 1, 1, 16, 4, cdna3=True),
    Mfma(16, 16, 4,  FP32, 32, 1, 1,  4, 1, cdna3=True),
    Mfma(32, 32, 1,  FP32, 64, 1, 1, 32, 2, cdna3=True),
    Mfma(32, 32, 2,  FP32, 64, 1, 1, 16, 1, cdna3=True),
    # FP16
    Mfma(16, 16,  4, FP16, 32, 2, 2, 16, 4, cdna3=True),
    Mfma(16, 16, 16, FP16, 16, 2, 2,  4, 1, cdna3=True),
    Mfma(32, 32,  4, FP16, 64, 2, 2, 32, 2, cdna3=True),
    Mfma(32, 32,  8, FP16, 32, 2, 2, 16, 1, cdna3=True),
    # BF16
    Mfma(16, 16,  4, BF16, 32, 2, 2, 16, 4, cdna3=True),
    Mfma(16, 16, 16, BF16, 16, 2, 2,  4, 1, cdna3=True),
    Mfma(32, 32,  4, BF16, 64, 2, 2, 32, 2, cdna3=True),
    Mfma(32, 32,  8, BF16, 32, 2, 2, 16, 1, cdna3=True),
    # INT8
    Mfma(16, 16, 32, INT8, 16, 2, 2,  4, 1, cdna3=True),
    Mfma(32, 32, 16, INT8, 32, 2, 2, 16, 1, cdna3=True),
    Mfma(16, 16,  4, INT8, 32, 1, 1, 16, 4, cdna3=True),
    Mfma(32, 32,  4, INT8, 64, 1, 1, 32, 2, cdna3=True),
    # XF32
    Mfma(16, 16, 8,  XF32, 16, 2, 2,  4, 1, cdna3=True),
    Mfma(32, 32, 4,  XF32, 32, 2, 2, 16, 1, cdna3=True),
    # FP8 / BF8 families
    Mfma(16, 16, 32, [FP8, FP8], 16, 2, 2,  4, 1, cdna3=True),
    Mfma(16, 16, 32, [FP8, BF8], 16, 2, 2,  4, 1, cdna3=True),
    Mfma(16, 16, 32, [BF8, FP8], 16, 2, 2,  4, 1, cdna3=True),
    Mfma(16, 16, 32, [BF8, BF8], 16, 2, 2,  4, 1, cdna3=True),
    Mfma(32, 32, 16, [FP8, FP8], 32, 2, 2, 16, 1, cdna3=True),
    Mfma(32, 32, 16, [FP8, BF8], 32, 2, 2, 16, 1, cdna3=True),
    Mfma(32, 32, 16, [BF8, FP8], 32, 2, 2, 16, 1, cdna3=True),
    Mfma(32, 32, 16, [BF8, BF8], 32, 2, 2, 16, 1, cdna3=True),
]

# CDNA4 (gfx950 / MI350X / MI355X) instructions.
#
# The CDNA3 opcodes keep their cycle counts, except FP64 16x16x4 (2x the
# cycles) and XF32 (removed). New in CDNA4: the double-K FP16 / BF16 / INT8
# ops (twice the K of their CDNA3 counterparts in the same number of cycles)
# and the f8f6f4 ops for FP8 / FP6 / FP4 operands, plain or block-scaled
# (MXFP).
#
# FP64 4x4x4_4b: the opcode table of the CDNA4 ISA guide lists 32 cycles,
# but its required-waits entries are the CDNA3 ones; the CDNA3 value (16)
# is used.
#
# `cycle` is the architectural pipeline latency used only for the
# implied-sclk / pipe_eff diagnostic; measured TFLOPS is cycle-independent
# (it is FLOPs_executed / wall_time).
CATALOG_GFX950 = [
    # FP64
    Mfma(16, 16, 4,  FP64, 64, 2, 2,  8, 1, cdna3=True),
    Mfma( 4,  4, 4,  FP64, 16, 2, 2,  2, 4, cdna3=True),
    # FP32
    Mfma(16, 16, 1,  FP32, 32, 1, 1, 16, 4, cdna3=True),
    Mfma(16, 16, 4,  FP32, 32, 1, 1,  4, 1, cdna3=True),
    Mfma(32, 32, 1,  FP32, 64, 1, 1, 32, 2, cdna3=True),
    Mfma(32, 32, 2,  FP32, 64, 1, 1, 16, 1, cdna3=True),
    # FP16 (last two: CDNA4 double-K)
    Mfma(16, 16,  4, FP16, 32, 2, 2, 16, 4, cdna3=True),
    Mfma(16, 16, 16, FP16, 16, 2, 2,  4, 1, cdna3=True),
    Mfma(32, 32,  4, FP16, 64, 2, 2, 32, 2, cdna3=True),
    Mfma(32, 32,  8, FP16, 32, 2, 2, 16, 1, cdna3=True),
    Mfma(16, 16, 32, FP16, 16, 4, 4,  4, 1, cdna3=True),
    Mfma(32, 32, 16, FP16, 32, 4, 4, 16, 1, cdna3=True),
    # BF16 (last two: CDNA4 double-K)
    Mfma(16, 16,  4, BF16, 32, 2, 2, 16, 4, cdna3=True),
    Mfma(16, 16, 16, BF16, 16, 2, 2,  4, 1, cdna3=True),
    Mfma(32, 32,  4, BF16, 64, 2, 2, 32, 2, cdna3=True),
    Mfma(32, 32,  8, BF16, 32, 2, 2, 16, 1, cdna3=True),
    Mfma(16, 16, 32, BF16, 16, 4, 4,  4, 1, cdna3=True),
    Mfma(32, 32, 16, BF16, 32, 4, 4, 16, 1, cdna3=True),
    # INT8 (last two: CDNA4 double-K)
    Mfma(16, 16, 32, INT8, 16, 2, 2,  4, 1, cdna3=True),
    Mfma(32, 32, 16, INT8, 32, 2, 2, 16, 1, cdna3=True),
    Mfma(16, 16,  4, INT8, 32, 1, 1, 16, 4, cdna3=True),
    Mfma(32, 32,  4, INT8, 64, 1, 1, 32, 2, cdna3=True),
    Mfma(16, 16, 64, INT8, 16, 4, 4,  4, 1, cdna3=True),
    Mfma(32, 32, 32, INT8, 32, 4, 4, 16, 1, cdna3=True),
    # FP8 / BF8 families (CDNA3 opcodes; half the f8f6f4 fp8 rate)
    Mfma(16, 16, 32, [FP8, FP8], 16, 2, 2,  4, 1, cdna3=True),
    Mfma(16, 16, 32, [FP8, BF8], 16, 2, 2,  4, 1, cdna3=True),
    Mfma(16, 16, 32, [BF8, FP8], 16, 2, 2,  4, 1, cdna3=True),
    Mfma(16, 16, 32, [BF8, BF8], 16, 2, 2,  4, 1, cdna3=True),
    Mfma(32, 32, 16, [FP8, FP8], 32, 2, 2, 16, 1, cdna3=True),
    Mfma(32, 32, 16, [FP8, BF8], 32, 2, 2, 16, 1, cdna3=True),
    Mfma(32, 32, 16, [BF8, FP8], 32, 2, 2, 16, 1, cdna3=True),
    Mfma(32, 32, 16, [BF8, BF8], 32, 2, 2, 16, 1, cdna3=True),
    # f8f6f4 — cbsz (SrcA) / blgp (SrcB): 0 = fp8, 2 = fp6, 4 = fp4.
    # 16 cycles (16x16x128) / 32 cycles (32x32x64); 2x if either is fp8.
    Mfma(16, 16, 128, FP8, 32, 0, 0,  4, 1, f8f6f4=True, cbsz=0, blgp=0),
    Mfma(16, 16, 128, FP8, 16, 0, 0,  4, 1, f8f6f4=True, cbsz=2, blgp=2),
    Mfma(16, 16, 128, FP8, 16, 0, 0,  4, 1, f8f6f4=True, cbsz=4, blgp=4),
    Mfma(32, 32,  64, FP8, 64, 0, 0, 16, 1, f8f6f4=True, cbsz=0, blgp=0),
    Mfma(32, 32,  64, FP8, 32, 0, 0, 16, 1, f8f6f4=True, cbsz=2, blgp=2),
    Mfma(32, 32,  64, FP8, 32, 0, 0, 16, 1, f8f6f4=True, cbsz=4, blgp=4),
    # Block-scaled f8f6f4 — the MXFP8 / MXFP6 / MXFP4 matrix path
    # (fp8 x fp4 = mixed formats: fp8 activations x fp4 weights).
    Mfma(16, 16, 128, FP8, 32, 0, 0,  4, 1, scaled=True, cbsz=0, blgp=0),
    Mfma(16, 16, 128, FP8, 32, 0, 0,  4, 1, scaled=True, cbsz=0, blgp=4),
    Mfma(16, 16, 128, FP8, 16, 0, 0,  4, 1, scaled=True, cbsz=2, blgp=2),
    Mfma(16, 16, 128, FP8, 16, 0, 0,  4, 1, scaled=True, cbsz=4, blgp=4),
    Mfma(32, 32,  64, FP8, 64, 0, 0, 16, 1, scaled=True, cbsz=0, blgp=0),
    Mfma(32, 32,  64, FP8, 32, 0, 0, 16, 1, scaled=True, cbsz=2, blgp=2),
    Mfma(32, 32,  64, FP8, 32, 0, 0, 16, 1, scaled=True, cbsz=4, blgp=4),
]


def select_catalog(arch):
    if arch.startswith("gfx950"):
        return CATALOG_GFX950
    # gfx908 / gfx90a not included here — we are MI300 / MI350-class focused.
    # If you need MI210/MI100/MI250, extend CATALOG_GFX94X with the
    # appropriate MFMA instruction descriptors (the older catalogues lived
    # in this repo's git history before 2026-05-27).
    if arch.startswith("gfx94"):
        return CATALOG_GFX94X
    raise SystemExit(
        "Unsupported arch '{}'. This script targets gfx94x (MI300X / MI308X, "
        "CATALOG_GFX94X) and gfx950 (MI350 / MI355X, CATALOG_GFX950). To add "
        "gfx908 / gfx90a, extend with the appropriate MFMA descriptors.".format(arch))


# -------------------------------------------------------------------------
# sysfs sclk discovery (used by the C++ host)
# -------------------------------------------------------------------------
def find_card_n(device=0, hip_bdf=None):
    """Return the /sys/class/drm/cardN index for HIP device `device`.

    Strategy: enumerate cards that expose pp_dpm_sclk (= AMD GPUs in compute
    mode), in PCI BDF order; pick the one at PCI address `hip_bdf` (as
    reported by HIP for the device), else the device-th one.
    """
    cards = []
    for path in sorted(glob.glob("/sys/class/drm/card[0-9]*/device/pp_dpm_sclk")):
        m = re.search(r"card(\d+)/device/pp_dpm_sclk", path)
        if not m:
            continue
        # Read PCI BDF for sort key
        ue = path.rsplit("/", 1)[0] + "/uevent"
        bdf = ""
        try:
            with open(ue, "r") as f:
                for line in f:
                    if line.startswith("PCI_SLOT_NAME="):
                        bdf = line.strip().split("=", 1)[1]
                        break
        except IOError:
            pass
        cards.append((bdf, int(m.group(1))))
    cards.sort()
    for bdf, n in cards:
        if hip_bdf and bdf.lower() == hip_bdf.lower():
            return n
    if device < len(cards):
        return cards[device][1]
    return -1


# -------------------------------------------------------------------------
# C++ host template (single launcher; loads .co file via hipModuleLoad)
# -------------------------------------------------------------------------
CPP_TEMPLATE = r"""// auto-generated by mfma_peak.py
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <thread>
#include <atomic>
#include <vector>
#include <algorithm>
#include <chrono>
#include <hip/hip_runtime.h>

#define HIP_CALL(c) do { hipError_t e = c; if (e != hipSuccess) { \
    fprintf(stderr, "HIP %d: %s\n", (int)e, hipGetErrorString(e)); exit(1); } } while(0)

// Read current sclk in MHz. Tries hwmon (most reliable, Hz-precision) first,
// falls back to pp_dpm_sclk (DPM level marker). Returns MHz or -1.
//
// hwmon path (preferred):
//   /sys/class/drm/cardN/device/hwmon/hwmonM/freq1_input  = current sclk in Hz
//     (freq1_label says "sclk", freq2_label says "mclk")
//
// pp_dpm_sclk format varies by platform / SR-IOV:
//   Bare metal:    "N: <MHZ>Mhz [*]"   one line per DPM level, * = active
//   SR-IOV / virt: "S: <MHZ>Mhz *"     "S" line = continuous current MHz
//                  "0: 500Mhz"
//                  "1: 1850Mhz"
static char g_hwmon_path[256] = "";
static bool g_hwmon_resolved = false;

static void resolve_hwmon_path(int card_n) {
    if (g_hwmon_resolved) return;
    g_hwmon_resolved = true;
    // Find hwmonM directory, check freq1_label == "sclk"
    for (int m = 0; m < 16; m++) {
        char label_path[256];
        snprintf(label_path, sizeof(label_path),
                 "/sys/class/drm/card%d/device/hwmon/hwmon%d/freq1_label",
                 card_n, m);
        FILE* f = fopen(label_path, "r");
        if (!f) continue;
        char label[32] = {0};
        if (fgets(label, sizeof(label), f)) {
            // Strip trailing whitespace
            for (char* p = label; *p; p++) if (*p == '\n' || *p == '\r') { *p = 0; break; }
            if (strcmp(label, "sclk") == 0) {
                snprintf(g_hwmon_path, sizeof(g_hwmon_path),
                         "/sys/class/drm/card%d/device/hwmon/hwmon%d/freq1_input",
                         card_n, m);
            }
        }
        fclose(f);
        if (g_hwmon_path[0]) break;
    }
}

static int read_sclk_mhz(int card_n) {
    resolve_hwmon_path(card_n);
    if (g_hwmon_path[0]) {
        FILE* f = fopen(g_hwmon_path, "r");
        if (f) {
            long long hz = -1;
            if (fscanf(f, "%lld", &hz) == 1 && hz > 0) {
                fclose(f);
                return (int)(hz / 1000000LL);
            }
            fclose(f);
        }
    }
    // Fallback: pp_dpm_sclk
    char path[128];
    snprintf(path, sizeof(path), "/sys/class/drm/card%d/device/pp_dpm_sclk", card_n);
    FILE* f = fopen(path, "r");
    if (!f) return -1;
    int mhz = -1;
    char line[128];
    while (fgets(line, sizeof(line), f)) {
        if (strchr(line, '*')) {
            const char* p = line;
            while (*p && (*p == ' ' || *p == '\t')) p++;
            const char* colon = strchr(p, ':');
            if (colon) p = colon + 1;
            int m = 0;
            if (sscanf(p, " %dMhz", &m) == 1 || sscanf(p, " %dMHz", &m) == 1) {
                mhz = m;
            }
            break;
        }
    }
    fclose(f);
    return mhz;
}

// Highest sclk DPM level (MHz) from pp_dpm_sclk = the boost ceiling. Used as
// the pipe_eff denominator only when the live sclk sensor under-reports
// (hwmon freq1_input / the pp_dpm_sclk '*' marker missing or parked near
// idle), which would otherwise yield a nonsensical pipe_eff > 100%.
static int read_dpm_max_mhz(int card_n) {
    char path[128];
    snprintf(path, sizeof(path), "/sys/class/drm/card%d/device/pp_dpm_sclk", card_n);
    FILE* f = fopen(path, "r");
    if (!f) return -1;
    int mx = -1, m;
    char line[128];
    while (fgets(line, sizeof(line), f)) {
        const char* p = strchr(line, ':');
        p = p ? p + 1 : line;
        if (sscanf(p, " %dMhz", &m) == 1 || sscanf(p, " %dMHz", &m) == 1)
            if (m > mx) mx = m;
    }
    fclose(f);
    return mx;
}

static std::atomic<bool> g_poll_run{false};
static std::vector<int> g_sclk_samples;
static int g_card_n = -1;

static void poller_fn(int interval_us) {
    while (g_poll_run.load()) {
        int m = read_sclk_mhz(g_card_n);
        if (m > 0) g_sclk_samples.push_back(m);
        std::this_thread::sleep_for(std::chrono::microseconds(interval_us));
    }
}

static int percentile_int(std::vector<int>& v, double p) {
    if (v.empty()) return -1;
    std::sort(v.begin(), v.end());
    size_t idx = (size_t)(v.size() * p);
    if (idx >= v.size()) idx = v.size() - 1;
    return v[idx];
}
static int median_int(std::vector<int>& v) { return percentile_int(v, 0.5); }
// "Effective sclk" = p90 — filters out between-launch idle samples (sclk
// drops to ~90 MHz between short kernel launches; p90 captures the
// loaded value).
static int effective_int(std::vector<int>& v) { return percentile_int(v, 0.90); }

int main(int argc, char** argv) {
    // "--bdf": print the PCI address of HIP device 0 (the device the kernels
    // run on), so the caller can pick the matching /sys/class/drm/cardN.
    if (argc == 2 && strcmp(argv[1], "--bdf") == 0) {
        char bdf[32] = "";
        HIP_CALL(hipDeviceGetPCIBusId(bdf, sizeof(bdf), 0));
        printf("%s\n", bdf);
        return 0;
    }
    if (argc < 10) {
        fprintf(stderr, "usage: %s HSACO KERNEL TAG M N K BLOCKS CYCLES CARD_N "
                       "[--csv] [--trials N]\n", argv[0]);
        return 1;
    }
    const char* hsaco  = argv[1];
    const char* kfunc  = argv[2];
    const char* tag    = argv[3];
    int M       = atoi(argv[4]);
    int N       = atoi(argv[5]);
    int K       = atoi(argv[6]);
    int blocks  = atoi(argv[7]);
    int cycles  = atoi(argv[8]);
    g_card_n    = atoi(argv[9]);

    int trials = 3;
    bool csv = false;
    for (int i = 10; i < argc; i++) {
        if (strcmp(argv[i], "--csv") == 0) csv = true;
        else if (strcmp(argv[i], "--trials") == 0 && i + 1 < argc) {
            trials = atoi(argv[++i]);
        }
    }

    HIP_CALL(hipSetDevice(0));
    hipDeviceProp_t prop;
    HIP_CALL(hipGetDeviceProperties(&prop, 0));
    int num_cu = prop.multiProcessorCount;
    char archname[64];
    snprintf(archname, sizeof(archname), "%s", prop.gcnArchName);
    for (char* p = archname; *p; ++p) if (*p == ':') { *p = 0; break; }  // strip :sramecc+:xnack-

    hipModule_t mod;
    hipFunction_t kf;
    HIP_CALL(hipModuleLoad(&mod, hsaco));
    HIP_CALL(hipModuleGetFunction(&kf, mod, kfunc));

    // Pick a kernel iteration count: each kernel runs 32 * inst_iter MFMAs
    // of `cycles` cycles each per wave. Assume 1.4 GHz sustained sclk for
    // sizing.
    unsigned int inst_iter;
    if (strncmp(archname, "gfx950", 6) == 0) {
        // ~30 ms per launch for every op (gives sclk time to ramp and
        // stay at boost, and the sclk telemetry time to follow).
        inst_iter = (unsigned int)
            (30ULL * 1400ULL * 1000ULL / (32ULL * (cycles > 0 ? cycles : 1)));
    } else {
        // gfx94x: the original sizing, kept so that results stay
        // comparable with earlier runs. The launch length scales with
        // cycles^2 / (blocks * M * N * K): ~30 ms when the two are equal,
        // shorter for high-K ops.
        unsigned long long fmas_per_iter =
            (unsigned long long)blocks * M * N * K * 32;
        if (fmas_per_iter == 0) fmas_per_iter = 1;
        inst_iter = (unsigned int)
            ((30ULL * 1000000ULL * 1400ULL * (unsigned long long)cycles)
             / fmas_per_iter / 1000ULL);
    }
    if (inst_iter < 1) inst_iter = 1;
    if (inst_iter > 1000000) inst_iter = 1000000;

    struct {
        float rand_seed;
        unsigned int inst_iter;
        int s_nop;
    } args;
    args.rand_seed = 0.5f;
    args.inst_iter = inst_iter;
    args.s_nop = 0;
    size_t arg_size = sizeof(args);
    void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args,
                      HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_size,
                      HIP_LAUNCH_PARAM_END};

    int bdx = 256;
    int gdx = num_cu;

    // Warmup
    for (int i = 0; i < 5; i++)
        HIP_CALL(hipModuleLaunchKernel(kf, gdx, 1, 1, bdx, 1, 1, 0, 0, NULL, config));
    HIP_CALL(hipDeviceSynchronize());

    int sclk_pre = read_sclk_mhz(g_card_n);

    std::vector<double> tflops_per_trial;
    std::vector<int> sclk_eff_per_trial;   // p90 (effective during compute)
    std::vector<int> sclk_max_per_trial;   // peak observed

    for (int t = 0; t < trials; t++) {
        hipEvent_t e0, e1;
        hipEventCreate(&e0); hipEventCreate(&e1);

        const int LOOPS = 30;

        g_sclk_samples.clear();
        g_poll_run.store(true);
        std::thread poller(poller_fn, 2000);  // 2 ms (fast sampling)

        HIP_CALL(hipDeviceSynchronize());
        hipEventRecord(e0, 0);
        for (int i = 0; i < LOOPS; i++)
            HIP_CALL(hipModuleLaunchKernel(kf, gdx, 1, 1, bdx, 1, 1, 0, 0, NULL, config));
        hipEventRecord(e1, 0);
        hipEventSynchronize(e1);

        g_poll_run.store(false);
        poller.join();

        float ms;
        hipEventElapsedTime(&ms, e0, e1);
        hipEventDestroy(e0); hipEventDestroy(e1);

        double time_per = (double)ms / LOOPS;  // ms
        double fmas_total = (double)2.0 * M * N * K * blocks * 4.0 * num_cu *
                            (32.0 * inst_iter);
        double tflops = fmas_total / (time_per * 1e-3) / 1e12;

        int sclk_eff = effective_int(g_sclk_samples);
        int sclk_mx  = g_sclk_samples.empty() ? -1 :
                       *std::max_element(g_sclk_samples.begin(), g_sclk_samples.end());
        tflops_per_trial.push_back(tflops);
        sclk_eff_per_trial.push_back(sclk_eff);
        sclk_max_per_trial.push_back(sclk_mx);
    }

    int sclk_post = read_sclk_mhz(g_card_n);
    int sclk_eff  = median_int(sclk_eff_per_trial);   // median of per-trial p90
    int sclk_mx   = sclk_max_per_trial.empty() ? -1 :
                    *std::max_element(sclk_max_per_trial.begin(), sclk_max_per_trial.end());

    std::sort(tflops_per_trial.begin(), tflops_per_trial.end());
    double tflops_min = tflops_per_trial.front();
    double tflops_max = tflops_per_trial.back();
    double tflops_med = tflops_per_trial[tflops_per_trial.size() / 2];

    int sclk_spread = (sclk_eff_per_trial.empty()) ? 0 :
        (*std::max_element(sclk_eff_per_trial.begin(), sclk_eff_per_trial.end())
         - *std::min_element(sclk_eff_per_trial.begin(), sclk_eff_per_trial.end()));

    // "Implied sclk" = the sclk required to deliver tflops_med assuming 100 %
    // MFMA pipeline efficiency. Compare against measured peak/p90 to see how
    // close the pipeline ran to ideal.
    //
    //   tflops = 2 * M*N*K * blocks * 4 * num_cu * sclk_GHz / cycles
    //   =>  sclk_MHz = tflops * cycles * 1000 /
    //                  (2 * M*N*K * blocks * 4 * num_cu / 1000)
    double fmas_per_cycle_per_cu = 2.0 * M * N * K * (double)blocks * 4.0;
    double implied_sclk_mhz = 0.0;
    if (fmas_per_cycle_per_cu > 0) {
        implied_sclk_mhz = tflops_med * (double)cycles * 1.0e6
                         / (fmas_per_cycle_per_cu * num_cu);
    }
    // pipe_eff denominator = peak sclk seen by the live sensor. Only when the
    // sensor under-reports (no or parked sclk telemetry: the implied sclk is
    // more than 5 % above its peak), fall back to the DPM max so pipe_eff
    // stays physically meaningful (it then reads as "fraction of max boost
    // clock the matrix pipe effectively held"); '*' flags the fallback.
    bool sclk_sensor_ok = (sclk_mx > 0 && implied_sclk_mhz <= (double)sclk_mx * 1.05);
    int sclk_peak = sclk_mx;
    if (!sclk_sensor_ok) {
        int sclk_dpm_max = read_dpm_max_mhz(g_card_n);
        if (sclk_dpm_max > sclk_peak) sclk_peak = sclk_dpm_max;
    }
    double pipeline_eff = (sclk_peak > 0) ? implied_sclk_mhz / (double)sclk_peak : 0.0;
    double gflop_per_call = 2.0 * M * N * K * blocks * 4.0 * num_cu *
                            (32.0 * inst_iter) / 1e9;

    if (csv) {
        printf("%s,%d,%s,%s,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.1f,%.4f,%.3f\n",
               archname, num_cu, tag, "_", sclk_pre, sclk_eff, sclk_peak,
               sclk_post, sclk_spread, trials,
               tflops_med, tflops_min, tflops_max,
               implied_sclk_mhz, pipeline_eff, gflop_per_call);
    } else {
        printf("%2d  %-36s  %6.1f  implied=%5.0fMHz  peak=%4d%s  p90=%4d  "
               "pipe_eff=%5.1f%%  (var %5.1f-%5.1f)\n",
               num_cu, tag, tflops_med, implied_sclk_mhz, sclk_peak,
               sclk_sensor_ok ? "" : "*", sclk_eff,
               pipeline_eff * 100, tflops_min, tflops_max);
    }
    return 0;
}
"""

# -------------------------------------------------------------------------
# ASM template (same scheme as MFMA_bench.py, with the v_fmac comma bug fixed
# and the v_iter advance corrected to srcA + srcB)
# -------------------------------------------------------------------------
ASM_TEMPLATE = r"""// auto-generated by mfma_peak.py
.text
.global kernel_func
.p2align 8
.type kernel_func,@function

.set v_end,     128
.set s_rand,    12
.set s_iter,    13
.set s_nop_cnt, 14
.set s_tmp,     15
.set s_scale,   27
.set a_end,     128

kernel_func:
    s_load_dword  s[s_rand],    s[0:1], 0
    s_load_dword  s[s_iter],    s[0:1], 4
    s_load_dword  s[s_nop_cnt], s[0:1], 8
    s_waitcnt     lgkmcnt(0)
    .cnt = 0
    .rept 128
        s_sub_u32 s[s_tmp], s[s_rand], .cnt
        v_mov_b32 v[.cnt], s[s_tmp]
        .cnt = .cnt + 1
    .endr
{scale_init}
    .a_itr = 0
    .v_itr = 0
{exp_init}
L_kernel_start:
    s_sub_u32 s[s_iter], s[s_iter], 1
    .rept 32
        {bench_inst}
        .a_itr = .a_itr + {a_iter}
        .if .a_itr > a_end
            .a_itr = 0
        .endif
        .v_itr = .v_itr + {v_iter}
        .if .v_itr > v_end
            .v_itr = 0
        .endif
{exp_advance}
    .endr
    s_cmp_gt_u32 s[s_iter], 0
    s_cbranch_scc1 L_kernel_start
    s_endpgm

.rodata
.p2align 6
.amdhsa_kernel kernel_func
    .amdhsa_group_segment_fixed_size 65536
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 256
    .amdhsa_next_free_sgpr 32
    .amdhsa_accum_offset 128
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version: [ 1, 0 ]
amdhsa.kernels:
  - .name: kernel_func
    .symbol: kernel_func.kd
    .sgpr_count: 32
    .vgpr_count: 256
    .kernarg_segment_align: 4
    .kernarg_segment_size: 12
    .group_segment_fixed_size: 65536
    .private_segment_fixed_size: 0
    .wavefront_size: 64
    .reqd_workgroup_size : [256, 1, 1]
    .max_flat_workgroup_size: 256
    .args:
    - {{ .name: rand_seed,   .size: 4, .offset:   0, .value_kind: by_value, .value_type: f32}}
    - {{ .name: inst_blocks, .size: 4, .offset:   4, .value_kind: by_value, .value_type: i32}}
    - {{ .name: s_nop,       .size: 4, .offset:   8, .value_kind: by_value, .value_type: i32}}
...
.end_amdgpu_metadata
"""


def render_asm(inst, with_exp):
    """Generate the .s source for one instruction. with_exp folds in the
    softmax fast-path triplet from MEXP_bench_2."""
    a_iter = inst.a_c
    v_iter = inst.v_a + inst.v_b   # bug-fix vs MFMA_bench.py

    bench_inst_line = inst.render(
        ".a_itr+0 :.a_itr+{}".format(a_iter - 1),
        ".v_itr+0 :.v_itr+{}".format(inst.v_a - 1),
        ".v_itr+{}:.v_itr+{}".format(inst.v_a, inst.v_a + inst.v_b - 1),
        ".a_itr+0 :.a_itr+{}".format(a_iter - 1),
    )

    scale_init = ""
    exp_init = ""
    exp_advance = ""

    if with_exp:
        scale_init = "    s_mov_b32 s[s_scale], 0.883883"
        exp_init = "    .v_exp_itr = v_end / 2"
        # Comma fix vs MEXP_bench_2.py + use plain s_scale operand
        bench_inst_line += "\n        v_fmac_f32 v[.v_exp_itr], s[s_scale], v[.v_exp_itr + 1]"
        bench_inst_line += "\n        v_exp_f32  v[.v_exp_itr], v[.v_exp_itr]"
        bench_inst_line += "\n        v_cvt_f16_f32 v[.v_exp_itr], v[.v_exp_itr]"
        exp_advance = """        .v_exp_itr = .v_exp_itr + {}
        .if .v_exp_itr > v_end
            .v_exp_itr = 0
        .endif""".format(v_iter)

    return ASM_TEMPLATE.format(
        scale_init=scale_init,
        exp_init=exp_init,
        bench_inst=bench_inst_line,
        a_iter=a_iter,
        v_iter=v_iter,
        exp_advance=exp_advance,
    )


# -------------------------------------------------------------------------
# f8f6f4 MFMA (gfx950 v_mfma[_scale]_f32_*_f8f6f4) code generator
#
# Layout differs from the generic path: SrcA/SrcB/SrcC/D are all VGPR, there
# are cbsz/blgp modifiers and, for the scaled op, two extra scale-VGPR
# operands.  Dependency-free loop = fixed read-only SrcA (v0..), SrcB
# (v8..), scales (v16,v17) and SrcC (v24..); only the write destination D
# rotates over a pool of independent accumulators (4 VGPRs each for 16x16,
# 16 for 32x32), so no MFMA ever reads another MFMA's result (0 NOPs,
# pipeline stays full).
# Placeholders use @NAME@ to avoid clashing with the metadata's literal
# braces.
# -------------------------------------------------------------------------
_SCALE_A_VGPR = 16
_SCALE_B_VGPR = 17
_SRC_C_VGPR = 24            # read-only accumulator source, v[24:27] / v[24:39]

F8F6F4_ASM_TEMPLATE = r"""// auto-generated by mfma_peak.py (f8f6f4)
.text
.global kernel_func
.p2align 8
.type kernel_func,@function

.set s_rand,    12
.set s_iter,    13
.set s_nop_cnt, 14
.set s_tmp,     15

kernel_func:
    s_load_dword  s[s_rand],    s[0:1], 0
    s_load_dword  s[s_iter],    s[0:1], 4
    s_load_dword  s[s_nop_cnt], s[0:1], 8
    s_waitcnt     lgkmcnt(0)
    .cnt = 0
    .rept 128
        s_sub_u32 s[s_tmp], s[s_rand], .cnt
        v_mov_b32 v[.cnt], s[s_tmp]
        .cnt = .cnt + 1
    .endr
    .d_itr = @POOLSTART@
L_kernel_start:
    s_sub_u32 s[s_iter], s[s_iter], 1
    .rept 32
        @BENCH@
        .d_itr = .d_itr + @ACC@
        .if .d_itr > @POOLLAST@
            .d_itr = @POOLSTART@
        .endif
    .endr
    s_cmp_gt_u32 s[s_iter], 0
    s_cbranch_scc1 L_kernel_start
    s_endpgm

.rodata
.p2align 6
.amdhsa_kernel kernel_func
    .amdhsa_group_segment_fixed_size 65536
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 256
    .amdhsa_next_free_sgpr 32
    .amdhsa_accum_offset 128
    .amdhsa_ieee_mode 0
    .amdhsa_dx10_clamp 0
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version: [ 1, 0 ]
amdhsa.kernels:
  - .name: kernel_func
    .symbol: kernel_func.kd
    .sgpr_count: 32
    .vgpr_count: 256
    .kernarg_segment_align: 4
    .kernarg_segment_size: 12
    .group_segment_fixed_size: 65536
    .private_segment_fixed_size: 0
    .wavefront_size: 64
    .reqd_workgroup_size : [256, 1, 1]
    .max_flat_workgroup_size: 256
    .args:
    - { .name: rand_seed,   .size: 4, .offset:   0, .value_kind: by_value, .value_type: f32}
    - { .name: inst_blocks, .size: 4, .offset:   4, .value_kind: by_value, .value_type: i32}
    - { .name: s_nop,       .size: 4, .offset:   8, .value_kind: by_value, .value_type: i32}
...
.end_amdgpu_metadata
"""


def render_f8f6f4_asm(inst):
    """Generate the .s source for a (scaled) f8f6f4 instruction."""
    a_hi = inst.v_a - 1                 # SrcA = v[0:v_a-1]
    b_lo, b_hi = 8, 8 + inst.v_b - 1    # SrcB = v[8:8+v_b-1]
    acc = inst.a_c                      # VGPRs per accumulator (SrcC, D)
    c_hi = _SRC_C_VGPR + acc - 1
    # rotating destinations: 8-aligned groups after SrcC, up to v127
    # (16x16: v[32:127] -> 24 groups; 32x32: v[40:119] -> 5 groups)
    pool_start = (c_hi + 8) // 8 * 8
    pool_last = pool_start + ((128 - pool_start) // acc - 1) * acc
    scales = ", v{}, v{}".format(_SCALE_A_VGPR, _SCALE_B_VGPR) \
        if inst.scaled else ""
    bench = ("{mn} v[.d_itr:.d_itr+{d}], v[0:{a_hi}], v[{b_lo}:{b_hi}], "
             "v[{c}:{c_hi}]{scales} cbsz:{cbsz} blgp:{blgp}").format(
        mn=inst.asm_mnemonic(), d=acc - 1, a_hi=a_hi, b_lo=b_lo, b_hi=b_hi,
        c=_SRC_C_VGPR, c_hi=c_hi, scales=scales,
        cbsz=inst.cbsz, blgp=inst.blgp)
    return (F8F6F4_ASM_TEMPLATE
            .replace("@BENCH@", bench)
            .replace("@ACC@", str(acc))
            .replace("@POOLSTART@", str(pool_start))
            .replace("@POOLLAST@", str(pool_last)))


# -------------------------------------------------------------------------
# Detect architecture
# -------------------------------------------------------------------------
def detect_arch():
    for tool in ("/opt/rocm/bin/rocm_agent_enumerator", "rocm_agent_enumerator"):
        try:
            out = subprocess.check_output([tool], stderr=subprocess.STDOUT).decode()
            for line in out.splitlines():
                line = line.strip()
                if line.startswith("gfx") and line != "gfx000":
                    return line
        except Exception:
            pass
    # Fallback: rocminfo
    try:
        out = subprocess.check_output(["rocminfo"], stderr=subprocess.STDOUT).decode()
        m = re.search(r"Name:\s+(gfx[0-9a-z]+)", out)
        if m:
            return m.group(1)
    except Exception:
        pass
    return "gfx942"  # final fallback


# -------------------------------------------------------------------------
# Build & run
# -------------------------------------------------------------------------
def have(path):
    return os.path.exists(path)


def hipcc_path():
    for p in ("/opt/rocm/bin/hipcc", "hipcc"):
        if have(p) or shutil.which(p):
            return p
    raise SystemExit("hipcc not found in /opt/rocm/bin or PATH")


def clang_path():
    for p in ("/opt/rocm/llvm/bin/clang++", "clang++"):
        if have(p) or shutil.which(p):
            return p
    raise SystemExit("clang++ not found in /opt/rocm/llvm/bin or PATH")


def compile_asm(arch, src, target):
    cmd = [clang_path(), "-x", "assembler", "-target", "amdgcn--amdhsa",
           "-mcpu={}".format(arch), src, "-o", target]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError("asm compile failed:\n{}\nstderr:\n{}".format(
            " ".join(cmd), p.stderr.decode()))


def compile_host(src, target):
    cmd = [hipcc_path(), "-O2", "-std=c++17", "-pthread", src, "-o", target]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError("host compile failed:\n{}\nstderr:\n{}".format(
            " ".join(cmd), p.stderr.decode()))


def query_hip_bdf(launcher):
    """PCI address of HIP device 0 (the GPU the kernels run on), or None."""
    p = subprocess.run([launcher, "--bdf"], capture_output=True)
    return p.stdout.decode().strip() if p.returncode == 0 else None


def run_one(launcher, hsaco, tag, inst, card_n, trials, csv):
    cmd = [launcher, hsaco, "kernel_func", tag,
           str(inst.m), str(inst.n), str(inst.k),
           str(inst.blocks), str(inst.cycle), str(card_n),
           "--trials", str(trials)]
    if csv:
        cmd.append("--csv")
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        sys.stderr.write("[run failed] {}: {}\n".format(tag, p.stderr.decode().strip()))
        return None
    return p.stdout.decode().strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", help="Override auto-detected gfxXXX (e.g. gfx942)")
    ap.add_argument("--with-exp", action="store_true",
                    help="Also run softmax fast-path mode (MFMA + fmac + exp + cvt)")
    ap.add_argument("--dtype", default="all",
                    help="Filter by primary dtype: bf16,fp16,int8,fp8,fp32,fp64,xf32,"
                         "fp6,fp4,all")
    ap.add_argument("--instructions", default=None,
                    help="Substring filter on instruction name (e.g. 16x16x16_bf16)")
    ap.add_argument("--csv", action="store_true", help="CSV output to stdout")
    ap.add_argument("--trials", type=int, default=3, help="Trials per instruction")
    ap.add_argument("--card", type=int, default=-1,
                    help="Override /sys/class/drm/cardN index (auto-detected by default)")
    ap.add_argument("--workdir", default="build/mfma_peak",
                    help="Build/working directory")
    args = ap.parse_args()

    arch = args.arch or detect_arch()
    catalog = select_catalog(arch)

    dtype_filter = set(s.strip() for s in args.dtype.split(",")) \
        if args.dtype != "all" else None

    selected = []
    for inst in catalog:
        if dtype_filter and inst.filter_tag() not in dtype_filter:
            continue
        if args.instructions and args.instructions not in inst.name():
            continue
        selected.append(inst)

    if not selected:
        sys.exit("No instructions match filter (dtype={}, instructions={})".format(
            args.dtype, args.instructions))

    os.makedirs(args.workdir, exist_ok=True)
    cpp_path = os.path.join(args.workdir, "launcher.cpp")
    launcher = os.path.join(args.workdir, "launcher.exe")

    with open(cpp_path, "w") as f:
        f.write(CPP_TEMPLATE)
    compile_host(cpp_path, launcher)

    card_n = args.card if args.card >= 0 else \
        find_card_n(0, query_hip_bdf(launcher))
    if card_n < 0:
        sys.stderr.write("WARN: could not auto-detect /sys/class/drm/cardN; "
                         "set --card N manually. Continuing with N=1.\n")
        card_n = 1

    if not args.csv:
        print("# arch={} card=/sys/class/drm/card{}  trials={}".format(
            arch, card_n, args.trials), file=sys.stderr)
        print("# implied = sclk required for measured TFLOPS at 100% pipeline")
        print("# peak    = max sclk observed during compute (hwmon freq1_input);"
              " '*' = sensor under-reports, DPM max used instead")
        print("# pipe_eff = implied / peak (close to 100% means pipeline saturated)")
        print("CU  instruction                            TFLOPS  ...")
    else:
        print("arch,cu,instruction,reserved,sclk_pre,sclk_p90,sclk_peak,sclk_post,"
              "sclk_spread,trials,tflops_med,tflops_min,tflops_max,"
              "implied_sclk_mhz,pipe_eff,gflop_per_call")

    modes = [("mfma", False)]
    if args.with_exp:
        modes.append(("exp", True))

    for inst in selected:
        for mode_name, with_exp in modes:
            if with_exp and inst.f8f6f4:
                continue   # softmax overlay not defined for the f8f6f4 path
            tag_name = inst.name() + ("_e" if with_exp else "")
            s_path = os.path.join(args.workdir, "kernel_{}.s".format(tag_name))
            co_path = os.path.join(args.workdir, "kernel_{}.co".format(tag_name))
            with open(s_path, "w") as f:
                f.write(render_f8f6f4_asm(inst) if inst.f8f6f4
                        else render_asm(inst, with_exp))
            try:
                compile_asm(arch, s_path, co_path)
            except RuntimeError as e:
                sys.stderr.write("[asm fail] {}: {}\n".format(tag_name, str(e)[:200]))
                continue
            line = run_one(launcher, co_path, tag_name, inst, card_n,
                           args.trials, args.csv)
            if line:
                print(line)
                sys.stdout.flush()


if __name__ == "__main__":
    main()
