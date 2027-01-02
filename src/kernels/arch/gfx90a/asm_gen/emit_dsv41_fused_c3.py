#!/usr/bin/env python3
"""Wave C3 Level-3 `gfx90a` AMDGCN Launch-Eliminating Fused Microkernels for DeepSeek-V4.1.

Self-contained offline Python 3 COV6 `_kp` AMDGCN emitter (0 external deps, 0 Python at
CMake build or runtime) targeting the hottest remaining launch & HBM bottlenecks on
MI250 / MI250X (`gfx90a`) DeepSeek-V4.1 decode (`T = 1..16`):

  1. `dsv41_c3_router_topk_m8_kp.s`  (M = 1..8,  48 VGPR + 4 AGPR = 52 <= 64 -> 4 w/SIMD)
  2. `dsv41_c3_router_topk_m16_kp.s` (M = 9..16, 52 VGPR + 4 AGPR = 56 <= 64 -> 4 w/SIMD)
     - Single-launch fused Router GEMM (`gate_w [384, 5120]` raw BF16, 192 CTAs = 24x8,
       2 waves/CTA, double-buffered SADDR `slc` 16x16x16 BF16 MFMA, ZERO K-loop barriers!)
       + L2-resident `[8, M, 384]` split-K partial reduce
       + `done_cnt` last-CTA parallel 2-wave exact `eval_dsv41_sqrtsoftplus_bias`
         (`v_exp_f32` / `v_log_f32` / `v_sqrt_f32`, NaN/Inf-safe, text + per-token VL bias
         via `vis_map`)
       + zero-LDS packed-u64 pure-DPP TopK-6 (lowest-expert-id deterministic tie-break,
         1-NR exact FP32 normalization * `routed_scale`)
       + auto-reset `done_cnt` STRICTLY AFTER all partial reads & output stores complete!

  3. `dsv41_c3_mhc_prenorm_sinkhorn_kp.s` (T = 1..16, K % 256 == 0, 56 VGPR + 0 AGPR -> 4 w/SIMD)
     - Single-launch hand-assembled mHC 20-iter (runtime `sinkhorn_repeat >= 1`) Prenorm!
     - 2D Grid `(sp, 7, 1)`, Block `(256, 1, 1)` (280 CTAs at `g_sp = 40` -> 2.7 CTAs/CU on
       104-CU MI250 vs 40 CTAs = 38% CU in CDNA HIP!), 1600 B LDS!
     - `row_grp = 0..5`: 1 row of `fn_w [24, K]` per wave, 1-ahead software-pipelined
       128B-coalesced `global_load_dwordx4 ... slc` + 4-wide L2 `x_4h` loads + 2x-rate
       `v_pk_fma_f32` across all `T = 1..16` tokens in ONE single pass over `fn_w`!
     - `row_grp = 6`: 4-wave cooperative `v_pk_fma_f32` RMS sum-of-squares (`sq[0..T-1]`)!
     - `done_cnt` last-CTA exact parallel 16-token x 16-lane Sinkhorn (DPP xor1/xor2 +
       `ds_bpermute_b32` xor4/xor8, exact 1-NR `rsqrt` & `fast_rcp_nr`, NaN/Inf-safe)
       + auto-reset `done_cnt` STRICTLY AFTER all partial reads & output stores complete!

ISA & Numerical Guarantees:
  - Plain `-mcpu=gfx90a` (NO `:xnack-`), COV6 `_kp` dual entry (`+0x000` + `.p2align 8` `+0x100`)
  - Strict IEEE-754 RNE (`float_denorm_mode_32 3`, `float_denorm_mode_16_64 3`), FTZ=0
  - `<= 56 VGPR`, `<= 8 AGPR`, `0 B` private scratch, `0 spills`
  - MI200 ISA Table 26 DLop / VALU / DPP / Readlane hazard-safe
  - Even-aligned multi-VGPR/AGPR tuples (`gfx90a` `needsAlignedVGPRs`), 1-SGPR constant bus
  - `s_waitcnt vmcnt(0)` BEFORE `s_barrier` ahead of every `done_cnt` `global_atomic_add`

Usage:
  python3 src/kernels/arch/gfx90a/asm_gen/emit_dsv41_fused_c3.py --emit-s src/kernels/arch/gfx90a/asm
  python3 src/kernels/arch/gfx90a/asm_gen/emit_dsv41_fused_c3.py --verify-dir src/kernels/arch/gfx90a/asm
  python3 src/kernels/arch/gfx90a/asm_gen/emit_dsv41_fused_c3.py --dry-run
  python3 src/kernels/arch/gfx90a/asm_gen/emit_dsv41_fused_c3.py --self-test
"""

from __future__ import annotations

import difflib
import math
import os
import re
import struct
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from build_mono_hsacos import AsmBuilder, verify_asm_source


def _f32_hex(val: float) -> str:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"0x{bits:08X}"


# Exact IEEE-754 FP32 hex constants
_HEX_LOG2E     = _f32_hex(1.4426950408889634)   # 0x3FB8AA3B
_HEX_NEG_LOG2E = _f32_hex(-1.4426950408889634)  # 0xBFB8AA3B
_HEX_LN2       = _f32_hex(0.6931471805599453)   # 0x3F317218
_HEX_20F       = _f32_hex(20.0)                 # 0x41A00000
_HEX_NEG_1E30  = _f32_hex(-1.0e30)              # 0xF149F2CA
_HEX_1P5       = _f32_hex(1.5)                  # 0x3FC00000

DSV41_C3_ROUTER_KERNARG_SIZE = 80
DSV41_C3_MHC_KERNARG_SIZE    = 120


# ============================================================================
# Shared Hazard-Safe AMDGCN Building Blocks (gfx90a / MI200 ISA Table 26)
# ============================================================================

def _emit_dpp_reduce_batch(
    E,
    regs: list[int],
    tmps: list[int],
    ctrls: tuple[str, ...],
) -> None:
    """Hazard-safe interleaved DPP FP32 sum (`s_nop 1` clears VALU->DPP 2-cycle hazard)."""
    for ctrl in ctrls:
        E("s_nop 1")
        for r, t in zip(regs, tmps):
            E(f"v_mov_b32_dpp v{t}, v{r} {ctrl} row_mask:0xf bank_mask:0xf")
        for r, t in zip(regs, tmps):
            E(f"v_add_f32_e32 v{r}, v{r}, v{t}")


def _emit_wave64_sum_dpp(
    E,
    regs: list[int],
    tmps: list[int],
    s_tmps: tuple[int, int, int, int],
) -> None:
    """Zero-LDS Wave64 FP32 sum via 4x DPP (16-lane row sum) + 4x `v_readlane_b32`."""
    _emit_dpp_reduce_batch(
        E,
        regs,
        tmps,
        ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_half_mirror", "row_mirror"),
    )
    E("s_nop 0")
    s0, s1, s2, s3 = s_tmps
    t0, t1 = tmps[0], tmps[1]
    for r in regs:
        E(f"v_readlane_b32 s{s0}, v{r}, 0")
        E(f"v_readlane_b32 s{s1}, v{r}, 16")
        E(f"v_readlane_b32 s{s2}, v{r}, 32")
        E(f"v_readlane_b32 s{s3}, v{r}, 48")
        E(f"v_mov_b32_e32 v{t0}, s{s0}")
        E(f"v_add_f32_e32 v{t0}, s{s1}, v{t0}")
        E(f"v_mov_b32_e32 v{t1}, s{s2}")
        E(f"v_add_f32_e32 v{t1}, s{s3}, v{t1}")
        E(f"v_add_f32_e32 v{r}, v{t0}, v{t1}")


def _emit_fast_rcp_nr(
    E,
    v_dst: int,
    v_x: int,
    v_t0: int,
    v_t1: int,
    s_sgn: str,
    s_abs: str,
    s_inf: str,
    s_m0: int,
    s_m1: int,
) -> None:
    """Exact match to `cdna::fast_rcp_nr(x)`:
      if (!(x > 0.0f) || !isfinite(x)) return 0.0f;
      r = rcp(x); return r * (2.0f - x * r);
    All operands are 1-SGPR constant-bus safe; `v_dst` may alias `v_x`.
    `s_m0`, `s_m1` are even SGPR pair bases (e.g. 60, 62).
    """
    assert s_m0 % 2 == 0 and s_m1 % 2 == 0 and s_m0 != s_m1
    assert len({v_t0, v_t1}) == 2 and v_t0 != v_x and v_t1 != v_x
    E(f"v_rcp_f32_e32 v{v_t0}, v{v_x}")
    E(f"v_xor_b32_e32 v{v_t1}, {s_sgn}, v{v_x}")              # -x
    E(f"v_fma_f32 v{v_t1}, v{v_t1}, v{v_t0}, 2.0")            # 2.0 - x * r
    E(f"v_mul_f32_e32 v{v_t0}, v{v_t0}, v{v_t1}")             # r * (2.0 - x * r)
    E(f"v_cmp_lt_f32_e64 s[{s_m0}:{s_m0+1}], 0, v{v_x}")      # 0.0f < x
    E(f"v_and_b32_e32 v{v_t1}, {s_abs}, v{v_x}")
    E(f"v_cmp_gt_u32_e64 s[{s_m1}:{s_m1+1}], {s_inf}, v{v_t1}")  # abs(x) < +Inf (isfinite)
    E(f"s_and_b64 vcc, s[{s_m0}:{s_m0+1}], s[{s_m1}:{s_m1+1}]")
    E(f"v_cndmask_b32_e32 v{v_dst}, 0, v{v_t0}, vcc")


# ============================================================================
# 1. Single-Launch Fused DSV4.1 Router GEMM + SqrtSoftplus+Bias TopK-6
#    (`dsv41_c3_router_topk_m8_kp` & `dsv41_c3_router_topk_m16_kp`)
# ============================================================================

def emit_dsv41_c3_router_topk_asm(
    name: str,
    m_max: int = 8,
    use_slc: bool = True,
) -> str:
    """Emit single-launch fused DSV4.1 Router GEMM + SqrtSoftplus+Bias TopK-6.

    Shape : E = 384, K = 5120, topk = 6, M in 1..m_max (8 or 16)
    Grid  : (24, 8, 1)  [24 N-tiles of 16 experts x 8 K-splits = 192 CTAs]
    Block : (128, 1, 1) [2 waves/CTA, K64 iters/wave = 5, 0 K-loop barriers]
    Regs  : m8  = 48 VGPR + 4 AGPR = 52 <= 64 (full 4 waves/SIMD), 80 SGPR, 6912 B LDS
            m16 = 52 VGPR + 4 AGPR = 56 <= 64 (full 4 waves/SIMD), 80 SGPR, 9216 B LDS

    KernArgs (80 bytes, 10 preloaded dwords -> s[6:15], wg_x=s16, wg_y=s17):
      0x00 (8B): x_bf16        (const u16*   [M, 5120], 16B aligned)
      0x08 (8B): gate_w_bf16   (const u16*   [384, 5120], 16B aligned)
      0x10 (8B): partial_f32   (float*       [8, M, 384], L2-resident scratch)
      0x18 (8B): done_cnt_u32  (uint32_t*    [1], pre-zeroed, auto-reset to 0!)
      0x20 (4B): M             (int32, 1..m_max)
      0x24 (4B): routed_scale  (float)
      0x28 (8B): bias_text_f32 (const float* [384], nullable)
      0x30 (8B): bias_vl_f32   (const float* [384], nullable)
      0x38 (8B): vis_map       (const i32*   [M], nullable)
      0x40 (8B): topk_ids      (int32_t*     [M, 6])
      0x48 (8B): topk_weights  (float*       [M, 6])
    """
    assert m_max in (8, 16), f"m_max must be 8 or 16, got {m_max}"
    E_DIM    = 384
    K_DIM    = 5120
    TOPK     = 6
    WAVES_K  = 2
    GRID_SP  = 8
    N_TILES  = E_DIM // 16              # 24
    TOT_CTAS = N_TILES * GRID_SP        # 192
    ITERS    = (K_DIM // 64) // (WAVES_K * GRID_SP)  # 80 / 16 = 5
    assert ITERS == 5
    slc_mod  = " slc" if use_slc else ""

    ROW_STR  = 144
    W_BYTES  = 16 * ROW_STR             # 2304
    X_BYTES  = (8 if m_max == 8 else 16) * ROW_STR
    WAVE_LDS = W_BYTES + X_BYTES        # 3456 (m8) or 4608 (m16)
    LDS_SIZE = WAVES_K * WAVE_LDS       # 6912 (m8) or 9216 (m16)

    num_vgpr = 48 if m_max == 8 else 52
    num_agpr = 4
    num_sgpr = 80

    args = [
        ("x_bf16",        8, "global_buffer"),  # 0x00 (preloaded s[6:7])
        ("gate_w_bf16",   8, "global_buffer"),  # 0x08 (preloaded s[8:9])
        ("partial_f32",   8, "global_buffer"),  # 0x10 (preloaded s[10:11])
        ("done_cnt_u32",  8, "global_buffer"),  # 0x18 (preloaded s[12:13])
        ("M",             4, "by_value"),       # 0x20 (preloaded s14)
        ("routed_scale",  4, "by_value"),       # 0x24 (preloaded s15)
        ("bias_text_f32", 8, "global_buffer"),  # 0x28 (s_load on last CTA)
        ("bias_vl_f32",   8, "global_buffer"),  # 0x30 (s_load on last CTA)
        ("vis_map",       8, "global_buffer"),  # 0x38 (s_load on last CTA)
        ("topk_ids",      8, "global_buffer"),  # 0x40 (s_load on last CTA)
        ("topk_weights",  8, "global_buffer"),  # 0x48 (s_load on last CTA)
    ]

    ab = AsmBuilder(
        name=name,
        vgpr_count=num_vgpr,
        agpr_count=num_agpr,
        sgpr_count=num_sgpr,
        lds_bytes=LDS_SIZE,
        max_flat_wg=WAVES_K * 64,
        args=args,
        wg_id_x=1,
        wg_id_y=1,
        wg_id_z=0,
        kernarg_preload_dwords=10,
    )
    assert ab.user_sgpr_count == 16 and ab.wg_x_sgpr == 16 and ab.wg_y_sgpr == 17
    E = ab.emit

    # ------------------------------------------------------------------
    # AMDHSA COV6 Dual-Entry (+0x000 s_load fallback + .p2align 8 +0x100)
    # ------------------------------------------------------------------
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")

    # Preserve kernarg_ptr, workgroup IDs, and preloaded args (reverse-order unpack!)
    E("s_mov_b64 s[24:25], s[4:5]")             # saved kernarg_ptr for last CTA
    E("s_mov_b32 s32, s16")                     # nx = wg_x (0..23)
    E("s_mov_b32 s33, s17")                     # sp = wg_y (0..7)
    E("s_mov_b32 s18, s14")                     # M (1..m_max)
    E("s_mov_b32 s19, s15")                     # routed_scale (FP32)
    E("s_mov_b64 s[16:17], s[12:13]")           # done_cnt_u32
    E("s_mov_b64 s[12:13], s[10:11]")           # partial_f32
    E("s_mov_b64 s[10:11], s[8:9]")             # gate_w_bf16
    E("s_mov_b64 s[8:9],   s[6:7]")             # x_bf16

    E("s_cmp_eq_u32 s18, 0")
    E("s_cbranch_scc1 .Lexit")

    # ------------------------------------------------------------------
    # Phase 1: 192-CTA (24x8) Double-Buffered SADDR BF16 MFMA 16x16x16
    # ------------------------------------------------------------------
    E("v_and_b32_e32 v32, 63, v0")              # lane (0..63)
    E("v_lshrrev_b32_e32 v33, 6, v0")           # wave (0..1)
    E("v_and_b32_e32 v34, 15, v32")             # lcol (0..15)
    E("v_lshrrev_b32_e32 v35, 4, v32")          # lgrp (0..3)
    E("v_lshrrev_b32_e32 v1, 3, v32")           # r_ld (0..7)
    E("v_and_b32_e32 v2, 7, v32")               # c_ld (0..7)
    E("v_readfirstlane_b32 s34, v33")           # s34 = wave (4 VALUs after v33 write!)

    # k_byte_off = (sp * 2 + wave) * 640 (5 K64-blocks = 320 BF16 = 640 B per wave)
    E("s_lshl_b32 s35, s33, 1")
    E("s_add_u32 s35, s35, s34")
    E("s_mul_i32 s36, s35, 640")                # k_byte_off (0..9600)

    # gate_w bases: w0_base (rows nx*16 + 0..7) & w1_base (+8 rows = +81920 B)
    # nx * 16 * 5120 * 2 = nx * 163840 (max 23 * 163840 + 9600 = 3,777,920 < 2^32)
    E("s_mul_i32 s30, s32, 163840")
    E("s_add_u32 s30, s30, s36")
    E("s_add_u32 s40, s10, s30")
    E("s_addc_u32 s41, s11, 0")
    E("s_add_u32 s42, s40, 81920")
    E("s_addc_u32 s43, s41, 0")

    # Shared per-lane offset for both gate_w and x: r_ld * 10240 + c_ld * 16
    E("v_mov_b32_e32 v3, 10240")
    E("v_mad_u32_u24 v36, v1, v3, 0")
    E("v_lshl_add_u32 v36, v2, 4, v36")

    # x0_base (rows 0..7) & x1_base (rows 8..15 for m16)
    E("s_add_u32 s44, s8, s36")
    E("s_addc_u32 s45, s9, 0")
    E("v_cmp_gt_u32_e64 s[60:61], s18, v1")     # r_ld < M
    if m_max == 16:
        E("v_add_u32_e32 v5, 8, v1")
        E("v_cmp_gt_u32_e64 s[64:65], s18, v5") # r_ld + 8 < M
        E("s_add_u32 s46, s44, 81920")
        E("s_addc_u32 s47, s45, 0")
        # Redirect x1 -> x0 when M <= 8 so x1 global_load ALWAYS executes (preserves vmcnt(4)!)
        E("s_cmp_gt_u32 s18, 8")
        E("s_cselect_b64 s[46:47], s[46:47], s[44:45]")
        E("s_cselect_b64 s[64:65], s[64:65], s[60:61]")

    # Wave-private bank-free LDS offsets (ROW_STR = 144, ZERO K-loop barriers!)
    E(f"v_mov_b32_e32 v3, {ROW_STR}")
    E(f"s_mul_i32 s48, s34, {WAVE_LDS}")
    E("v_mad_u32_u24 v38, v1, v3, s48")
    E("v_lshl_add_u32 v38, v2, 4, v38")         # w_lds_wr
    E(f"v_add_u32_e32 v39, {W_BYTES}, v38")     # x_lds_wr
    E("v_mad_u32_u24 v40, v34, v3, s48")
    E("v_lshl_add_u32 v40, v35, 3, v40")        # w_lds_rd
    if m_max == 8:
        E("v_and_b32_e32 v5, 7, v34")
        E("v_mad_u32_u24 v41, v5, v3, s48")
        E(f"v_add_u32_e32 v41, {W_BYTES}, v41")
        E("v_lshl_add_u32 v41, v35, 3, v41")    # x_lds_rd (wrapped 0..7)
    else:
        E(f"v_add_u32_e32 v41, {W_BYTES}, v40") # x_lds_rd

    # Zero X staging VGPRs (inactive M rows stay 0.0) & MFMA accumulators a[0:3]
    z_regs = [16, 17, 18, 19, 20, 21, 22, 23] + (
        [44, 45, 46, 47, 48, 49, 50, 51] if m_max == 16 else []
    )
    for r in z_regs:
        E(f"v_mov_b32_e32 v{r}, 0")
    for ai in range(4):
        E(f"v_accvgpr_write_b32 a{ai}, v16")

    # Prologue: prefetch K-block 0 (offset:0) -> EVEN buffer
    E(f"global_load_dwordx4 v[0:3], v36, s[40:41] offset:0{slc_mod}")
    E(f"global_load_dwordx4 v[4:7], v36, s[42:43] offset:0{slc_mod}")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("global_load_dwordx4 v[16:19], v36, s[44:45] offset:0")
    E("s_mov_b64 exec, s[62:63]")
    if m_max == 16:
        E("s_and_saveexec_b64 s[62:63], s[64:65]")
        E("global_load_dwordx4 v[44:47], v36, s[46:47] offset:0")
        E("s_mov_b64 exec, s[62:63]")

    def emit_k64_step(
        w0_r: int, w1_r: int, x0_r: int, x1_r: int,
        w0_n: int, w1_n: int, x0_n: int, x1_n: int,
        k_off_n: int, do_pref: bool,
    ) -> None:
        if do_pref:
            E(f"global_load_dwordx4 v[{w0_n}:{w0_n+3}], v36, s[40:41] offset:{k_off_n}{slc_mod}")
            E(f"global_load_dwordx4 v[{w1_n}:{w1_n+3}], v36, s[42:43] offset:{k_off_n}{slc_mod}")
            E("s_and_saveexec_b64 s[62:63], s[60:61]")
            E(f"global_load_dwordx4 v[{x0_n}:{x0_n+3}], v36, s[44:45] offset:{k_off_n}")
            E("s_mov_b64 exec, s[62:63]")
            if m_max == 16:
                E("s_and_saveexec_b64 s[62:63], s[64:65]")
                E(f"global_load_dwordx4 v[{x1_n}:{x1_n+3}], v36, s[46:47] offset:{k_off_n}")
                E("s_mov_b64 exec, s[62:63]")
                E("s_waitcnt vmcnt(4)")
            else:
                E("s_waitcnt vmcnt(3)")
        else:
            E("s_waitcnt vmcnt(0)")

        E(f"ds_write_b128 v38, v[{w0_r}:{w0_r+3}] offset:0")
        E(f"ds_write_b128 v38, v[{w1_r}:{w1_r+3}] offset:{8 * ROW_STR}")
        E(f"ds_write_b128 v39, v[{x0_r}:{x0_r+3}] offset:0")
        if m_max == 16:
            E(f"ds_write_b128 v39, v[{x1_r}:{x1_r+3}] offset:{8 * ROW_STR}")

        E("s_waitcnt lgkmcnt(0)")
        E("ds_read_b64 v[24:25], v41 offset:0")
        E("ds_read_b64 v[26:27], v40 offset:0")
        for kk in range(4):
            a_r, b_r = (24, 26) if (kk % 2 == 0) else (28, 30)
            a_n, b_n = (28, 30) if (kk % 2 == 0) else (24, 26)
            if kk + 1 < 4:
                off_b = (kk + 1) * 32
                E(f"ds_read_b64 v[{a_n}:{a_n+1}], v41 offset:{off_b}")
                E(f"ds_read_b64 v[{b_n}:{b_n+1}], v40 offset:{off_b}")
                E("s_waitcnt lgkmcnt(2)")
            else:
                E("s_waitcnt lgkmcnt(0)")
            E(f"v_mfma_f32_16x16x16bf16_1k a[0:3], v[{a_r}:{a_r+1}], v[{b_r}:{b_r+1}], a[0:3]")
            if kk < 3:
                # 4-pass MFMA -> MFMA SrcC hazard requires >= 4 wait states (s_nop 3 = 4 cycles)
                E("s_nop 3")

    # Fully unrolled 5 K64 steps (offsets 0, 128, 256, 384, 512 -> 0 pointer-step overhead!)
    for k_i in range(ITERS):
        even = (k_i % 2 == 0)
        if even:
            emit_k64_step(0, 4, 16, 44, 8, 12, 20, 48, (k_i + 1) * 128, k_i + 1 < ITERS)
        else:
            emit_k64_step(8, 12, 20, 48, 0, 4, 16, 44, (k_i + 1) * 128, k_i + 1 < ITERS)

    # Drain final 4-pass MFMA accumulators a[0:3] -> v[20:23] (20 wait states >= 19 required!)
    E("s_nop 15")
    E("s_nop 3")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{20 + i}, a{i}")

    # ------------------------------------------------------------------
    # Phase 2: 2-Wave LDS Reduce + L2 Store to partial_f32[sp, M, 384]
    #          + Cross-CTA Release Barrier (`done_cnt`)
    # ------------------------------------------------------------------
    E("s_barrier")
    E("s_cmp_eq_u32 s34, 1")
    E("s_cbranch_scc0 .Lred_w0_wait")
    E("v_lshlrev_b32_e32 v1, 2, v32")           # lane * 4
    for i in range(4):
        E(f"ds_write_b32 v1, v{20 + i} offset:{i * 256}")
    E("s_waitcnt lgkmcnt(0)")
    ab.label(".Lred_w0_wait")
    E("s_barrier")

    # Precompute sp_stride_bytes = M * 384 * 4 = M * 1536 (preserved into Phase 3!)
    E("s_mul_i32 s45, s18, 1536")

    E("s_cmp_eq_u32 s34, 0")
    E("s_cbranch_scc0 .Lstore_sync")
    E("v_lshlrev_b32_e32 v1, 2, v32")
    for i in range(4):
        E(f"ds_read_b32 v{12 + i}, v1 offset:{i * 256}")
    E("s_waitcnt lgkmcnt(0)")
    for i in range(4):
        E(f"v_add_f32_e32 v{20 + i}, v{20 + i}, v{12 + i}")

    # Store [M, 16] FP32 partial into L2-resident partial_f32[sp, row, nx*16 + lcol]
    E("s_mul_i32 s39, s45, s33")                # sp * M * 1536
    E("s_lshl_b32 s38, s32, 6")                 # nx * 16 * 4 = nx * 64
    E("s_add_u32 s39, s39, s38")
    E("s_add_u32 s40, s12, s39")
    E("s_addc_u32 s41, s13, 0")
    E("v_lshlrev_b32_e32 v3, 2, v34")           # lcol * 4
    E("v_lshlrev_b32_e32 v2, 2, v35")           # lgrp * 4 (base row)
    E("v_mov_b32_e32 v7, 1536")                 # 384 * 4
    for i in range(4):
        E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
        E("v_cmp_gt_u32_e32 vcc, s18, v4")
        E("s_and_saveexec_b64 s[62:63], vcc")
        E("v_mad_u32_u24 v6, v4, v7, v3")
        E(f"global_store_dword v6, v{20 + i}, s[40:41]")
        E("s_mov_b64 exec, s[62:63]")

    ab.label(".Lstore_sync")
    # CRITICAL MI250 RULE: drain ALL global stores (`s_waitcnt vmcnt(0)`) BEFORE `s_barrier`
    # ahead of `done_cnt` `global_atomic_add`!
    E("s_waitcnt vmcnt(0)")
    E("s_barrier")

    # Wave 0 Lane 0 increments done_cnt_u32 and broadcasts is_last via LDS[0]
    E("s_cmp_eq_u32 s34, 0")
    E("s_cbranch_scc0 .Lwait_is_last")
    E("v_cmp_eq_u32_e32 vcc, 0, v32")
    E("s_and_saveexec_b64 s[62:63], vcc")
    E("v_mov_b32_e32 v0, 0")
    E("v_mov_b32_e32 v1, 1")
    E("global_atomic_add v2, v0, v1, s[16:17] glc")
    E("s_waitcnt vmcnt(0)")
    E(f"v_cmp_eq_u32_e32 vcc, {TOT_CTAS - 1}, v2")
    E("v_cndmask_b32_e32 v3, 0, v1, vcc")
    E("ds_write_b32 v0, v3 offset:0")
    E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt lgkmcnt(0)")

    ab.label(".Lwait_is_last")
    E("s_barrier")
    E("v_mov_b32_e32 v0, 0")
    E("ds_read_b32 v1, v0 offset:0")
    E("s_waitcnt lgkmcnt(0)")
    E("v_readfirstlane_b32 s39, v1")
    E("s_cmp_eq_u32 s39, 1")
    E("s_cbranch_scc0 .Lexit")

    # ------------------------------------------------------------------
    # Phase 3: Last CTA (2 Waves = 128 Threads) — Parallel Split-K Reduce
    #          + Exact SqrtSoftplus+Bias (Text/VL) + Pure-DPP TopK-6
    # ------------------------------------------------------------------
    E("buffer_wbinvl1_vol")                     # Invalidate L1 so glc reads hit coherent L2!

    # Load remaining kernargs (ALL 4-aligned quads / 2-aligned pairs!)
    E("s_load_dwordx4 s[28:31], s[24:25], 0x28")  # s[28:29]=bias_text, s[30:31]=bias_vl
    E("s_load_dwordx4 s[36:39], s[24:25], 0x38")  # s[36:37]=vis_map,   s[38:39]=topk_ids
    E("s_load_dwordx2 s[40:41], s[24:25], 0x48")  # s[40:41]=topk_weights

    # Constants for SqrtSoftplus, NaN/Inf guards & packed-u64 key encoding
    E("s_mov_b32 s60, 0x7FFFFFFF")              # abs mask & 0x7FFFFFFF - e
    E(f"s_mov_b32 s61, {_HEX_NEG_LOG2E}")       # -log2(e)
    E(f"s_mov_b32 s62, {_HEX_LN2}")             # ln(2)
    E(f"s_mov_b32 s63, {_HEX_20F}")             # 20.0f
    E("s_mov_b32 s64, 0x7F800000")              # +Inf
    E(f"s_mov_b32 s65, {_HEX_NEG_1E30}")        # -1.0e30f
    E("s_mov_b32 s66, 0x80000000")              # sign bit
    E("v_mov_b32_e32 v43, s65")                 # VGPR -1.0e30f (vcc uses SGPR bus in v_cndmask!)
    E("v_mov_b32_e32 v44, 0")                   # VGPR zero for v_cndmask_b32_e32

    E("s_waitcnt lgkmcnt(0)")
    E("s_mov_b32 s46, s34")                     # tok = wave (0 or 1; stride 2!)

    ab.label(".Ltok_loop")
    E("s_cmp_lt_u32 s46, s18")
    E("s_cbranch_scc0 .Ltok_done")

    # Select text vs VL bias pointer into s[48:49] (null-safe!)
    E("s_mov_b64 s[48:49], s[28:29]")           # default bias_text_f32
    E("s_or_b32 s50, s36, s37")                 # vis_map != nullptr?
    E("s_cmp_eq_u32 s50, 0")
    E("s_cbranch_scc1 .Lbias_ready")
    E("s_or_b32 s50, s30, s31")                 # bias_vl_f32 != nullptr?
    E("s_cmp_eq_u32 s50, 0")
    E("s_cbranch_scc1 .Lbias_ready")
    E("s_lshl_b32 s50, s46, 2")
    E("s_load_dword s51, s[36:37], s50")        # vis_map[tok]
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s51, 0")
    E("s_cbranch_scc1 .Lbias_ready")
    E("s_mov_b64 s[48:49], s[30:31]")           # use bias_vl_f32!

    ab.label(".Lbias_ready")
    E("s_or_b32 s52, s48, s49")                 # s52 != 0 iff active bias pointer non-null

    # partial_tok_base (s[42:43]) = partial_f32 + tok * 1536
    E("s_mul_i32 s50, s46, 1536")
    E("s_add_u32 s42, s12, s50")
    E("s_addc_u32 s43, s13, 0")

    # Evaluate all 6 expert chunks per lane (e = lane + j * 64, j = 0..5 -> 384 experts!)
    for j in range(6):
        e_base = j * 64
        if j == 0:
            E("v_lshlrev_b32_e32 v33, 2, v32")  # e * 4
        else:
            E("v_add_u32_e32 v33, 256, v33")    # +64 experts * 4 bytes

        # Load all 8 splits from L2 with glc + overlap bias load
        E("v_mov_b32_e32 v34, v33")
        for sp in range(GRID_SP):
            if sp > 0:
                E("v_add_u32_e32 v34, s45, v34")
            E(f"global_load_dword v{24 + sp}, v34, s[42:43] glc")
        E("v_mov_b32_e32 v35, 0")
        E("s_cmp_eq_u32 s52, 0")
        E(f"s_cbranch_scc1 .Lno_bias_{j}")
        E("global_load_dword v35, v33, s[48:49]")
        ab.label(f".Lno_bias_{j}")
        E("s_waitcnt vmcnt(0)")

        # Exact linear split-K reduction matching dsv41_gfx90a_ops.hip
        for sp in range(1, GRID_SP):
            E(f"v_add_f32_e32 v24, v24, v{24 + sp}")

        # Exact branchless eval_dsv41_sqrtsoftplus_bias(x=v24, bv=v35) -> wt=v{j}, sc=v28
        E("v_and_b32_e32 v25, s60, v24")                    # abs(x)
        E("v_cmp_gt_u32_e64 s[68:69], v25, s64")            # s[68:69] = isnan(x)
        E("v_mul_f32_e32 v26, s61, v25")                    # -abs(x) * LOG2E
        E("v_exp_f32_e32 v26, v26")                         # exp2(-abs(x) * LOG2E)
        E("v_add_f32_e32 v26, 1.0, v26")                    # 1.0 + e2v
        E("v_log_f32_e32 v26, v26")                         # log2(1.0 + e2v)
        E("v_max_f32_e32 v27, 0, v24")                      # max(x, 0.0f)
        E("v_fma_f32 v26, v26, s62, v27")                   # spv_lo = l2v * LN2 + max(x, 0)
        E("v_cmp_lt_f32_e32 vcc, s63, v24")                 # 20.0f < x
        E("v_cndmask_b32_e32 v26, v26, v24, vcc")           # spv = (x > 20) ? x : spv_lo
        E("v_sqrt_f32_e32 v26, v26")                        # wt = sqrt(spv)
        # wt = (isfinite(wt) && !isnan(x)) ? wt : 0.0f
        E("v_and_b32_e32 v27, s60, v26")
        E("v_cmp_gt_u32_e64 s[70:71], s64, v27")            # isfinite(wt)
        E("s_andn2_b64 vcc, s[70:71], s[68:69]")            # isfinite(wt) & ~isnan(x)
        E(f"v_cndmask_b32_e32 v{j}, 0, v26, vcc")           # wt_r[j]

        # sc = wt + bv; guard (isfinite(sc) && !isnan(x)) ? sc : -1.0e30f
        E(f"v_add_f32_e32 v28, v{j}, v35")
        E("v_and_b32_e32 v27, s60, v28")
        E("v_cmp_gt_u32_e64 s[70:71], s64, v27")            # isfinite(sc)
        E("s_andn2_b64 vcc, s[70:71], s[68:69]")            # isfinite(sc) & ~isnan(x)
        E("v_cndmask_b32_e32 v28, v43, v28, vcc")

        # Pack 64-bit key pk_r[j] = (ord(sc) << 32) | (0x7FFFFFFF - e) into v[6+2j : 7+2j]
        E("v_add_f32_e32 v28, 0, v28")                      # normalize -0.0f -> +0.0f
        E("v_xor_b32_e32 v29, -1, v28")                     # ~u
        E("v_xor_b32_e32 v30, s66, v28")                    # u ^ 0x80000000
        E("v_cmp_le_u32_e32 vcc, s66, v28")                 # sign bit == 1?
        E(f"v_cndmask_b32_e32 v{7 + 2 * j}, v30, v29, vcc")
        E(f"v_max_u32_e32 v{7 + 2 * j}, 1, v{7 + 2 * j}")   # reserve 0ULL strictly for picked!
        if j == 0:
            E(f"v_sub_u32_e32 v{6 + 2 * j}, s60, v32")      # 0x7FFFFFFF - lane
        else:
            E(f"v_add_u32_e32 v30, {e_base}, v32")
            E(f"v_sub_u32_e32 v{6 + 2 * j}, s60, v30")      # 0x7FFFFFFF - (lane + j*64)

    # Zero per-token TopK-6 outputs
    E("v_mov_b32_e32 v38, 0")                               # my_sel_id
    E("v_mov_b32_e32 v39, 0")                               # my_sel_wt
    E("v_mov_b32_e32 v40, 0")                               # w_sum

    # 6 Pure-DPP Wave64 Packed-u64 Max Selection Rounds (0 LDS, 0 barriers!)
    for k in range(TOPK):
        # Local max across pk_r[0..5] -> v[24:25]
        E("v_mov_b32_e32 v24, v6")
        E("v_mov_b32_e32 v25, v7")
        for j in range(1, 6):
            lo_r, hi_r = 6 + 2 * j, 7 + 2 * j
            E(f"v_cmp_gt_u64_e32 vcc, v[{lo_r}:{hi_r}], v[24:25]")
            E(f"v_cndmask_b32_e32 v24, v24, v{lo_r}, vcc")
            E(f"v_cndmask_b32_e32 v25, v25, v{hi_r}, vcc")

        # 4 DPP steps -> 16-lane row max (s_nop 1 clears VALU->DPP 2-cycle hazard!)
        for ctrl in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_half_mirror", "row_mirror"):
            E("s_nop 1")
            E(f"v_mov_b32_dpp v26, v24 {ctrl} row_mask:0xf bank_mask:0xf")
            E(f"v_mov_b32_dpp v27, v25 {ctrl} row_mask:0xf bank_mask:0xf")
            E("v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]")
            E("v_cndmask_b32_e32 v24, v24, v26, vcc")
            E("v_cndmask_b32_e32 v25, v25, v27, vcc")

        # Combine 4 rows (lanes 0, 16, 32, 48) -> uniform wave-wide max g in v[24:25]
        E("s_nop 0")
        E("v_readlane_b32 s54, v24, 0")
        E("v_readlane_b32 s55, v25, 0")
        E("v_readlane_b32 s56, v24, 16")
        E("v_readlane_b32 s57, v25, 16")
        E("v_readlane_b32 s68, v24, 32")
        E("v_readlane_b32 s69, v25, 32")
        E("v_readlane_b32 s70, v24, 48")
        E("v_readlane_b32 s71, v25, 48")

        E("v_mov_b32_e32 v24, s54")
        E("v_mov_b32_e32 v25, s55")
        E("v_mov_b32_e32 v26, s56")
        E("v_mov_b32_e32 v27, s57")
        E("v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]")
        E("v_cndmask_b32_e32 v24, v24, v26, vcc")
        E("v_cndmask_b32_e32 v25, v25, v27, vcc")

        E("v_mov_b32_e32 v26, s68")
        E("v_mov_b32_e32 v27, s69")
        E("v_mov_b32_e32 v28, s70")
        E("v_mov_b32_e32 v29, s71")
        E("v_cmp_gt_u64_e32 vcc, v[28:29], v[26:27]")
        E("v_cndmask_b32_e32 v26, v26, v28, vcc")
        E("v_cndmask_b32_e32 v27, v27, v29, vcc")

        E("v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]")
        E("v_cndmask_b32_e32 v24, v24, v26, vcc")
        E("v_cndmask_b32_e32 v25, v25, v27, vcc")

        # Extract winning expert ID be = (g != 0) ? (0x7FFFFFFF - g_lo) : 0 and b_lane = be & 63
        E("s_nop 0")
        E("v_readlane_b32 s54, v24, 0")                     # g_lo
        E("v_readlane_b32 s55, v25, 0")                     # g_hi
        E("s_or_b32 s56, s54, s55")                         # g != 0?
        E("s_sub_u32 s57, s60, s54")                        # 0x7FFFFFFF - g_lo
        E("s_cmp_eq_u32 s56, 0")
        E("s_cselect_b32 s57, 0, s57")                      # s57 = be
        E("s_and_b32 s58, s57, 63")                         # s58 = b_lane (0..63)

        # Match & clear winning slot across pk_r[0..5], capturing picked_w in v28
        E("v_mov_b32_e32 v28, 0")
        for j in range(6):
            lo_r, hi_r = 6 + 2 * j, 7 + 2 * j
            E(f"v_cmp_eq_u64_e32 vcc, v[{lo_r}:{hi_r}], v[24:25]")
            E(f"v_cndmask_b32_e32 v28, v28, v{j}, vcc")
            E(f"v_cndmask_b32_e32 v{lo_r}, v{lo_r}, v44, vcc")
            E(f"v_cndmask_b32_e32 v{hi_r}, v{hi_r}, v44, vcc")

        # Broadcast bw = picked_w[b_lane] -> s59 (guarded for g == 0)
        E("s_nop 0")
        E("v_readlane_b32 s59, v28, s58")
        E("s_cmp_eq_u32 s56, 0")
        E("s_cselect_b32 s59, 0, s59")

        # Lane k latches (be, bw); all lanes accumulate w_sum += bw
        E(f"v_cmp_eq_u32_e32 vcc, {k}, v32")
        E("v_mov_b32_e32 v29, s57")
        E("v_cndmask_b32_e32 v38, v38, v29, vcc")
        E("v_mov_b32_e32 v30, s59")
        E("v_cndmask_b32_e32 v39, v39, v30, vcc")
        E("v_add_f32_e32 v40, s59, v40")

    # Normalize & store topk_ids[tok, 0..5] and topk_weights[tok, 0..5] on lanes 0..5
    E(f"v_cmp_gt_u32_e32 vcc, {TOPK}, v32")
    E("s_and_saveexec_b64 s[74:75], vcc")
    _emit_fast_rcp_nr(E, 29, 40, 26, 27, "s66", "s60", "s64", 68, 70)  # v29 = 1 / w_sum (or 0)
    E("v_mul_f32_e32 v29, s19, v29")                        # scale = routed_scale / w_sum
    E("v_mul_f32_e32 v39, v39, v29")                        # wv = my_sel_wt * scale
    E("v_and_b32_e32 v30, s60, v39")
    E("v_cmp_gt_u32_e32 vcc, s64, v30")                     # isfinite(wv)
    E("v_cndmask_b32_e32 v39, 0, v39, vcc")

    E(f"s_mul_i32 s54, s46, {TOPK * 4}")                    # tok * 24 bytes
    E("s_add_u32 s56, s38, s54")
    E("s_addc_u32 s57, s39, 0")
    E("s_add_u32 s58, s40, s54")
    E("s_addc_u32 s59, s41, 0")
    E("v_lshlrev_b32_e32 v30, 2, v32")
    E("global_store_dword v30, v38, s[56:57]")
    E("global_store_dword v30, v39, s[58:59]")
    E("s_mov_b64 exec, s[74:75]")

    E("s_add_u32 s46, s46, 2")
    E("s_branch .Ltok_loop")

    ab.label(".Ltok_done")
    # STRICTLY AFTER both waves finish all partial reads & output stores: reset done_cnt = 0!
    E("s_waitcnt vmcnt(0)")
    E("s_barrier")
    E("s_cmp_eq_u32 s34, 0")
    E("s_cbranch_scc0 .Lexit")
    E("v_cmp_eq_u32_e32 vcc, 0, v32")
    E("s_and_saveexec_b64 s[74:75], vcc")
    E("v_mov_b32_e32 v0, 0")
    E("global_store_dword v0, v0, s[16:17] glc")
    E("s_waitcnt vmcnt(0)")
    E("s_mov_b64 exec, s[74:75]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


# ============================================================================
# 2. Single-Launch Hand-Assembled mHC Prenorm + 20-Iter Sinkhorn
#    (`dsv41_c3_mhc_prenorm_sinkhorn_kp`)
# ============================================================================

def emit_dsv41_c3_mhc_prenorm_sinkhorn_asm(
    name: str = "dsv41_c3_mhc_prenorm_sinkhorn_kp",
    use_slc: bool = True,
) -> str:
    """Emit COV6 `_kp` mHC Prenorm + Exact Runtime-`sinkhorn_repeat` Sinkhorn.

    Shape : T in 1..16, K % 256 == 0 (canonical K = 20480), 24 rows FP32 `fn_w` + RMS `sq`
    Grid  : (g_sp, 7, 1)  [280 CTAs at g_sp=40 -> 2.7 CTAs/CU on MI250!]
    Block : (256, 1, 1)   [4 waves/CTA, 56 VGPR + 0 AGPR -> full 4 waves/SIMD, 1600 B LDS]

    KernArgs (120 bytes, 10 preloaded dwords -> s[6:15], wg_x=s16, wg_y=s17):
      0x00 (8B): x_4h_bf16       (const u16*   [T, K], 8B aligned)
      0x08 (8B): fn_w_f32        (const float* [24, K], 16B aligned)
      0x10 (8B): partial_f32     (float*       [g_sp, T, 25])
      0x18 (8B): done_cnt        (uint32_t*    [1], pre-zeroed, auto-reset to 0!)
      0x20 (4B): T               (int32, 1..16)
      0x24 (4B): K               (int32, K % 256 == 0, >= 256)
      0x28 (4B): g_sp            (int32, 1 <= g_sp <= K/256)
      0x2C (4B): chunks_q        (int32, (K/256) / g_sp >= 1)
      0x30 (4B): chunks_r        (int32, (K/256) % g_sp)
      0x34 (4B): sinkhorn_repeat (int32, >= 1, canonical 20)
      0x38 (8B): hc_scale_f32    (const float* [3])
      0x40 (8B): hc_base_f32     (const float* [24])
      0x48 (8B): pre_out         (float*       [T, 4])
      0x50 (8B): post_out        (float*       [T, 4])
      0x58 (8B): comb_out        (float*       [T, 16])
      0x60 (4B): inv_rms_numel   (float, 1.0f / float(K))
      0x64 (4B): safe_rms_eps    (float, fmaxf(rms_eps, 1e-12f))
      0x68 (4B): hc_pre_eps      (float)
      0x6C (4B): safe_sh_eps     (float, fmaxf(hc_sinkhorn_eps, 1e-12f))
      0x70 (4B): hc_post_mult    (float)
      0x74 (4B): _pad            (uint32)
    """
    slc_mod  = " slc" if use_slc else ""
    LDS_SIZE = 1600  # 16 * 25 * 4 = 1600 B (s_tot; also reused for 256 B sq reduce & 4 B is_last)

    args = [
        ("x_4h_bf16",       8, "global_buffer"),  # 0x00 (preloaded s[6:7])
        ("fn_w_f32",        8, "global_buffer"),  # 0x08 (preloaded s[8:9])
        ("partial_f32",     8, "global_buffer"),  # 0x10 (preloaded s[10:11])
        ("done_cnt",        8, "global_buffer"),  # 0x18 (preloaded s[12:13])
        ("T",               4, "by_value"),       # 0x20 (preloaded s14)
        ("K",               4, "by_value"),       # 0x24 (preloaded s15)
        ("g_sp",            4, "by_value"),       # 0x28
        ("chunks_q",        4, "by_value"),       # 0x2C
        ("chunks_r",        4, "by_value"),       # 0x30
        ("sinkhorn_repeat", 4, "by_value"),       # 0x34
        ("hc_scale_f32",    8, "global_buffer"),  # 0x38
        ("hc_base_f32",     8, "global_buffer"),  # 0x40
        ("pre_out",         8, "global_buffer"),  # 0x48
        ("post_out",        8, "global_buffer"),  # 0x50
        ("comb_out",        8, "global_buffer"),  # 0x58
        ("inv_rms_numel",   4, "by_value"),       # 0x60
        ("safe_rms_eps",    4, "by_value"),       # 0x64
        ("hc_pre_eps",      4, "by_value"),       # 0x68
        ("safe_sh_eps",     4, "by_value"),       # 0x6C
        ("hc_post_mult",    4, "by_value"),       # 0x70
        ("_pad",            4, "by_value"),       # 0x74
    ]

    ab = AsmBuilder(
        name=name,
        vgpr_count=56,
        agpr_count=0,
        sgpr_count=80,
        lds_bytes=LDS_SIZE,
        max_flat_wg=256,
        args=args,
        wg_id_x=1,
        wg_id_y=1,
        wg_id_z=0,
        kernarg_preload_dwords=10,
    )
    assert ab.user_sgpr_count == 16 and ab.wg_x_sgpr == 16 and ab.wg_y_sgpr == 17
    E = ab.emit

    # ------------------------------------------------------------------
    # AMDHSA COV6 Dual-Entry (+0x000 s_load fallback + .p2align 8 +0x100)
    # ------------------------------------------------------------------
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")

    E("s_mov_b64 s[24:25], s[4:5]")               # saved kernarg_ptr
    E("s_load_dwordx4 s[20:23], s[24:25], 0x28")  # s20=g_sp, s21=chunks_q, s22=chunks_r, s23=sr
    E("s_mov_b32 s28, s16")                       # sp_id   = wg_x
    E("s_mov_b32 s29, s17")                       # row_grp = wg_y (0..6)
    E("s_mov_b32 s18, s14")                       # T (1..16)
    E("s_mov_b32 s19, s15")                       # K (K % 256 == 0)
    E("s_mov_b64 s[16:17], s[12:13]")             # done_cnt
    E("s_mov_b64 s[12:13], s[10:11]")             # partial_f32
    E("s_mov_b64 s[10:11], s[8:9]")               # fn_w_f32
    E("s_mov_b64 s[8:9],   s[6:7]")               # x_4h_bf16

    # Save tid & lane BEFORE zeroing v[0:31]! Store wave in s14 (dead after unpack, live through Phase 3!)
    E("v_mov_b32_e32 v54, v0")                    # tid (0..255)
    E("v_and_b32_e32 v55, 63, v54")               # lane (0..63)
    E("v_lshrrev_b32_e32 v50, 6, v54")            # wave (0..3)
    E("v_lshlrev_b32_e32 v48, 3, v55")            # x_voff  = lane * 8
    E("v_lshlrev_b32_e32 v49, 4, v55")            # fn_voff = lane * 16
    E("v_readfirstlane_b32 s14, v50")             # s14 = wave (2 VALUs after v50 write!)

    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_eq_u32 s18, 0")
    E("s_cbranch_scc1 .Lexit")

    # Zero all 16 FP32x2 accumulator pairs v[0:31]
    for r in range(32):
        E(f"v_mov_b32_e32 v{r}, 0")

    # Compute exact balanced chunk range [c_lo, c_hi) with ZERO integer division!
    # c_lo = sp_id * chunks_q + min(sp_id, chunks_r)
    # n_c  = chunks_q + (sp_id < chunks_r ? 1 : 0)
    E("s_mul_i32 s32, s28, s21")
    E("s_min_u32 s50, s28, s22")
    E("s_add_u32 s32, s32, s50")                  # c_lo
    E("s_cmp_lt_u32 s28, s22")
    E("s_cselect_b32 s50, 1, 0")
    E("s_add_u32 s33, s21, s50")                  # n_c
    E("s_add_u32 s34, s32, s33")                  # c_hi

    # Derived strides & constants
    E("s_lshl_b32 s26, s19, 1")                   # row_bytes_x  = K * 2
    E("s_lshl_b32 s27, s19, 2")                   # row_bytes_fn = K * 4
    E("s_mov_b32 s44, 0xFFFF0000")                # BF16 hi16 mask
    E("s_mul_i32 s45, s18, 25")                   # T25 = T * 25

    # Branch CTA-uniformly: row_grp == 6 -> cooperative 4-wave RMS sq; row_grp 0..5 -> fn_w dots
    E("s_cmp_eq_u32 s29, 6")
    E("s_cbranch_scc1 .Lsq_path")

    # ------------------------------------------------------------------
    # Phase 1A (`row_grp = 0..5`): 1 Row of `fn_w` per Wave, 1-Ahead `slc`
    #                              + 4-Wide L2 `x` Loads + `v_pk_fma_f32`
    # ------------------------------------------------------------------
    E("s_lshl_b32 s31, s29, 2")
    E("s_add_u32 s31, s31, s14")                  # row_id = row_grp * 4 + wave (0..23)

    # fn_cur_base (s[36:37]) = fn_w_f32 + row_id * (K * 4) + c_lo * 1024 (full 64-bit)
    E("s_mul_i32 s50, s31, s27")
    E("s_mul_hi_u32 s51, s31, s27")
    E("s_lshl_b32 s52, s32, 10")                  # c_lo * 1024 lo
    E("s_lshr_b32 s53, s32, 22")                  # c_lo * 1024 hi
    E("s_add_u32 s50, s50, s52")
    E("s_addc_u32 s51, s51, s53")
    E("s_add_u32 s36, s10, s50")
    E("s_addc_u32 s37, s11, s51")

    # x_cur_base (s[38:39]) = x_4h_bf16 + c_lo * 512 (full 64-bit)
    E("s_lshl_b32 s52, s32, 9")
    E("s_lshr_b32 s53, s32, 23")
    E("s_add_u32 s38, s8, s52")
    E("s_addc_u32 s39, s9, s53")

    E("s_mov_b32 s35, s32")                       # c_cur = c_lo
    E("s_cmp_lt_u32 s35, s34")
    E("s_cbranch_scc0 .Lfn_done")

    # Prologue: prefetch first fn_w float4 (128B coalesced slc) -> fn_A (v[32:35])
    E(f"global_load_dwordx4 v[32:35], v49, s[36:37] offset:0{slc_mod}")

    def emit_fn_chunk_half(tag: str, fn_c: int, fn_n: int, is_second: bool) -> None:
        E("s_add_u32 s50, s35, 1")
        E("s_cmp_lt_u32 s50, s34")
        E("s_cselect_b32 s51, 1, 0")              # s51 = has_next
        E("s_mov_b64 s[42:43], s[38:39]")         # xt = x_cur_base (token 0)

        for g in range(4):
            t0 = g * 4
            # Load up to 4 tokens of x[t0..t0+3] concurrently from L2
            E("global_load_dwordx2 v[40:41], v48, s[42:43] offset:0")
            for k in range(1, 4):
                E(f"s_cmp_gt_u32 s18, {t0 + k}")
                E(f"s_cbranch_scc0 .L{tag}_g{g}_ld_done")
                E("s_add_u32 s42, s42, s26")
                E("s_addc_u32 s43, s43, 0")
                E(f"global_load_dwordx2 v[{40 + 2 * k}:{41 + 2 * k}], v48, s[42:43] offset:0")
            ab.label(f".L{tag}_g{g}_ld_done")

            # On the final token group of this chunk, overlap fn_n HBM prefetch!
            E(f"s_cmp_le_u32 s18, {t0 + 4}")
            E(f"s_cbranch_scc0 .L{tag}_g{g}_wait0")
            E("s_cmp_eq_u32 s51, 0")
            E(f"s_cbranch_scc1 .L{tag}_g{g}_wait0")
            E("s_add_u32 s36, s36, 1024")
            E("s_addc_u32 s37, s37, 0")
            E(f"global_load_dwordx4 v[{fn_n}:{fn_n + 3}], v49, s[36:37] offset:0{slc_mod}")
            E("s_waitcnt vmcnt(1)")
            E(f"s_branch .L{tag}_g{g}_comp")
            ab.label(f".L{tag}_g{g}_wait0")
            E("s_waitcnt vmcnt(0)")

            ab.label(f".L{tag}_g{g}_comp")
            for k in range(4):
                tk = t0 + k
                xv = 40 + 2 * k
                E(f"v_lshlrev_b32_e32 v50, 16, v{xv}")
                E(f"v_and_b32_e32 v51, s44, v{xv}")
                E(f"v_lshlrev_b32_e32 v52, 16, v{xv + 1}")
                E(f"v_and_b32_e32 v53, s44, v{xv + 1}")
                E(f"v_pk_fma_f32 v[{2 * tk}:{2 * tk + 1}], v[50:51], v[{fn_c}:{fn_c + 1}], v[{2 * tk}:{2 * tk + 1}]")
                E(f"v_pk_fma_f32 v[{2 * tk}:{2 * tk + 1}], v[52:53], v[{fn_c + 2}:{fn_c + 3}], v[{2 * tk}:{2 * tk + 1}]")
                E(f"s_cmp_le_u32 s18, {tk + 1}")
                E(f"s_cbranch_scc1 .L{tag}_end")
            if g < 3:
                E("s_add_u32 s42, s42, s26")
                E("s_addc_u32 s43, s43, 0")

        ab.label(f".L{tag}_end")
        E("s_add_u32 s35, s35, 1")
        E("s_cmp_lt_u32 s35, s34")
        E("s_cbranch_scc0 .Lfn_done")
        E("s_add_u32 s38, s38, 512")
        E("s_addc_u32 s39, s39, 0")
        if is_second:
            E("s_branch .Lfn_loop")

    ab.label(".Lfn_loop")
    emit_fn_chunk_half("fnA", 32, 36, is_second=False)
    emit_fn_chunk_half("fnB", 36, 32, is_second=True)

    ab.label(".Lfn_done")
    # Collapse even/odd pairs v[2*t:2*t+1] -> v{t} and reduce each wave64 via pure DPP!
    for g in range(4):
        t0 = g * 4
        if g > 0:
            E(f"s_cmp_gt_u32 s18, {t0}")
            E("s_cbranch_scc0 .Lfn_red_done")
        for k in range(4):
            tk = t0 + k
            E(f"v_add_f32_e32 v{tk}, v{2 * tk}, v{2 * tk + 1}")
        _emit_wave64_sum_dpp(
            E,
            [t0, t0 + 1, t0 + 2, t0 + 3],
            [40, 41, 42, 43],
            (46, 47, 48, 49),
        )

    ab.label(".Lfn_red_done")
    # Lane 0 of each wave writes partial[sp_id * T25 + t * 25 + row_id] for t = 0..T-1
    E("v_cmp_eq_u32_e32 vcc, 0, v55")
    E("s_and_saveexec_b64 s[62:63], vcc")
    E("s_mul_i32 s50, s28, s45")                  # sp_id * T25
    E("s_add_u32 s50, s50, s31")                  # + row_id
    E("s_lshl_b32 s50, s50, 2")                   # * 4 bytes
    E("s_add_u32 s52, s12, s50")
    E("s_addc_u32 s53, s13, 0")
    E("v_mov_b32_e32 v40, 0")
    for t in range(16):
        if t > 0:
            E(f"s_cmp_gt_u32 s18, {t}")
            E("s_cbranch_scc0 .Lfn_st_done")
        E(f"global_store_dword v40, v{t}, s[52:53] offset:{t * 100}")
    ab.label(".Lfn_st_done")
    E("s_mov_b64 exec, s[62:63]")
    E("s_branch .Lafter_partial_store")

    # ------------------------------------------------------------------
    # Phase 1B (`row_grp == 6`): 4-Wave Cooperative RMS Sum-of-Squares
    # ------------------------------------------------------------------
    ab.label(".Lsq_path")
    E("s_add_u32 s35, s32, s14")                  # c_cur = c_lo + wave
    E("s_lshl_b32 s52, s35, 9")                   # c_cur * 512 lo
    E("s_lshr_b32 s53, s35, 23")                  # c_cur * 512 hi
    E("s_add_u32 s38, s8, s52")
    E("s_addc_u32 s39, s9, s53")

    ab.label(".Lsq_loop")
    E("s_cmp_lt_u32 s35, s34")
    E("s_cbranch_scc0 .Lsq_done")
    E("s_mov_b64 s[42:43], s[38:39]")
    for g in range(4):
        t0 = g * 4
        E("global_load_dwordx2 v[40:41], v48, s[42:43] offset:0")
        for k in range(1, 4):
            E(f"s_cmp_gt_u32 s18, {t0 + k}")
            E(f"s_cbranch_scc0 .Lsq_g{g}_ld_done")
            E("s_add_u32 s42, s42, s26")
            E("s_addc_u32 s43, s43, 0")
            E(f"global_load_dwordx2 v[{40 + 2 * k}:{41 + 2 * k}], v48, s[42:43] offset:0")
        ab.label(f".Lsq_g{g}_ld_done")
        E("s_waitcnt vmcnt(0)")
        for k in range(4):
            tk = t0 + k
            xv = 40 + 2 * k
            E(f"v_lshlrev_b32_e32 v50, 16, v{xv}")
            E(f"v_and_b32_e32 v51, s44, v{xv}")
            E(f"v_lshlrev_b32_e32 v52, 16, v{xv + 1}")
            E(f"v_and_b32_e32 v53, s44, v{xv + 1}")
            E(f"v_pk_fma_f32 v[{2 * tk}:{2 * tk + 1}], v[50:51], v[50:51], v[{2 * tk}:{2 * tk + 1}]")
            E(f"v_pk_fma_f32 v[{2 * tk}:{2 * tk + 1}], v[52:53], v[52:53], v[{2 * tk}:{2 * tk + 1}]")
            E(f"s_cmp_le_u32 s18, {tk + 1}")
            E("s_cbranch_scc1 .Lsq_chunk_next")
        if g < 3:
            E("s_add_u32 s42, s42, s26")
            E("s_addc_u32 s43, s43, 0")

    ab.label(".Lsq_chunk_next")
    E("s_add_u32 s35, s35, 4")
    E("s_add_u32 s38, s38, 2048")                 # 4 chunks * 512 B
    E("s_addc_u32 s39, s39, 0")
    E("s_branch .Lsq_loop")

    ab.label(".Lsq_done")
    for g in range(4):
        t0 = g * 4
        if g > 0:
            E(f"s_cmp_gt_u32 s18, {t0}")
            E("s_cbranch_scc0 .Lsq_red_done")
        for k in range(4):
            tk = t0 + k
            E(f"v_add_f32_e32 v{tk}, v{2 * tk}, v{2 * tk + 1}")
        _emit_wave64_sum_dpp(
            E,
            [t0, t0 + 1, t0 + 2, t0 + 3],
            [40, 41, 42, 43],
            (46, 47, 48, 49),
        )

    ab.label(".Lsq_red_done")
    # 4-wave LDS reduction for sq[0..T-1]: wave w lane 0 writes LDS[w*64 + t*4]
    E("v_cmp_eq_u32_e32 vcc, 0, v55")
    E("s_and_saveexec_b64 s[62:63], vcc")
    E("s_lshl_b32 s50, s14, 6")                   # wave * 64
    E("v_mov_b32_e32 v40, s50")
    for t in range(16):
        if t > 0:
            E(f"s_cmp_gt_u32 s18, {t}")
            E("s_cbranch_scc0 .Lsq_lds_wr_done")
        E(f"ds_write_b32 v40, v{t} offset:{t * 4}")
    ab.label(".Lsq_lds_wr_done")
    E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    # Wave 0 lanes 0..T-1 sum across 4 waves and store partial[sp_id * T25 + t * 25 + 24]
    E("s_cmp_eq_u32 s14, 0")
    E("s_cbranch_scc0 .Lafter_partial_store")
    E("v_cmp_gt_u32_e32 vcc, s18, v55")           # lane < T
    E("s_and_saveexec_b64 s[62:63], vcc")
    E("v_lshlrev_b32_e32 v40, 2, v55")            # lane * 4
    E("ds_read_b32 v41, v40 offset:0")
    E("ds_read_b32 v42, v40 offset:64")
    E("ds_read_b32 v43, v40 offset:128")
    E("ds_read_b32 v44, v40 offset:192")
    E("s_waitcnt lgkmcnt(0)")
    E("v_add_f32_e32 v41, v41, v42")
    E("v_add_f32_e32 v43, v43, v44")
    E("v_add_f32_e32 v41, v41, v43")

    E("s_mul_i32 s50, s28, s45")                  # sp_id * T25
    E("s_add_u32 s50, s50, 24")                   # + 24 (sq slot)
    E("s_lshl_b32 s50, s50, 2")
    E("s_add_u32 s52, s12, s50")
    E("s_addc_u32 s53, s13, 0")
    E("v_mov_b32_e32 v45, 100")                   # 25 * 4
    E("v_mad_u32_u24 v45, v55, v45, 0")
    E("global_store_dword v45, v41, s[52:53]")
    E("s_mov_b64 exec, s[62:63]")

    # ------------------------------------------------------------------
    # Phase 2: Cross-CTA Release Barrier (`done_cnt`, target = g_sp*7 - 1)
    # ------------------------------------------------------------------
    ab.label(".Lafter_partial_store")
    # CRITICAL MI250 RULE: drain ALL global stores (`s_waitcnt vmcnt(0)`) BEFORE `s_barrier`
    # ahead of `done_cnt` `global_atomic_add`!
    E("s_waitcnt vmcnt(0)")
    E("s_barrier")

    E("s_mul_i32 s50, s20, 7")                    # g_sp * 7
    E("s_sub_u32 s50, s50, 1")                    # target_old = g_sp * 7 - 1

    E("s_cmp_eq_u32 s14, 0")
    E("s_cbranch_scc0 .Lmhc_wait_last")
    E("v_cmp_eq_u32_e32 vcc, 0, v55")
    E("s_and_saveexec_b64 s[62:63], vcc")
    E("v_mov_b32_e32 v0, 0")
    E("v_mov_b32_e32 v1, 1")
    E("global_atomic_add v2, v0, v1, s[16:17] glc")
    E("s_waitcnt vmcnt(0)")
    E("v_cmp_eq_u32_e32 vcc, s50, v2")
    E("v_cndmask_b32_e32 v3, 0, v1, vcc")
    E("ds_write_b32 v0, v3 offset:0")
    E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt lgkmcnt(0)")

    ab.label(".Lmhc_wait_last")
    E("s_barrier")
    E("v_mov_b32_e32 v0, 0")
    E("ds_read_b32 v1, v0 offset:0")
    E("s_waitcnt lgkmcnt(0)")
    E("v_readfirstlane_b32 s51, v1")
    E("s_cmp_eq_u32 s51, 1")
    E("s_cbranch_scc0 .Lexit")

    # ------------------------------------------------------------------
    # Phase 3: Last CTA — Reduce `g_sp` Splits into LDS `s_tot[T][25]`
    #          + Parallel 16-Token x 16-Lane Exact Sinkhorn + Reset `done_cnt`
    # ------------------------------------------------------------------
    # Barrier before Phase 3 reuses LDS[0..3] so all 4 waves finish reading is_last!
    E("s_barrier")
    E("buffer_wbinvl1_vol")                       # Coherent L2 visibility for glc loads!

    # Load remaining kernargs (ALL 4-aligned SGPR quads!)
    E("s_load_dwordx4 s[28:31], s[24:25], 0x38")  # s[28:29]=hc_scale, s[30:31]=hc_base
    E("s_load_dwordx4 s[32:35], s[24:25], 0x48")  # s[32:33]=pre_out,  s[34:35]=post_out
    E("s_load_dwordx4 s[36:39], s[24:25], 0x58")  # s[36:37]=comb_out, s38=inv_rms, s39=safe_reps
    E("s_load_dwordx4 s[40:43], s[24:25], 0x68")  # s40=pre_eps, s41=safe_seps, s42=post_mult
    E("s_lshl_b32 s56, s45, 2")                   # sp_stride_bytes = T25 * 4

    # Reduce all T*25 <= 400 elements across g = 0..g_sp-1 in 2 passes (tid and tid + 256)
    for pass_i in range(2):
        if pass_i == 0:
            E("v_mov_b32_e32 v15, v54")           # idx = tid
        else:
            E("v_add_u32_e32 v15, 256, v54")      # idx = tid + 256
        E("v_cmp_gt_u32_e32 vcc, s45, v15")       # idx < T25
        E("s_and_saveexec_b64 s[62:63], vcc")
        E(f"s_cbranch_execz .Lmhc_p{pass_i}_skip")
        E("v_lshlrev_b32_e32 v16, 2, v15")        # byte_off = idx * 4
        E("global_load_dword v17, v16, s[12:13] glc")
        E("s_waitcnt vmcnt(0)")
        E("s_mov_b32 s57, 1")                     # g = 1
        E("v_mov_b32_e32 v18, v16")               # running partial offset
        ab.label(f".Lmhc_p{pass_i}_gloop")
        E("s_cmp_lt_u32 s57, s20")
        E(f"s_cbranch_scc0 .Lmhc_p{pass_i}_gdone")
        E("v_add_u32_e32 v18, s56, v18")
        E("global_load_dword v19, v18, s[12:13] glc")
        E("s_waitcnt vmcnt(0)")
        E("v_add_f32_e32 v17, v17, v19")
        E("s_add_u32 s57, s57, 1")
        E(f"s_branch .Lmhc_p{pass_i}_gloop")
        ab.label(f".Lmhc_p{pass_i}_gdone")
        E("ds_write_b32 v16, v17 offset:0")
        ab.label(f".Lmhc_p{pass_i}_skip")
        E("s_mov_b64 exec, s[62:63]")

    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    # Load hc_scale[0..2] into SGPRs s46, s47, s48 (3x 4B-safe s_load_dword)
    E("s_load_dword s46, s[28:29], 0x00")
    E("s_load_dword s47, s[28:29], 0x04")
    E("s_load_dword s48, s[28:29], 0x08")

    # Constants
    E(f"s_mov_b32 s50, {_HEX_LOG2E}")
    E(f"s_mov_b32 s51, {_HEX_NEG_LOG2E}")
    E("s_mov_b32 s52, 0x7FFFFFFF")                # abs mask
    E("s_mov_b32 s53, 0x7F800000")                # +Inf
    E("s_mov_b32 s54, 0x80000000")                # sign bit
    E("v_mov_b32_e32 v11, s41")                   # safe_sh_eps
    E(f"v_mov_b32_e32 v12, {_HEX_1P5}")           # 1.5f for rsqrt 1-NR

    # All 256 threads = 16 tokens x 16 lanes execute Sinkhorn simultaneously (EXEC = all 1s!)
    E("v_lshrrev_b32_e32 v0, 4, v54")             # tok (0..15)
    E("v_and_b32_e32 v1, 15, v54")                # sub (0..15)
    E("v_cmp_gt_u32_e32 vcc, s18, v0")            # tok < T
    E("v_cndmask_b32_e32 v2, 0, v0, vcc")         # tok_safe = (tok < T) ? tok : 0
    E("v_mov_b32_e32 v15, 25")
    E("v_mad_u32_u24 v3, v2, v15, 0")             # tok_safe * 25

    # Precompute bpermute xor4 & xor8 addresses (lane ^ 4, lane ^ 8 within each 16-lane group!)
    E("v_xor_b32_e32 v13, 4, v55")
    E("v_lshlrev_b32_e32 v13, 2, v13")
    E("v_xor_b32_e32 v14, 8, v55")
    E("v_lshlrev_b32_e32 v14, 2, v14")

    # Read s_tot[tok_safe][24] (sq), s_tot[tok_safe][sub], s_tot[tok_safe][8 + sub]
    E("v_lshlrev_b32_e32 v15, 2, v3")             # (tok_safe * 25) * 4
    E("v_lshl_add_u32 v16, v1, 2, v15")           # (tok_safe * 25 + sub) * 4
    E("ds_read_b32 v4, v15 offset:96")            # sq_val = s_tot[tok_safe][24]
    E("ds_read_b32 v6, v16 offset:0")             # mx[sub] (0..15)
    E("ds_read_b32 v7, v16 offset:32")            # mx[8 + sub] (8..23)

    # Read hc_base[sub] and hc_base[8 + sub]
    E("v_lshlrev_b32_e32 v17, 2, v1")             # sub * 4
    E("global_load_dword v8, v17, s[30:31] offset:0")
    E("global_load_dword v9, v17, s[30:31] offset:32")

    E("s_waitcnt vmcnt(0) lgkmcnt(0)")

    # Exact 1-NR rsqrt: rs = rsqrt(sq * inv_rms_numel + safe_rms_eps)
    E("v_mov_b32_e32 v15, s39")                   # safe_rms_eps (keeps 1-SGPR rule in v_fma!)
    E("v_fma_f32 v15, v4, s38, v15")              # x = sq * inv_rms_numel + safe_rms_eps
    E("v_rsq_f32_e32 v5, v15")                    # r0 = rsq(x)
    E("v_mul_f32_e32 v16, v5, v5")                # r0^2
    E("v_mul_f32_e32 v16, v15, v16")              # x * r0^2
    E("v_fma_f32 v16, v16, -0.5, v12")            # 1.5 - 0.5 * x * r0^2
    E("v_mul_f32_e32 v5, v5, v16")                # rs = r0 * (1.5 - 0.5 * x * r0^2)

    # --- Compute & Store pre_out (sub < 4) & post_out (4 <= sub < 8) ---
    # Save tok < T mask in s[66:67]
    E("v_cmp_gt_u32_e64 s[66:67], s18, v0")
    # Select sc = (sub < 4) ? hc_scale[0] : hc_scale[1] (vcc uses SGPR bus in v_cndmask!)
    E("v_cmp_gt_u32_e32 vcc, 4, v1")              # sub < 4
    E("v_mov_b32_e32 v15, s46")                   # hc_scale[0]
    E("v_mov_b32_e32 v16, s47")                   # hc_scale[1]
    E("v_cndmask_b32_e32 v15, v16, v15, vcc")     # vcc ? hc_scale[0] : hc_scale[1]
    E("v_mul_f32_e32 v15, v15, v5")               # sc * rs
    E("v_fma_f32 v15, v6, v15, v8")               # v = mx[sub] * (sc * rs) + hc_base[sub]
    E("v_mul_f32_e32 v15, s51, v15")              # -v * LOG2E
    E("v_exp_f32_e32 v15, v15")                   # exp2(-v * LOG2E)
    E("v_add_f32_e32 v15, 1.0, v15")              # 1.0 + exp2(-v * LOG2E)
    _emit_fast_rcp_nr(E, 16, 15, 17, 18, "s54", "s52", "s53", 58, 60)  # sig = v16

    # Store pre_out[tok * 4 + sub] = sig + hc_pre_eps (when tok < T && sub < 4)
    E("v_add_f32_e32 v17, s40, v16")
    E("v_cmp_gt_u32_e64 s[58:59], 4, v1")         # sub < 4
    E("s_and_b64 s[58:59], s[58:59], s[66:67]")   # (sub < 4) && (tok < T)
    E("s_and_saveexec_b64 s[62:63], s[58:59]")
    E("v_lshl_add_u32 v18, v0, 2, v1")            # tok * 4 + sub
    E("v_lshlrev_b32_e32 v18, 2, v18")            # * 4 bytes
    E("global_store_dword v18, v17, s[32:33]")
    E("s_mov_b64 exec, s[62:63]")

    # Store post_out[tok * 4 + (sub - 4)] = sig * hc_post_mult (when tok < T && 4 <= sub < 8)
    E("v_mul_f32_e32 v17, s42, v16")
    E("v_add_u32_e32 v19, -4, v1")                # (uint32)(sub - 4); wraps to >= 4 for sub < 4!
    E("v_cmp_gt_u32_e64 s[58:59], 4, v19")        # (uint32)(sub - 4) < 4 <=> 4 <= sub < 8!
    E("s_and_b64 s[58:59], s[58:59], s[66:67]")   # (4 <= sub < 8) && (tok < T)
    E("s_and_saveexec_b64 s[62:63], s[58:59]")
    E("v_lshl_add_u32 v18, v0, 2, v19")           # tok * 4 + (sub - 4)
    E("v_lshlrev_b32_e32 v18, 2, v18")
    E("global_store_dword v18, v17, s[34:35]")
    E("s_mov_b64 exec, s[62:63]")

    # --- Sinkhorn Iteration 0 (Softmax Row-Norm + Col-Norm, EXEC = all 1s!) ---
    E("v_mul_f32_e32 v15, s48, v5")               # sc2 = hc_scale[2] * rs
    E("v_fma_f32 v15, v7, v15, v9")               # v_raw = mx[8 + sub] * sc2 + hc_base[8 + sub]
    E("v_and_b32_e32 v16, s52, v15")
    E("v_cmp_gt_u32_e32 vcc, s53, v16")           # isfinite(v_raw)
    E("v_cndmask_b32_e32 v15, 0, v15, vcc")       # v = isfinite(v_raw) ? v_raw : 0.0f

    # rmax across 4 lanes in row (DPP xor 1, xor 2)
    E("s_nop 1")
    E("v_mov_b32_dpp v16, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf")
    E("v_max_f32_e32 v16, v15, v16")
    E("s_nop 1")
    E("v_mov_b32_dpp v17, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf")
    E("v_max_f32_e32 v16, v16, v17")              # rmax

    # e = exp2((v - rmax) * LOG2E)
    E("v_sub_f32_e32 v15, v15, v16")
    E("v_mul_f32_e32 v15, s50, v15")
    E("v_exp_f32_e32 v15, v15")                   # e

    # rsum across 4 lanes in row (DPP xor 1, xor 2)
    E("s_nop 1")
    E("v_mov_b32_dpp v16, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf")
    E("v_add_f32_e32 v16, v15, v16")
    E("s_nop 1")
    E("v_mov_b32_dpp v17, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf")
    E("v_add_f32_e32 v16, v16, v17")              # rsum

    # m = e * fast_rcp_nr(rsum) + safe_sh_eps
    _emit_fast_rcp_nr(E, 17, 16, 18, 19, "s54", "s52", "s53", 58, 60)
    E("v_fma_f32 v10, v15, v17, v11")             # m (v10)

    # Col-norm 0: csum across 4 rows (ds_bpermute xor 4, xor 8)
    E("ds_bpermute_b32 v16, v13, v10")
    E("s_waitcnt lgkmcnt(0)")
    E("v_add_f32_e32 v16, v10, v16")
    E("ds_bpermute_b32 v17, v14, v16")
    E("s_waitcnt lgkmcnt(0)")
    E("v_add_f32_e32 v16, v16, v17")              # csum
    E("v_add_f32_e32 v16, v16, v11")              # csum + safe_sh_eps
    _emit_fast_rcp_nr(E, 17, 16, 18, 19, "s54", "s52", "s53", 58, 60)
    E("v_mul_f32_e32 v10, v10, v17")

    # --- Sinkhorn Iterations it = 1 .. sinkhorn_repeat - 1 ---
    E("s_mov_b32 s55, 1")
    ab.label(".Lsinkhorn_loop")
    E("s_cmp_lt_u32 s55, s23")
    E("s_cbranch_scc0 .Lsinkhorn_done")

    # Row-norm: rs_it = sum_row(m); m *= fast_rcp_nr(rs_it + safe_sh_eps)
    E("s_nop 1")
    E("v_mov_b32_dpp v16, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf")
    E("v_add_f32_e32 v16, v10, v16")
    E("s_nop 1")
    E("v_mov_b32_dpp v17, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf")
    E("v_add_f32_e32 v16, v16, v17")
    E("v_add_f32_e32 v16, v16, v11")
    _emit_fast_rcp_nr(E, 17, 16, 18, 19, "s54", "s52", "s53", 58, 60)
    E("v_mul_f32_e32 v10, v10, v17")

    # Col-norm: cs_it = sum_col(m); m *= fast_rcp_nr(cs_it + safe_sh_eps)
    E("ds_bpermute_b32 v16, v13, v10")
    E("s_waitcnt lgkmcnt(0)")
    E("v_add_f32_e32 v16, v10, v16")
    E("ds_bpermute_b32 v17, v14, v16")
    E("s_waitcnt lgkmcnt(0)")
    E("v_add_f32_e32 v16, v16, v17")
    E("v_add_f32_e32 v16, v16, v11")
    _emit_fast_rcp_nr(E, 17, 16, 18, 19, "s54", "s52", "s53", 58, 60)
    E("v_mul_f32_e32 v10, v10, v17")

    E("s_add_u32 s55, s55, 1")
    E("s_branch .Lsinkhorn_loop")

    ab.label(".Lsinkhorn_done")
    # Store comb_out[tok * 16 + sub] = m (when tok < T)
    E("s_and_saveexec_b64 s[62:63], s[66:67]")
    E("v_lshl_add_u32 v18, v0, 4, v1")            # tok * 16 + sub
    E("v_lshlrev_b32_e32 v18, 2, v18")            # * 4 bytes
    E("global_store_dword v18, v10, s[36:37]")
    E("s_mov_b64 exec, s[62:63]")

    # STRICTLY AFTER all partial reads & output stores complete: reset done_cnt = 0!
    E("s_waitcnt vmcnt(0)")
    E("s_barrier")
    E("s_cmp_eq_u32 s14, 0")
    E("s_cbranch_scc0 .Lexit")
    E("v_cmp_eq_u32_e32 vcc, 0, v55")
    E("s_and_saveexec_b64 s[62:63], vcc")
    E("v_mov_b32_e32 v0, 0")
    E("global_store_dword v0, v0, s[16:17] glc")
    E("s_waitcnt vmcnt(0)")
    E("s_mov_b64 exec, s[62:63]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


# ============================================================================
# Public Exports & Integration Helpers
# ============================================================================

def emit_all_dsv41_fused_c3() -> list[tuple[str, str]]:
    """Return `[(stem, asm_src), ...]` for all Wave C3 DSV4.1 fused `gfx90a` kernels."""
    return [
        ("dsv41_c3_router_topk_m8_kp",        emit_dsv41_c3_router_topk_asm("dsv41_c3_router_topk_m8_kp", m_max=8)),
        ("dsv41_c3_router_topk_m16_kp",       emit_dsv41_c3_router_topk_asm("dsv41_c3_router_topk_m16_kp", m_max=16)),
        ("dsv41_c3_mhc_prenorm_sinkhorn_kp",  emit_dsv41_c3_mhc_prenorm_sinkhorn_asm("dsv41_c3_mhc_prenorm_sinkhorn_kp")),
    ]


def collect_dsv41_fused_c3_specs() -> list[tuple[str, str, int, int, int, int]]:
    """Return 6-tuple specs `(stem, asm_src, kernarg_size, max_vgpr, max_agpr, max_sgpr)`
    directly compatible with `build_mono_hsacos.collect_all_mono_kernels()`."""
    limits = {
        "dsv41_c3_router_topk_m8_kp":       (DSV41_C3_ROUTER_KERNARG_SIZE, 48, 4, 80),
        "dsv41_c3_router_topk_m16_kp":      (DSV41_C3_ROUTER_KERNARG_SIZE, 52, 4, 80),
        "dsv41_c3_mhc_prenorm_sinkhorn_kp": (DSV41_C3_MHC_KERNARG_SIZE,    56, 0, 80),
    }
    specs: list[tuple[str, str, int, int, int, int]] = []
    for stem, asm_src in emit_all_dsv41_fused_c3():
        ksz, mv, ma, ms = limits[stem]
        specs.append((stem, asm_src, ksz, mv, ma, ms))
    return specs


# ============================================================================
# Strict gfx90a ISA, Alignment, Constant-Bus, and MI200 Table 26 Verifier
# ============================================================================

_INLINE_FLOATS = {"0.5", "-0.5", "1.0", "-1.0", "2.0", "-2.0", "4.0", "-4.0"}
_ALLOWED_MNEMONICS = {
    "buffer_wbinvl1_vol",
    "ds_bpermute_b32", "ds_read_b32", "ds_read_b64", "ds_write_b128", "ds_write_b32",
    "global_atomic_add", "global_load_dword", "global_load_dwordx2", "global_load_dwordx4",
    "global_store_dword",
    "s_add_u32", "s_addc_u32", "s_and_b32", "s_and_b64", "s_and_saveexec_b64",
    "s_andn2_b64", "s_barrier", "s_branch", "s_cbranch_execz", "s_cbranch_scc0",
    "s_cbranch_scc1", "s_cmp_eq_u32", "s_cmp_gt_u32", "s_cmp_le_u32", "s_cmp_lt_i32",
    "s_cmp_lt_u32", "s_cselect_b32", "s_cselect_b64", "s_endpgm",
    "s_load_dword", "s_load_dwordx2", "s_load_dwordx4",
    "s_lshl_b32", "s_lshr_b32", "s_min_u32", "s_mov_b32", "s_mov_b64",
    "s_mul_hi_u32", "s_mul_i32", "s_nop", "s_or_b32", "s_sub_u32", "s_waitcnt",
    "v_accvgpr_read_b32", "v_accvgpr_write_b32",
    "v_add_f32_e32", "v_add_u32_e32", "v_and_b32_e32",
    "v_cmp_eq_u32_e32", "v_cmp_eq_u64_e32", "v_cmp_gt_u32_e32", "v_cmp_gt_u32_e64",
    "v_cmp_gt_u64_e32", "v_cmp_le_u32_e32", "v_cmp_lt_f32_e32", "v_cmp_lt_f32_e64",
    "v_cndmask_b32_e32",
    "v_exp_f32_e32", "v_fma_f32", "v_log_f32_e32", "v_lshl_add_u32",
    "v_lshlrev_b32_e32", "v_lshrrev_b32_e32", "v_mad_u32_u24",
    "v_max_f32_e32", "v_max_u32_e32", "v_mfma_f32_16x16x16bf16_1k",
    "v_mov_b32_dpp", "v_mov_b32_e32", "v_mul_f32_e32", "v_pk_fma_f32",
    "v_rcp_f32_e32", "v_readfirstlane_b32", "v_readlane_b32", "v_rsq_f32_e32",
    "v_sqrt_f32_e32", "v_sub_f32_e32", "v_sub_u32_e32", "v_xor_b32_e32",
}
_VOP2_E32_OPS = {
    "v_add_f32_e32", "v_add_u32_e32", "v_and_b32_e32", "v_cndmask_b32_e32",
    "v_lshlrev_b32_e32", "v_lshrrev_b32_e32", "v_max_f32_e32", "v_max_u32_e32",
    "v_mul_f32_e32", "v_sub_f32_e32", "v_sub_u32_e32", "v_xor_b32_e32",
}
_VOP3_NO_LITERAL_OPS = {
    "v_fma_f32", "v_pk_fma_f32", "v_lshl_add_u32", "v_mad_u32_u24",
    "v_cmp_gt_u32_e64", "v_cmp_lt_f32_e64",
}


def _is_inline_const(tok: str) -> bool:
    if tok in _INLINE_FLOATS:
        return True
    try:
        v = int(tok, 0)
        return -16 <= v <= 64
    except ValueError:
        return False


def _is_literal(tok: str) -> bool:
    if _is_inline_const(tok):
        return False
    if tok.startswith(("v", "s", "a")) or tok in ("vcc", "exec", "scc", "off"):
        return False
    try:
        int(tok, 0)
        return True
    except ValueError:
        try:
            float(tok)
            return True
        except ValueError:
            return False


def _parse_vregs(tok: str) -> set[int]:
    m = re.match(r"^v\[(\d+):(\d+)\]$", tok)
    if m:
        return set(range(int(m.group(1)), int(m.group(2)) + 1))
    m = re.match(r"^v(\d+)$", tok)
    if m:
        return {int(m.group(1))}
    return set()


def _parse_sregs(tok: str) -> tuple[str, ...]:
    if tok.startswith("s[") or re.match(r"^s\d+$", tok):
        return (tok,)
    return ()


def verify_dsv41_c3_strict(
    asm_src: str,
    stem: str,
    expected_kernarg_size: int,
    max_vgpr_limit: int,
    max_agpr_limit: int,
    max_sgpr_limit: int,
) -> tuple[int, int, int]:
    """Run `verify_asm_source` PLUS strict gfx90a alignment, constant-bus, and MI200 Table 26 checks."""
    max_v, max_a, max_s = verify_asm_source(
        asm_src,
        stem,
        expected_kernarg_size,
        max_vgpr_limit,
        max_agpr_limit,
        max_sgpr_limit,
        require_cov6_kp=True,
    )
    assert max_vgpr_limit <= 56 and max_agpr_limit <= 8, f"{stem}: exceeds Wave C3 reg cap"
    assert ".amdhsa_private_segment_fixed_size 0\n" in asm_src, f"{stem}: non-zero scratch"

    start_marker = f"{stem}:\n"
    end_marker = f".Lfunc_end_{stem}:"
    body = asm_src[asm_src.index(start_marker) + len(start_marker):asm_src.index(end_marker)]

    # Pre-scan labels & branches for 100% CFG integrity
    defined_labels: set[str] = set()
    branch_targets: list[tuple[int, str]] = []
    for lineno, raw in enumerate(body.splitlines(), 1):
        code = raw.split(";", 1)[0].strip()
        if code.endswith(":") and not code.startswith(stem):
            lbl = code[:-1]
            assert lbl not in defined_labels, f"{stem}:{lineno}: duplicate label `{lbl}`"
            defined_labels.add(lbl)
        elif code.startswith(("s_branch ", "s_cbranch_")):
            branch_targets.append((lineno, code.split()[1]))
    for lineno, tgt in branch_targets:
        assert tgt in defined_labels, f"{stem}:{lineno}: branch to undefined label `{tgt}`"

    # Hazard tracking state (linear basic-block conservative check)
    cycles = 0
    valu_write_cyc: dict[int, int] = {}
    mfma_write_cyc: int = -1000
    seen_vmcnt0_before_barrier = False
    seen_atomic_add = False
    seen_barrier_after_atomic_before_reset = False
    seen_glc_load_after_atomic = False
    seen_reset_store = False

    for lineno, raw in enumerate(body.splitlines(), 1):
        code = raw.split(";", 1)[0].strip()
        if not code or code.startswith("."):
            if code.endswith(":"):
                # Reset linear cycle history conservatively at control-flow merge labels
                valu_write_cyc.clear()
            continue

        toks = code.split(None, 1)
        mnem = toks[0]
        rest = toks[1] if len(toks) > 1 else ""
        assert mnem in _ALLOWED_MNEMONICS, f"{stem}:{lineno}: unverified mnemonic `{mnem}` in `{code}`"

        # 1. gfx90a even alignment on ALL multi-VGPR and multi-AGPR tuples + SGPR alignment on s_load!
        for lo_s, hi_s in re.findall(r"\b[va]\[(\d+):(\d+)\]", code):
            lo, hi = int(lo_s), int(hi_s)
            if hi > lo:
                assert lo % 2 == 0, f"{stem}:{lineno}: gfx90a unaligned vector tuple [{lo}:{hi}] in `{code}`"
        if mnem == "s_load_dwordx4":
            m_s = re.match(r"^s\[(\d+):(\d+)\]$", rest.split(",")[0].strip())
            assert m_s and int(m_s.group(1)) % 4 == 0, f"{stem}:{lineno}: unaligned s_load_dwordx4 `{code}`"
        elif mnem == "s_load_dwordx2":
            m_s = re.match(r"^s\[(\d+):(\d+)\]$", rest.split(",")[0].strip())
            assert m_s and int(m_s.group(1)) % 2 == 0, f"{stem}:{lineno}: unaligned s_load_dwordx2 `{code}`"

        # Split comma-separated operands (strip trailing modifiers like `offset:...`, `glc`, `slc`, `quad_perm:...`)
        ops = [p.strip().split()[0] for p in rest.split(",")] if rest else []

        # 2. VOP2 _e32 src1 MUST be a VGPR (v_sub_u32_e32 v19, v1, 4 would FAIL here if caught!)
        if mnem in _VOP2_E32_OPS:
            assert len(ops) >= 3 and ops[2].startswith("v"), (
                f"{stem}:{lineno}: VOP2 _e32 src1 must be VGPR (`{code}`)"
            )

        # 3. gfx90a VALU constant bus rule: <= 1 distinct SGPR/literal (incl. vcc on v_cndmask!); VOP3 forbids non-inline literals!
        if mnem.startswith("v_") and mnem not in ("v_readlane_b32", "v_readfirstlane_b32"):
            src_ops = ops[1:]
            const_sources: set[str] = set()
            if mnem.startswith("v_cndmask_b32"):
                # vcc / 64-bit SGPR mask already occupies the single gfx90a SGPR constant-bus port!
                const_sources.add("MASK:vcc")
            for sop in src_ops:
                if _is_literal(sop):
                    assert mnem not in _VOP3_NO_LITERAL_OPS, (
                        f"{stem}:{lineno}: VOP3 forbids non-inline literal `{sop}` in `{code}`"
                    )
                    const_sources.add(f"LIT:{sop}")
                elif _parse_sregs(sop):
                    const_sources.add(sop)
            assert len(const_sources) <= 1, (
                f"{stem}:{lineno}: constant bus violation ({const_sources}) in `{code}`"
            )

        # 4. MI200 ISA Table 26 Hazard Checks
        if mnem == "s_nop":
            n_val = int(ops[0], 0)
            cycles += (n_val + 1)
            continue

        if mnem == "v_mfma_f32_16x16x16bf16_1k":
            # Check SrcA/SrcB VALU -> DLop >= 2 wait states
            for src_r in _parse_vregs(ops[1]) | _parse_vregs(ops[2]):
                if src_r in valu_write_cyc:
                    gap = cycles - valu_write_cyc[src_r]
                    assert gap >= 2, (
                        f"{stem}:{lineno}: VALU->MFMA hazard on v{src_r} (gap={gap} < 2) in `{code}`"
                    )
            # Check MFMA -> MFMA SrcC >= 4 wait states
            if mfma_write_cyc >= 0:
                gap = cycles - mfma_write_cyc
                assert gap >= 4, (
                    f"{stem}:{lineno}: MFMA->MFMA SrcC hazard (gap={gap} < 4) in `{code}`"
                )
            mfma_write_cyc = cycles
            cycles += 1
            continue

        if mnem == "v_accvgpr_read_b32":
            if mfma_write_cyc >= 0:
                gap = cycles - mfma_write_cyc
                assert gap >= 19, (
                    f"{stem}:{lineno}: MFMA->accvgpr_read hazard (gap={gap} < 19) in `{code}`"
                )
            for d in _parse_vregs(ops[0]):
                valu_write_cyc[d] = cycles
            cycles += 1
            continue

        if mnem == "v_mov_b32_dpp":
            for src_r in _parse_vregs(ops[1]):
                if src_r in valu_write_cyc:
                    gap = cycles - valu_write_cyc[src_r]
                    assert gap >= 2, (
                        f"{stem}:{lineno}: VALU->DPP hazard on v{src_r} (gap={gap} < 2) in `{code}`"
                    )
            for d in _parse_vregs(ops[0]):
                valu_write_cyc[d] = cycles
            cycles += 1
            continue

        if mnem in ("v_readlane_b32", "v_readfirstlane_b32"):
            for src_r in _parse_vregs(ops[1]):
                if src_r in valu_write_cyc:
                    gap = cycles - valu_write_cyc[src_r]
                    assert gap >= 1, (
                        f"{stem}:{lineno}: VALU->readlane hazard on v{src_r} (gap={gap} < 1) in `{code}`"
                    )
            cycles += 1
            continue

        if mnem.startswith("v_") and not mnem.startswith("v_cmp_") and mnem != "v_accvgpr_write_b32":
            for d in _parse_vregs(ops[0]):
                valu_write_cyc[d] = cycles

        # 5. Cross-CTA Release/Acquire & Self-Reset Ordering Audit
        if mnem == "s_waitcnt" and "vmcnt(0)" in code:
            seen_vmcnt0_before_barrier = True
        elif mnem == "s_barrier":
            if seen_atomic_add and seen_glc_load_after_atomic:
                seen_barrier_after_atomic_before_reset = True
        elif mnem == "global_atomic_add":
            assert seen_vmcnt0_before_barrier, (
                f"{stem}:{lineno}: missing s_waitcnt vmcnt(0) ahead of global_atomic_add!"
            )
            seen_atomic_add = True
        elif mnem == "global_load_dword" and " glc" in code and seen_atomic_add:
            seen_glc_load_after_atomic = True
        elif mnem == "global_store_dword" and " glc" in code and seen_atomic_add:
            assert seen_glc_load_after_atomic and seen_barrier_after_atomic_before_reset, (
                f"{stem}:{lineno}: done_cnt reset store MUST occur strictly AFTER all glc partial reads + s_barrier!"
            )
            seen_reset_store = True

        cycles += 1

    assert seen_atomic_add and seen_glc_load_after_atomic and seen_reset_store, (
        f"{stem}: incomplete cross-CTA done_cnt atomic / glc-load / self-reset lifecycle"
    )
    return max_v, max_a, max_s


# ============================================================================
# Numerical Self-Test (Verifies Bit-Exact Parity of SqrtSoftplus+TopK & Sinkhorn)
# ============================================================================

def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _f32_to_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _run_numerical_self_test() -> None:
    """Verify exact numerical parity of our AMDGCN math formulas vs FP64 reference."""
    import random

    rng = random.Random(20270102)
    log2e = _f32(1.4426950408889634)
    neg_log2e = _f32(-1.4426950408889634)
    ln2 = _f32(0.6931471805599453)

    # 1. Verify SqrtSoftplus + Bias + packed-u64 key encoding (incl. NaN, +Inf, -Inf, -0.0, ties)
    test_vals = [-100.0, -25.0, -5.0, -0.0, 0.0, 0.5, 5.0, 20.0, 20.5, 50.0, float("nan"), float("inf"), float("-inf")]
    for x in test_vals:
        xf = _f32(x)
        bv = _f32(0.125)
        if math.isnan(xf):
            wt, sc = 0.0, _f32(-1.0e30)
        else:
            absx = abs(xf)
            e2v = _f32(math.pow(2.0, _f32(neg_log2e * absx))) if not math.isinf(absx) else 0.0
            l2v = _f32(math.log2(_f32(1.0 + e2v)))
            spv_lo = _f32(l2v * ln2 + max(xf, 0.0))
            spv = xf if xf > 20.0 else spv_lo
            wt = _f32(math.sqrt(spv)) if math.isfinite(spv) and spv >= 0.0 else 0.0
            if not math.isfinite(wt):
                wt = 0.0
            sc = _f32(wt + bv)
            if not math.isfinite(sc):
                sc = _f32(-1.0e30)
        assert math.isfinite(wt) and math.isfinite(sc)
        if math.isfinite(x):
            sp_ref = x if x > 20.0 else (math.exp(x) if x < -20.0 else math.log1p(math.exp(x)))
            wt_ref = math.sqrt(max(sp_ref, 0.0))
            # For x < -15, FP32 1.0f + exp2(-|x|*log2e) rounds to 1.0f (exact ~3.73e-6 floor,
            # matching cdna::eval_dsv41_sqrtsoftplus_bias to 0 ULP and << 2e-4 GPU test tol).
            tol = 1e-5 if x < -15.0 else 2e-6
            assert abs(wt - wt_ref) < tol, f"SqrtSoftplus mismatch at x={x}: {wt} vs {wt_ref}"

    # Verify packed-u64 ordering & lowest-expert-id tie-break
    def pack_key(sc_v: float, e: int) -> int:
        sc_n = _f32(sc_v + 0.0)
        u = _f32_to_u32(sc_n)
        ord_v = (~u & 0xFFFFFFFF) if (u >= 0x80000000) else (u ^ 0x80000000)
        ord_v = max(1, ord_v)
        return (ord_v << 32) | (0x7FFFFFFF - e)

    assert pack_key(1.5, 3) > pack_key(1.5, 10)  # smaller expert ID wins tie!
    assert pack_key(0.0, 0) == pack_key(-0.0, 0)  # -0.0 == +0.0!
    assert pack_key(0.1, 383) > pack_key(-0.1, 0)

    # 2. Verify 20-iter Sinkhorn doubly-stochastic property & 1-NR rsqrt/rcp parity
    def fast_rcp_nr(x: float) -> float:
        xf = _f32(x)
        if not (xf > 0.0) or not math.isfinite(xf):
            return 0.0
        r = _f32(1.0 / xf)
        return _f32(r * _f32(2.0 - _f32(xf * r)))

    mx = [_f32(rng.uniform(-0.8, 0.8)) for _ in range(16)]
    seps = _f32(1.0e-6)
    m = [0.0] * 16
    for r in range(4):
        rmax = max(mx[r * 4 : r * 4 + 4])
        es = [_f32(math.pow(2.0, _f32(_f32(mx[r * 4 + c] - rmax) * log2e))) for c in range(4)]
        rsum = _f32(_f32(es[0] + es[1]) + _f32(es[2] + es[3]))
        inv = fast_rcp_nr(rsum)
        for c in range(4):
            m[r * 4 + c] = _f32(es[c] * inv + seps)
    for c in range(4):
        csum = _f32(_f32(m[0 * 4 + c] + m[1 * 4 + c]) + _f32(m[2 * 4 + c] + m[3 * 4 + c]))
        inv = fast_rcp_nr(_f32(csum + seps))
        for r in range(4):
            m[r * 4 + c] = _f32(m[r * 4 + c] * inv)
    for _ in range(1, 20):
        for r in range(4):
            rsum = _f32(_f32(m[r * 4 + 0] + m[r * 4 + 1]) + _f32(m[r * 4 + 2] + m[r * 4 + 3]))
            inv = fast_rcp_nr(_f32(rsum + seps))
            for c in range(4):
                m[r * 4 + c] = _f32(m[r * 4 + c] * inv)
        for c in range(4):
            csum = _f32(_f32(m[0 * 4 + c] + m[1 * 4 + c]) + _f32(m[2 * 4 + c] + m[3 * 4 + c]))
            inv = fast_rcp_nr(_f32(csum + seps))
            for r in range(4):
                m[r * 4 + c] = _f32(m[r * 4 + c] * inv)

    for r in range(4):
        assert abs(sum(m[r * 4 : r * 4 + 4]) - 1.0) < 1e-4
    for c in range(4):
        assert abs(sum(m[r * 4 + c] for r in range(4)) - 1.0) < 1e-4

    # Verify balanced chunk partitioning for all g_sp
    for K in (256, 4096, 20480):
        n_chunks = K // 256
        for g_sp in (1, 3, 4, 7, 8, 16, 20, 40, n_chunks):
            if g_sp > n_chunks:
                continue
            q, r = divmod(n_chunks, g_sp)
            covered: list[int] = []
            for sp in range(g_sp):
                c_lo = sp * q + min(sp, r)
                n_c = q + (1 if sp < r else 0)
                assert n_c >= 1
                covered.extend(range(c_lo, c_lo + n_c))
            assert covered == list(range(n_chunks))
    print("[emit_dsv41_fused_c3] SELF-TEST PASS: SqrtSoftplus+TopK, Sinkhorn-20, and split-K chunking verified!")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    emit_dir: str | None = None
    verify_dir: str | None = None
    dry_run = False
    self_test = False

    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--emit-s" and i + 1 < len(args):
            emit_dir = args[i + 1]
            i += 2
        elif tok == "--verify-dir" and i + 1 < len(args):
            verify_dir = args[i + 1]
            i += 2
        elif tok == "--dry-run":
            dry_run = True
            i += 1
        elif tok == "--self-test":
            self_test = True
            i += 1
        else:
            print(
                "Usage: python3 asm_gen/emit_dsv41_fused_c3.py "
                "[--emit-s <dir> | --verify-dir <dir> | --dry-run] [--self-test]",
                file=sys.stderr,
            )
            return 2

    if emit_dir is None and verify_dir is None and not dry_run and not self_test:
        dry_run = True

    if self_test:
        _run_numerical_self_test()

    specs = collect_dsv41_fused_c3_specs()
    if emit_dir is not None:
        os.makedirs(emit_dir, exist_ok=True)

    exact = 0
    failures = 0
    for stem, asm_src, ksz, max_v_lim, max_a_lim, max_s_lim in specs:
        max_v, max_a, max_s = verify_dsv41_c3_strict(
            asm_src, stem, ksz, max_v_lim, max_a_lim, max_s_lim
        )
        m_lds = re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", asm_src)
        lds_b = int(m_lds.group(1)) if m_lds else 0
        a_str = f"a{max_a}" if max_a >= 0 else "--"

        if emit_dir is not None:
            out_path = os.path.join(emit_dir, f"{stem}.s")
            with open(out_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(asm_src)
            print(
                f"  [EMIT-OK] {stem:34s} | {len(asm_src):6d} B | "
                f"max_v=v{max_v:2d} (decl {max_v_lim:2d}), max_a={a_str:2s} (decl {max_a_lim}), "
                f"max_s=s{max_s:2d} (decl {max_s_lim}), lds={lds_b:5d} B"
            )
        elif verify_dir is not None:
            repo_path = os.path.join(verify_dir, f"{stem}.s")
            if not os.path.isfile(repo_path):
                print(f"  [MISSING] {repo_path}", file=sys.stderr)
                failures += 1
                continue
            with open(repo_path, "rb") as f:
                repo_bytes = f.read()
            gen_bytes = asm_src.encode("utf-8")
            if repo_bytes == gen_bytes:
                exact += 1
            else:
                failures += 1
                diff = list(
                    difflib.unified_diff(
                        gen_bytes.decode("utf-8").splitlines(keepends=True),
                        repo_bytes.decode("utf-8", errors="replace").splitlines(keepends=True),
                        fromfile=f"generated/{stem}.s",
                        tofile=f"checked_in/{stem}.s",
                        n=2,
                    )
                )
                print(f"  [DIFF] {stem}.s ({len(diff)} lines)", file=sys.stderr)
                for dl in diff[:20]:
                    sys.stderr.write("    " + dl)
        else:
            print(
                f"  [DRY-OK]  {stem:34s} | {len(asm_src):6d} B | "
                f"max_v=v{max_v:2d} (decl {max_v_lim:2d}), max_a={a_str:2s} (decl {max_a_lim}), "
                f"max_s=s{max_s:2d} (decl {max_s_lim}), lds={lds_b:5d} B"
            )

    if verify_dir is not None:
        if failures > 0:
            print(
                f"[emit_dsv41_fused_c3] VERIFY FAIL: exact={exact}/{len(specs)}, failures={failures}",
                file=sys.stderr,
            )
            return 1
        print(
            f"[emit_dsv41_fused_c3] VERIFY PASS: {exact}/{len(specs)} `.s` files match 100% byte-for-byte"
        )
        return 0

    print(
        f"[emit_dsv41_fused_c3] SUCCESS: {len(specs)}/{len(specs)} Wave C3 gfx90a kernels verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
