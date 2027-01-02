#!/usr/bin/env python3
"""Wave C2 Level-3 AMDGCN (gfx90a / CDNA2) Qwen4 Block-128 FP8 E4M3FN MoE Emitters.

Self-contained offline Python 3 generator emitting 2 hand-assembled COV6 `_kp`
AMDGCN microkernels for Qwen4 decode (T = 1..4, hidden_size == 2048,
inter_local % 64 == 0, arbitrary runtime topk & n_sc_l):

  1. `q4_moe_fp8_g1_swiglu_h2048_kp.s`:
     - 1-Wave64 (64 threads), 0 B LDS, <= 52 VGPRs + 0 AGPRs -> 8 waves/SIMD!
     - 2-row/wave x-reuse (4x reuse across 2 gate + 2 up rows, shared n_blk).
     - Software-pipelined 2-ahead `global_load_dwordx4 ... slc` weight streaming.
     - Branchless 254/254 finite-exact FP8 E4M3FN -> normal FP16 via 1-cycle
       `v_pk_mul_f16(..., 256.0h)` (requires FTZ=0: `float_denorm_mode_16_64 3`)
       + `v_dot2_f32_f16` on `v_med3_f32`-saturated FP16 activations.
     - Exact IEEE-754 RNE BF16 SwiGLU (`silu(gate) * up`) packed 4B store.
     - EP-safe: early `s_branch .Lexit` on `eid < 0` with ZERO weight reads.

  2. `q4_moe_fp8_g2_reduce_h2048_kp.s`:
     - ZERO atomics, 100% bit-deterministic!
     - 4-Wave Parallel-Expert (256 threads, 256 B LDS, <= 52 VGPRs + 0 AGPRs ->
       8 waves/SIMD!), 16 output rows/CTA (`Grid = (128, T, 1)`).
     - Splits `topk` across 4 waves (`ks = wave; ks < topk; ks += 4`), supports
       both `inter_local % 128 == 0` (128B full-line `dwordx4 ... slc` 1-ahead
       ping-pong) and `inter_local % 64 == 0` (e.g. TP8 `inter_local == 64` via
       64B `dwordx2 ... slc`).
     - EP-safe: skips `eid < 0` with 0 weight reads; writes exact `0.0f` when
       all `topk` experts are `< 0`.

Usage:
  python3 src/kernels/arch/gfx90a/asm_gen/emit_qwen4_moe_fp8_c2.py --emit-s src/kernels/arch/gfx90a/asm
"""

from __future__ import annotations

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from build_mono_hsacos import AsmBuilder, verify_asm_source


# ============================================================================
# Shared gfx90a AMDGCN Building Blocks (Strict IEEE-754 RNE, 1-SGPR Bus Safe)
# ============================================================================

def _emit_bf16x4_to_fp16x2_sat(
    E,
    p0: int,
    p1: int,
    dst_ev: int,
    dst_od: int,
    t0: int,
    t1: int,
    t2: int,
    t3: int,
    s_hi16: str,
    v_neg65504: str,
    s_pos65504: str,
) -> None:
    """Convert 4 BF16s in (v{p0}, v{p1}) -> FP16-saturated even {x0,x2} & odd {x1,x3}.
    Hardware `v_cvt_pkrtz_f16_f32` (IEEE-754 RTZ) automatically saturates ALL finite
    BF16 |x| > 65504 to finite +-65504.0h (zero Inf*0=NaN, 0 extra `v_med3_f32`!).
    """
    (void_unused := (v_neg65504, s_pos65504))
    E(f"v_lshlrev_b32_e32 v{t0}, 16, v{p0}")
    E(f"v_and_b32_e32 v{t1}, {s_hi16}, v{p0}")
    E(f"v_lshlrev_b32_e32 v{t2}, 16, v{p1}")
    E(f"v_and_b32_e32 v{t3}, {s_hi16}, v{p1}")
    E(f"v_cvt_pkrtz_f16_f32 v{dst_ev}, v{t0}, v{t2}")
    E(f"v_cvt_pkrtz_f16_f32 v{dst_od}, v{t1}, v{t3}")


def _emit_load_x16_to_fp16(
    E,
    xa_base: int,
    xb_base: int,
    xf_base: int,
    t0: int,
    t1: int,
    t2: int,
    t3: int,
    s_hi16: str,
    v_neg65504: str,
    s_pos65504: str,
) -> None:
    _emit_bf16x4_to_fp16x2_sat(E, xa_base + 0, xa_base + 1, xf_base + 0, xf_base + 1, t0, t1, t2, t3, s_hi16, v_neg65504, s_pos65504)
    _emit_bf16x4_to_fp16x2_sat(E, xa_base + 2, xa_base + 3, xf_base + 2, xf_base + 3, t0, t1, t2, t3, s_hi16, v_neg65504, s_pos65504)
    _emit_bf16x4_to_fp16x2_sat(E, xb_base + 0, xb_base + 1, xf_base + 4, xf_base + 5, t0, t1, t2, t3, s_hi16, v_neg65504, s_pos65504)
    _emit_bf16x4_to_fp16x2_sat(E, xb_base + 2, xb_base + 3, xf_base + 6, xf_base + 7, t0, t1, t2, t3, s_hi16, v_neg65504, s_pos65504)


def _emit_dot_fp16_fp8(
    E,
    xf_base: int,
    w_base: int,
    n_dwords: int,
    acc_ev: int,
    acc_od: int,
    t0: int,
    t1: int,
    ev: int,
    od: int,
    s_m_s0: str,
    s_m_e0: str,
    s_k256: str,
) -> None:
    """Branchless 254/254 finite-exact FP8 E4M3FN -> FP16 (`v_pk_mul_f16(..., 256.0h)`) + `v_dot2_f32_f16`.

    CDNA2 (`gfx90a` / MI200 ISA Table 26 + LLVM `GCNHazardRecognizer::checkMAIVALUHazards`):
      `v_dot2_f32_f16` is a `DLop` (`VOP3P-MAI` / `SIInstrInfo::isDOT`) with NO hardware
      interlock to/from non-DLop VALU instructions:
        - `VALU writes VGPR -> DLop reads VGPR`: requires >= 2 wait states (`s_nop 1` gives
          6 wait states for `ev` and 3 wait states for `od`).
        - Dual independent accumulators (`acc_ev != acc_od`) ensure >= 12 wait states between
          successive `v_dot2_f32_f16` writes to the same accumulator (zero reliance on SrcC
          forwarding!).
        - `DLop writes VGPR -> non-DLop VALU reads/writes VGPR`: requires >= 3 wait states
          (`s_nop 4` inserts 5 wait states before combining `acc_ev + acc_od` into `acc_ev`).
    """
    assert acc_ev != acc_od and n_dwords >= 1
    E(f"v_mov_b32_e32 v{acc_ev}, 0")
    E(f"v_mov_b32_e32 v{acc_od}, 0")
    for j in range(n_dwords):
        w_r = f"v{w_base + j}"
        E(f"v_lshlrev_b32_e32 v{t0}, 8, {w_r}")
        E(f"v_and_b32_e32 v{t0}, {s_m_s0}, v{t0}")
        E(f"v_lshlrev_b32_e32 v{t1}, 7, {w_r}")
        if j > 0:
            # 3 VALU + prior v_dot2(ev) = 4 wait states since previous od write -> ZERO s_nop!
            E(f"v_dot2_f32_f16 v{acc_od}, v{xf_base + 2 * (j - 1) + 1}, v{od}, v{acc_od}")
        E(f"v_and_or_b32 v{ev}, v{t1}, {s_m_e0}, v{t0}")
        E(f"v_pk_mul_f16 v{ev}, v{ev}, {s_k256}")

        E(f"v_and_b32_e32 v{t0}, {s_m_s0}, {w_r}")
        E(f"v_lshrrev_b32_e32 v{t1}, 1, {w_r}")
        E(f"v_and_or_b32 v{od}, v{t1}, {s_m_e0}, v{t0}")
        E(f"v_pk_mul_f16 v{od}, v{od}, {s_k256}")

        # 4 VALU cycles since ev write (>= 2 wait states required) -> ZERO s_nop!
        E(f"v_dot2_f32_f16 v{acc_ev}, v{xf_base + 2 * j}, v{ev}, v{acc_ev}")
    # Final pending od dot: s_nop 1 (+ v_dot2 = 3 wait states >= 2), then s_nop 3 (4 wait states >= 3)
    E("s_nop 1")
    E(f"v_dot2_f32_f16 v{acc_od}, v{xf_base + 2 * (n_dwords - 1) + 1}, v{od}, v{acc_od}")
    E("s_nop 3")
    E(f"v_add_f32_e32 v{acc_ev}, v{acc_ev}, v{acc_od}")


def _emit_dpp_reduce_batch(E, regs: list[int], tmps: list[int], ctrls: tuple[str, ...]) -> None:
    """Hazard-safe interleaved DPP reduction (`s_nop 1` clears VALU->DPP 2-cycle hazard)."""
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
    """Zero-LDS Wave64 sum via 4x DPP (16-lane row sum) + 4x `v_readlane_b32` (0,16,32,48)."""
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


def _emit_f32_to_bf16_rne(
    E,
    v_src: int,
    v_dst: int,
    t0: int,
    t1: int,
    s_7fff: str,
    s_7fffffff: str,
    s_7f800000: str,
) -> None:
    """Exact IEEE-754 RNE FP32 -> BF16 (preserves NaN as qNaN, matching `moe_fp8.hip`)."""
    assert v_dst != t0 and v_dst != t1 and t0 != t1
    E(f"v_bfe_u32 v{t0}, v{v_src}, 16, 1")
    E(f"v_add_u32_e32 v{t0}, {s_7fff}, v{t0}")
    E(f"v_add_u32_e32 v{t0}, v{v_src}, v{t0}")
    E(f"v_lshrrev_b32_e32 v{t0}, 16, v{t0}")
    E(f"v_lshrrev_b32_e32 v{t1}, 16, v{v_src}")
    E(f"v_or_b32_e32 v{t1}, 64, v{t1}")
    E(f"v_and_b32_e32 v{v_dst}, {s_7fffffff}, v{v_src}")
    E(f"v_cmp_lt_u32_e32 vcc, {s_7f800000}, v{v_dst}")
    E(f"v_cndmask_b32_e32 v{v_dst}, v{t0}, v{t1}, vcc")


# ============================================================================
# 1. Qwen4 FP8 Block-128 Decode G1 + SwiGLU (`q4_moe_fp8_g1_swiglu_h2048_kp`)
# ============================================================================

def emit_q4_moe_fp8_g1_swiglu_h2048_asm(
    name: str = "q4_moe_fp8_g1_swiglu_h2048_kp",
) -> str:
    """Emit COV6 `_kp` Qwen4 FP8 Block-128 G1+SwiGLU (H=2048, inter_local%2==0, any topk).

    Grid : (inter_local / 2, topk, num_tokens)
    Block: (64, 1, 1)  [1 Wave64, 0 B LDS, 52 VGPR + 0 AGPR -> 8 waves/SIMD!]

    KernArgs (56 bytes, 10 dwords preloaded):
      0x00 (8B): x_bf16      (const u16* [T, 2048])
      0x08 (8B): w13_fp8     (const u8*  [E, 2*inter_local, 2048])
      0x10 (8B): s13_f32     (const f32* [E, 2*n_sc_l, 16])
      0x18 (8B): topk_ids    (const i32* [T*topk])
      0x20 (8B): inter_bf16  (u16*       [T*topk, inter_local])
      0x28 (4B): inter_local (i32)
      0x2C (4B): n_sc_l      (i32)
      0x30 (4B): topk        (i32)
      0x34 (4B): _pad        (u32)
    """
    args = [
        ("x_bf16",      8, "global_buffer"),
        ("w13_fp8",     8, "global_buffer"),
        ("s13_f32",     8, "global_buffer"),
        ("topk_ids",    8, "global_buffer"),
        ("inter_bf16",  8, "global_buffer"),
        ("inter_local", 4, "by_value"),
        ("n_sc_l",      4, "by_value"),
        ("topk",        4, "by_value"),
        ("_pad",        4, "by_value"),
    ]
    ab = AsmBuilder(
        name=name,
        vgpr_count=52,
        agpr_count=0,
        sgpr_count=64,
        lds_bytes=0,
        max_flat_wg=64,
        args=args,
        wg_id_x=1,
        wg_id_y=1,
        wg_id_z=1,
        kernarg_preload_dwords=10,
    )
    E = ab.emit

    # --- AMDHSA COV6 Dual-Entry (+0x000 s_load fallback + `.p2align 8` +0x100 preloaded) ---
    assert ab.wg_x_sgpr == 16 and ab.wg_y_sgpr == 17 and ab.wg_z_sgpr == 18
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")

    # Save 3D workgroup IDs and load remaining 4 kernarg dwords (0x28..0x34)
    E("s_mov_b32 s24, s16")                         # n_pair = wg_x
    E("s_mov_b32 s25, s17")                         # k_idx  = wg_y
    E("s_mov_b32 s26, s18")                         # tok    = wg_z
    E("s_load_dwordx4 s[20:23], s[4:5], 0x28")      # s20=inter_local, s21=n_sc_l, s22=topk
    E("v_mov_b32_e32 v32, v0")                      # lane (0..63)
    E("v_lshlrev_b32_e32 v33, 4, v32")              # w_voff = lane * 16
    E("v_lshlrev_b32_e32 v34, 5, v32")              # x_voff = lane * 32
    E("v_lshrrev_b32_e32 v35, 3, v32")              # k_blk0 = lane >> 3 (0..7)
    E("v_lshlrev_b32_e32 v35, 2, v35")              # s_voff = (lane >> 3) * 4
    E("s_waitcnt lgkmcnt(0)")

    # slot = tok * topk + k_idx; load eid = topk_ids[slot]
    E("s_mul_i32 s27, s26, s22")
    E("s_add_u32 s27, s27, s25")
    E("s_lshl_b32 s49, s27, 2")
    E("s_load_dword s28, s[12:13], s49")
    E("s_lshl_b32 s29, s24, 1")                     # n0 = n_pair * 2
    E("s_waitcnt lgkmcnt(0)")

    # EP contract: eid < 0 -> early exit, ZERO weight / x / scale reads!
    E("s_cmp_lt_i32 s28, 0")
    E("s_cbranch_scc1 .Lexit")

    # Full 64-bit base pointers:
    # x_base = x_bf16 + tok * 4096
    E("s_lshl_b32 s50, s26, 12")
    E("s_lshr_b32 s51, s26, 20")
    E("s_add_u32 s30, s6, s50")
    E("s_addc_u32 s31, s7, s51")

    # wg0_base = w13_fp8 + (eid * 2 * inter_local + n0) * 2048
    E("s_lshl_b32 s49, s20, 1")                     # 2 * inter_local
    E("s_mul_i32 s50, s28, s49")                    # eid * 2 * inter_local
    E("s_add_u32 s50, s50, s29")                    # + n0
    E("s_lshl_b32 s51, s50, 11")                    # * 2048 lo32
    E("s_lshr_b32 s52, s50, 21")                    # * 2048 hi32
    E("s_add_u32 s32, s8, s51")
    E("s_addc_u32 s33, s9, s52")                    # wg0_base
    E("s_add_u32 s34, s32, 2048")
    E("s_addc_u32 s35, s33, 0")                     # wg1_base = wg0_base + 2048

    # wu0_base = wg0_base + inter_local * 2048
    E("s_lshl_b32 s51, s20, 11")
    E("s_lshr_b32 s52, s20, 21")
    E("s_add_u32 s36, s32, s51")
    E("s_addc_u32 s37, s33, s52")                   # wu0_base
    E("s_add_u32 s38, s36, 2048")
    E("s_addc_u32 s39, s37, 0")                     # wu1_base = wu0_base + 2048

    # sg_base = s13_f32 + (eid * 2 * n_sc_l + min(n0 >> 7, n_sc_l - 1)) * 64
    E("s_lshr_b32 s49, s29, 7")                     # n0 >> 7
    E("s_sub_u32 s50, s21, 1")                      # n_sc_l - 1
    E("s_min_u32 s49, s49, s50")                    # n_blk
    E("s_lshl_b32 s50, s21, 1")                     # 2 * n_sc_l
    E("s_mul_i32 s50, s28, s50")
    E("s_add_u32 s50, s50, s49")
    E("s_lshl_b32 s51, s50, 6")                     # * 64 lo32
    E("s_lshr_b32 s52, s50, 26")                    # * 64 hi32
    E("s_add_u32 s40, s10, s51")
    E("s_addc_u32 s41, s11, s52")                   # sg_base
    E("s_lshl_b32 s51, s21, 6")                     # n_sc_l * 64
    E("s_add_u32 s42, s40, s51")
    E("s_addc_u32 s43, s41, 0")                     # su_base

    # Decode constants
    E("s_mov_b32 s44, 0x80008000")                  # FP8 sign mask
    E("s_mov_b32 s45, 0x3F803F80")                  # FP8 EM mask
    E("s_mov_b32 s46, 0x5C005C00")                  # FP16 {256.0h, 256.0h}
    E("s_mov_b32 s47, 0xFFFF0000")                  # BF16 hi16 mask
    E("s_mov_b32 s48, 0x477FE000")                  # +65504.0f
    E("v_mov_b32_e32 v49, 0xC77FE000")              # -65504.0f

    # --- Half 0 (k = 0..1023) Software-Pipelined Loads ---
    # Issue L1/L2-cached x0 + scales FIRST, then slc gate0, then slc up0 (strict FIFO!)
    E("global_load_dwordx4 v[16:19], v34, s[30:31] offset:0")
    E("global_load_dwordx4 v[20:23], v34, s[30:31] offset:16")
    E("global_load_dword v36, v35, s[40:41] offset:0")     # sg0
    E("global_load_dword v37, v35, s[40:41] offset:32")    # sg1
    E("global_load_dword v38, v35, s[42:43] offset:0")     # su0
    E("global_load_dword v39, v35, s[42:43] offset:32")    # su1
    E("global_load_dwordx4 v[0:3],   v33, s[32:33] offset:0 slc")   # wg0_h0
    E("global_load_dwordx4 v[4:7],   v33, s[34:35] offset:0 slc")   # wg1_h0
    E("global_load_dwordx4 v[8:11],  v33, s[36:37] offset:0 slc")   # wu0_h0
    E("global_load_dwordx4 v[12:15], v33, s[38:39] offset:0 slc")   # wu1_h0

    # Wait for xa0, xb0, sg0..su1, wg0_h0, wg1_h0 while wu0_h0, wu1_h0 fly from HBM
    E("s_waitcnt vmcnt(2)")
    _emit_load_x16_to_fp16(E, 16, 20, 24, 44, 45, 46, 47, "s47", "v49", "s48")

    # Compute Half-0 Gate dots (r=0, r=1)
    _emit_dot_fp16_fp8(E, 24, 0, 4, 48, 50, 44, 45, 46, 47, "s44", "s45", "s46")
    E("v_mul_f32_e32 v40, v48, v36")                # g_acc0 = dot(xf, wg0_h0) * sg0
    _emit_dot_fp16_fp8(E, 24, 4, 4, 48, 50, 44, 45, 46, 47, "s44", "s45", "s46")
    E("v_mul_f32_e32 v41, v48, v36")                # g_acc1 = dot(xf, wg1_h0) * sg0

    # Prefetch Half-1 gate weights (slc) behind wu0_h0, wu1_h0 (pure slc FIFO!)
    E("global_load_dwordx4 v[0:3], v33, s[32:33] offset:1024 slc")  # wg0_h1
    E("global_load_dwordx4 v[4:7], v33, s[34:35] offset:1024 slc")  # wg1_h1

    # Wait for wu0_h0, wu1_h0 while wg0_h1, wg1_h1 fly from HBM
    E("s_waitcnt vmcnt(2)")
    # Issue Half-1 x loads (L1/L2 cached) while computing Half-0 Up dots!
    E("global_load_dwordx4 v[16:19], v34, s[30:31] offset:2048")
    E("global_load_dwordx4 v[20:23], v34, s[30:31] offset:2064")

    _emit_dot_fp16_fp8(E, 24, 8, 4, 48, 50, 44, 45, 46, 47, "s44", "s45", "s46")
    E("v_mul_f32_e32 v42, v48, v38")                # u_acc0 = dot(xf, wu0_h0) * su0
    _emit_dot_fp16_fp8(E, 24, 12, 4, 48, 50, 44, 45, 46, 47, "s44", "s45", "s46")
    E("v_mul_f32_e32 v43, v48, v38")                # u_acc1 = dot(xf, wu1_h0) * su0

    # Prefetch Half-1 up weights (slc) behind wg0_h1, wg1_h1, xa1, xb1
    E("global_load_dwordx4 v[8:11],  v33, s[36:37] offset:1024 slc") # wu0_h1
    E("global_load_dwordx4 v[12:15], v33, s[38:39] offset:1024 slc") # wu1_h1

    # Wait for wg0_h1, wg1_h1, xa1, xb1 while wu0_h1, wu1_h1 fly from HBM
    E("s_waitcnt vmcnt(2)")
    _emit_load_x16_to_fp16(E, 16, 20, 24, 44, 45, 46, 47, "s47", "v49", "s48")

    _emit_dot_fp16_fp8(E, 24, 0, 4, 48, 50, 44, 45, 46, 47, "s44", "s45", "s46")
    E("v_fma_f32 v40, v48, v37, v40")               # g_acc0 += dot(xf, wg0_h1) * sg1
    _emit_dot_fp16_fp8(E, 24, 4, 4, 48, 50, 44, 45, 46, 47, "s44", "s45", "s46")
    E("v_fma_f32 v41, v48, v37, v41")               # g_acc1 += dot(xf, wg1_h1) * sg1

    # Wait for final wu0_h1, wu1_h1
    E("s_waitcnt vmcnt(0)")
    _emit_dot_fp16_fp8(E, 24, 8, 4, 48, 50, 44, 45, 46, 47, "s44", "s45", "s46")
    E("v_fma_f32 v42, v48, v39, v42")               # u_acc0 += dot(xf, wu0_h1) * su1
    _emit_dot_fp16_fp8(E, 24, 12, 4, 48, 50, 44, 45, 46, 47, "s44", "s45", "s46")
    E("v_fma_f32 v43, v48, v39, v43")               # u_acc1 += dot(xf, wu1_h1) * su1

    # --- Zero-LDS Wave64 DPP Reduction across all 4 accumulators ---
    _emit_wave64_sum_dpp(E, [40, 41, 42, 43], [44, 45, 46, 47], (49, 50, 51, 52))

    # --- Epilogue: SwiGLU + IEEE-754 RNE BF16 Pack + Single 4B Store on Lane 0 ---
    E("v_cmp_eq_u32_e32 vcc, 0, v32")
    E("s_and_saveexec_b64 s[56:57], vcc")
    E("s_mov_b32 s49, 0xBFB8AA3B")                  # -log2(e)
    E("s_mov_b32 s50, 0x00007FFF")
    E("s_mov_b32 s51, 0x7FFFFFFF")
    E("s_mov_b32 s52, 0x7F800000")

    # Row 0: silu(g0) * u0
    E("v_mul_f32_e32 v44, s49, v40")
    E("v_exp_f32_e32 v44, v44")
    E("v_add_f32_e32 v44, 1.0, v44")
    E("v_rcp_f32_e32 v44, v44")
    E("v_mul_f32_e32 v40, v40, v44")
    E("v_mul_f32_e32 v40, v40, v42")
    _emit_f32_to_bf16_rne(E, 40, 40, 44, 45, "s50", "s51", "s52")

    # Row 1: silu(g1) * u1
    E("v_mul_f32_e32 v44, s49, v41")
    E("v_exp_f32_e32 v44, v44")
    E("v_add_f32_e32 v44, 1.0, v44")
    E("v_rcp_f32_e32 v44, v44")
    E("v_mul_f32_e32 v41, v41, v44")
    E("v_mul_f32_e32 v41, v41, v43")
    _emit_f32_to_bf16_rne(E, 41, 41, 44, 45, "s50", "s51", "s52")

    # Pack {bf16_row1, bf16_row0} -> single 4B-aligned global_store_dword
    E("v_lshl_or_b32 v40, v41, 16, v40")

    # dst_base = inter_bf16 + (slot * inter_local + n0) * 2 (full 64-bit)
    E("s_mul_i32 s52, s27, s20")
    E("s_mul_hi_u32 s53, s27, s20")
    E("s_add_u32 s52, s52, s29")
    E("s_addc_u32 s53, s53, 0")
    E("s_lshl_b64 s[52:53], s[52:53], 1")
    E("s_add_u32 s54, s14, s52")
    E("s_addc_u32 s55, s15, s53")
    E("v_mov_b32_e32 v44, 0")
    E("global_store_dword v44, v40, s[54:55]")
    E("s_mov_b64 exec, s[56:57]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


# ============================================================================
# 2. Qwen4 FP8 Block-128 Decode G2 + Zero-Atomic Reduce (`q4_moe_fp8_g2_reduce_h2048_kp`)
# ============================================================================

def emit_q4_moe_fp8_g2_reduce_h2048_asm(
    name: str = "q4_moe_fp8_g2_reduce_h2048_kp",
) -> str:
    """Emit COV6 `_kp` Qwen4 FP8 Block-128 G2+Reduce (H=2048, inter_local%64==0, any topk).

    ZERO atomics, 100% deterministic, writes exact 0.0f when all topk experts < 0!
    Grid : (128, num_tokens, 1)  [128 = 2048 / 16 rows per CTA]
    Block: (256, 1, 1)           [4 Waves, 256 B LDS, 52 VGPR + 0 AGPR -> 8 waves/SIMD!]

    KernArgs (64 bytes, 10 dwords preloaded):
      0x00 (8B): inter_bf16   (const u16* [T*topk, inter_local])
      0x08 (8B): w2_fp8       (const u8*  [E, 2048, inter_local])
      0x10 (8B): s2_f32       (const f32* [E, 16, n_sc_l])
      0x18 (8B): topk_ids     (const i32* [T*topk])
      0x20 (8B): topk_weights (const f32* [T*topk])
      0x28 (8B): out_f32      (f32*       [T, 2048])
      0x30 (4B): inter_local  (i32)
      0x34 (4B): n_sc_l       (i32)
      0x38 (4B): topk         (i32)
      0x3C (4B): _pad         (u32)
    """
    args = [
        ("inter_bf16",   8, "global_buffer"),
        ("w2_fp8",       8, "global_buffer"),
        ("s2_f32",       8, "global_buffer"),
        ("topk_ids",     8, "global_buffer"),
        ("topk_weights", 8, "global_buffer"),
        ("out_f32",      8, "global_buffer"),
        ("inter_local",  4, "by_value"),
        ("n_sc_l",       4, "by_value"),
        ("topk",         4, "by_value"),
        ("_pad",         4, "by_value"),
    ]
    ab = AsmBuilder(
        name=name,
        vgpr_count=52,
        agpr_count=0,
        sgpr_count=72,
        lds_bytes=256,
        max_flat_wg=256,
        args=args,
        wg_id_x=1,
        wg_id_y=1,
        wg_id_z=0,
        kernarg_preload_dwords=10,
    )
    E = ab.emit

    # --- AMDHSA COV6 Dual-Entry ---
    assert ab.wg_x_sgpr == 16 and ab.wg_y_sgpr == 17 and ab.wg_z_sgpr == -1
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")

    E("s_mov_b32 s28, s16")                         # n_tile16 = wg_x (0..127)
    E("s_mov_b32 s29, s17")                         # tok      = wg_y
    E("s_load_dwordx2 s[20:21], s[4:5], 0x28")      # s[20:21] = out_f32
    E("s_load_dwordx4 s[24:27], s[4:5], 0x30")      # s24=inter_local, s25=n_sc_l, s26=topk

    # Thread/wave/group coordinates (space v_lshrrev -> v_readfirstlane by 5 independent VALU ops!)
    E("v_mov_b32_e32 v32, v0")                      # tid (0..255)
    E("v_lshrrev_b32_e32 v40, 6, v32")              # wave (0..3)
    E("v_and_b32_e32 v33, 63, v32")                 # lane (0..63)
    E("v_lshrrev_b32_e32 v34, 3, v33")              # grp (0..7)
    E("v_and_b32_e32 v35, 7, v33")                  # g   (0..7)

    # Zero FP32 accumulators (guarantees 0.0f if all topk experts < 0 or wave >= topk!)
    E("v_mov_b32_e32 v36, 0")                       # acc0
    E("v_mov_b32_e32 v37, 0")                       # acc1
    E("v_readfirstlane_b32 s30, v40")               # s30 = wave (0..3)

    # Decode constants
    E("s_mov_b32 s44, 0x80008000")                  # FP8 sign mask
    E("s_mov_b32 s45, 0x3F803F80")                  # FP8 EM mask
    E("s_mov_b32 s46, 0x5C005C00")                  # FP16 {256.0h, 256.0h}
    E("s_mov_b32 s47, 0xFFFF0000")                  # BF16 hi16 mask
    E("s_mov_b32 s48, 0x477FE000")                  # +65504.0f
    E("v_mov_b32_e32 v49, 0xC77FE000")              # -65504.0f

    E("s_waitcnt lgkmcnt(0)")

    # s31 = n_cta = wg_x * 16; s32 = n_blk = wg_x >> 3; s33 = n_sc_l - 1
    E("s_lshl_b32 s31, s28, 4")
    E("s_lshr_b32 s32, s28, 3")
    E("s_sub_u32 s33, s25, 1")
    # s34 = tok_slot0 = tok * topk
    E("s_mul_i32 s34, s29, s26")

    # Select Path B (inter_local % 128 == 0, 128B full-line dwordx4) vs Path A (inter_local % 64 == 0, 64B dwordx2)
    E("s_and_b32 s50, s24, 127")
    E("s_cmp_eq_u32 s50, 0")
    E("s_cbranch_scc0 .Lpath_k64")

    # ========================================================================
    # Path B: inter_local % 128 == 0 (128, 256, 512, ... -> 128B coalesced dwordx4 slc)
    # ========================================================================
    # w_voff0 (v38) = (grp * 2) * inter_local + g * 16; w_voff1 (v48) = w_voff0 + inter_local
    E("v_lshlrev_b32_e32 v40, 1, v34")
    E("v_mul_lo_u32 v38, v40, s24")
    E("v_lshl_add_u32 v38, v35, 4, v38")
    E("v_add_u32_e32 v48, s24, v38")
    E("v_lshlrev_b32_e32 v39, 5, v35")              # x_voff = g * 32

    E("s_lshr_b32 s35, s24, 7")                     # num_kb = inter_local >> 7 (>= 1)
    E("s_mov_b32 s49, s30")                         # ks = wave

    ab.label(".Lb_exp_loop")
    E("s_cmp_lt_u32 s49, s26")
    E("s_cbranch_scc0 .Lreduce_lds")

    # slot = tok * topk + ks; load eid and rw
    E("s_add_u32 s50, s34, s49")                    # slot
    E("s_lshl_b32 s51, s50, 2")
    E("s_load_dword s52, s[12:13], s51")            # eid
    E("s_load_dword s53, s[14:15], s51")            # rw (FP32)
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s52, 0")
    E("s_cbranch_scc1 .Lb_next_exp")

    # w2_base (s[36:37]) = w2_fp8 + (eid * 2048 + n_cta) * inter_local (full 64-bit)
    E("s_lshl_b32 s51, s52, 11")
    E("s_add_u32 s51, s51, s31")
    E("s_mul_i32 s54, s51, s24")
    E("s_mul_hi_u32 s55, s51, s24")
    E("s_add_u32 s36, s8, s54")
    E("s_addc_u32 s37, s9, s55")

    # x_base (s[38:39]) = inter_bf16 + slot * inter_local * 2 (full 64-bit)
    E("s_mul_i32 s54, s50, s24")
    E("s_mul_hi_u32 s55, s50, s24")
    E("s_lshl_b64 s[54:55], s[54:55], 1")
    E("s_add_u32 s38, s6, s54")
    E("s_addc_u32 s39, s7, s55")

    # s2_base (s[40:41]) = s2_f32 + (eid * 16 + n_blk) * n_sc_l * 4 (full 64-bit)
    E("s_lshl_b32 s51, s52, 4")
    E("s_add_u32 s51, s51, s32")
    E("s_mul_i32 s54, s51, s25")
    E("s_mul_hi_u32 s55, s51, s25")
    E("s_lshl_b64 s[54:55], s[54:55], 2")
    E("s_add_u32 s40, s10, s54")
    E("s_addc_u32 s41, s11, s55")

    # Prologue kb = 0: issue w2_A (slc), x (cached), s2[0] (SMEM)
    E("global_load_dwordx4 v[0:3],   v38, s[36:37] offset:0 slc")
    E("global_load_dwordx4 v[4:7],   v48, s[36:37] offset:0 slc")
    E("global_load_dwordx4 v[16:19], v39, s[38:39] offset:0")
    E("global_load_dwordx4 v[20:23], v39, s[38:39] offset:16")
    E("s_load_dword s54, s[40:41], 0x00")           # s2[0]
    E("s_mov_b32 s55, 0")                           # kb = 0

    def _emit_b_half(tag: str, w0_r: int, w1_r: int, w0_n: int, w1_n: int, next_lbl: str, is_second: bool) -> None:
        E("s_add_u32 s56, s55, 1")
        E("s_cmp_lt_u32 s56, s35")
        E(f"s_cbranch_scc0 .Lb_{tag}_nopref")
        E("s_add_u32 s36, s36, 128")
        E("s_addc_u32 s37, s37, 0")
        E("s_add_u32 s38, s38, 256")
        E("s_addc_u32 s39, s39, 0")
        E(f"global_load_dwordx4 v[{w0_n}:{w0_n+3}], v38, s[36:37] offset:0 slc")
        E(f"global_load_dwordx4 v[{w1_n}:{w1_n+3}], v48, s[36:37] offset:0 slc")
        E("s_waitcnt vmcnt(2)")
        E(f"s_branch .Lb_{tag}_comp")
        ab.label(f".Lb_{tag}_nopref")
        E("s_waitcnt vmcnt(0)")
        ab.label(f".Lb_{tag}_comp")
        E("s_waitcnt lgkmcnt(0)")
        # sc = s2[kb] * rw (in v50)
        E("v_mov_b32_e32 v50, s54")
        E("v_mul_f32_e32 v50, s53, v50")
        _emit_load_x16_to_fp16(E, 16, 20, 24, 40, 41, 42, 43, "s47", "v49", "s48")
        _emit_dot_fp16_fp8(E, 24, w0_r, 4, 44, 46, 40, 41, 42, 43, "s44", "s45", "s46")
        E("v_fma_f32 v36, v44, v50, v36")
        _emit_dot_fp16_fp8(E, 24, w1_r, 4, 45, 47, 40, 41, 42, 43, "s44", "s45", "s46")
        E("v_fma_f32 v37, v45, v50, v37")
        E("s_mov_b32 s55, s56")
        E("s_cmp_lt_u32 s55, s35")
        E("s_cbranch_scc0 .Lb_next_exp")
        # Issue x_nxt (cached) and s2[min(kb, n_sc_l-1)] behind prefetched w2_nxt
        E("global_load_dwordx4 v[16:19], v39, s[38:39] offset:0")
        E("global_load_dwordx4 v[20:23], v39, s[38:39] offset:16")
        E("s_min_u32 s57, s55, s33")
        E("s_lshl_b32 s57, s57, 2")
        E("s_load_dword s54, s[40:41], s57")
        if is_second:
            E(f"s_branch {next_lbl}")

    ab.label(".Lb_kb_loop")
    _emit_b_half("A", 0, 4, 8, 12, ".Lb_kb_loop", is_second=False)
    _emit_b_half("B", 8, 12, 0, 4, ".Lb_kb_loop", is_second=True)

    ab.label(".Lb_next_exp")
    E("s_add_u32 s49, s49, 4")
    E("s_branch .Lb_exp_loop")

    # ========================================================================
    # Path A: inter_local % 64 == 0 (e.g. TP8 inter_local == 64 -> 64B dwordx2 slc)
    # ========================================================================
    ab.label(".Lpath_k64")
    E("v_lshlrev_b32_e32 v40, 1, v34")
    E("v_mul_lo_u32 v38, v40, s24")
    E("v_lshl_add_u32 v38, v35, 3, v38")            # w_voff0 = (grp*2)*inter_local + g*8
    E("v_add_u32_e32 v48, s24, v38")                # w_voff1 = w_voff0 + inter_local
    E("v_lshlrev_b32_e32 v39, 4, v35")              # x_voff  = g * 16

    E("s_lshr_b32 s35, s24, 6")                     # num_k64 = inter_local >> 6 (>= 1)
    E("s_mov_b32 s49, s30")                         # ks = wave

    ab.label(".La_exp_loop")
    E("s_cmp_lt_u32 s49, s26")
    E("s_cbranch_scc0 .Lreduce_lds")

    E("s_add_u32 s50, s34, s49")                    # slot
    E("s_lshl_b32 s51, s50, 2")
    E("s_load_dword s52, s[12:13], s51")            # eid
    E("s_load_dword s53, s[14:15], s51")            # rw
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s52, 0")
    E("s_cbranch_scc1 .La_next_exp")

    # w2_base (s[36:37])
    E("s_lshl_b32 s51, s52, 11")
    E("s_add_u32 s51, s51, s31")
    E("s_mul_i32 s54, s51, s24")
    E("s_mul_hi_u32 s55, s51, s24")
    E("s_add_u32 s36, s8, s54")
    E("s_addc_u32 s37, s9, s55")

    # x_base (s[38:39])
    E("s_mul_i32 s54, s50, s24")
    E("s_mul_hi_u32 s55, s50, s24")
    E("s_lshl_b64 s[54:55], s[54:55], 1")
    E("s_add_u32 s38, s6, s54")
    E("s_addc_u32 s39, s7, s55")

    # s2_base (s[40:41])
    E("s_lshl_b32 s51, s52, 4")
    E("s_add_u32 s51, s51, s32")
    E("s_mul_i32 s54, s51, s25")
    E("s_mul_hi_u32 s55, s51, s25")
    E("s_lshl_b64 s[54:55], s[54:55], 2")
    E("s_add_u32 s40, s10, s54")
    E("s_addc_u32 s41, s11, s55")

    E("s_mov_b32 s55, 0")                           # k64 = 0
    ab.label(".La_k64_loop")
    E("s_lshr_b32 s57, s55, 1")                     # kb = k64 >> 1
    E("s_min_u32 s57, s57, s33")                    # min(kb, n_sc_l - 1)
    E("s_lshl_b32 s57, s57, 2")
    E("s_load_dword s54, s[40:41], s57")            # s2[kb]
    E("global_load_dwordx2 v[0:1],   v38, s[36:37] offset:0 slc")
    E("global_load_dwordx2 v[4:5],   v48, s[36:37] offset:0 slc")
    E("global_load_dwordx4 v[16:19], v39, s[38:39] offset:0")
    E("s_waitcnt vmcnt(0) lgkmcnt(0)")

    E("v_mov_b32_e32 v50, s54")
    E("v_mul_f32_e32 v50, s53, v50")                # sc = s2[kb] * rw
    _emit_bf16x4_to_fp16x2_sat(E, 16, 17, 24, 25, 40, 41, 42, 43, "s47", "v49", "s48")
    _emit_bf16x4_to_fp16x2_sat(E, 18, 19, 26, 27, 40, 41, 42, 43, "s47", "v49", "s48")
    _emit_dot_fp16_fp8(E, 24, 0, 2, 44, 46, 40, 41, 42, 43, "s44", "s45", "s46")
    E("v_fma_f32 v36, v44, v50, v36")
    _emit_dot_fp16_fp8(E, 24, 4, 2, 45, 47, 40, 41, 42, 43, "s44", "s45", "s46")
    E("v_fma_f32 v37, v45, v50, v37")

    E("s_add_u32 s55, s55, 1")
    E("s_cmp_lt_u32 s55, s35")
    E("s_cbranch_scc0 .La_next_exp")
    E("s_add_u32 s36, s36, 64")
    E("s_addc_u32 s37, s37, 0")
    E("s_add_u32 s38, s38, 128")
    E("s_addc_u32 s39, s39, 0")
    E("s_branch .La_k64_loop")

    ab.label(".La_next_exp")
    E("s_add_u32 s49, s49, 4")
    E("s_branch .La_exp_loop")

    # ========================================================================
    # 8-Lane DPP Reduction + 4-Wave 256B LDS Reduce -> Deterministic FP32 Store
    # ========================================================================
    ab.label(".Lreduce_lds")
    _emit_dpp_reduce_batch(
        E,
        [36, 37],
        [40, 41],
        ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_half_mirror"),
    )

    # g == 0 writes (acc0, acc1) via 8B ds_write_b64 into s_red[wave][grp*2]
    E("v_cmp_eq_u32_e32 vcc, 0, v35")
    E("s_and_saveexec_b64 s[58:59], vcc")
    E("s_lshl_b32 s50, s30, 6")                     # wave * 64
    E("v_lshl_add_u32 v40, v34, 3, s50")            # wave * 64 + grp * 8
    E("ds_write_b64 v40, v[36:37] offset:0")
    E("s_mov_b64 exec, s[58:59]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    # Wave 0, lanes 0..15 sum across 4 waves and write exact out_f32[tok, n_cta + tid]
    E("s_cmp_eq_u32 s30, 0")
    E("s_cbranch_scc0 .Lexit")
    E("v_cmp_gt_u32_e32 vcc, 16, v32")
    E("s_and_saveexec_b64 s[58:59], vcc")
    E("v_lshlrev_b32_e32 v44, 2, v32")              # tid * 4
    E("ds_read_b32 v40, v44 offset:0")
    E("ds_read_b32 v41, v44 offset:64")
    E("ds_read_b32 v42, v44 offset:128")
    E("ds_read_b32 v43, v44 offset:192")
    E("s_waitcnt lgkmcnt(0)")
    E("v_add_f32_e32 v40, v40, v41")
    E("v_add_f32_e32 v42, v42, v43")
    E("v_add_f32_e32 v40, v40, v42")

    # out_base (s[60:61]) = out_f32 + (tok * 2048 + n_cta) * 4 (full 64-bit)
    E("s_lshl_b32 s50, s29, 11")                    # tok * 2048
    E("s_add_u32 s50, s50, s31")                    # + n_cta
    E("s_lshl_b32 s52, s50, 2")                     # * 4 lo32
    E("s_lshr_b32 s53, s50, 30")                    # * 4 hi32
    E("s_add_u32 s60, s20, s52")
    E("s_addc_u32 s61, s21, s53")
    E("global_store_dword v44, v40, s[60:61]")
    E("s_mov_b64 exec, s[58:59]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


def emit_all_qwen4_moe_fp8_c2() -> list[tuple[str, str]]:
    """Return list of `(stem, asm_src)` pairs for all Qwen4 FP8 Block-128 Wave C2 kernels."""
    return [
        ("q4_moe_fp8_g1_swiglu_h2048_kp", emit_q4_moe_fp8_g1_swiglu_h2048_asm()),
        ("q4_moe_fp8_g2_reduce_h2048_kp", emit_q4_moe_fp8_g2_reduce_h2048_asm()),
    ]


def _verify_all(pairs: list[tuple[str, str]]) -> None:
    expected = {
        "q4_moe_fp8_g1_swiglu_h2048_kp": (56, 56, 0, 64),
        "q4_moe_fp8_g2_reduce_h2048_kp": (64, 56, 0, 72),
    }
    for stem, src in pairs:
        ksz, mv, ma, ms = expected[stem]
        max_v, max_a, max_s = verify_asm_source(src, stem, ksz, mv, ma, ms, require_cov6_kp=True)
        print(
            f"  [VERIFIED] {stem:36s} | {len(src):6d} B | "
            f"max_v=v{max_v:2d} (<{mv}), max_a={max_a}, max_s=s{max_s:2d} (<{ms})",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    pairs = emit_all_qwen4_moe_fp8_c2()
    _verify_all(pairs)

    if "--emit-s" in args:
        idx = args.index("--emit-s")
        if idx + 1 >= len(args):
            print("Usage: emit_qwen4_moe_fp8_c2.py --emit-s <dir>", file=sys.stderr)
            return 2
        out_dir = args[idx + 1]
        os.makedirs(out_dir, exist_ok=True)
        for stem, src in pairs:
            path = os.path.join(out_dir, f"{stem}.s")
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(src)
            print(f"  [EMIT]     {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
