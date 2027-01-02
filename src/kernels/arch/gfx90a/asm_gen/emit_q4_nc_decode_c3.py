#!/usr/bin/env python3
"""Wave C3 Level-3 AMDGCN (gfx90a / CDNA2) Qwen4 & NemoChonk Non-MoE Decode Emitters.

100% self-contained offline Python 3 generator (ZERO external dependencies, ZERO Python
at CMake build or runtime) emitting 6 hand-assembled COV6 `_kp` AMDGCN microkernels
for MI250 / MI250X (`-mcpu=gfx90a`, NO `:xnack-`, strict IEEE-754 RNE, FTZ=0,
<= 56 VGPR, 0 AGPR, 0 B private scratch, 0 spills, MI200 ISA Table 26 DLop-safe):

  1. `q4nc_c3_lm_head_bf16_h2048_m1_kp.s`:
     - `sybila_lm_head_greedy_argmax_f32` (`T == 1`, any `H % 256 == 0`, arbitrary
       `vocab_local` & `vocab_offset`).
     - Dedicated `H == 2048` register-cached `x` fastpath (loads all 4 KiB of `x` ONCE
       into VGPRs `v[32:47]` -> ZERO `x` loads inside the persistent vocab loop!) with
       cross-row 2-ahead `slc` streaming, `v_pk_fma_f32`, Wave64 DPP, exact IEEE-754
       `pack_logit_id_u64` tie-break, and relaxed-prefiltered `global_atomic_umax_x2`.
     - General `H % 256 == 0` path for arbitrary hidden sizes (3072, 5120, etc.).
     - 52 VGPR + 0 AGPR, 64 SGPR, 32 B LDS -> full 8 CTAs/CU = 32 waves/CU!

  2. `q4nc_c3_lm_head_bf16_h2048_m4_kp.s`:
     - `sybila_lm_head_greedy_argmax_f32` (`T in 1..4`, any `H % 256 == 0`, arbitrary
       `vocab_local` & `vocab_offset`).
     - Bank-conflict-free 16 KiB LDS `x` cache (fits Qwen4 `H=2048, T=1..4` -> 4 CTAs/CU
       = 16 waves/CU!), 2-ahead 3-buffer `slc` ring on weights (unpacks `w` ONCE across
       all `T` tokens!), overlapped `ds_read_b128`, `v_pk_fma_f32`, Wave64 DPP, exact
       `pack_logit_id_u64`, and `global_atomic_umax_x2`.
     - Seamless non-LDS L1/L2 global `x` path when `T * H * 2 > 16384` or `H % 512 != 0`.
     - 56 VGPR + 0 AGPR, 80 SGPR, 16384 B LDS -> 16 waves/CU!

  3. `q4nc_c3_lm_head_mxfp8_m1_kp.s`:
     - `sybila_lm_head_mxfp8_greedy_argmax_f32` (`T == 1`, any `H % 256 == 0`, covers
       Qwen4 `H=2048`, NemoChonk `H=3072`, DSV4.1 `H=5120`, and any `H % 256 == 0`).
     - 16 lanes/row (4 rows/wave, 16 rows/CTA), 10 KiB bank-conflict-free de-interleaved
       FP16x2 `x` LDS cache (pre-converted ONCE per CTA -> 6 CTAs/CU = 24 waves/CU!),
       2-ahead 3-buffer `slc` streaming (`dwordx4` weights + `ubyte` UE8M0 scales),
       branchless 254/254 finite-exact E4M3FN -> FP16 (`v_pk_mul_f16(..., 256.0h)`),
       hazard-free dual-accumulator `v_dot2_f32_f16` (ZERO `s_nop 1` in loop, `s_nop 3`
       before `v_add_f32`), exact OCP UE8M0 (`0 -> 2^-127`, `255 -> qNaN`), 4-step
       `row16_sum_dpp`, exact `pack_logit_id_u64`, and `global_atomic_umax_x2`.
     - 56 VGPR + 0 AGPR, 72 SGPR, 10240 B LDS -> 24 waves/CU!

  4. `q4nc_c3_lm_head_mxfp8_m4_kp.s`:
     - `sybila_lm_head_mxfp8_greedy_argmax_f32` (`T in 1..4`, any `H % 256 == 0`).
     - 16-wave (1024-thread) CTA with 40 KiB bank-conflict-free de-interleaved FP16x2 `x`
       LDS cache -> fits ALL `T=1..4` for `H in {2048, 3072, 5120}` at 16 waves/CU (4x
       higher occupancy than 4-wave 40 KiB `cdna`!), 2-ahead 3-buffer `slc` streaming,
       decodes FP8 weights & UE8M0 scale ONCE across all `T` tokens, dual-accumulator
       `v_dot2_f32_f16` (ZERO `s_nop 1` in loop, `s_nop 3` before `v_add_f32`), 64-slot
       Wave0 CTA reduction, and `global_atomic_umax_x2`.
     - 56 VGPR + 0 AGPR, 80 SGPR, 40960 B LDS -> 16 waves/CU!

  5. `q4nc_c3_hc_mix_down_inj_kp.s`:
     - `sybila_hc_mix_down_inj` (Qwen4 `T in 1..4`, 80x/forward pass).
     - 8-wave split-K (`block = 512`, `grid = inj ? 260 : 256` -> 20 waves/CU!),
       2048 B contiguous `slc` per wave (BOTH chunks fired upfront, 0 loop branches!),
       specialized `T=1..4` weight-reuse `v_pk_fma_f32`, Wave64 DPP + 128 B LDS 8-wave
       tree reduce, overflow-free branchless `silu` / `2*sigmoid`, strict IEEE-754 RNE.
     - 52 VGPR + 0 AGPR, 64 SGPR, 128 B LDS -> 20 waves/CU!

  6. `q4nc_c3_hc_mix_up_reduce_kp.s`:
     - `sybila_hc_mix_up_reduce` (Qwen4 `T in 1..4`, 80x/forward pass).
     - Zero-LDS, zero-barrier 32-lane/row (`block = 64`, `grid = 1024` -> 10 waves/CU,
       2x `cdna`!), fires ALL 4 streams of `w_up` (`slc`) + register-cached `d_bf16[0..T-1]`
       + SMEM `s_load_dword` `h_norm` pairs upfront, `v_pk_fma_f32` weight reuse across
       `T=1..4`, batched 32-lane DPP reduction, overflow-free `sigmoid`, 4B-aligned
       packed BF16x2 store!
     - 56 VGPR + 0 AGPR, 72 SGPR, 0 B LDS -> full 8 waves/SIMD!

Usage:
  python3 src/kernels/arch/gfx90a/asm_gen/emit_q4_nc_decode_c3.py --emit-s src/kernels/arch/gfx90a/asm
  python3 src/kernels/arch/gfx90a/asm_gen/emit_q4_nc_decode_c3.py --verify-dir src/kernels/arch/gfx90a/asm
  python3 src/kernels/arch/gfx90a/asm_gen/emit_q4_nc_decode_c3.py --dry-run
"""

from __future__ import annotations

import difflib
import os
import re
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from build_mono_hsacos import AsmBuilder, verify_asm_source


# ============================================================================
# 1. Shared gfx90a AMDGCN Building Blocks (Strict IEEE-754 RNE, Table-26 Safe)
# ============================================================================

def _emit_unpack_bf16x8(
    E,
    src_base: int,
    dst_base: int,
    s_hi16: str,
) -> None:
    """Unpack 4 dwords (8 BF16s) at `v[src_base:src_base+3]` -> 8 FP32s at `v[dst_base:dst_base+7]`."""
    assert dst_base % 2 == 0
    for j in range(4):
        E(f"v_lshlrev_b32_e32 v{dst_base + 2*j},     16, v{src_base + j}")
        E(f"v_and_b32_e32     v{dst_base + 2*j + 1}, {s_hi16}, v{src_base + j}")


def _emit_dot8_bf16_pk(
    E,
    a_base: int,
    b_base: int,
    acc_pair: int,
    ta_pair: int,
    tb_pair: int,
    s_hi16: str,
) -> None:
    """Accumulate dot product of 8 BF16s in `v[a_base:a_base+3]` and `v[b_base:b_base+3]`
    into even FP32x2 pair `v[acc_pair:acc_pair+1]` using 4x `v_pk_fma_f32`."""
    assert acc_pair % 2 == 0 and ta_pair % 2 == 0 and tb_pair % 2 == 0
    for j in range(4):
        E(f"v_lshlrev_b32_e32 v{ta_pair},     16, v{a_base + j}")
        E(f"v_and_b32_e32     v{ta_pair + 1}, {s_hi16}, v{a_base + j}")
        E(f"v_lshlrev_b32_e32 v{tb_pair},     16, v{b_base + j}")
        E(f"v_and_b32_e32     v{tb_pair + 1}, {s_hi16}, v{b_base + j}")
        E(f"v_pk_fma_f32 v[{acc_pair}:{acc_pair+1}], v[{ta_pair}:{ta_pair+1}], v[{tb_pair}:{tb_pair+1}], v[{acc_pair}:{acc_pair+1}]")


def _emit_dot8_bf16_preunpacked_pk(
    E,
    a_base: int,
    wf_base: int,
    acc_pair: int,
    ta_pair: int,
    s_hi16: str,
) -> None:
    """Accumulate 8 BF16s in `v[a_base:a_base+3]` against pre-unpacked FP32 `v[wf_base:wf_base+7]`."""
    assert acc_pair % 2 == 0 and wf_base % 2 == 0 and ta_pair % 2 == 0
    for j in range(4):
        E(f"v_lshlrev_b32_e32 v{ta_pair},     16, v{a_base + j}")
        E(f"v_and_b32_e32     v{ta_pair + 1}, {s_hi16}, v{a_base + j}")
        E(f"v_pk_fma_f32 v[{acc_pair}:{acc_pair+1}], v[{ta_pair}:{ta_pair+1}], v[{wf_base + 2*j}:{wf_base + 2*j + 1}], v[{acc_pair}:{acc_pair+1}]")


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
) -> None:
    """Convert 4 BF16s in (v{p0}, v{p1}) -> FP16-saturated even {x0,x2} & odd {x1,x3}.
    Hardware `v_cvt_pkrtz_f16_f32` (RTZ) saturates all finite |x| > 65504 to +-65504.0h.
    """
    E(f"v_lshlrev_b32_e32 v{t0}, 16, v{p0}")
    E(f"v_and_b32_e32     v{t1}, {s_hi16}, v{p0}")
    E(f"v_lshlrev_b32_e32 v{t2}, 16, v{p1}")
    E(f"v_and_b32_e32     v{t3}, {s_hi16}, v{p1}")
    E(f"v_cvt_pkrtz_f16_f32 v{dst_ev}, v{t0}, v{t2}")
    E(f"v_cvt_pkrtz_f16_f32 v{dst_od}, v{t1}, v{t3}")


def _emit_bf16x8_to_fp16x4_sat(
    E,
    src_base: int,
    dst_base: int,
    t0: int,
    t1: int,
    t2: int,
    t3: int,
    s_hi16: str,
) -> None:
    """Convert 8 BF16s in `v[src_base:src_base+3]` -> 4 FP16x2 regs `[ev0,od0,ev1,od1]` at `v[dst_base:dst_base+3]`.
    Safe for in-place (`dst_base == src_base`) when `t0..t3` are disjoint from `src_base..src_base+3`!
    """
    _emit_bf16x4_to_fp16x2_sat(E, src_base + 0, src_base + 1, dst_base + 0, dst_base + 1, t0, t1, t2, t3, s_hi16)
    _emit_bf16x4_to_fp16x2_sat(E, src_base + 2, src_base + 3, dst_base + 2, dst_base + 3, t0, t1, t2, t3, s_hi16)


def _emit_unpack_fp8x16_to_fp16x8(
    E,
    w_base: int,
    dst_base: int,
    t0: int,
    t1: int,
    s_m_s0: str,
    s_m_e0: str,
    s_k256: str,
) -> None:
    """Branchless 254/254 finite-exact FP8 E4M3FN -> normal FP16x2 for 16 bytes `v[w_base:w_base+3]`.
    Outputs `[we0, wo0, we1, wo1, we2, wo2, we3, wo3]` into `v[dst_base:dst_base+7]`.
    Requires FTZ=0 (`float_denorm_mode_16_64 3`).
    """
    for j in range(4):
        w_r = f"v{w_base + j}"
        ev = dst_base + 2 * j
        od = dst_base + 2 * j + 1
        E(f"v_lshlrev_b32_e32 v{t0}, 8, {w_r}")
        E(f"v_and_b32_e32     v{t0}, {s_m_s0}, v{t0}")
        E(f"v_lshlrev_b32_e32 v{t1}, 7, {w_r}")
        E(f"v_and_or_b32      v{ev}, v{t1}, {s_m_e0}, v{t0}")
        E(f"v_pk_mul_f16      v{ev}, v{ev}, {s_k256}")

        E(f"v_and_b32_e32     v{t0}, {s_m_s0}, {w_r}")
        E(f"v_lshrrev_b32_e32 v{t1}, 1, {w_r}")
        E(f"v_and_or_b32      v{od}, v{t1}, {s_m_e0}, v{t0}")
        E(f"v_pk_mul_f16      v{od}, v{od}, {s_k256}")


def _emit_ue8m0_exact_sgpr(
    E,
    v_sb: int,
    v_dst: int,
    v_tmp: int,
    s_zero_e8m0: str,
    s_nan_e8m0: str,
    s_255: str,
) -> None:
    """Exact branchless OCP UE8M0 byte -> FP32 (0 -> 2^-127 [FTZ=0], 255 -> qNaN, else s<<23).
    Materializes SGPR constants into `v_tmp` before `v_cndmask_b32_e32` because `vcc`
    already consumes the single SGPR constant-bus slot on `gfx90a`.
    """
    assert v_tmp != v_dst and v_tmp != v_sb
    E(f"v_lshlrev_b32_e32 v{v_dst}, 23, v{v_sb}")
    E(f"v_mov_b32_e32     v{v_tmp}, {s_zero_e8m0}")
    E(f"v_cmp_ne_u32_e32  vcc, 0, v{v_sb}")
    E(f"v_cndmask_b32_e32 v{v_dst}, v{v_tmp}, v{v_dst}, vcc")
    E(f"v_mov_b32_e32     v{v_tmp}, {s_nan_e8m0}")
    E(f"v_cmp_ne_u32_e32  vcc, {s_255}, v{v_sb}")
    E(f"v_cndmask_b32_e32 v{v_dst}, v{v_tmp}, v{v_dst}, vcc")


def _emit_dot_fp16_fp8_interleaved(
    E,
    xf_base: int,
    w_base: int,
    acc_ev: int,
    acc_od: int,
    t0: int,
    t1: int,
    ev: int,
    od: int,
    s_m_s0: str,
    s_m_e0: str,
    s_k256: str,
    s_sb: int,
    v_sc: int,
    s_zero_e8m0: str,
    s_nan_e8m0: str,
    s_255: str,
) -> None:
    """MI200 ISA Table 26 hazard-free FP8->FP16 + dual-accumulator `v_dot2_f32_f16` + UE8M0 decode.
    - ZERO `s_nop 1` anywhere in the loop (even final `od` is hidden behind UE8M0 VALU ops!).
    - Dual independent accumulators (`acc_ev != acc_od`, >= 10 wait states between same-acc writes).
    - Explicit `s_nop 3` (4 wait states >= 3 required) before `v_add_f32_e32`!
    - Produces both `v{acc_ev}` (dot sum of 16 elems) and `v{v_sc}` (exact UE8M0 FP32 scale).
    """
    assert acc_ev != acc_od
    E(f"v_mov_b32_e32 v{acc_ev}, 0")
    E(f"v_mov_b32_e32 v{acc_od}, 0")
    for j in range(4):
        w_r = f"v{w_base + j}"
        E(f"v_lshlrev_b32_e32 v{t0}, 8, {w_r}")
        E(f"v_and_b32_e32     v{t0}, {s_m_s0}, v{t0}")
        E(f"v_lshlrev_b32_e32 v{t1}, 7, {w_r}")
        if j > 0:
            # 3 VALU + prior v_dot2(ev) = 4 wait states since od write -> ZERO s_nop!
            E(f"v_dot2_f32_f16 v{acc_od}, v{xf_base + 2 * (j - 1) + 1}, v{od}, v{acc_od}")
        E(f"v_and_or_b32      v{ev}, v{t1}, {s_m_e0}, v{t0}")
        E(f"v_pk_mul_f16      v{ev}, v{ev}, {s_k256}")

        E(f"v_and_b32_e32     v{t0}, {s_m_s0}, {w_r}")
        E(f"v_lshrrev_b32_e32 v{t1}, 1, {w_r}")
        E(f"v_and_or_b32      v{od}, v{t1}, {s_m_e0}, v{t0}")
        E(f"v_pk_mul_f16      v{od}, v{od}, {s_k256}")

        # 4 VALU cycles since ev write (>= 2 required) -> ZERO s_nop!
        E(f"v_dot2_f32_f16 v{acc_ev}, v{xf_base + 2 * j}, v{ev}, v{acc_ev}")

    # Hide the >= 2 VALU->DLop wait states for final `od` behind UE8M0 decode (7 VALU ops -> ZERO s_nop 1!)
    _emit_ue8m0_exact_sgpr(E, s_sb, v_sc, t0, s_zero_e8m0, s_nan_e8m0, s_255)
    E(f"v_dot2_f32_f16 v{acc_od}, v{xf_base + 7}, v{od}, v{acc_od}")
    E("s_nop 3")
    E(f"v_add_f32_e32 v{acc_ev}, v{acc_ev}, v{acc_od}")


def _emit_dpp_reduce_batch(E, regs: list[int], tmps: list[int], ctrls: tuple[str, ...]) -> None:
    """Hazard-safe interleaved DPP FP32 sum (`s_nop 1` clears VALU->DPP 2-cycle hazard)."""
    for ctrl in ctrls:
        E("s_nop 1")
        for r, t in zip(regs, tmps):
            E(f"v_mov_b32_dpp v{t}, v{r} {ctrl} row_mask:0xf bank_mask:0xf")
        for r, t in zip(regs, tmps):
            E(f"v_add_f32_e32 v{r}, v{r}, v{t}")


def _emit_row16_sum_dpp(E, regs: list[int], tmps: list[int]) -> None:
    _emit_dpp_reduce_batch(
        E,
        regs,
        tmps,
        ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_half_mirror", "row_mirror"),
    )


def _emit_wave64_sum_dpp(
    E,
    regs: list[int],
    tmps: list[int],
    s_tmps: tuple[int, int, int, int],
) -> None:
    """Zero-LDS Wave64 sum via 4x DPP (16-lane row sum) + 4x `v_readlane_b32` (0,16,32,48)."""
    _emit_row16_sum_dpp(E, regs, tmps)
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


def _emit_row16_max_u64_dpp(E, pair: int, tmp_pair: int) -> None:
    """4-step 16-lane DPP unsigned 64-bit max on even-aligned pair `v[pair:pair+1]`."""
    assert pair % 2 == 0 and tmp_pair % 2 == 0
    for ctrl in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_half_mirror", "row_mirror"):
        E("s_nop 1")
        E(f"v_mov_b32_dpp v{tmp_pair},     v{pair}     {ctrl} row_mask:0xf bank_mask:0xf")
        E(f"v_mov_b32_dpp v{tmp_pair + 1}, v{pair + 1} {ctrl} row_mask:0xf bank_mask:0xf")
        E(f"v_cmp_gt_u64_e32  vcc, v[{tmp_pair}:{tmp_pair+1}], v[{pair}:{pair+1}]")
        E(f"v_cndmask_b32_e32 v{pair},     v{pair},     v{tmp_pair},     vcc")
        E(f"v_cndmask_b32_e32 v{pair + 1}, v{pair + 1}, v{tmp_pair + 1}, vcc")


def _emit_umax_u64(E, dst_pair: int, cand_pair: int) -> None:
    """Branchless `v[dst_pair:dst_pair+1] = max_u64(dst, cand)`."""
    assert dst_pair % 2 == 0 and cand_pair % 2 == 0
    E(f"v_cmp_gt_u64_e32  vcc, v[{cand_pair}:{cand_pair+1}], v[{dst_pair}:{dst_pair+1}]")
    E(f"v_cndmask_b32_e32 v{dst_pair},     v{dst_pair},     v{cand_pair},     vcc")
    E(f"v_cndmask_b32_e32 v{dst_pair + 1}, v{dst_pair + 1}, v{cand_pair + 1}, vcc")


def _emit_pack_logit_id_u64(
    E,
    v_val: int,
    v_gid: int,
    dst_pair: int,
    t0: int,
    t1: int,
    t2: int,
    s_abs: str,
    s_inf: str,
    s_sgn: str,
) -> None:
    """Exact bit-for-bit IEEE-754 `pack_logit_id_u64(float v, uint32_t global_id)` matching `cdna`:
      - NaN -> `0ull` (both hi=0 and lo=0)
      - `-0.0f` normalized to `+0.0f` (`ord = 0x80000000`)
      - Ordered uint32 `ord = sign ? ~u : (u ^ 0x80000000)` in high 32 bits
      - `0xFFFFFFFFu - global_id` (`~global_id`) in low 32 bits (lowest global_id wins ties!)
    """
    assert dst_pair % 2 == 0
    dst_lo, dst_hi = dst_pair, dst_pair + 1
    assert len({dst_lo, dst_hi, t0, t1, t2}) == 5
    E(f"v_and_b32_e32     v{t0}, {s_abs}, v{v_val}")
    E(f"v_cmp_ne_u32_e32  vcc, 0, v{t0}")
    E(f"v_cndmask_b32_e32 v{t1}, 0, v{v_val}, vcc")
    E(f"v_not_b32_e32     v{t2}, v{t1}")
    E(f"v_xor_b32_e32     v{dst_hi}, {s_sgn}, v{t1}")
    E(f"v_cmp_gt_i32_e32  vcc, 0, v{t1}")
    E(f"v_cndmask_b32_e32 v{dst_hi}, v{dst_hi}, v{t2}, vcc")
    E(f"v_not_b32_e32     v{dst_lo}, v{v_gid}")
    E(f"v_cmp_ge_u32_e32  vcc, {s_inf}, v{t0}")
    E(f"v_cndmask_b32_e32 v{dst_hi}, 0, v{dst_hi}, vcc")
    E(f"v_cndmask_b32_e32 v{dst_lo}, 0, v{dst_lo}, vcc")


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
    """Exact IEEE-754 RNE FP32 -> BF16 (preserves NaN as qNaN)."""
    assert v_dst != t0 and v_dst != t1 and t0 != t1
    E(f"v_bfe_u32         v{t0}, v{v_src}, 16, 1")
    E(f"v_add_u32_e32     v{t0}, {s_7fff}, v{t0}")
    E(f"v_add_u32_e32     v{t0}, v{v_src}, v{t0}")
    E(f"v_lshrrev_b32_e32 v{t0}, 16, v{t0}")
    E(f"v_lshrrev_b32_e32 v{t1}, 16, v{v_src}")
    E(f"v_or_b32_e32      v{t1}, 64, v{t1}")
    E(f"v_and_b32_e32     v{v_dst}, {s_7fffffff}, v{v_src}")
    E(f"v_cmp_lt_u32_e32  vcc, {s_7f800000}, v{v_dst}")
    E(f"v_cndmask_b32_e32 v{v_dst}, v{t0}, v{t1}, vcc")


def _emit_safe_sigmoid_f32(
    E,
    v_x: int,
    v_sig: int,
    t0: int,
    t1: int,
    t2: int,
    s_abs: str,
    s_neg_log2e: str,
) -> None:
    """Branchless overflow-free `sigmoid(x)` for all finite/infinite/NaN `x`:
      `e = exp2(-log2(e) * |x|) in [0, 1]`, `r = 1 / (1 + e)`, `sig = (x >= 0) ? r : e*r`.
    """
    assert len({v_sig, t0, t1, t2}) == 4 or (v_sig == v_x and len({v_x, t0, t1, t2}) == 4)
    E(f"v_and_b32_e32     v{t0}, {s_abs}, v{v_x}")
    E(f"v_mul_f32_e32     v{t0}, {s_neg_log2e}, v{t0}")
    E(f"v_exp_f32_e32     v{t0}, v{t0}")
    E(f"v_add_f32_e32     v{t1}, 1.0, v{t0}")
    E(f"v_rcp_f32_e32     v{t1}, v{t1}")
    E(f"v_mul_f32_e32     v{t2}, v{t0}, v{t1}")
    E(f"v_cmp_le_f32_e32  vcc, 0, v{v_x}")
    E(f"v_cndmask_b32_e32 v{v_sig}, v{t2}, v{t1}, vcc")


def _emit_prefilter_atomic_umax_x2(
    E,
    ab: AsmBuilder,
    v_off: int,
    cand_pair: int,
    cur_pair: int,
    s_base_pair: str,
    s_exec_pair: str,
    tag: str,
) -> None:
    """Relaxed `global_load_dwordx2 glc` pre-filter + `global_atomic_umax_x2`."""
    assert cand_pair % 2 == 0 and cur_pair % 2 == 0
    E(f"global_load_dwordx2 v[{cur_pair}:{cur_pair+1}], v{v_off}, {s_base_pair} glc")
    E("s_waitcnt vmcnt(0)")
    E(f"v_cmp_gt_u64_e32 vcc, v[{cand_pair}:{cand_pair+1}], v[{cur_pair}:{cur_pair+1}]")
    E(f"s_and_saveexec_b64 {s_exec_pair}, vcc")
    E(f"s_cbranch_execz .Lskip_at_{tag}")
    E(f"global_atomic_umax_x2 v{v_off}, v[{cand_pair}:{cand_pair+1}], {s_base_pair}")
    ab.label(f".Lskip_at_{tag}")
    E(f"s_mov_b64 exec, {s_exec_pair}")


# ============================================================================
# 2. Kernel 1: BF16 LM-Head Greedy Argmax T=1 (`q4nc_c3_lm_head_bf16_h2048_m1_kp`)
# ============================================================================

def emit_lm_head_bf16_m1_asm(
    name: str = "q4nc_c3_lm_head_bf16_h2048_m1_kp",
) -> str:
    """Emit COV6 `_kp` BF16 LM-Head Greedy Argmax for `T == 1`, any `H % 256 == 0`.

    Dedicated `H == 2048` turbo path keeps ALL 4 KiB of `x` in VGPRs `v[32:47]`
    (ZERO `x` loads in the persistent vocab loop!) with cross-row 2-ahead `slc`
    streaming, `v_pk_fma_f32`, Wave64 DPP, exact `pack_logit_id_u64`, and
    `global_atomic_umax_x2`. General path covers any other `H % 256 == 0`.

    Grid : (min(8 * cu_count, ceil(vocab_local / 4)), 1, 1)
    Block: (256, 1, 1)  [4 Waves, 32 B LDS, 52 VGPR + 0 AGPR -> 32 waves/CU!]

    KernArgs (48 B, 10 dwords preloaded + 1 `s_load_dword` @ 0x28):
      0x00 (8B): x_bf16       (const u16* [1, H])   -> s[6:7]
      0x08 (8B): w_bf16       (const u16* [V, H])   -> s[8:9]
      0x10 (8B): row_best_u64 (u64*       [1])      -> s[10:11]
      0x18 (4B): num_tokens   (i32, == 1)           -> s12
      0x1C (4B): hidden_size  (i32, H % 256 == 0)   -> s13
      0x20 (4B): vocab_local  (i32)                 -> s14
      0x24 (4B): vocab_offset (i32)                 -> s15
      0x28 (4B): grid_x       (i32)                 -> s_load s18
      0x2C (4B): _pad         (u32)
    """
    args = [
        ("x_bf16",       8, "global_buffer"),
        ("w_bf16",       8, "global_buffer"),
        ("row_best_u64", 8, "global_buffer"),
        ("num_tokens",   4, "by_value"),
        ("hidden_size",  4, "by_value"),
        ("vocab_local",  4, "by_value"),
        ("vocab_offset", 4, "by_value"),
        ("grid_x",       4, "by_value"),
        ("_pad",         4, "by_value"),
    ]
    ab = AsmBuilder(
        name=name,
        vgpr_count=52,
        agpr_count=0,
        sgpr_count=64,
        lds_bytes=32,
        max_flat_wg=256,
        args=args,
        wg_id_x=1,
        wg_id_y=0,
        wg_id_z=0,
        kernarg_preload_dwords=10,
    )
    assert ab.wg_x_sgpr == 16
    E = ab.emit

    # --- AMDHSA COV6 Dual-Entry ---
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")

    E("s_load_dword s18, s[4:5], 0x28")             # s18 = grid_x
    E("s_mov_b32 s19, s16")                         # s19 = wg_x
    # Thread / wave coordinates (space v_lshrrev -> v_readfirstlane by >= 2 VALU ops!)
    E("v_mov_b32_e32     v48, v0")                  # tid (0..255)
    E("v_lshrrev_b32_e32 v49, 6, v48")              # wave (0..3)
    E("v_and_b32_e32     v30, 63, v48")             # lane (0..63)
    E("v_lshlrev_b32_e32 v31, 4, v30")              # w_voff = lane * 16 (0..1008)
    E("v_mov_b32_e32     v22, 0")                   # best_lo = 0
    E("v_mov_b32_e32     v23, 0")                   # best_hi = 0
    E("v_readfirstlane_b32 s20, v49")               # s20 = wave (0..3)

    # Constants
    E("s_mov_b32 s44, 0xFFFF0000")                  # BF16 hi16 mask
    E("s_mov_b32 s45, 0x7FFFFFFF")                  # abs mask
    E("s_mov_b32 s46, 0x7F800000")                  # +Inf bits
    E("s_mov_b32 s47, 0x80000000")                  # sign bit

    E("s_waitcnt lgkmcnt(0)")

    # Persistent vocab row assignment: s24 = v = wg_x*4 + wave; s25 = v_stride = grid_x*4
    E("s_lshl_b32 s24, s19, 2")
    E("s_add_u32  s24, s24, s20")
    E("s_lshl_b32 s25, s18, 2")

    # If v >= vocab_local, skip directly to CTA reduction (best stays 0ull -> barrier-safe!)
    E("s_cmp_lt_u32 s24, s14")
    E("s_cbranch_scc0 .Lcta_reduce")

    # Dispatch H == 2048 register-cached turbo path vs general H % 256 == 0 path
    E("s_cmp_eq_u32 s13, 2048")
    E("s_cbranch_scc0 .Lgen_path")

    # ========================================================================
    # Path A: H == 2048 Turbo Path (x[0..2047] resident in VGPRs v[32:47]!)
    # ========================================================================
    # Full 64-bit w_ptr = w_bf16 + v * 4096; w_step = v_stride * 4096
    E("s_lshl_b32 s30, s24, 12")
    E("s_lshr_b32 s31, s24, 20")
    E("s_add_u32  s26, s8, s30")
    E("s_addc_u32 s27, s9, s31")                    # s[26:27] = w_ptr
    E("s_lshl_b32 s28, s25, 12")
    E("s_lshr_b32 s29, s25, 20")                    # s[28:29] = w_step

    # Load ALL 4096 B of x ONCE into v[32:47] (L1/L2), THEN prefetch first row's w_A, w_B (slc)!
    E("global_load_dwordx4 v[32:35], v31, s[6:7] offset:0")
    E("global_load_dwordx4 v[36:39], v31, s[6:7] offset:1024")
    E("global_load_dwordx4 v[40:43], v31, s[6:7] offset:2048")
    E("global_load_dwordx4 v[44:47], v31, s[6:7] offset:3072")
    E("global_load_dwordx4 v[0:3],   v31, s[26:27] offset:0    slc")
    E("global_load_dwordx4 v[4:7],   v31, s[26:27] offset:1024 slc")

    ab.label(".Lh2048_loop")
    # Precompute next row index & pointer
    E("s_add_u32  s32, s24, s25")                   # v_next
    E("s_add_u32  s34, s26, s28")
    E("s_addc_u32 s35, s27, s29")                   # w_next_ptr

    # Chunk 0: fire chunk 2 (w_C), wait vmcnt(2) -> w_A (& x on iter 0!) ready
    E("global_load_dwordx4 v[8:11], v31, s[26:27] offset:2048 slc")
    E("v_mov_b32_e32 v12, 0")
    E("v_mov_b32_e32 v13, 0")
    E("s_waitcnt vmcnt(2)")
    _emit_dot8_bf16_pk(E, 32, 0, 12, 14, 16, "s44")

    # Chunk 1: fire chunk 3 (w_A), wait vmcnt(2) -> w_B ready
    E("global_load_dwordx4 v[0:3], v31, s[26:27] offset:3072 slc")
    E("s_waitcnt vmcnt(2)")
    _emit_dot8_bf16_pk(E, 36, 4, 12, 14, 16, "s44")

    # Chunk 2: wait vmcnt(1) -> w_C ready
    E("s_waitcnt vmcnt(1)")
    _emit_dot8_bf16_pk(E, 40, 8, 12, 14, 16, "s44")

    # Chunk 3: wait vmcnt(0) -> w_A ready
    E("s_waitcnt vmcnt(0)")
    _emit_dot8_bf16_pk(E, 44, 0, 12, 14, 16, "s44")

    # Cross-row 2-ahead prefetch: fire next row's w_A, w_B BEFORE DPP + argmax!
    E("s_cmp_lt_u32 s32, s14")
    E("s_cbranch_scc0 .Lh2048_nopref")
    E("global_load_dwordx4 v[0:3], v31, s[34:35] offset:0    slc")
    E("global_load_dwordx4 v[4:7], v31, s[34:35] offset:1024 slc")
    ab.label(".Lh2048_nopref")

    # Wave64 DPP sum + exact pack_logit_id_u64 + u64 max
    E("v_add_f32_e32 v12, v12, v13")
    _emit_wave64_sum_dpp(E, [12], [26, 27], (40, 41, 42, 43))
    E("s_add_u32     s36, s15, s24")                # global_id = vocab_offset + v
    E("v_mov_b32_e32 v29, s36")
    _emit_pack_logit_id_u64(E, 12, 29, 24, 26, 27, 28, "s45", "s46", "s47")
    _emit_umax_u64(E, 22, 24)

    # Advance to next row
    E("s_mov_b32  s24, s32")
    E("s_mov_b64  s[26:27], s[34:35]")
    E("s_cmp_lt_u32 s24, s14")
    E("s_cbranch_scc1 .Lh2048_loop")
    E("s_branch .Lcta_reduce")

    # ========================================================================
    # Path B: General H % 256 == 0 (e.g. H=256, 768, 3072, 4096, 5120, ...)
    # ========================================================================
    ab.label(".Lgen_path")
    E("s_lshl_b32   s36, s13, 1")                   # row_bytes = H * 2
    E("s_lshr_b32   s37, s13, 9")                   # n_k512 = H >> 9
    E("s_lshr_b32   s38, s13, 8")
    E("s_and_b32    s38, s38, 1")                   # has_t256 = (H >> 8) & 1

    # Full 64-bit w_row_ptr = w_bf16 + v * row_bytes; w_step = v_stride * row_bytes
    E("s_mul_i32    s30, s24, s36")
    E("s_mul_hi_u32 s31, s24, s36")
    E("s_add_u32    s26, s8, s30")
    E("s_addc_u32   s27, s9, s31")                  # s[26:27] = w_row_ptr
    E("s_mul_i32    s28, s25, s36")
    E("s_mul_hi_u32 s29, s25, s36")                 # s[28:29] = w_step

    ab.label(".Lgen_row_loop")
    E("v_mov_b32_e32 v12, 0")
    E("v_mov_b32_e32 v13, 0")
    E("s_mov_b64     s[32:33], s[26:27]")           # w_cur_ptr
    E("s_mov_b64     s[34:35], s[6:7]")             # x_cur_ptr

    E("s_cmp_eq_u32 s37, 0")
    E("s_cbranch_scc1 .Lgen_tail256")

    # 1-ahead FIFO-safe streaming over n_k512 chunks (1024 B each)
    E("global_load_dwordx4 v[0:3],   v31, s[32:33] offset:0 slc")
    E("global_load_dwordx4 v[32:35], v31, s[34:35] offset:0")
    E("s_mov_b32 s39, s37")                         # rem = n_k512
    E("s_cmp_eq_u32 s39, 1")
    E("s_cbranch_scc1 .Lgen_last_even")

    ab.label(".Lgen_k_loop")
    # Invariant: rem >= 2, EVEN (v[0:3], v[32:35]) in flight at cur+0
    E("global_load_dwordx4 v[4:7],   v31, s[32:33] offset:1024 slc")
    E("global_load_dwordx4 v[36:39], v31, s[34:35] offset:1024")
    E("s_waitcnt vmcnt(2)")
    _emit_dot8_bf16_pk(E, 32, 0, 12, 14, 16, "s44")
    E("s_add_u32  s32, s32, 2048")
    E("s_addc_u32 s33, s33, 0")
    E("s_add_u32  s34, s34, 2048")
    E("s_addc_u32 s35, s35, 0")
    E("s_sub_u32  s39, s39, 2")
    E("s_cmp_eq_u32 s39, 0")
    E("s_cbranch_scc1 .Lgen_last_odd")
    E("global_load_dwordx4 v[0:3],   v31, s[32:33] offset:0 slc")
    E("global_load_dwordx4 v[32:35], v31, s[34:35] offset:0")
    E("s_waitcnt vmcnt(2)")
    _emit_dot8_bf16_pk(E, 36, 4, 12, 14, 16, "s44")
    E("s_cmp_gt_u32 s39, 1")
    E("s_cbranch_scc1 .Lgen_k_loop")

    ab.label(".Lgen_last_even")
    E("s_waitcnt vmcnt(0)")
    _emit_dot8_bf16_pk(E, 32, 0, 12, 14, 16, "s44")
    E("s_add_u32  s32, s32, 1024")
    E("s_addc_u32 s33, s33, 0")
    E("s_add_u32  s34, s34, 1024")
    E("s_addc_u32 s35, s35, 0")
    E("s_branch .Lgen_tail256")

    ab.label(".Lgen_last_odd")
    E("s_waitcnt vmcnt(0)")
    _emit_dot8_bf16_pk(E, 36, 4, 12, 14, 16, "s44")

    ab.label(".Lgen_tail256")
    E("s_cmp_eq_u32 s38, 0")
    E("s_cbranch_scc1 .Lgen_row_end")
    # 256-BF16 tail (512 B = lanes 0..31 * 16 B)
    E("v_cmp_gt_u32_e32 vcc, 32, v30")
    E("s_and_saveexec_b64 s[58:59], vcc")
    E("global_load_dwordx4 v[0:3],   v31, s[32:33] offset:0 slc")
    E("global_load_dwordx4 v[32:35], v31, s[34:35] offset:0")
    E("s_waitcnt vmcnt(0)")
    _emit_dot8_bf16_pk(E, 32, 0, 12, 14, 16, "s44")
    E("s_mov_b64 exec, s[58:59]")

    ab.label(".Lgen_row_end")
    E("v_add_f32_e32 v12, v12, v13")
    _emit_wave64_sum_dpp(E, [12], [26, 27], (40, 41, 42, 43))
    E("s_add_u32     s40, s15, s24")
    E("v_mov_b32_e32 v29, s40")
    _emit_pack_logit_id_u64(E, 12, 29, 24, 26, 27, 28, "s45", "s46", "s47")
    _emit_umax_u64(E, 22, 24)

    E("s_add_u32  s24, s24, s25")
    E("s_add_u32  s26, s26, s28")
    E("s_addc_u32 s27, s27, s29")
    E("s_cmp_lt_u32 s24, s14")
    E("s_cbranch_scc1 .Lgen_row_loop")

    # ========================================================================
    # CTA 4-Wave Reduction + Relaxed Pre-Filter `global_atomic_umax_x2`
    # ========================================================================
    ab.label(".Lcta_reduce")
    E("v_cmp_eq_u32_e32 vcc, 0, v30")
    E("s_and_saveexec_b64 s[58:59], vcc")
    E("v_lshlrev_b32_e32 v26, 3, v49")              # wave * 8
    E("ds_write_b64 v26, v[22:23] offset:0")
    E("s_mov_b64 exec, s[58:59]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    E("s_cmp_eq_u32 s20, 0")
    E("s_cbranch_scc0 .Lexit")
    E("v_cmp_eq_u32_e32 vcc, 0, v30")
    E("s_and_saveexec_b64 s[58:59], vcc")
    E("v_mov_b32_e32 v26, 0")
    E("ds_read_b64 v[22:23], v26 offset:0")
    E("ds_read_b64 v[24:25], v26 offset:8")
    E("ds_read_b64 v[28:29], v26 offset:16")
    E("ds_read_b64 v[32:33], v26 offset:24")
    E("s_waitcnt lgkmcnt(0)")
    _emit_umax_u64(E, 22, 24)
    _emit_umax_u64(E, 28, 32)
    _emit_umax_u64(E, 22, 28)
    _emit_prefilter_atomic_umax_x2(E, ab, 26, 22, 24, "s[10:11]", "s[56:57]", "m1")
    E("s_mov_b64 exec, s[58:59]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


# ============================================================================
# 3. Kernel 2: BF16 LM-Head Greedy Argmax T=1..4 (`q4nc_c3_lm_head_bf16_h2048_m4_kp`)
# ============================================================================

def emit_lm_head_bf16_m4_asm(
    name: str = "q4nc_c3_lm_head_bf16_h2048_m4_kp",
) -> str:
    """Emit COV6 `_kp` BF16 LM-Head Greedy Argmax for `T in 1..4`, any `H % 256 == 0`.

    Primary path (`T*H*2 <= 16384 && H % 512 == 0`, incl. Qwen4 `H=2048, T=1..4`):
      - Caches all `x[0..T-1, 0..H-1]` in 16 KiB bank-conflict-free LDS (4 CTAs/CU = 16 waves/CU!).
      - 2-ahead 3-buffer `slc` ring on weights (unpacks `w` ONCE across all `T` tokens!).
      - Overlapped `ds_read_b128` + `v_pk_fma_f32`, Wave64 DPP, exact `pack_logit_id_u64`,
        and relaxed-prefiltered `global_atomic_umax_x2`.
    Fallback path (`T*H*2 > 16384 || H % 512 != 0`, incl. `H=3072/5120, T=3..4`):
      - 1-ahead FIFO-safe `slc` weight streaming + cached global `x` loads.

    Grid : (min(4 * cu_count, ceil(vocab_local / 4)), 1, 1)
    Block: (256, 1, 1)  [4 Waves, 16384 B LDS, 56 VGPR + 0 AGPR -> 16 waves/CU!]

    KernArgs (48 B, identical to `m1_kp`):
      0x00 (8B): x_bf16       | 0x08 (8B): w_bf16      | 0x10 (8B): row_best_u64
      0x18 (4B): num_tokens   | 0x1C (4B): hidden_size | 0x20 (4B): vocab_local
      0x24 (4B): vocab_offset | 0x28 (4B): grid_x      | 0x2C (4B): _pad
    """
    args = [
        ("x_bf16",       8, "global_buffer"),
        ("w_bf16",       8, "global_buffer"),
        ("row_best_u64", 8, "global_buffer"),
        ("num_tokens",   4, "by_value"),
        ("hidden_size",  4, "by_value"),
        ("vocab_local",  4, "by_value"),
        ("vocab_offset", 4, "by_value"),
        ("grid_x",       4, "by_value"),
        ("_pad",         4, "by_value"),
    ]
    LDS_SIZE = 16384
    ab = AsmBuilder(
        name=name,
        vgpr_count=56,
        agpr_count=0,
        sgpr_count=80,
        lds_bytes=LDS_SIZE,
        max_flat_wg=256,
        args=args,
        wg_id_x=1,
        wg_id_y=0,
        wg_id_z=0,
        kernarg_preload_dwords=10,
    )
    assert ab.wg_x_sgpr == 16
    E = ab.emit

    # --- AMDHSA COV6 Dual-Entry ---
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")

    E("s_load_dword s18, s[4:5], 0x28")             # s18 = grid_x
    E("s_mov_b32 s19, s16")                         # s19 = wg_x
    E("v_mov_b32_e32     v52, v0")                  # tid (0..255)
    E("v_lshrrev_b32_e32 v49, 6, v52")              # wave (0..3)
    E("v_and_b32_e32     v48, 63, v52")             # lane (0..63)
    E("v_lshlrev_b32_e32 v50, 4, v48")              # w_voff = lane * 16 (0..1008)
    # Zero best[0..3] (v[32:39])
    for r in range(32, 40):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("v_readfirstlane_b32 s20, v49")               # s20 = wave (0..3)

    # Constants
    E("s_mov_b32 s44, 0xFFFF0000")                  # BF16 hi16 mask
    E("s_mov_b32 s45, 0x7FFFFFFF")                  # abs mask
    E("s_mov_b32 s46, 0x7F800000")                  # +Inf bits
    E("s_mov_b32 s47, 0x80000000")                  # sign bit

    E("s_waitcnt lgkmcnt(0)")

    # Derived scalar dims:
    # s21 = row_bytes = H * 2; s22 = n_k512 = H >> 9; s23 = has_t256 = (H >> 8) & 1
    E("s_lshl_b32 s21, s13, 1")
    E("s_lshr_b32 s22, s13, 9")
    E("s_lshr_b32 s23, s13, 8")
    E("s_and_b32  s23, s23, 1")

    # Persistent row assignment: s24 = v = wg_x*4 + wave; s25 = v_stride = grid_x*4
    E("s_lshl_b32 s24, s19, 2")
    E("s_add_u32  s24, s24, s20")
    E("s_lshl_b32 s25, s18, 2")

    # Full 64-bit w_row_ptr (s[26:27]) & w_step (s[28:29])
    E("s_mul_i32    s30, s24, s21")
    E("s_mul_hi_u32 s31, s24, s21")
    E("s_add_u32    s26, s8, s30")
    E("s_addc_u32   s27, s9, s31")
    E("s_mul_i32    s28, s25, s21")
    E("s_mul_hi_u32 s29, s25, s21")

    # Check if x fits in 16 KiB LDS AND H % 512 == 0 AND n_k512 >= 2:
    # x_total_bytes = T * (H * 2)
    E("s_mul_i32  s30, s12, s21")                   # s30 = T * H * 2
    E("s_cmp_le_u32 s30, 16384")
    E("s_cbranch_scc0 .Lnon_lds_path")
    E("s_cmp_eq_u32 s23, 0")
    E("s_cbranch_scc0 .Lnon_lds_path")
    E("s_cmp_ge_u32 s22, 2")
    E("s_cbranch_scc0 .Lnon_lds_path")

    # ========================================================================
    # Path A: 16 KiB Bank-Free LDS `x` Cache + 2-Ahead 3-Buffer `slc` Ring
    # ========================================================================
    # ALL 4 waves cooperatively load x[0..T-1, 0..H-1] into LDS[0..x_total_bytes-1]
    E("v_lshlrev_b32_e32 v53, 4, v52")              # byte_off = tid * 16
    E("s_mov_b32 s31, 4096")                        # stride = 256 * 16 B
    ab.label(".Llds_x_load_loop")
    E("v_cmp_lt_u32_e64 s[60:61], v53, s30")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("s_cbranch_execz .Llds_x_load_done")
    E("global_load_dwordx4 v[0:3], v53, s[6:7]")
    E("s_waitcnt vmcnt(0)")
    E("ds_write_b128 v53, v[0:3] offset:0")
    E("s_mov_b64 exec, s[62:63]")
    E("v_add_u32_e32 v53, s31, v53")
    E("s_branch .Llds_x_load_loop")
    ab.label(".Llds_x_load_done")
    E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    # Skip vocab loop if v >= vocab_local (still hits final s_barrier in .Lcta_reduce!)
    E("s_cmp_lt_u32 s24, s14")
    E("s_cbranch_scc0 .Lcta_reduce")

    step_uid = [0]

    def emit_lds_chunk_compute(w_reg: int) -> None:
        uid = step_uid[0]
        step_uid[0] += 1
        # Unpack w ONCE into v[12:19] for all T tokens!
        _emit_unpack_bf16x8(E, w_reg, 12, "s44")
        # Overlapped ds_read_b128 across t = 0..T-1 (v51 = chunk_base + lane*16, s21 = H*2)
        E("ds_read_b128 v[20:23], v51 offset:0")
        E("s_cmp_lt_u32 s12, 2")
        E(f"s_cbranch_scc1 .Lm4_t0_{uid}")
        E("v_add_u32_e32 v53, s21, v51")
        E("ds_read_b128 v[44:47], v53 offset:0")
        E("s_waitcnt lgkmcnt(1)")
        _emit_dot8_bf16_preunpacked_pk(E, 20, 12, 24, 40, "s44")
        E("s_cmp_lt_u32 s12, 3")
        E(f"s_cbranch_scc1 .Lm4_t1_{uid}")
        E("v_add_u32_e32 v53, s21, v53")
        E("ds_read_b128 v[20:23], v53 offset:0")
        E("s_waitcnt lgkmcnt(1)")
        _emit_dot8_bf16_preunpacked_pk(E, 44, 12, 26, 40, "s44")
        E("s_cmp_lt_u32 s12, 4")
        E(f"s_cbranch_scc1 .Lm4_t2_{uid}")
        E("v_add_u32_e32 v53, s21, v53")
        E("ds_read_b128 v[44:47], v53 offset:0")
        E("s_waitcnt lgkmcnt(1)")
        _emit_dot8_bf16_preunpacked_pk(E, 20, 12, 28, 40, "s44")
        E("s_waitcnt lgkmcnt(0)")
        _emit_dot8_bf16_preunpacked_pk(E, 44, 12, 30, 40, "s44")
        E(f"s_branch .Lm4_tdone_{uid}")

        ab.label(f".Lm4_t0_{uid}")
        E("s_waitcnt lgkmcnt(0)")
        _emit_dot8_bf16_preunpacked_pk(E, 20, 12, 24, 40, "s44")
        E(f"s_branch .Lm4_tdone_{uid}")

        ab.label(f".Lm4_t1_{uid}")
        E("s_waitcnt lgkmcnt(0)")
        _emit_dot8_bf16_preunpacked_pk(E, 44, 12, 26, 40, "s44")
        E(f"s_branch .Lm4_tdone_{uid}")

        ab.label(f".Lm4_t2_{uid}")
        E("s_waitcnt lgkmcnt(0)")
        _emit_dot8_bf16_preunpacked_pk(E, 20, 12, 28, 40, "s44")

        ab.label(f".Lm4_tdone_{uid}")
        E("v_add_u32_e32 v51, s32, v51")            # x_lds_cur += 1024 (s32 = 1024)

    E("s_mov_b32 s32, 1024")
    # Prologue row 0: fire w_A (chunk 0) and w_B (chunk 1)
    E("global_load_dwordx4 v[0:3], v50, s[26:27] offset:0    slc")
    E("global_load_dwordx4 v[4:7], v50, s[26:27] offset:1024 slc")

    ab.label(".Llds_row_loop")
    # Zero acc[0..3] (v[24:31])
    for r in range(24, 32):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("v_mov_b32_e32 v51, v50")                     # x_lds_cur = lane * 16
    # s[34:35] = w_pref_ptr = w_row_ptr + 2048; s36 = rem = n_k512 - 2
    E("s_add_u32  s34, s26, 2048")
    E("s_addc_u32 s35, s27, 0")
    E("s_sub_u32  s36, s22, 2")

    # 2-ahead 3-buffer ring loop (handles ALL n_k512 >= 2; H==2048 jumps right to .Llds_tail2!)
    ab.label(".Llds_ring_top")
    E("s_cmp_lt_u32 s36, 3")
    E("s_cbranch_scc1 .Llds_ring_tail")

    # Step 0: prefetch w_C @ +0, wait vmcnt(2), compute w_A
    E("global_load_dwordx4 v[8:11], v50, s[34:35] offset:0 slc")
    E("s_waitcnt vmcnt(2)")
    emit_lds_chunk_compute(0)

    # Step 1: prefetch w_A @ +1024, wait vmcnt(2), compute w_B
    E("global_load_dwordx4 v[0:3], v50, s[34:35] offset:1024 slc")
    E("s_waitcnt vmcnt(2)")
    emit_lds_chunk_compute(4)

    # Step 2: prefetch w_B @ +2048, wait vmcnt(2), compute w_C
    E("global_load_dwordx4 v[4:7], v50, s[34:35] offset:2048 slc")
    E("s_waitcnt vmcnt(2)")
    emit_lds_chunk_compute(8)

    E("s_add_u32  s34, s34, 3072")
    E("s_addc_u32 s35, s35, 0")
    E("s_sub_u32  s36, s36, 3")
    E("s_branch .Llds_ring_top")

    ab.label(".Llds_ring_tail")
    E("s_cmp_eq_u32 s36, 0")
    E("s_cbranch_scc1 .Llds_tail0")
    E("s_cmp_eq_u32 s36, 1")
    E("s_cbranch_scc1 .Llds_tail1")

    # s36 == 2 (e.g. H == 2048 -> 100% unrolled 4-chunk 2-ahead pipeline!):
    E("global_load_dwordx4 v[8:11], v50, s[34:35] offset:0 slc")
    E("s_waitcnt vmcnt(2)")
    emit_lds_chunk_compute(0)
    E("global_load_dwordx4 v[0:3], v50, s[34:35] offset:1024 slc")
    E("s_waitcnt vmcnt(2)")
    emit_lds_chunk_compute(4)
    E("s_waitcnt vmcnt(1)")
    emit_lds_chunk_compute(8)
    E("s_waitcnt vmcnt(0)")
    emit_lds_chunk_compute(0)
    E("s_branch .Llds_row_finish")

    ab.label(".Llds_tail1")
    E("global_load_dwordx4 v[8:11], v50, s[34:35] offset:0 slc")
    E("s_waitcnt vmcnt(2)")
    emit_lds_chunk_compute(0)
    E("s_waitcnt vmcnt(1)")
    emit_lds_chunk_compute(4)
    E("s_waitcnt vmcnt(0)")
    emit_lds_chunk_compute(8)
    E("s_branch .Llds_row_finish")

    ab.label(".Llds_tail0")
    E("s_waitcnt vmcnt(1)")
    emit_lds_chunk_compute(0)
    E("s_waitcnt vmcnt(0)")
    emit_lds_chunk_compute(4)

    ab.label(".Llds_row_finish")
    # Precompute next row & cross-row 2-ahead prefetch BEFORE DPP + argmax!
    E("s_add_u32  s38, s24, s25")                   # v_next
    E("s_add_u32  s40, s26, s28")
    E("s_addc_u32 s41, s27, s29")                   # w_next_ptr
    E("s_cmp_lt_u32 s38, s14")
    E("s_cbranch_scc0 .Llds_nopref")
    E("global_load_dwordx4 v[0:3], v50, s[40:41] offset:0    slc")
    E("global_load_dwordx4 v[4:7], v50, s[40:41] offset:1024 slc")
    ab.label(".Llds_nopref")

    # Batched Wave64 DPP sum + exact pack_logit_id_u64 + umax for t = 0..T-1
    for t in range(4):
        E(f"v_add_f32_e32 v{24 + 2*t}, v{24 + 2*t}, v{24 + 2*t + 1}")
    _emit_wave64_sum_dpp(E, [24, 26, 28, 30], [44, 45, 46, 47], (50, 51, 52, 53))
    E("s_add_u32     s50, s15, s24")                # global_id
    E("v_mov_b32_e32 v53, s50")
    for t in range(4):
        if t > 0:
            E(f"s_cmp_lt_u32 s12, {t + 1}")
            E("s_cbranch_scc1 .Llds_pack_done")
        _emit_pack_logit_id_u64(E, 24 + 2*t, 53, 42, 44, 45, 46, "s45", "s46", "s47")
        _emit_umax_u64(E, 32 + 2*t, 42)
    ab.label(".Llds_pack_done")

    E("s_mov_b32  s24, s38")
    E("s_mov_b64  s[26:27], s[40:41]")
    E("s_cmp_lt_u32 s24, s14")
    E("s_cbranch_scc1 .Llds_row_loop")
    E("s_branch .Lcta_reduce")

    # ========================================================================
    # Path B: Non-LDS Fallback (T*H*2 > 16384 or H % 512 != 0, e.g. H=3072/5120)
    # ========================================================================
    ab.label(".Lnon_lds_path")
    E("s_cmp_lt_u32 s24, s14")
    E("s_cbranch_scc0 .Lcta_reduce")

    # Precompute 64-bit x row base offsets: s[54:55]=x1, s[56:57]=x2, s[58:59]=x3
    E("s_add_u32  s54, s6, s21");  E("s_addc_u32 s55, s7, 0")
    E("s_add_u32  s56, s54, s21"); E("s_addc_u32 s57, s55, 0")
    E("s_add_u32  s58, s56, s21"); E("s_addc_u32 s59, s57, 0")

    def emit_nonlds_load_x(s_xoff_lo: str, s_xoff_hi: str, tag: str) -> None:
        # s[64:65] = x0 + xoff -> load v[20:23] (t=0)
        E(f"s_add_u32  s64, s6, {s_xoff_lo}");  E(f"s_addc_u32 s65, s7, {s_xoff_hi}")
        E("global_load_dwordx4 v[20:23], v50, s[64:65] offset:0")
        E("s_cmp_lt_u32 s12, 2")
        E(f"s_cbranch_scc1 .Lnlx_done_{tag}")
        E(f"s_add_u32  s64, s54, {s_xoff_lo}"); E(f"s_addc_u32 s65, s55, {s_xoff_hi}")
        E("global_load_dwordx4 v[44:47], v50, s[64:65] offset:0")
        E("s_cmp_lt_u32 s12, 3")
        E(f"s_cbranch_scc1 .Lnlx_done_{tag}")
        E(f"s_add_u32  s64, s56, {s_xoff_lo}"); E(f"s_addc_u32 s65, s57, {s_xoff_hi}")
        E("global_load_dwordx4 v[8:11], v50, s[64:65] offset:0")
        E("s_cmp_lt_u32 s12, 4")
        E(f"s_cbranch_scc1 .Lnlx_done_{tag}")
        E(f"s_add_u32  s64, s58, {s_xoff_lo}"); E(f"s_addc_u32 s65, s59, {s_xoff_hi}")
        E("global_load_dwordx4 v[16:19], v50, s[64:65] offset:0")
        ab.label(f".Lnlx_done_{tag}")

    def emit_nonlds_compute(w_reg: int, tag: str) -> None:
        # Compute t=3 first (x_3 in v[16:19]) so v[16:19] is freed for unpacked wf v[12:19]!
        E("s_cmp_lt_u32 s12, 4")
        E(f"s_cbranch_scc1 .Lnlc_u_{tag}")
        _emit_dot8_bf16_pk(E, 16, w_reg, 30, 40, 12, "s44")
        ab.label(f".Lnlc_u_{tag}")
        _emit_unpack_bf16x8(E, w_reg, 12, "s44")
        _emit_dot8_bf16_preunpacked_pk(E, 20, 12, 24, 40, "s44")
        E("s_cmp_lt_u32 s12, 2")
        E(f"s_cbranch_scc1 .Lnlc_done_{tag}")
        _emit_dot8_bf16_preunpacked_pk(E, 44, 12, 26, 40, "s44")
        E("s_cmp_lt_u32 s12, 3")
        E(f"s_cbranch_scc1 .Lnlc_done_{tag}")
        _emit_dot8_bf16_preunpacked_pk(E, 8, 12, 28, 40, "s44")
        ab.label(f".Lnlc_done_{tag}")

    ab.label(".Lnl_row_loop")
    for r in range(24, 32):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("s_mov_b64 s[34:35], s[26:27]")               # w_cur_ptr
    E("s_mov_b32 s36, 0")                           # x_off_lo = 0
    E("s_mov_b32 s37, 0")                           # x_off_hi = 0
    E("s_cmp_eq_u32 s22, 0")
    E("s_cbranch_scc1 .Lnl_tail256")

    # 1-ahead FIFO-safe streaming: load x_cur BEFORE w_next (slc) -> wait vmcnt(1)!
    E("global_load_dwordx4 v[0:3], v50, s[34:35] offset:0 slc")
    E("s_mov_b32 s38, s22")                         # rem = n_k512
    E("s_cmp_eq_u32 s38, 1")
    E("s_cbranch_scc1 .Lnl_last_even")

    ab.label(".Lnl_k_loop")
    emit_nonlds_load_x("s36", "s37", "ev")
    E("global_load_dwordx4 v[4:7], v50, s[34:35] offset:1024 slc")
    E("s_waitcnt vmcnt(1)")
    emit_nonlds_compute(0, "ev")
    E("s_add_u32  s36, s36, 1024"); E("s_addc_u32 s37, s37, 0")
    E("s_add_u32  s34, s34, 2048"); E("s_addc_u32 s35, s35, 0")
    E("s_sub_u32  s38, s38, 2")
    E("s_cmp_eq_u32 s38, 0")
    E("s_cbranch_scc1 .Lnl_last_odd")
    emit_nonlds_load_x("s36", "s37", "od")
    E("global_load_dwordx4 v[0:3], v50, s[34:35] offset:0 slc")
    E("s_waitcnt vmcnt(1)")
    emit_nonlds_compute(4, "od")
    E("s_add_u32  s36, s36, 1024"); E("s_addc_u32 s37, s37, 0")
    E("s_cmp_gt_u32 s38, 1")
    E("s_cbranch_scc1 .Lnl_k_loop")

    ab.label(".Lnl_last_even")
    emit_nonlds_load_x("s36", "s37", "lev")
    E("s_waitcnt vmcnt(0)")
    emit_nonlds_compute(0, "lev")
    E("s_add_u32  s34, s34, 1024"); E("s_addc_u32 s35, s35, 0")
    E("s_add_u32  s36, s36, 1024"); E("s_addc_u32 s37, s37, 0")
    E("s_branch .Lnl_tail256")

    ab.label(".Lnl_last_odd")
    emit_nonlds_load_x("s36", "s37", "lod")
    E("s_waitcnt vmcnt(0)")
    emit_nonlds_compute(4, "lod")
    E("s_add_u32  s36, s36, 1024"); E("s_addc_u32 s37, s37, 0")

    ab.label(".Lnl_tail256")
    E("s_cmp_eq_u32 s23, 0")
    E("s_cbranch_scc1 .Lnl_row_finish")
    E("v_cmp_gt_u32_e32 vcc, 32, v48")
    E("s_and_saveexec_b64 s[62:63], vcc")
    E("global_load_dwordx4 v[0:3], v50, s[34:35] offset:0 slc")
    emit_nonlds_load_x("s36", "s37", "t256")
    E("s_waitcnt vmcnt(0)")
    emit_nonlds_compute(0, "t256")
    E("s_mov_b64 exec, s[62:63]")

    ab.label(".Lnl_row_finish")
    for t in range(4):
        E(f"v_add_f32_e32 v{24 + 2*t}, v{24 + 2*t}, v{24 + 2*t + 1}")
    _emit_wave64_sum_dpp(E, [24, 26, 28, 30], [44, 45, 46, 47], (50, 51, 52, 53))
    E("s_add_u32     s50, s15, s24")
    E("v_mov_b32_e32 v53, s50")
    for t in range(4):
        if t > 0:
            E(f"s_cmp_lt_u32 s12, {t + 1}")
            E("s_cbranch_scc1 .Lnl_pack_done")
        _emit_pack_logit_id_u64(E, 24 + 2*t, 53, 42, 44, 45, 46, "s45", "s46", "s47")
        _emit_umax_u64(E, 32 + 2*t, 42)
    ab.label(".Lnl_pack_done")

    E("s_add_u32  s24, s24, s25")
    E("s_add_u32  s26, s26, s28")
    E("s_addc_u32 s27, s27, s29")
    E("s_cmp_lt_u32 s24, s14")
    E("s_cbranch_scc1 .Lnl_row_loop")

    # ========================================================================
    # Shared CTA 4-Wave Reduction + Relaxed Pre-Filter `global_atomic_umax_x2`
    # ========================================================================
    ab.label(".Lcta_reduce")
    E("s_barrier")                                  # ensure all LDS x reads finished before reusing LDS[0..127]!
    E("v_cmp_eq_u32_e32 vcc, 0, v48")
    E("s_and_saveexec_b64 s[62:63], vcc")
    E("v_lshlrev_b32_e32 v44, 5, v49")              # wave * 32
    for t in range(4):
        E(f"ds_write_b64 v44, v[{32 + 2*t}:{32 + 2*t + 1}] offset:{t * 8}")
    E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    E("s_cmp_eq_u32 s20, 0")
    E("s_cbranch_scc0 .Lexit")
    E("v_cmp_gt_u32_e32 vcc, s12, v48")             # lane < T
    E("s_and_saveexec_b64 s[62:63], vcc")
    E("v_lshlrev_b32_e32 v44, 3, v48")              # t * 8
    E("ds_read_b64 v[32:33], v44 offset:0")
    E("ds_read_b64 v[34:35], v44 offset:32")
    E("ds_read_b64 v[36:37], v44 offset:64")
    E("ds_read_b64 v[38:39], v44 offset:96")
    E("s_waitcnt lgkmcnt(0)")
    _emit_umax_u64(E, 32, 34)
    _emit_umax_u64(E, 36, 38)
    _emit_umax_u64(E, 32, 36)
    _emit_prefilter_atomic_umax_x2(E, ab, 44, 32, 42, "s[10:11]", "s[60:61]", "m4")
    E("s_mov_b64 exec, s[62:63]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


# ============================================================================
# 4. Kernel 3: MXFP8 LM-Head Greedy Argmax T=1 (`q4nc_c3_lm_head_mxfp8_m1_kp`)
# ============================================================================

def emit_lm_head_mxfp8_m1_asm(
    name: str = "q4nc_c3_lm_head_mxfp8_m1_kp",
) -> str:
    """Emit COV6 `_kp` MXFP8 LM-Head Greedy Argmax for `T == 1`, any `H % 256 == 0`.

    Covers Qwen4 (H=2048), NemoChonk (H=3072), DSV4.1 (H=5120) via 10 KiB bank-free
    de-interleaved FP16x2 `x` LDS cache (6 CTAs/CU = 24 waves/CU!), plus general
    H > 5120 global-load fallback.

    - 16 lanes/row (4 rows/wave, 16 rows/CTA), `global_load_dwordx4 ... slc` (256 B/row)
      + `global_load_ubyte ... slc` (8 B scales/row).
    - 2-ahead 3-buffer `slc` ring (`vmcnt(4)`).
    - Branchless 254/254 finite-exact FP8 E4M3FN -> FP16 (`v_pk_mul_f16(..., 256.0h)`).
    - MI200 ISA Table 26 hazard-free dual-accumulator `v_dot2_f32_f16` (ZERO `s_nop 1`
      in loop, `s_nop 3` before `v_add_f32`!).
    - Exact OCP UE8M0 scale (`0 -> 2^-127`, `255 -> qNaN`).
    - 4-step `row16_sum_dpp`, exact `pack_logit_id_u64`, `global_atomic_umax_x2`.

    Grid : (min(6 * cu_count, ceil(vocab_local / 16)), 1, 1)
    Block: (256, 1, 1)  [4 Waves, 10240 B LDS, 56 VGPR + 0 AGPR -> 24 waves/CU!]

    KernArgs (56 B, 10 dwords preloaded + `s_load_dwordx4` @ 0x28):
      0x00 (8B): x_bf16       (const u16* [1, H])    -> s[6:7]
      0x08 (8B): w_fp8        (const u8*  [V, H])    -> s[8:9]
      0x10 (8B): w_scale      (const u8*  [V, H/32]) -> s[10:11]
      0x18 (8B): row_best_u64 (u64*       [1])       -> s[12:13]
      0x20 (4B): num_tokens   (i32, == 1)            -> s14
      0x24 (4B): hidden_size  (i32, H % 256 == 0)    -> s15
      0x28 (4B): vocab_local  (i32)                  -> s20
      0x2C (4B): vocab_offset (i32)                  -> s21
      0x30 (4B): grid_x       (i32)                  -> s22
      0x34 (4B): _pad         (u32)                  -> s23
    """
    args = [
        ("x_bf16",       8, "global_buffer"),
        ("w_fp8",        8, "global_buffer"),
        ("w_scale",      8, "global_buffer"),
        ("row_best_u64", 8, "global_buffer"),
        ("num_tokens",   4, "by_value"),
        ("hidden_size",  4, "by_value"),
        ("vocab_local",  4, "by_value"),
        ("vocab_offset", 4, "by_value"),
        ("grid_x",       4, "by_value"),
        ("_pad",         4, "by_value"),
    ]
    LDS_SIZE = 10240  # fits H <= 5120 in FP16x2 -> 6 CTAs/CU = 24 waves/CU!
    ab = AsmBuilder(
        name=name,
        vgpr_count=56,
        agpr_count=0,
        sgpr_count=72,
        lds_bytes=LDS_SIZE,
        max_flat_wg=256,
        args=args,
        wg_id_x=1,
        wg_id_y=0,
        wg_id_z=0,
        kernarg_preload_dwords=10,
    )
    assert ab.wg_x_sgpr == 16
    E = ab.emit

    # --- AMDHSA COV6 Dual-Entry ---
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")

    E("s_load_dwordx4 s[20:23], s[4:5], 0x28")      # s20=vocab_local, s21=vocab_offset, s22=grid_x
    E("s_mov_b32 s19, s16")                         # s19 = wg_x
    E("v_mov_b32_e32     v48, v0")                  # tid (0..255)
    E("v_lshrrev_b32_e32 v46, 6, v48")              # wave (0..3)
    E("v_and_b32_e32     v49, 15, v48")             # klane = lane & 15 (0..15)
    E("v_lshrrev_b32_e32 v51, 4, v48")              # slot16 = tid >> 4 (0..15)
    E("v_lshlrev_b32_e32 v47, 4, v49")              # x_lds_base = klane * 16 (0..240)
    E("v_mov_b32_e32     v28, 0")                   # best_lo = 0
    E("v_mov_b32_e32     v29, 0")                   # best_hi = 0
    E("v_readfirstlane_b32 s24, v46")               # s24 = wave (0..3)

    # Constants
    E("s_mov_b32 s40, 0x80008000")                  # FP8 sign mask
    E("s_mov_b32 s41, 0x3F803F80")                  # FP8 EM mask
    E("s_mov_b32 s42, 0x5C005C00")                  # FP16 {256.0h, 256.0h}
    E("s_mov_b32 s43, 0xFFFF0000")                  # BF16 hi16 mask
    E("s_mov_b32 s44, 0x00400000")                  # UE8M0 s==0 -> 2^-127 (FTZ=0!)
    E("s_mov_b32 s45, 0x7FC00000")                  # UE8M0 s==255 -> qNaN
    E("s_mov_b32 s46, 255")                         # UE8M0 NaN sentinel
    E("s_mov_b32 s47, 0x7FFFFFFF")                  # abs mask
    E("s_mov_b32 s48, 0x7F800000")                  # +Inf bits
    E("s_mov_b32 s49, 0x80000000")                  # sign bit
    E("s_mov_b32 s50, 256")                         # w K-step bytes
    E("s_mov_b32 s51, 512")                         # x_lds K-step bytes

    E("s_waitcnt lgkmcnt(0)")

    # Derived dims: s25 = n_k256 = H >> 8; s26 = n_blk = H >> 5
    E("s_lshr_b32 s25, s15, 8")
    E("s_lshr_b32 s26, s15, 5")
    # Initial vocab row per 16-lane group: v50 = wg_x * 16 + slot16; s27 = row_stride = grid_x * 16
    E("s_lshl_b32 s28, s19, 4")                     # wg_x * 16
    E("v_add_u32_e32 v50, s28, v51")                # v_row
    E("s_lshl_b32 s27, s22, 4")                     # row_stride = grid_x * 16

    # Check if H <= 5120 (x_bytes = H*2 <= 10240 fits in LDS!)
    E("s_cmp_le_u32 s15, 5120")
    E("s_cbranch_scc0 .Lnl_path")

    # ========================================================================
    # Path A: 10 KiB Bank-Free De-Interleaved FP16x2 `x` LDS + 2-Ahead `slc`
    # ========================================================================
    # total_u4 = H >> 3 (multiple of 32). All 256 threads convert BF16 -> FP16x2 once!
    E("s_lshr_b32 s30, s15, 3")                     # total_u4
    E("v_mov_b32_e32 v32, v48")                     # i = tid
    E("s_mov_b32 s31, 0xFFFFFFE0")                  # ~31
    ab.label(".Linit_x_loop")
    E("v_cmp_lt_u32_e64 s[60:61], v32, s30")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("s_cbranch_execz .Linit_x_done")
    E("v_lshlrev_b32_e32 v33, 4, v32")              # i * 16 B
    E("global_load_dwordx4 v[0:3], v33, s[6:7]")
    E("s_waitcnt vmcnt(0)")
    _emit_bf16x8_to_fp16x4_sat(E, 0, 4, 16, 17, 18, 19, "s43")
    # Bank-free de-interleave: slot = (i & ~31) | ((i & 1) << 4) | ((i >> 1) & 15)
    E("v_and_b32_e32     v33, s31, v32")            # i & ~31
    E("v_and_b32_e32     v34, 1, v32")
    E("v_lshl_or_b32     v33, v34, 4, v33")         # | ((i & 1) << 4)
    E("v_lshrrev_b32_e32 v34, 1, v32")
    E("v_and_b32_e32     v34, 15, v34")
    E("v_or_b32_e32      v33, v33, v34")
    E("v_lshlrev_b32_e32 v33, 4, v33")              # slot * 16 B
    E("ds_write_b128 v33, v[4:7] offset:0")
    E("s_mov_b64 exec, s[62:63]")
    E("v_add_u32_e32 v32, s50, v32")                # i += 256
    E("s_branch .Linit_x_loop")
    ab.label(".Linit_x_done")
    E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    # Persistent row loop: mask exec to active rows (v_row < vocab_local)
    # Precompute klane*16 (v47) and klane>>1 (v45) for address calculation
    E("v_lshrrev_b32_e32 v45, 1, v49")              # s_lane_off = klane >> 1 (0..7)
    E("v_mov_b32_e32     v44, s15")                 # H (for v_mad_u64_u32)
    E("v_mov_b32_e32     v52, s26")                 # n_blk (for v_mad_u64_u32)

    def emit_m1_lds_step(w_c: int, s_c: int, w_n: int, s_n: int, do_pref: bool, vm_rem: int) -> None:
        if do_pref:
            E(f"global_load_dwordx4 v[{w_n}:{w_n+3}], v[36:37], off offset:0 slc")
            E(f"global_load_ubyte   v{s_n},           v[38:39], off offset:0 slc")
            E("v_add_co_u32_e32  v36, vcc, s50, v36")
            E("v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc")
            E("v_add_co_u32_e32  v38, vcc, 8,   v38")
            E("v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc")
            E(f"s_waitcnt vmcnt({vm_rem})")
        else:
            E(f"s_waitcnt vmcnt({vm_rem})")
        # Bank-conflict-free LDS reads of pre-converted FP16x2 x[0..15]
        E("ds_read_b128 v[16:19], v46 offset:0")
        E("ds_read_b128 v[20:23], v46 offset:256")
        E("v_add_u32_e32 v46, s51, v46")            # x_lds_cur += 512
        E("s_waitcnt lgkmcnt(0)")
        _emit_dot_fp16_fp8_interleaved(
            E, 16, w_c, 25, 26, 32, 33, 34, 35,
            "s40", "s41", "s42", s_c, 15, "s44", "s45", "s46",
        )
        E("v_fma_f32 v24, v25, v15, v24")

    ab.label(".Llds_row_loop")
    E("v_cmp_gt_u32_e64 s[58:59], s20, v50")        # v_row < vocab_local
    E("s_and_saveexec_b64 s[60:61], s[58:59]")
    E("s_cbranch_execz .Llds_rows_done")

    # Full 64-bit w_addr (v[36:37]) = w_fp8 + v_row*H + klane*16
    E("v_mad_u64_u32     v[36:37], s[54:55], v50, v44, s[8:9]")
    E("v_add_co_u32_e32  v36, vcc, v47, v36")
    E("v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc")
    # Full 64-bit s_addr (v[38:39]) = w_scale + v_row*n_blk + (klane >> 1)
    E("v_mad_u64_u32     v[38:39], s[54:55], v50, v52, s[10:11]")
    E("v_add_co_u32_e32  v38, vcc, v45, v38")
    E("v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc")

    E("v_mov_b32_e32 v24, 0")                       # acc = 0.0f
    E("v_mov_b32_e32 v46, v47")                     # x_lds_cur = klane * 16

    # Handle n_k256 == 1 vs n_k256 >= 2
    E("s_cmp_eq_u32 s25, 1")
    E("s_cbranch_scc0 .Llds_k_ge2")
    E("global_load_dwordx4 v[0:3], v[36:37], off offset:0 slc")
    E("global_load_ubyte   v12,    v[38:39], off offset:0 slc")
    emit_m1_lds_step(0, 12, 0, 12, False, 0)
    E("s_branch .Llds_row_end")

    ab.label(".Llds_k_ge2")
    # Prologue: fire (w0, s0) @ +0 and (w1, s1) @ +256/+8, advance pointers by 2 steps
    E("global_load_dwordx4 v[0:3], v[36:37], off offset:0   slc")
    E("global_load_ubyte   v12,    v[38:39], off offset:0   slc")
    E("global_load_dwordx4 v[4:7], v[36:37], off offset:256 slc")
    E("global_load_ubyte   v13,    v[38:39], off offset:8   slc")
    E("v_add_co_u32_e32  v36, vcc, s51, v36")       # +512
    E("v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc")
    E("v_add_co_u32_e32  v38, vcc, 16,  v38")       # +16
    E("v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc")
    E("s_sub_u32 s32, s25, 2")                      # rem = n_k256 - 2

    ab.label(".Llds_ring_top")
    E("s_cmp_lt_u32 s32, 3")
    E("s_cbranch_scc1 .Llds_ring_tail")
    emit_m1_lds_step(0, 12, 8, 14, True, 4)
    emit_m1_lds_step(4, 13, 0, 12, True, 4)
    emit_m1_lds_step(8, 14, 4, 13, True, 4)
    E("s_sub_u32 s32, s32, 3")
    E("s_branch .Llds_ring_top")

    ab.label(".Llds_ring_tail")
    E("s_cmp_eq_u32 s32, 0")
    E("s_cbranch_scc1 .Llds_tail0")
    E("s_cmp_eq_u32 s32, 1")
    E("s_cbranch_scc1 .Llds_tail1")
    # rem == 2:
    emit_m1_lds_step(0, 12, 8, 14, True, 4)
    emit_m1_lds_step(4, 13, 0, 12, True, 4)
    emit_m1_lds_step(8, 14, 0, 12, False, 2)
    emit_m1_lds_step(0, 12, 0, 12, False, 0)
    E("s_branch .Llds_row_end")

    ab.label(".Llds_tail1")
    emit_m1_lds_step(0, 12, 8, 14, True, 4)
    emit_m1_lds_step(4, 13, 0, 12, False, 2)
    emit_m1_lds_step(8, 14, 0, 12, False, 0)
    E("s_branch .Llds_row_end")

    ab.label(".Llds_tail0")
    emit_m1_lds_step(0, 12, 0, 12, False, 2)
    emit_m1_lds_step(4, 13, 0, 12, False, 0)

    ab.label(".Llds_row_end")
    # 4-step 16-lane DPP row sum + exact pack_logit_id_u64 + umax (on active rows!)
    _emit_row16_sum_dpp(E, [24], [32])
    E("v_add_u32_e32 v35, s21, v50")                # global_id = vocab_offset + v_row
    _emit_pack_logit_id_u64(E, 24, 35, 30, 32, 33, 34, "s47", "s48", "s49")
    _emit_umax_u64(E, 28, 30)

    E("s_mov_b64 exec, s[60:61]")
    E("v_add_u32_e32 v50, s27, v50")                # v_row += row_stride
    E("s_branch .Llds_row_loop")

    ab.label(".Llds_rows_done")
    E("s_mov_b64 exec, s[60:61]")
    E("s_branch .Lcta_reduce")

    # ========================================================================
    # Path B: Non-LDS Fallback (H > 5120, any H % 256 == 0)
    # ========================================================================
    ab.label(".Lnl_path")
    E("v_lshrrev_b32_e32 v45, 1, v49")
    E("v_mov_b32_e32     v44, s15")
    E("v_mov_b32_e32     v52, s26")
    E("v_lshlrev_b32_e32 v53, 5, v49")              # x_voff = klane * 32 (0..480)

    ab.label(".Lnl_row_loop")
    E("v_cmp_gt_u32_e64 s[58:59], s20, v50")
    E("s_and_saveexec_b64 s[60:61], s[58:59]")
    E("s_cbranch_execz .Lnl_rows_done")

    E("v_mad_u64_u32     v[36:37], s[54:55], v50, v44, s[8:9]")
    E("v_add_co_u32_e32  v36, vcc, v47, v36")
    E("v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc")
    E("v_mad_u64_u32     v[38:39], s[54:55], v50, v52, s[10:11]")
    E("v_add_co_u32_e32  v38, vcc, v45, v38")
    E("v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc")
    E("s_mov_b64 s[34:35], s[6:7]")                 # x_cur_ptr
    E("v_mov_b32_e32 v24, 0")
    E("s_mov_b32 s32, s25")                         # rem = n_k256

    ab.label(".Lnl_k_loop")
    E("global_load_dwordx4 v[0:3],   v[36:37], off offset:0  slc")
    E("global_load_ubyte   v12,      v[38:39], off offset:0  slc")
    E("global_load_dwordx4 v[16:19], v53, s[34:35] offset:0")
    E("global_load_dwordx4 v[20:23], v53, s[34:35] offset:16")
    E("s_waitcnt vmcnt(0)")
    _emit_bf16x8_to_fp16x4_sat(E, 16, 16, 8, 9, 10, 11, "s43")
    _emit_bf16x8_to_fp16x4_sat(E, 20, 20, 8, 9, 10, 11, "s43")
    _emit_dot_fp16_fp8_interleaved(
        E, 16, 0, 25, 26, 32, 33, 34, 35,
        "s40", "s41", "s42", 12, 15, "s44", "s45", "s46",
    )
    E("v_fma_f32 v24, v25, v15, v24")
    E("v_add_co_u32_e32  v36, vcc, s50, v36")
    E("v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc")
    E("v_add_co_u32_e32  v38, vcc, 8,   v38")
    E("v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc")
    E("s_add_u32  s34, s34, 512")
    E("s_addc_u32 s35, s35, 0")
    E("s_sub_u32  s32, s32, 1")
    E("s_cmp_gt_u32 s32, 0")
    E("s_cbranch_scc1 .Lnl_k_loop")

    _emit_row16_sum_dpp(E, [24], [32])
    E("v_add_u32_e32 v35, s21, v50")
    _emit_pack_logit_id_u64(E, 24, 35, 30, 32, 33, 34, "s47", "s48", "s49")
    _emit_umax_u64(E, 28, 30)

    E("s_mov_b64 exec, s[60:61]")
    E("v_add_u32_e32 v50, s27, v50")
    E("s_branch .Lnl_row_loop")

    ab.label(".Lnl_rows_done")
    E("s_mov_b64 exec, s[60:61]")

    # ========================================================================
    # CTA 16-Slot Reduction + Relaxed Pre-Filter `global_atomic_umax_x2`
    # ========================================================================
    ab.label(".Lcta_reduce")
    E("s_barrier")
    E("v_cmp_eq_u32_e32 vcc, 0, v49")               # klane == 0 (16 slots)
    E("s_and_saveexec_b64 s[60:61], vcc")
    E("v_lshlrev_b32_e32 v32, 3, v51")              # slot16 * 8
    E("ds_write_b64 v32, v[28:29] offset:0")
    E("s_mov_b64 exec, s[60:61]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    E("s_cmp_eq_u32 s24, 0")
    E("s_cbranch_scc0 .Lexit")
    E("v_cmp_gt_u32_e32 vcc, 16, v48")              # lanes 0..15
    E("s_and_saveexec_b64 s[60:61], vcc")
    E("v_lshlrev_b32_e32 v32, 3, v48")              # tid * 8
    E("ds_read_b64 v[28:29], v32 offset:0")
    E("s_waitcnt lgkmcnt(0)")
    _emit_row16_max_u64_dpp(E, 28, 30)
    E("v_cmp_eq_u32_e32 vcc, 0, v48")
    E("s_and_saveexec_b64 s[58:59], vcc")
    E("v_mov_b32_e32 v32, 0")
    _emit_prefilter_atomic_umax_x2(E, ab, 32, 28, 30, "s[12:13]", "s[56:57]", "fp8m1")
    E("s_mov_b64 exec, s[58:59]")
    E("s_mov_b64 exec, s[60:61]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


# ============================================================================
# 5. Kernel 4: MXFP8 LM-Head Greedy Argmax T=1..4 (`q4nc_c3_lm_head_mxfp8_m4_kp`)
# ============================================================================

def emit_lm_head_mxfp8_m4_asm(
    name: str = "q4nc_c3_lm_head_mxfp8_m4_kp",
) -> str:
    """Emit COV6 `_kp` MXFP8 LM-Head Greedy Argmax for `T in 1..4`, any `H % 256 == 0`.

    16-Wave (1024-thread) CTA with 40 KiB bank-conflict-free de-interleaved FP16x2 `x`
    LDS cache:
      - Fits ALL `T = 1..4` for `H = 2048` (16 KiB), `H = 3072` (24 KiB), and
        `H = 5120` (40 KiB) at 16 waves/CU (4x higher occupancy than `cdna`'s 4 waves/CU!).
      - 2-ahead 3-buffer `slc` streaming (`dwordx4` weights + `ubyte` scales, `vmcnt(4)`).
      - Decodes FP8 weights & UE8M0 scale ONCE per K=256 step across all `T` tokens!
      - Dual-accumulator `v_dot2_f32_f16` (ZERO `s_nop 1` in loop, `s_nop 3` before
        `v_add_f32`, 100% MI200 ISA Table 26 compliant!).
      - 64-slot Wave0 CTA reduction + relaxed pre-filtered `global_atomic_umax_x2`.
      - Seamless non-LDS fallback when `T * H * 2 > 40960` (e.g. H > 5120, T=4).

    Grid : (min(cu_count, ceil(vocab_local / 64)), 1, 1)
    Block: (1024, 1, 1) [16 Waves, 40960 B LDS, 56 VGPR + 0 AGPR -> 16 waves/CU!]

    KernArgs (56 B, identical to `lm_head_mxfp8_m1_kp`):
      0x00 (8B): x_bf16       | 0x08 (8B): w_fp8       | 0x10 (8B): w_scale
      0x18 (8B): row_best_u64 | 0x20 (4B): num_tokens  | 0x24 (4B): hidden_size
      0x28 (4B): vocab_local  | 0x2C (4B): vocab_offset| 0x30 (4B): grid_x | 0x34: _pad
    """
    args = [
        ("x_bf16",       8, "global_buffer"),
        ("w_fp8",        8, "global_buffer"),
        ("w_scale",      8, "global_buffer"),
        ("row_best_u64", 8, "global_buffer"),
        ("num_tokens",   4, "by_value"),
        ("hidden_size",  4, "by_value"),
        ("vocab_local",  4, "by_value"),
        ("vocab_offset", 4, "by_value"),
        ("grid_x",       4, "by_value"),
        ("_pad",         4, "by_value"),
    ]
    LDS_SIZE = 40960  # 4 * 5120 * 2 B -> 1 CTA/CU * 16 waves/CTA = 16 waves/CU!
    ab = AsmBuilder(
        name=name,
        vgpr_count=56,
        agpr_count=0,
        sgpr_count=80,
        lds_bytes=LDS_SIZE,
        max_flat_wg=1024,
        args=args,
        wg_id_x=1,
        wg_id_y=0,
        wg_id_z=0,
        kernarg_preload_dwords=10,
    )
    assert ab.wg_x_sgpr == 16
    E = ab.emit

    # --- AMDHSA COV6 Dual-Entry ---
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")

    E("s_load_dwordx4 s[20:23], s[4:5], 0x28")      # s20=vocab_local, s21=vocab_offset, s22=grid_x
    E("s_mov_b32 s19, s16")                         # s19 = wg_x
    E("v_mov_b32_e32     v52, v0")                  # tid (0..1023)
    E("v_lshrrev_b32_e32 v54, 6, v52")              # wave (0..15)
    E("v_and_b32_e32     v53, 15, v52")             # klane (0..15)
    E("v_lshrrev_b32_e32 v55, 4, v52")              # slot64 = tid >> 4 (0..63)
    # Zero best[0..3] (v[36:43])
    for r in range(36, 44):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("v_readfirstlane_b32 s24, v54")               # s24 = wave (0..15)

    # Constants
    E("s_mov_b32 s40, 0x80008000")                  # FP8 sign mask
    E("s_mov_b32 s41, 0x3F803F80")                  # FP8 EM mask
    E("s_mov_b32 s42, 0x5C005C00")                  # FP16 {256.0h, 256.0h}
    E("s_mov_b32 s43, 0xFFFF0000")                  # BF16 hi16 mask
    E("s_mov_b32 s44, 0x00400000")                  # UE8M0 s==0 -> 2^-127 (FTZ=0!)
    E("s_mov_b32 s45, 0x7FC00000")                  # UE8M0 s==255 -> qNaN
    E("s_mov_b32 s46, 255")                         # UE8M0 NaN sentinel
    E("s_mov_b32 s47, 0x7FFFFFFF")                  # abs mask
    E("s_mov_b32 s48, 0x7F800000")                  # +Inf bits
    E("s_mov_b32 s49, 0x80000000")                  # sign bit
    E("s_mov_b32 s50, 256")                         # w K-step bytes
    E("s_mov_b32 s51, 512")                         # x_lds K-step bytes

    E("s_waitcnt lgkmcnt(0)")

    # Derived dims: s25 = n_k256 = H >> 8; s26 = n_blk = H >> 5; s29 = row_bytes_x = H * 2
    E("s_lshr_b32 s25, s15, 8")
    E("s_lshr_b32 s26, s15, 5")
    E("s_lshl_b32 s29, s15, 1")
    # Initial vocab row per 16-lane group: v51 = wg_x * 64 + slot64; s27 = row_stride = grid_x * 64
    E("s_lshl_b32 s28, s19, 6")                     # wg_x * 64
    E("v_add_u32_e32 v51, s28, v55")                # v_row
    E("s_lshl_b32 s27, s22, 6")                     # row_stride = grid_x * 64

    # Check if T * H * 2 <= 40960 (all Qwen4/NemoChonk/DSV4.1 T=1..4 fit!)
    E("s_mul_i32 s30, s14, s29")                    # x_total_bytes = T * H * 2
    E("s_cmp_le_u32 s30, 40960")
    E("s_cbranch_scc0 .Lnl_path")

    # ========================================================================
    # Path A: 40 KiB Bank-Free De-Interleaved FP16x2 `x` LDS + 2-Ahead `slc`
    # ========================================================================
    # total_u4 = (T * H) >> 3 (multiple of 32). All 1024 threads cooperate!
    E("s_lshr_b32 s31, s30, 4")                     # total_u4 = x_total_bytes / 16
    E("v_mov_b32_e32 v48, v52")                     # i = tid
    E("s_mov_b32 s33, 0xFFFFFFE0")                  # ~31
    E("s_mov_b32 s34, 1024")                        # blockDim.x
    ab.label(".Linit_x_loop")
    E("v_cmp_lt_u32_e64 s[60:61], v48, s31")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("s_cbranch_execz .Linit_x_done")
    E("v_lshlrev_b32_e32 v49, 4, v48")
    E("global_load_dwordx4 v[0:3], v49, s[6:7]")
    E("s_waitcnt vmcnt(0)")
    _emit_bf16x8_to_fp16x4_sat(E, 0, 4, 16, 17, 18, 19, "s43")
    # Bank-free de-interleave: slot = (i & ~31) | ((i & 1) << 4) | ((i >> 1) & 15)
    E("v_and_b32_e32     v49, s33, v48")
    E("v_and_b32_e32     v54, 1, v48")
    E("v_lshl_or_b32     v49, v54, 4, v49")
    E("v_lshrrev_b32_e32 v54, 1, v48")
    E("v_and_b32_e32     v54, 15, v54")
    E("v_or_b32_e32      v49, v49, v54")
    E("v_lshlrev_b32_e32 v49, 4, v49")
    E("ds_write_b128 v49, v[4:7] offset:0")
    E("s_mov_b64 exec, s[62:63]")
    E("v_add_u32_e32 v48, s34, v48")                # i += 1024
    E("s_branch .Linit_x_loop")
    ab.label(".Linit_x_done")
    E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    step_uid = [0]

    def emit_m4_lds_step(w_c: int, s_c: int, w_n: int, s_n: int, do_pref: bool, vm_rem: int) -> None:
        uid = step_uid[0]
        step_uid[0] += 1
        if do_pref:
            E(f"global_load_dwordx4 v[{w_n}:{w_n+3}], v[44:45], off offset:0 slc")
            E(f"global_load_ubyte   v{s_n},           v[46:47], off offset:0 slc")
            E("v_add_co_u32_e32  v44, vcc, s50, v44")
            E("v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc")
            E("v_add_co_u32_e32  v46, vcc, 8,   v46")
            E("v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc")
            E(f"s_waitcnt vmcnt({vm_rem})")
        else:
            E(f"s_waitcnt vmcnt({vm_rem})")

        # 1. Decode FP8 w_c ONCE -> v[16:23] (reused across ALL T tokens!)
        _emit_unpack_fp8x16_to_fp16x8(E, w_c, 16, 54, 55, "s40", "s41", "s42")
        # 2. Zero dual accumulators v48, v49 BEFORE UE8M0 decode -> >= 5 VALU wait states!
        E("v_mov_b32_e32 v48, 0")
        E("v_mov_b32_e32 v49, 0")
        # 3. Decode UE8M0 scale ONCE -> v15 (7 VALU insts clear VALU->DLop for v[16:23] & v48/v49!)
        _emit_ue8m0_exact_sgpr(E, s_c, 15, 55, "s44", "s45", "s46")

        # 4. Accumulate all active tokens t = 0..T-1
        E("v_mov_b32_e32 v54, v50")                 # x_lds_t = x_lds_cur (token 0)
        for t in range(4):
            if t > 0:
                E(f"s_cmp_lt_u32 s14, {t + 1}")
                E(f"s_cbranch_scc1 .Lm4s_done_{uid}")
                # Zero dual accs BEFORE address add + 2x ds_read_b128 + lgkmcnt(0)
                E("v_mov_b32_e32 v48, 0")
                E("v_mov_b32_e32 v49, 0")
                E("v_add_u32_e32 v54, s29, v54")    # x_lds_t += H * 2
            E("ds_read_b128 v[24:27], v54 offset:0")
            E("ds_read_b128 v[28:31], v54 offset:256")
            E("s_waitcnt lgkmcnt(0)")
            # 8 interleaved dual-acc v_dot2_f32_f16 (ZERO s_nop 1 in loop!)
            E("v_dot2_f32_f16 v48, v24, v16, v48")
            E("v_dot2_f32_f16 v49, v25, v17, v49")
            E("v_dot2_f32_f16 v48, v26, v18, v48")
            E("v_dot2_f32_f16 v49, v27, v19, v49")
            E("v_dot2_f32_f16 v48, v28, v20, v48")
            E("v_dot2_f32_f16 v49, v29, v21, v49")
            E("v_dot2_f32_f16 v48, v30, v22, v48")
            E("v_dot2_f32_f16 v49, v31, v23, v49")
            E("s_nop 3")
            E("v_add_f32_e32 v48, v48, v49")
            E(f"v_fma_f32 v{32 + t}, v48, v15, v{32 + t}")
        ab.label(f".Lm4s_done_{uid}")
        E("v_add_u32_e32 v50, s51, v50")            # x_lds_cur += 512

    ab.label(".Llds_row_loop")
    E("v_cmp_gt_u32_e64 s[58:59], s20, v51")        # v_row < vocab_local
    E("s_and_saveexec_b64 s[60:61], s[58:59]")
    E("s_cbranch_execz .Llds_rows_done")

    # Compute 64-bit w_addr (v[44:45]) & s_addr (v[46:47]) directly from v51 (v_row)
    E("v_mov_b32_e32     v54, s15")                 # H
    E("v_mad_u64_u32     v[44:45], s[54:55], v51, v54, s[8:9]")
    E("v_lshlrev_b32_e32 v50, 4, v53")              # klane * 16 (also x_lds_cur initial!)
    E("v_add_co_u32_e32  v44, vcc, v50, v44")
    E("v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc")
    E("v_mov_b32_e32     v54, s26")                 # n_blk
    E("v_mad_u64_u32     v[46:47], s[54:55], v51, v54, s[10:11]")
    E("v_lshrrev_b32_e32 v55, 1, v53")              # klane >> 1
    E("v_add_co_u32_e32  v46, vcc, v55, v46")
    E("v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc")

    for r in range(32, 36):
        E(f"v_mov_b32_e32 v{r}, 0")                 # acc[0..3] = 0.0f

    E("s_cmp_eq_u32 s25, 1")
    E("s_cbranch_scc0 .Llds_k_ge2")
    E("global_load_dwordx4 v[0:3], v[44:45], off offset:0 slc")
    E("global_load_ubyte   v12,    v[46:47], off offset:0 slc")
    emit_m4_lds_step(0, 12, 0, 12, False, 0)
    E("s_branch .Llds_row_end")

    ab.label(".Llds_k_ge2")
    E("global_load_dwordx4 v[0:3], v[44:45], off offset:0   slc")
    E("global_load_ubyte   v12,    v[46:47], off offset:0   slc")
    E("global_load_dwordx4 v[4:7], v[44:45], off offset:256 slc")
    E("global_load_ubyte   v13,    v[46:47], off offset:8   slc")
    E("v_add_co_u32_e32  v44, vcc, s51, v44")       # +512
    E("v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc")
    E("v_add_co_u32_e32  v46, vcc, 16,  v46")       # +16
    E("v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc")
    E("s_sub_u32 s32, s25, 2")

    ab.label(".Llds_ring_top")
    E("s_cmp_lt_u32 s32, 3")
    E("s_cbranch_scc1 .Llds_ring_tail")
    emit_m4_lds_step(0, 12, 8, 14, True, 4)
    emit_m4_lds_step(4, 13, 0, 12, True, 4)
    emit_m4_lds_step(8, 14, 4, 13, True, 4)
    E("s_sub_u32 s32, s32, 3")
    E("s_branch .Llds_ring_top")

    ab.label(".Llds_ring_tail")
    E("s_cmp_eq_u32 s32, 0")
    E("s_cbranch_scc1 .Llds_tail0")
    E("s_cmp_eq_u32 s32, 1")
    E("s_cbranch_scc1 .Llds_tail1")
    # rem == 2:
    emit_m4_lds_step(0, 12, 8, 14, True, 4)
    emit_m4_lds_step(4, 13, 0, 12, True, 4)
    emit_m4_lds_step(8, 14, 0, 12, False, 2)
    emit_m4_lds_step(0, 12, 0, 12, False, 0)
    E("s_branch .Llds_row_end")

    ab.label(".Llds_tail1")
    emit_m4_lds_step(0, 12, 8, 14, True, 4)
    emit_m4_lds_step(4, 13, 0, 12, False, 2)
    emit_m4_lds_step(8, 14, 0, 12, False, 0)
    E("s_branch .Llds_row_end")

    ab.label(".Llds_tail0")
    emit_m4_lds_step(0, 12, 0, 12, False, 2)
    emit_m4_lds_step(4, 13, 0, 12, False, 0)

    ab.label(".Llds_row_end")
    # Batched 4-step 16-lane DPP row sum across acc[0..3] -> pack & umax!
    _emit_row16_sum_dpp(E, [32, 33, 34, 35], [24, 25, 26, 27])
    E("v_add_u32_e32 v54, s21, v51")                # global_id = vocab_offset + v_row
    for t in range(4):
        if t > 0:
            E(f"s_cmp_lt_u32 s14, {t + 1}")
            E("s_cbranch_scc1 .Llds_pack_done")
        _emit_pack_logit_id_u64(E, 32 + t, 54, 48, 24, 25, 26, "s47", "s48", "s49")
        _emit_umax_u64(E, 36 + 2*t, 48)
    ab.label(".Llds_pack_done")

    E("s_mov_b64 exec, s[60:61]")
    E("v_add_u32_e32 v51, s27, v51")                # v_row += row_stride
    E("s_branch .Llds_row_loop")

    ab.label(".Llds_rows_done")
    E("s_mov_b64 exec, s[60:61]")
    E("s_branch .Lcta_reduce")

    # ========================================================================
    # Path B: Non-LDS Fallback (T * H * 2 > 40960, e.g. H > 5120, T=4)
    # ========================================================================
    ab.label(".Lnl_path")
    # Precompute 64-bit x row bases: s[64:65]=x1, s[66:67]=x2, s[68:69]=x3
    E("s_add_u32  s64, s6, s29");  E("s_addc_u32 s65, s7, 0")
    E("s_add_u32  s66, s64, s29"); E("s_addc_u32 s67, s65, 0")
    E("s_add_u32  s68, s66, s29"); E("s_addc_u32 s69, s67, 0")

    ab.label(".Lnl_row_loop")
    E("v_cmp_gt_u32_e64 s[58:59], s20, v51")
    E("s_and_saveexec_b64 s[60:61], s[58:59]")
    E("s_cbranch_execz .Lnl_rows_done")

    E("v_mov_b32_e32     v54, s15")
    E("v_mad_u64_u32     v[44:45], s[54:55], v51, v54, s[8:9]")
    E("v_lshlrev_b32_e32 v55, 4, v53")
    E("v_add_co_u32_e32  v44, vcc, v55, v44")
    E("v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc")
    E("v_mov_b32_e32     v54, s26")
    E("v_mad_u64_u32     v[46:47], s[54:55], v51, v54, s[10:11]")
    E("v_lshrrev_b32_e32 v55, 1, v53")
    E("v_add_co_u32_e32  v46, vcc, v55, v46")
    E("v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc")
    E("v_lshlrev_b32_e32 v50, 5, v53")              # x_voff = klane * 32
    for r in range(32, 36):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("s_mov_b32 s34, 0")                           # x_koff_lo
    E("s_mov_b32 s35, 0")                           # x_koff_hi
    E("s_mov_b32 s32, s25")                         # rem = n_k256

    ab.label(".Lnl_k_loop")
    E("global_load_dwordx4 v[0:3], v[44:45], off offset:0 slc")
    E("global_load_ubyte   v12,    v[46:47], off offset:0 slc")
    E("s_waitcnt vmcnt(0)")
    _emit_unpack_fp8x16_to_fp16x8(E, 0, 16, 54, 55, "s40", "s41", "s42")
    _emit_ue8m0_exact_sgpr(E, 12, 15, 55, "s44", "s45", "s46")

    for t, (xb_lo, xb_hi) in enumerate((("s6", "s7"), ("s64", "s65"), ("s66", "s67"), ("s68", "s69"))):
        if t > 0:
            E(f"s_cmp_lt_u32 s14, {t + 1}")
            E("s_cbranch_scc1 .Lnl_t_done")
        E(f"s_add_u32  s70, {xb_lo}, s34")
        E(f"s_addc_u32 s71, {xb_hi}, s35")
        E("global_load_dwordx4 v[24:27], v50, s[70:71] offset:0")
        E("global_load_dwordx4 v[28:31], v50, s[70:71] offset:16")
        E("v_mov_b32_e32 v48, 0")
        E("v_mov_b32_e32 v49, 0")
        E("s_waitcnt vmcnt(0)")
        # Convert BF16 -> FP16x2 in-place using v[8:11] (w_C free!) as temps
        _emit_bf16x8_to_fp16x4_sat(E, 24, 24, 8, 9, 10, 11, "s43")
        _emit_bf16x8_to_fp16x4_sat(E, 28, 28, 8, 9, 10, 11, "s43")
        # v31 was just written by v_cvt_pkrtz -> insert 2 wait states for VALU->DLop
        E("s_nop 1")
        E("v_dot2_f32_f16 v48, v24, v16, v48")
        E("v_dot2_f32_f16 v49, v25, v17, v49")
        E("v_dot2_f32_f16 v48, v26, v18, v48")
        E("v_dot2_f32_f16 v49, v27, v19, v49")
        E("v_dot2_f32_f16 v48, v28, v20, v48")
        E("v_dot2_f32_f16 v49, v29, v21, v49")
        E("v_dot2_f32_f16 v48, v30, v22, v48")
        E("v_dot2_f32_f16 v49, v31, v23, v49")
        E("s_nop 3")
        E("v_add_f32_e32 v48, v48, v49")
        E(f"v_fma_f32 v{32 + t}, v48, v15, v{32 + t}")
    ab.label(".Lnl_t_done")
    E("v_add_co_u32_e32  v44, vcc, s50, v44")
    E("v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc")
    E("v_add_co_u32_e32  v46, vcc, 8,   v46")
    E("v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc")
    E("s_add_u32  s34, s34, 512"); E("s_addc_u32 s35, s35, 0")
    E("s_sub_u32  s32, s32, 1")
    E("s_cmp_gt_u32 s32, 0")
    E("s_cbranch_scc1 .Lnl_k_loop")

    _emit_row16_sum_dpp(E, [32, 33, 34, 35], [24, 25, 26, 27])
    E("v_add_u32_e32 v54, s21, v51")
    for t in range(4):
        if t > 0:
            E(f"s_cmp_lt_u32 s14, {t + 1}")
            E("s_cbranch_scc1 .Lnl_pack_done")
        _emit_pack_logit_id_u64(E, 32 + t, 54, 48, 24, 25, 26, "s47", "s48", "s49")
        _emit_umax_u64(E, 36 + 2*t, 48)
    ab.label(".Lnl_pack_done")

    E("s_mov_b64 exec, s[60:61]")
    E("v_add_u32_e32 v51, s27, v51")
    E("s_branch .Lnl_row_loop")

    ab.label(".Lnl_rows_done")
    E("s_mov_b64 exec, s[60:61]")

    # ========================================================================
    # Shared 16-Wave (64-Slot) CTA Reduction -> Relaxed Pre-Filter `umax_x2`
    # ========================================================================
    ab.label(".Lcta_reduce")
    E("s_barrier")                                  # all 16 waves finished LDS x reads -> reuse LDS[0..2047]
    E("v_cmp_eq_u32_e32 vcc, 0, v53")               # klane == 0 (64 slots: slot64 = tid >> 4)
    E("s_and_saveexec_b64 s[60:61], vcc")
    E("v_lshrrev_b32_e32 v55, 4, v52")              # slot64 (0..63)
    E("v_lshlrev_b32_e32 v55, 3, v55")              # slot64 * 8 (0..504)
    for t in range(4):
        E(f"ds_write_b64 v55, v[{36 + 2*t}:{36 + 2*t + 1}] offset:{t * 512}")
    E("s_mov_b64 exec, s[60:61]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    # Wave 0 (64 lanes) reduces 64 slots -> 1 u64 per token t = 0..T-1
    E("s_cmp_eq_u32 s24, 0")
    E("s_cbranch_scc0 .Lexit")
    E("v_lshlrev_b32_e32 v55, 3, v52")              # lane * 8 (0..504)
    for t in range(4):
        if t > 0:
            E(f"s_cmp_lt_u32 s14, {t + 1}")
            E("s_cbranch_scc1 .Lexit")
        E(f"ds_read_b64 v[48:49], v55 offset:{t * 512}")
        E("s_waitcnt lgkmcnt(0)")
        _emit_row16_max_u64_dpp(E, 48, 24)
        # Combine the 4 row-leaders (lanes 0, 16, 32, 48) via v_readlane_b32!
        E("s_nop 0")
        E("v_readlane_b32 s64, v48, 0");  E("v_readlane_b32 s65, v49, 0")
        E("v_readlane_b32 s66, v48, 16"); E("v_readlane_b32 s67, v49, 16")
        E("v_readlane_b32 s68, v48, 32"); E("v_readlane_b32 s69, v49, 32")
        E("v_readlane_b32 s70, v48, 48"); E("v_readlane_b32 s71, v49, 48")
        E("v_cmp_eq_u32_e32 vcc, 0, v52")
        E("s_and_saveexec_b64 s[60:61], vcc")
        E("v_mov_b32_e32 v48, s64"); E("v_mov_b32_e32 v49, s65")
        E("v_mov_b32_e32 v24, s66"); E("v_mov_b32_e32 v25, s67")
        _emit_umax_u64(E, 48, 24)
        E("v_mov_b32_e32 v24, s68"); E("v_mov_b32_e32 v25, s69")
        _emit_umax_u64(E, 48, 24)
        E("v_mov_b32_e32 v24, s70"); E("v_mov_b32_e32 v25, s71")
        _emit_umax_u64(E, 48, 24)
        E(f"v_mov_b32_e32 v54, {t * 8}")
        _emit_prefilter_atomic_umax_x2(E, ab, 54, 48, 24, "s[12:13]", "s[56:57]", f"fp8m4_{t}")
        E("s_mov_b64 exec, s[60:61]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


# ============================================================================
# 6. Kernel 5: Qwen4 HC Mix Down+Inj (`q4nc_c3_hc_mix_down_inj_kp`)
# ============================================================================

def emit_hc_mix_down_inj_asm(
    name: str = "q4nc_c3_hc_mix_down_inj_kp",
) -> str:
    """Emit COV6 `_kp` Qwen4 4-Stream HyperConnection Down+Inj (`8192 -> 256 + 4`, `T in 1..4`).

    8-Wave Split-K (`block = 512`, `grid = inj ? 260 : 256` -> 20 waves/CU, 2x `cdna`!):
      - Each wave owns 2048 contiguous bytes (`offset:0` & `offset:1024` immediate!).
      - Fires BOTH `w_down_inj` chunks (`slc`) AND all `T` `h_norm` chunk-0 loads upfront!
      - Specialized `T = 1, 2, 3, 4` branches with 0 divergence and 0 wasted FMAs!
      - Unpacks `w` ONCE across all `T` tokens + `v_pk_fma_f32`!
      - Wave64 DPP + 128 B LDS 8-wave deterministic tree sum + overflow-free `silu`/`2*sigmoid`
        + exact IEEE-754 RNE BF16 store (`n < 256`) or FP32 store (`n >= 256`, null-safe!).

    Grid : (inj_out_f32 ? 260 : 256, 1, 1)
    Block: (512, 1, 1)  [8 Waves, 128 B LDS, 52 VGPR + 0 AGPR -> 20 waves/CU!]

    KernArgs (40 B, ALL 9 dwords preloaded -> ZERO `s_load` in `.Lkp_entry`!):
      0x00 (8B): h_norm_bf16 (const u16* [T, 8192])   -> s[6:7]
      0x08 (8B): w_down_inj  (const u16* [260, 8192]) -> s[8:9]
      0x10 (8B): d_out_bf16  (u16*       [T, 256])    -> s[10:11]
      0x18 (8B): inj_out_f32 (f32*       [T, 4]?)     -> s[12:13]
      0x20 (4B): num_tokens  (i32, 1..4)              -> s14
      0x24 (4B): _pad        (u32)
    """
    args = [
        ("h_norm_bf16", 8, "global_buffer"),
        ("w_down_inj",  8, "global_buffer"),
        ("d_out_bf16",  8, "global_buffer"),
        ("inj_out_f32", 8, "global_buffer"),
        ("num_tokens",  4, "by_value"),
        ("_pad",        4, "by_value"),
    ]
    ab = AsmBuilder(
        name=name,
        vgpr_count=52,
        agpr_count=0,
        sgpr_count=64,
        lds_bytes=128,
        max_flat_wg=512,
        args=args,
        wg_id_x=1,
        wg_id_y=0,
        wg_id_z=0,
        kernarg_preload_dwords=9,
    )
    assert ab.wg_x_sgpr == 15
    E = ab.emit

    # --- AMDHSA COV6 Dual-Entry ---
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx2 s[12:13], s[4:5], 0x18")
    E("s_load_dword   s14,      s[4:5], 0x20")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")

    # Save wg_x (n in 0..259)
    E("s_mov_b32 s16, s15")                         # s16 = n (0..259)

    # Guard n >= 256 with inj_out_f32 == nullptr
    E("s_cmp_lt_u32 s16, 256")
    E("s_cbranch_scc1 .Ln_ok")
    E("s_or_b32 s17, s12, s13")
    E("s_cmp_eq_u32 s17, 0")
    E("s_cbranch_scc1 .Lexit")
    ab.label(".Ln_ok")

    # Thread / wave coordinates (space v_lshrrev -> v_readfirstlane by >= 2 VALU!)
    E("v_mov_b32_e32     v46, v0")                  # tid (0..511)
    E("v_lshrrev_b32_e32 v47, 6, v46")              # wave (0..7)
    E("v_and_b32_e32     v48, 63, v46")             # lane (0..63)
    E("v_lshlrev_b32_e32 v49, 4, v48")              # voff = lane * 16 (0..1008)
    E("v_readfirstlane_b32 s17, v47")               # s17 = wave (0..7)

    # Constants
    E("s_mov_b32 s44, 0xFFFF0000")                  # BF16 hi16 mask
    E("s_mov_b32 s45, 0x3E800000")                  # 0.25f
    E("s_mov_b32 s46, 0x7FFFFFFF")                  # abs mask
    E("s_mov_b32 s47, 0xBFB8AA3B")                  # -log2(e)
    E("s_mov_b32 s48, 0x00007FFF")                  # RNE bias
    E("s_mov_b32 s49, 0x7F800000")                  # +Inf bits

    # Wave bases:
    # s18 = wave * 2048; w_base (s[20:21]) = w_down_inj + n * 16384 + wave * 2048
    E("s_lshl_b32 s18, s17, 11")                    # wave * 2048
    E("s_lshl_b32 s19, s16, 14")                    # n * 16384
    E("s_add_u32  s19, s19, s18")
    E("s_add_u32  s20, s8, s19")
    E("s_addc_u32 s21, s9, 0")                      # s[20:21] = w_base
    # h_base[0..3] = h_norm_bf16 + t * 16384 + wave * 2048
    E("s_add_u32  s22, s6, s18");    E("s_addc_u32 s23, s7, 0")
    E("s_add_u32  s24, s22, 16384"); E("s_addc_u32 s25, s23, 0")
    E("s_add_u32  s26, s24, 16384"); E("s_addc_u32 s27, s25, 0")
    E("s_add_u32  s28, s26, 16384"); E("s_addc_u32 s29, s27, 0")

    # Zero acc[0..3] (v[32:39])
    for r in range(32, 40):
        E(f"v_mov_b32_e32 v{r}, 0")

    # Dispatch specialized zero-branch path for T = 1, 2, 3, 4!
    E("s_cmp_eq_u32 s14, 1")
    E("s_cbranch_scc1 .Ldo_t1")
    E("s_cmp_eq_u32 s14, 2")
    E("s_cbranch_scc1 .Ldo_t2")
    E("s_cmp_eq_u32 s14, 3")
    E("s_cbranch_scc1 .Ldo_t3")

    h_bases = ("s[22:23]", "s[24:25]", "s[26:27]", "s[28:29]")
    x_regs = (8, 12, 16, 20)

    def emit_down_for_T(T: int) -> None:
        ab.label(f".Ldo_t{T}")
        # Fire w0 (slc), ALL T x_c0 (L1/L2 cached), THEN w1 (slc) -> strict FIFO vmcnt(1)!
        E("global_load_dwordx4 v[0:3], v49, s[20:21] offset:0 slc")
        for t in range(T):
            xr = x_regs[t]
            E(f"global_load_dwordx4 v[{xr}:{xr+3}], v49, {h_bases[t]} offset:0")
        E("global_load_dwordx4 v[4:7], v49, s[20:21] offset:1024 slc")
        E("s_waitcnt vmcnt(1)")

        # Chunk 0: unpack w0 ONCE into v[24:31] -> v_pk_fma_f32 across all T tokens
        _emit_unpack_bf16x8(E, 0, 24, "s44")
        for t in range(T):
            _emit_dot8_bf16_preunpacked_pk(E, x_regs[t], 24, 32 + 2*t, 40, "s44")

        # Fire ALL T x_c1 (L1/L2 cached), wait vmcnt(0) -> w1 + x_c1 ready!
        for t in range(T):
            xr = x_regs[t]
            E(f"global_load_dwordx4 v[{xr}:{xr+3}], v49, {h_bases[t]} offset:1024")
        E("s_waitcnt vmcnt(0)")

        # Chunk 1: unpack w1 ONCE into v[24:31] -> v_pk_fma_f32 across all T tokens
        _emit_unpack_bf16x8(E, 4, 24, "s44")
        for t in range(T):
            _emit_dot8_bf16_preunpacked_pk(E, x_regs[t], 24, 32 + 2*t, 40, "s44")

        # Combine acc pairs and run Wave64 DPP sum on ONLY the T active tokens!
        act_regs = [32 + 2*t for t in range(T)]
        for r in act_regs:
            E(f"v_add_f32_e32 v{r}, v{r}, v{r + 1}")
        _emit_wave64_sum_dpp(E, act_regs, [40, 41, 42, 43][:max(2, T)], (30, 31, 32, 33))
        if T != 4:
            E("s_branch .Llds_red")

    # Emit T=4 fallthrough, then T=1, T=2, T=3
    emit_down_for_T(4)
    E("s_branch .Llds_red")
    emit_down_for_T(1)
    emit_down_for_T(2)
    emit_down_for_T(3)

    # ========================================================================
    # 8-Wave 128B LDS Deterministic Tree Reduction + silu / 2*sigmoid Store
    # ========================================================================
    ab.label(".Llds_red")
    E("v_cmp_eq_u32_e32 vcc, 0, v48")               # lane == 0 of each wave
    E("s_and_saveexec_b64 s[58:59], vcc")
    E("v_lshlrev_b32_e32 v40, 2, v47")              # wave * 4
    for t in range(4):
        E(f"ds_write_b32 v40, v{32 + 2*t} offset:{t * 32}")
    E("s_mov_b64 exec, s[58:59]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    # Wave 0, lanes 0..T-1 reduce 8 wave partials and write output!
    E("s_cmp_eq_u32 s17, 0")
    E("s_cbranch_scc0 .Lexit")
    E("v_cmp_gt_u32_e32 vcc, s14, v46")             # tid < T
    E("s_and_saveexec_b64 s[58:59], vcc")
    E("v_lshlrev_b32_e32 v40, 5, v46")              # tid * 32
    for w in range(8):
        E(f"ds_read_b32 v{w}, v40 offset:{w * 4}")
    E("s_waitcnt lgkmcnt(0)")
    E("v_add_f32_e32 v0, v0, v1")
    E("v_add_f32_e32 v2, v2, v3")
    E("v_add_f32_e32 v4, v4, v5")
    E("v_add_f32_e32 v6, v6, v7")
    E("v_add_f32_e32 v0, v0, v2")
    E("v_add_f32_e32 v4, v4, v6")
    E("v_add_f32_e32 v0, v0, v4")                   # tot
    E("v_mul_f32_e32 v0, s45, v0")                  # x = tot * 0.25f

    # Branchless overflow-free sigmoid(x) -> v8
    _emit_safe_sigmoid_f32(E, 0, 8, 9, 10, 11, "s46", "s47")

    E("s_cmp_lt_u32 s16, 256")
    E("s_cbranch_scc0 .Lstore_inj")

    # n < 256: d_out_bf16[tid * 256 + n] = f32_to_bf16_rne(x * sigmoid(x))
    E("v_mul_f32_e32 v0, v0, v8")
    _emit_f32_to_bf16_rne(E, 0, 0, 9, 10, "s48", "s46", "s49")
    E("s_lshl_b32 s34, s16, 1")                     # n * 2
    E("v_lshlrev_b32_e32 v9, 9, v46")               # tid * 512
    E("v_add_u32_e32 v9, s34, v9")
    E("global_store_short v9, v0, s[10:11]")
    E("s_branch .Lstore_done")

    ab.label(".Lstore_inj")
    # n >= 256: inj_out_f32[tid * 4 + (n - 256)] = 2.0f * sigmoid(x)
    E("v_mul_f32_e32 v0, 2.0, v8")
    E("s_sub_u32 s34, s16, 256")
    E("s_lshl_b32 s34, s34, 2")                     # (n - 256) * 4
    E("v_lshlrev_b32_e32 v9, 4, v46")               # tid * 16
    E("v_add_u32_e32 v9, s34, v9")
    E("global_store_dword v9, v0, s[12:13]")

    ab.label(".Lstore_done")
    E("s_mov_b64 exec, s[58:59]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


# ============================================================================
# 7. Kernel 6: Qwen4 HC Mix Up+Reduce (`q4nc_c3_hc_mix_up_reduce_kp`)
# ============================================================================

def emit_hc_mix_up_reduce_asm(
    name: str = "q4nc_c3_hc_mix_up_reduce_kp",
) -> str:
    """Emit COV6 `_kp` Qwen4 4-Stream HyperConnection Up+Reduce (`256 -> 8192 -> 2048`, `T in 1..4`).

    Zero-LDS, Zero-Barrier 32-Lane/Row (`block = 64`, `grid = 1024` -> 10 waves/CU, 2x `cdna`!):
      - Each wave handles 2 adjacent columns (`col0 = wg_x*2`, `col1 = col0 + 1`).
      - Fires ALL `T` tokens of `d_bf16` (cached into VGPRs `v[16:31]`), ALL 4 streams of
        `w_up_bf16` (`v[0:15]`, `slc` -> 100% in flight simultaneously!), AND all `4*T` pairs
        of `h_norm_bf16` via 4B-aligned SMEM `s_load_dword` upfront!
      - Specialized `T = 1, 2, 3, 4` paths, unpacks `w_up` ONCE across all `T` tokens,
        `v_pk_fma_f32`, batched 4-step `row16_sum_dpp` + `v_readlane_b32`, overflow-free
        `sigmoid`, strict IEEE-754 RNE BF16x2 packed 4B-aligned `global_store_dword`!

    Grid : (1024, 1, 1)  [2048 / 2 cols per wave]
    Block: (64, 1, 1)    [1 Wave, 0 B LDS, 56 VGPR + 0 AGPR -> full 8 waves/SIMD!]

    KernArgs (40 B, ALL 9 dwords preloaded -> ZERO `s_load` in `.Lkp_entry`!):
      0x00 (8B): d_bf16         (const u16* [T, 256])  -> s[6:7]
      0x08 (8B): h_norm_bf16    (const u16* [T, 8192]) -> s[8:9]
      0x10 (8B): w_up_bf16      (const u16* [8192,256])-> s[10:11]
      0x18 (8B): mixed_out_bf16 (u16*       [T, 2048]) -> s[12:13]
      0x20 (4B): num_tokens     (i32, 1..4)            -> s14
      0x24 (4B): _pad           (u32)
    """
    args = [
        ("d_bf16",         8, "global_buffer"),
        ("h_norm_bf16",    8, "global_buffer"),
        ("w_up_bf16",      8, "global_buffer"),
        ("mixed_out_bf16", 8, "global_buffer"),
        ("num_tokens",     4, "by_value"),
        ("_pad",           4, "by_value"),
    ]
    ab = AsmBuilder(
        name=name,
        vgpr_count=56,
        agpr_count=0,
        sgpr_count=72,
        lds_bytes=0,
        max_flat_wg=64,
        args=args,
        wg_id_x=1,
        wg_id_y=0,
        wg_id_z=0,
        kernarg_preload_dwords=9,
    )
    assert ab.wg_x_sgpr == 15
    E = ab.emit

    # --- AMDHSA COV6 Dual-Entry ---
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx2 s[12:13], s[4:5], 0x18")
    E("s_load_dword   s14,      s[4:5], 0x20")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")

    E("s_lshl_b32 s46, s15, 2")                     # col0 * 2 = wg_x * 4 (4B aligned!)

    # Lane / subwarp coordinates
    E("v_mov_b32_e32     v52, v0")                  # lane (0..63)
    E("v_lshrrev_b32_e32 v53, 5, v52")              # sub_id (0=col0, 1=col1)
    E("v_and_b32_e32     v54, 31, v52")             # k_sub (0..31)
    E("v_lshlrev_b32_e32 v48, 4, v54")              # d_voff = k_sub * 16 (0..496)
    E("v_lshl_add_u32    v49, v53, 9, v48")         # w_voff = sub_id * 512 + k_sub * 16

    # Constants
    E("s_mov_b32 s40, 0xFFFF0000")                  # BF16 hi16 mask
    E("s_mov_b32 s41, 0x7FFFFFFF")                  # abs mask
    E("s_mov_b32 s42, 0xBFB8AA3B")                  # -log2(e)
    E("s_mov_b32 s43, 0x3E800000")                  # 0.25f
    E("s_mov_b32 s44, 0x00007FFF")                  # RNE bias
    E("s_mov_b32 s45, 0x7F800000")                  # +Inf bits

    # Precompute 4 stream w_up bases: w_base_s = w_up_bf16 + col0*512 + s*1048576
    E("s_lshl_b32 s47, s15, 10")                    # col0 * 512 = wg_x * 1024
    E("s_add_u32  s16, s10, s47");      E("s_addc_u32 s17, s11, 0")
    E("s_mov_b32  s47, 0x100000")                   # 2048 * 512 = 1 MiB
    E("s_add_u32  s18, s16, s47");      E("s_addc_u32 s19, s17, 0")
    E("s_add_u32  s20, s18, s47");      E("s_addc_u32 s21, s19, 0")
    E("s_add_u32  s22, s20, s47");      E("s_addc_u32 s23, s21, 0")

    # Precompute 4 token d_bf16 bases (+512 B/token) & h_norm bases (+16384 B/token + col0*2)
    E("s_mov_b64  s[24:25], s[6:7]")
    E("s_add_u32  s26, s24, 512");      E("s_addc_u32 s27, s25, 0")
    E("s_add_u32  s28, s26, 512");      E("s_addc_u32 s29, s27, 0")
    E("s_add_u32  s30, s28, 512");      E("s_addc_u32 s31, s29, 0")

    E("s_add_u32  s32, s8, s46");       E("s_addc_u32 s33, s9, 0")
    E("s_add_u32  s34, s32, 16384");    E("s_addc_u32 s35, s33, 0")
    E("s_add_u32  s36, s34, 16384");    E("s_addc_u32 s37, s35, 0")
    E("s_add_u32  s38, s36, 16384");    E("s_addc_u32 s39, s37, 0")

    # Zero sum_out[0..3] (v[42:45])
    for r in range(42, 46):
        E(f"v_mov_b32_e32 v{r}, 0")

    # Dispatch specialized zero-branch path for T = 1, 2, 3, 4!
    E("s_cmp_eq_u32 s14, 1")
    E("s_cbranch_scc1 .Lup_t1")
    E("s_cmp_eq_u32 s14, 2")
    E("s_cbranch_scc1 .Lup_t2")
    E("s_cmp_eq_u32 s14, 3")
    E("s_cbranch_scc1 .Lup_t3")

    d_bases = ("s[24:25]", "s[26:27]", "s[28:29]", "s[30:31]")
    h_bases = ("s[32:33]", "s[34:35]", "s[36:37]", "s[38:39]")
    w_bases = ("s[16:17]", "s[18:19]", "s[20:21]", "s[22:23]")

    def emit_up_for_T(T: int) -> None:
        ab.label(f".Lup_t{T}")
        # 1. Fire ALL T cached d_bf16 loads FIRST -> v[16:16+4*T-1]
        for t in range(T):
            dr = 16 + 4 * t
            E(f"global_load_dwordx4 v[{dr}:{dr+3}], v48, {d_bases[t]} offset:0")
        # 2. Fire ALL 4 streams of w_up_bf16 (slc) AFTER -> v[0:15] (strict FIFO!)
        for s in range(4):
            wr = 4 * s
            E(f"global_load_dwordx4 v[{wr}:{wr+3}], v49, {w_bases[s]} offset:0 slc")
        # 3. Fire ALL 4*T SMEM h_norm_bf16 4B pair loads -> s[48:48+4*T-1]
        for t in range(T):
            for s in range(4):
                E(f"s_load_dword s{48 + t*4 + s}, {h_bases[t]}, 0x{s * 4096:04x}")

        # 4. Unrolled 4-stream compute (s = 0..3)
        for s in range(4):
            if s == 0:
                E("s_waitcnt vmcnt(3) lgkmcnt(0)")
            else:
                E(f"s_waitcnt vmcnt({3 - s})")
            # Unpack w_up stream s ONCE into v[32:39] across all T tokens!
            _emit_unpack_bf16x8(E, 4 * s, 32, "s40")
            # Dot against all T cached d[t] -> partial sums in v[48:48+T-1]
            for t in range(T):
                E("v_mov_b32_e32 v40, 0")
                E("v_mov_b32_e32 v41, 0")
                _emit_dot8_bf16_preunpacked_pk(E, 16 + 4 * t, 32, 40, 46, "s40")
                E(f"v_add_f32_e32 v{48 + t}, v40, v41")
            # Batched 4-step row16 DPP sum across all T tokens (reuse v[32:35] as tmps!)
            dot_regs = [48 + t for t in range(T)]
            _emit_row16_sum_dpp(E, dot_regs, [32, 33, 34, 35][:T])
            E("s_nop 0")
            # Combine 32-lane subwarps + overflow-free sigmoid + FMA with SMEM h_norm!
            for t in range(T):
                dr = 48 + t
                s_hn = f"s{48 + t*4 + s}"
                E(f"v_readlane_b32 s64, v{dr}, 0")
                E(f"v_readlane_b32 s65, v{dr}, 16")
                E(f"v_readlane_b32 s66, v{dr}, 32")
                E(f"v_readlane_b32 s67, v{dr}, 48")
                E("v_mov_b32_e32 v32, s64")
                E("v_add_f32_e32 v32, s65, v32")    # col0 dot
                E("v_mov_b32_e32 v33, s66")
                E("v_add_f32_e32 v33, s67, v33")    # col1 dot
                E("v_cmp_eq_u32_e32 vcc, 0, v53")   # sub_id == 0
                E("v_cndmask_b32_e32 v32, v33, v32, vcc")
                # Branchless overflow-free sigmoid(dot) -> v32
                _emit_safe_sigmoid_f32(E, 32, 32, 33, 34, 35, "s41", "s42")
                # Unpack SMEM h_norm pair -> col0 (lo16) & col1 (hi16) FP32
                E(f"s_lshl_b32 s64, {s_hn}, 16")
                E(f"s_and_b32  s65, {s_hn}, s40")
                E("v_mov_b32_e32 v33, s64")
                E("v_mov_b32_e32 v34, s65")
                E("v_cmp_eq_u32_e32 vcc, 0, v53")
                E("v_cndmask_b32_e32 v33, v34, v33, vcc")
                E(f"v_fma_f32 v{42 + t}, v32, v33, v{42 + t}")

        # 5. Epilogue: * 0.25f -> strict IEEE-754 RNE BF16 -> pack {col1, col0} -> 4B store!
        for t in range(T):
            E(f"v_mul_f32_e32 v{42 + t}, s43, v{42 + t}")
            _emit_f32_to_bf16_rne(E, 42 + t, 42 + t, 32, 33, "s44", "s41", "s45")
        E("s_nop 0")
        for t in range(T):
            E(f"v_readlane_b32 s64, v{42 + t}, 0")
            E(f"v_readlane_b32 s65, v{42 + t}, 32")
            E("s_lshl_b32 s65, s65, 16")
            E("s_or_b32   s64, s64, s65")
            E(f"v_mov_b32_e32 v{48 + t}, s64")

        # Single 4B-aligned store per token on lane 0 (advance scalar base by 4096 B!)
        E("s_add_u32  s66, s12, s46")
        E("s_addc_u32 s67, s13, 0")                 # out_base = mixed_out + col0*2
        E("v_cmp_eq_u32_e32 vcc, 0, v52")
        E("s_and_saveexec_b64 s[68:69], vcc")
        E("v_mov_b32_e32 v32, 0")
        for t in range(T):
            if t > 0:
                E("s_add_u32  s66, s66, 4096")
                E("s_addc_u32 s67, s67, 0")
            E(f"global_store_dword v32, v{48 + t}, s[66:67]")
        E("s_mov_b64 exec, s[68:69]")
        E("s_branch .Lexit")

    emit_up_for_T(4)
    emit_up_for_T(1)
    emit_up_for_T(2)
    emit_up_for_T(3)

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


# ============================================================================
# 8. Extra Strict gfx90a ISA & MI200 Table 26 Hazard Verifier
# ============================================================================

_RE_V_TUPLE = re.compile(r"\bv\[(\d+):(\d+)\]")
_RE_V_ANY = re.compile(r"\bv(\d+)\b")
_RE_S_TUPLE = re.compile(r"\bs\[(\d+):(\d+)\]")
_RE_S_ANY = re.compile(r"\bs(\d+)\b")


def _extract_vgprs(text: str) -> set[int]:
    out: set[int] = set()
    for lo_s, hi_s in _RE_V_TUPLE.findall(text):
        out.update(range(int(lo_s), int(hi_s) + 1))
    for v_s in _RE_V_ANY.findall(text):
        out.add(int(v_s))
    return out


def verify_gfx90a_isa_and_hazards(asm_src: str, stem: str) -> None:
    """Strict local static verifier for gfx90a alignment, constant bus, and MI200 Table 26 hazards."""
    start_marker = f"{stem}:\n"
    end_marker = f".Lfunc_end_{stem}:"
    body_lines = asm_src[asm_src.index(start_marker) + len(start_marker):asm_src.index(end_marker)].splitlines()

    # Track last write cycle per VGPR for VALU vs DLop (reset at labels conservatively -> ok for straight-line)
    cyc = 0
    last_valu_wr: dict[int, int] = {}
    last_dlop_wr: dict[int, int] = {}
    prev_dot_acc: int | None = None

    for ln_no, raw in enumerate(body_lines, start=1):
        code = raw.split(";", 1)[0].strip()
        if not code or code.startswith("."):
            if code.endswith(":"):
                # Conservative barrier on label entry (in loops, branches add >= 4 cycles anyway)
                cyc += 4
                prev_dot_acc = None
            continue

        # 1. Even-alignment check for ALL multi-VGPR tuples on gfx90a!
        for lo_s, hi_s in _RE_V_TUPLE.findall(code):
            lo, hi = int(lo_s), int(hi_s)
            if hi > lo:
                assert lo % 2 == 0, f"{stem}:{ln_no}: unaligned VGPR tuple v[{lo}:{hi}] in `{code}`"

        toks = code.split(None, 1)
        mnem = toks[0]
        ops_str = toks[1] if len(toks) > 1 else ""
        ops = [p.strip() for p in ops_str.split(",")] if ops_str else []

        # 2. s_nop advances cycle counter by (N + 1)
        if mnem == "s_nop":
            n_val = int(ops[0])
            assert 0 <= n_val <= 15, f"{stem}:{ln_no}: invalid s_nop {n_val}"
            cyc += n_val + 1
            prev_dot_acc = None
            continue

        # 3. Check VALU constant-bus limit (<= 1 distinct SGPR / literal) and inline floats
        if mnem.startswith("v_"):
            is_dlop = mnem.startswith("v_dot2_") or mnem.startswith("v_mfma_")
            is_dpp = mnem.endswith("_dpp")
            is_readlane = mnem in ("v_readlane_b32", "v_readfirstlane_b32")

            # Parse dst vs srcs
            if mnem.startswith("v_cmp_"):
                dst_vgprs: set[int] = set()
                src_ops = ops[1:]
            elif mnem in ("v_mad_u64_u32", "v_add_co_u32_e32", "v_addc_co_u32_e32"):
                dst_vgprs = _extract_vgprs(ops[0])
                src_ops = ops[2:]
            else:
                dst_vgprs = _extract_vgprs(ops[0]) if ops else set()
                src_ops = ops[1:]

            src_str = ", ".join(src_ops)
            src_vgprs = _extract_vgprs(src_str)

            # Constant bus check: on gfx90a, VALU can read at most 1 SGPR/literal;
            # `vcc` (in v_cndmask_b32_e32 / v_addc_co_u32 / v_subb_co_u32) already consumes
            # that single SGPR constant-bus slot!
            sgpr_bases: set[str] = set()
            uses_vcc_src = False
            for so in src_ops:
                s_clean = so.split()[0]
                if s_clean == "vcc":
                    uses_vcc_src = True
                elif re.match(r"^s\d+$", s_clean) or re.match(r"^s\[\d+:\d+\]$", s_clean):
                    sgpr_bases.add(s_clean)
            if not is_readlane:
                total_cbus = len(sgpr_bases) + (1 if uses_vcc_src else 0)
                assert total_cbus <= 1, (
                    f"{stem}:{ln_no}: constant bus violation (sgprs={sgpr_bases}, vcc={uses_vcc_src}) in `{code}`"
                )

            # Check literal / inline-float legality in VALU
            valid_inline_floats = {"0", "0.0", "0.5", "-0.5", "1.0", "-1.0", "2.0", "-2.0", "4.0", "-4.0"}
            has_cbus_used = (len(sgpr_bases) > 0) or uses_vcc_src
            for so in src_ops:
                tok0 = so.split()[0]
                if re.match(r"^-?0x[0-9a-fA-F]+$", tok0) or re.match(r"^-?\d+$", tok0):
                    iv = int(tok0, 0)
                    if not (-16 <= iv <= 64):
                        vop3_no_lit = mnem.endswith("_e64") or mnem in (
                            "v_fma_f32", "v_and_or_b32", "v_lshl_or_b32", "v_lshl_add_u32",
                            "v_bfe_u32", "v_pk_fma_f32", "v_pk_mul_f16", "v_dot2_f32_f16",
                            "v_mad_u64_u32",
                        )
                        assert not (has_cbus_used or vop3_no_lit), (
                            f"{stem}:{ln_no}: illegal literal `{tok0}` in `{code}`"
                        )
                elif re.match(r"^-?\d+\.\d+$", tok0):
                    assert tok0 in valid_inline_floats, (
                        f"{stem}:{ln_no}: non-inline float `{tok0}` in `{code}`"
                    )

            # VOP2 _e32 src1 must be VGPR
            if mnem.endswith("_e32") and len(ops) >= 3 and not mnem.startswith(("v_mov_", "v_not_", "v_exp_", "v_rcp_", "v_cvt_", "v_cmp_")):
                idx_src1 = 3 if mnem in ("v_add_co_u32_e32", "v_addc_co_u32_e32") else 2
                if idx_src1 < len(ops):
                    s1 = ops[idx_src1]
                    assert s1.startswith("v"), f"{stem}:{ln_no}: VOP2 _e32 src1 not VGPR in `{code}`"

            # MI200 Table 26 Hazard Checks!
            if is_dlop:
                # VALU write -> DLop read requires >= 2 wait states (cyc - wr_cyc >= 3)
                for r in src_vgprs:
                    if r in last_valu_wr:
                        ws = cyc - last_valu_wr[r] - 1
                        assert ws >= 2, (
                            f"{stem}:{ln_no}: MI200 Table 26 VALU->DLop hazard on v{r} "
                            f"(only {ws} wait states < 2) in `{code}`"
                        )
                # Ensure dual accumulators (no back-to-back single-acc v_dot2)
                if mnem == "v_dot2_f32_f16":
                    cur_acc = next(iter(dst_vgprs))
                    assert cur_acc != prev_dot_acc, (
                        f"{stem}:{ln_no}: back-to-back single-acc v_dot2 on v{cur_acc} in `{code}`"
                    )
                    prev_dot_acc = cur_acc
                for r in dst_vgprs:
                    last_dlop_wr[r] = cyc
                    last_valu_wr.pop(r, None)
            else:
                prev_dot_acc = None
                # DLop write -> non-DLop VALU read OR write requires >= 3 wait states (cyc - wr_cyc >= 4)
                for r in (src_vgprs | dst_vgprs):
                    if r in last_dlop_wr:
                        ws = cyc - last_dlop_wr[r] - 1
                        assert ws >= 3, (
                            f"{stem}:{ln_no}: MI200 Table 26 DLop->VALU hazard on v{r} "
                            f"(only {ws} wait states < 3) in `{code}`"
                        )
                if is_dpp:
                    for r in src_vgprs:
                        if r in last_valu_wr:
                            ws = cyc - last_valu_wr[r] - 1
                            assert ws >= 2, (
                                f"{stem}:{ln_no}: VALU->DPP hazard on v{r} "
                                f"(only {ws} wait states < 2) in `{code}`"
                            )
                if is_readlane:
                    for r in src_vgprs:
                        if r in last_valu_wr:
                            ws = cyc - last_valu_wr[r] - 1
                            assert ws >= 1, (
                                f"{stem}:{ln_no}: VALU->readlane hazard on v{r} "
                                f"(only {ws} wait states < 1) in `{code}`"
                            )
                for r in dst_vgprs:
                    last_valu_wr[r] = cyc
                    last_dlop_wr.pop(r, None)
            cyc += 1
        else:
            prev_dot_acc = None
            # Give ZERO wait-state credit for s_waitcnt so Table 26 checks are strictly static!
            if not mnem.startswith("s_waitcnt"):
                cyc += 1


# ============================================================================
# 9. Public Exports & CLI (`--emit-s`, `--verify-dir`, `--dry-run`)
# ============================================================================

# (stem, emitter_fn, kernarg_size, max_vgpr, max_agpr, max_sgpr)
Q4_NC_DECODE_C3_SPECS: list[tuple[str, object, int, int, int, int]] = [
    ("q4nc_c3_lm_head_bf16_h2048_m1_kp", emit_lm_head_bf16_m1_asm, 48, 52, 0, 64),
    ("q4nc_c3_lm_head_bf16_h2048_m4_kp", emit_lm_head_bf16_m4_asm, 48, 56, 0, 80),
    ("q4nc_c3_lm_head_mxfp8_m1_kp",      emit_lm_head_mxfp8_m1_asm, 56, 56, 0, 72),
    ("q4nc_c3_lm_head_mxfp8_m4_kp",      emit_lm_head_mxfp8_m4_asm, 56, 56, 0, 80),
    ("q4nc_c3_hc_mix_down_inj_kp",       emit_hc_mix_down_inj_asm, 40, 52, 0, 64),
    ("q4nc_c3_hc_mix_up_reduce_kp",      emit_hc_mix_up_reduce_asm, 40, 56, 0, 72),
]


def emit_all_q4_nc_decode_c3() -> list[tuple[str, str]]:
    """Return `[(stem, asm_src), ...]` for all 6 Wave C3 Qwen4 & NemoChonk decode kernels."""
    return [(stem, fn(stem)) for stem, fn, *_ in Q4_NC_DECODE_C3_SPECS]


def collect_q4_nc_decode_c3_specs() -> list[tuple[str, str, int, int, int, int]]:
    """Return 6-tuple specs `(stem, asm_src, kernarg_size, max_vgpr, max_agpr, max_sgpr)`
    directly compatible with `build_mono_hsacos.collect_all_mono_kernels()`."""
    return [
        (stem, fn(stem), ksz, mv, ma, ms)
        for stem, fn, ksz, mv, ma, ms in Q4_NC_DECODE_C3_SPECS
    ]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    emit_dir: str | None = None
    verify_dir: str | None = None
    dry_run = False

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
        else:
            print(
                "Usage: python3 asm_gen/emit_q4_nc_decode_c3.py "
                "[--emit-s <dir> | --verify-dir <dir> | --dry-run]",
                file=sys.stderr,
            )
            return 2

    if emit_dir is None and verify_dir is None and not dry_run:
        dry_run = True

    specs = collect_q4_nc_decode_c3_specs()
    if emit_dir is not None:
        os.makedirs(emit_dir, exist_ok=True)

    exact = 0
    failures = 0
    for stem, asm_src, ksz, max_v_lim, max_a_lim, max_s_lim in specs:
        max_v, max_a, max_s = verify_asm_source(
            asm_src, stem, ksz, max_v_lim, max_a_lim, max_s_lim, require_cov6_kp=True
        )
        verify_gfx90a_isa_and_hazards(asm_src, stem)
        m_lds = re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", asm_src)
        lds_b = int(m_lds.group(1)) if m_lds else 0

        if emit_dir is not None:
            out_path = os.path.join(emit_dir, f"{stem}.s")
            with open(out_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(asm_src)
            print(
                f"  [EMIT-OK] {stem:34s} | {len(asm_src):6d} B | "
                f"max_v=v{max_v:2d} (decl {max_v_lim:2d}), agpr={max_a_lim}, "
                f"max_s=s{max_s:2d} (decl {max_s_lim:2d}), lds={lds_b:5d} B",
                flush=True,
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
                f"max_v=v{max_v:2d} (decl {max_v_lim:2d}), agpr={max_a_lim}, "
                f"max_s=s{max_s:2d} (decl {max_s_lim:2d}), lds={lds_b:5d} B",
                flush=True,
            )

    if verify_dir is not None:
        if failures > 0:
            print(
                f"[emit_q4_nc_decode_c3] VERIFY FAIL: exact={exact}/{len(specs)}, failures={failures}",
                file=sys.stderr,
            )
            return 1
        print(
            f"[emit_q4_nc_decode_c3] VERIFY PASS: {exact}/{len(specs)} `.s` files match 100% byte-for-byte",
            flush=True,
        )
        return 0

    print(
        f"[emit_q4_nc_decode_c3] SUCCESS: {len(specs)}/{len(specs)} gfx90a Wave C3 decode kernels verified",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
