#!/usr/bin/env python3
"""Prefill MXFP4 MoE GEMM1 + GEMM2 AMDGCN (gfx90a / CDNA2) Offline Emitter.

100% self-contained offline generator (ZERO external dependencies) for the 6
prefill MXFP4 MoE `.s` kernels:
  - `mxfp4_g1_l2swiz_k{3,6}`          (Block=192, Grid=(3, max_t), LUT decode)
  - `mxfp4_g2_w8_l2swiz_k{3,6}`       (Block=512, Grid=(10, max_t), BF16 store, perm decode)
  - `mxfp4_g2_w8_atomic_k{3,6}_w19`   (Block=512, Grid=(10, max_t), FP32 atomic add, perm decode)

Architecture highlights (gfx90a / CDNA2):
  - VGPR-direct MFMA (`v[96:127]`, 128 VGPR + 0 AGPR = 4 waves/SIMD occupancy),
    eliminating `v_accvgpr_read_b32` and collapsing scale-fold to 2x `v_pk_fma_f32`.
  - Zero-LDS `v_perm_b32` FP4-E2M1 decode (`decode="perm"`) vs LDS LUT (`decode="lut"`).
  - Double-buffered LDS A-tiles (`0x0800` / `0x1A00`) with zero exposed LDS stalls.
  - Full-64 tile epilogue fastpath (`s_cmp_eq_u32 s30, 64`), strict IEEE-754 RNE,
    plain `-mcpu=gfx90a` (no `:xnack-`), 0 B scratch / 0 spills.
"""

from __future__ import annotations

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from build_mono_hsacos import AsmBuilder


def _emit_perm_const_init(E) -> None:
    """Load 8 FP4-E2M1 permute constants into s[64:71] (0 VGPRs, 0 occupancy cost)."""
    E("s_mov_b32 s64, 0x07070707")  # sel mask
    E("s_mov_b32 s65, 0x08080808")  # sign mask
    E("s_mov_b32 s66, 0x40404040")  # hi1
    E("s_mov_b32 s67, 0x3f3f3f00")  # hi0
    E("s_mov_b32 s68, 0xc0804000")  # lo1
    E("s_mov_b32 s69, 0xc0800000")  # lo0
    E("s_mov_b32 s70, 0x05010400")  # p0
    E("s_mov_b32 s71, 0x07030602")  # p1


def _emit_perm_decode_part1(E, w_reg: int, out_base: int) -> None:
    """Steps 1..10 of 21-op zero-LDS FP4 decode of v{w_reg} -> v[out_base:out_base+3].
    Uses ONLY v22, v23, v25 as scratch (never clobbers v{w_reg} or v24).
    At end of part1: live = {v22=hi_e, out1=hi_o, out0=sel_e, out3=sel_o, v25=hi0}.
    """
    o0, o1, o2, o3 = f"v{out_base}", f"v{out_base+1}", f"v{out_base+2}", f"v{out_base+3}"
    w = f"v{w_reg}"
    E(f"v_and_b32_e32 {o0}, s64, {w}")            # sel_e
    E(f"v_and_b32_e32 {o1}, s65, {w}")            # sgn_e
    E(f"v_lshrrev_b32_e32 {o2}, 4, {w}")          # w4
    E(f"v_and_b32_e32 {o3}, s64, {o2}")           # sel_o
    E(f"v_and_b32_e32 {o2}, s65, {o2}")           # sgn_o
    E("v_mov_b32_e32 v25, s67")                   # v_hi0
    E(f"v_perm_b32 v22, s66, v25, {o0}")          # hi_e_mag
    E(f"v_lshl_or_b32 v22, {o1}, 4, v22")         # hi_e in v22
    E(f"v_perm_b32 {o1}, s66, v25, {o3}")         # hi_o_mag
    E(f"v_lshl_or_b32 {o1}, {o2}, 4, {o1}")       # hi_o in o1


def _emit_perm_decode_part2(E, out_base: int) -> None:
    """Steps 11..21 of 21-op zero-LDS FP4 decode -> writes final Bf16x4 pairs into v[out_base:out_base+3]."""
    o0, o1, o2, o3 = f"v{out_base}", f"v{out_base+1}", f"v{out_base+2}", f"v{out_base+3}"
    E("v_mov_b32_e32 v25, s69")                   # v_lo0
    E(f"v_perm_b32 v23, s68, v25, {o0}")          # lo_e in v23
    E(f"v_perm_b32 {o2}, s68, v25, {o3}")         # lo_o in o2
    E(f"v_perm_b32 v25, {o1}, v22, s70")          # hi0 in v25
    E(f"v_perm_b32 {o3}, {o2}, v23, s70")         # lo0 in o3
    E(f"v_perm_b32 v22, {o1}, v22, s71")          # hi1 in v22
    E(f"v_perm_b32 v23, {o2}, v23, s71")          # lo1 in v23
    E(f"v_perm_b32 {o0}, v25, {o3}, s70")         # b_lo.x
    E(f"v_perm_b32 {o1}, v25, {o3}, s71")         # b_lo.y
    E(f"v_perm_b32 {o2}, v22, v23, s70")          # b_hi.x
    E(f"v_perm_b32 {o3}, v22, v23, s71")          # b_hi.y


def _emit_dual_m_pass_v13(
    E,
    w_reg: int,
    sc_reg: int,
    acc_prev_m1: int,
    acc_cur_m0: int,
    decode: str,
    lds_lut: int,
    prefetch_next_w=None,
) -> None:
    """VGPR-direct MFMA (`v[96:111]`=m0, `v[112:127]`=m1) dual-M pass with ZERO exposed LDS stalls."""

    def emit_fold4(tmp_vbase: int, acc_vgpr: int, k: int) -> None:
        # 2x v_pk_fma_f32 (vs 6 ops with AGPRs). v24 = FP32 scale via op_sel_hi:[0,1,1].
        E(f"v_pk_fma_f32 v[{acc_vgpr+k}:{acc_vgpr+k+1}], v[24:25], v[{tmp_vbase+k}:{tmp_vbase+k+1}], v[{acc_vgpr+k}:{acc_vgpr+k+1}] op_sel_hi:[0,1,1]")
        E(f"v_pk_fma_f32 v[{acc_vgpr+k+2}:{acc_vgpr+k+3}], v[24:25], v[{tmp_vbase+k+2}:{tmp_vbase+k+3}], v[{acc_vgpr+k+2}:{acc_vgpr+k+3}] op_sel_hi:[0,1,1]")

    def emit_dec_lut(wr: int, hi16: bool, dst_r: int) -> None:
        b0 = "BYTE_2" if hi16 else "BYTE_0"
        b1 = "BYTE_3" if hi16 else "BYTE_1"
        E(f"v_lshlrev_b32_sdwa v22, v25, v{wr} dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:{b0}")
        E(f"v_lshlrev_b32_sdwa v23, v25, v{wr} dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:{b1}")
        E(f"ds_read_b32 v{dst_r},   v22 offset:{lds_lut}")
        E(f"ds_read_b32 v{dst_r+1}, v23 offset:{lds_lut}")

    if decode == "perm":
        # --- PHASE 1 (m=0 -> v[96:111]), fold prev m=1 (v[112:127]), zero-LDS permute decode ---
        E("v_add_u32_e32 v22, s46, v28")
        E("ds_read2_b64 v[18:21], v22 offset0:0 offset1:2")
        _emit_perm_decode_part1(E, w_reg, 4)
        _emit_perm_decode_part2(E, 4)
        E("s_waitcnt lgkmcnt(0)")  # a_m0[0..1] already back

        # m0 i=0 (reads v[18:19], v[4:5])
        E("v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[4:5], 0")
        E("s_nop 2")                           # guarantees >=19 cycles since prev m1 i=3 -> v[112:127] ready
        emit_fold4(112, acc_prev_m1, 0)        # 2 ops (5 cycles past m0 i=0 -> v[18:19] safe to overwrite)
        E("v_add_u32_e32 v22, s46, v28")
        E("ds_read_b64 v[18:19], v22 offset:32")  # a_m0[2] prefetched 16+ cycles early
        _emit_perm_decode_part1(E, w_reg + 1, 8)  # 10 ops (uses v22,v23,v25; leaves v22=hi_e live)

        # m0 i=1 (reads v[20:21], v[6:7])
        E("v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[6:7], v[96:111]")
        emit_fold4(112, acc_prev_m1, 4)        # 2 ops
        _emit_perm_decode_part2(E, 8)          # 11 ops -> b2,b3 in v[8:11] DONE, v22 FREE
        E("v_add_u32_e32 v22, s46, v28")
        E("ds_read_b64 v[20:21], v22 offset:48")  # a_m0[3] prefetched 16+ cycles early
        E("s_waitcnt lgkmcnt(1)")              # a_m0[2] ready (0 stall)

        # m0 i=2 (reads v[18:19], v[8:9]) + fold prev_m1[8..11]
        E("v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[8:9], v[96:111]")
        emit_fold4(112, acc_prev_m1, 8)
        E("s_waitcnt lgkmcnt(0)")              # a_m0[3] ready (0 stall)

        # m0 i=3 (reads v[20:21], v[10:11]) + fold prev_m1[12..15] + scale + PREFETCH a_m1[0..1] + next_w
        E("v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[10:11], v[96:111]")
        emit_fold4(112, acc_prev_m1, 12)
        E(f"v_lshlrev_b32_e32 v24, 23, v{sc_reg}")
        E("v_add_u32_e32 v22, s46, v28")
        E("v_add_u32_e32 v22, 2304, v22")
        E("ds_read2_b64 v[18:21], v22 offset0:0 offset1:2")
        if prefetch_next_w is not None:
            prefetch_next_w()
    else:
        # --- PHASE 1 (LUT variant) ---
        E("v_add_u32_e32 v22, s46, v28")
        E("ds_read2_b64 v[18:21], v22 offset0:0 offset1:2")
        emit_dec_lut(w_reg, False, 4)
        emit_dec_lut(w_reg, True, 6)
        E("s_waitcnt lgkmcnt(2)")

        E("v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[4:5], 0")
        E("s_nop 2")
        emit_fold4(112, acc_prev_m1, 0)
        emit_dec_lut(w_reg + 1, False, 8)
        E("v_add_u32_e32 v22, s46, v28")
        E("ds_read_b64 v[18:19], v22 offset:32")
        E("s_waitcnt lgkmcnt(3)")  # b1 ready; b2(2) + a_m0[2](1) in flight

        E("v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[6:7], v[96:111]")
        emit_fold4(112, acc_prev_m1, 4)
        emit_dec_lut(w_reg + 1, True, 10)
        E("v_add_u32_e32 v22, s46, v28")
        E("ds_read_b64 v[20:21], v22 offset:48")
        E("s_waitcnt lgkmcnt(3)")  # b2 + a_m0[2] ready; b3(2) + a_m0[3](1) in flight

        E("v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[8:9], v[96:111]")
        emit_fold4(112, acc_prev_m1, 8)
        E("s_waitcnt lgkmcnt(0)")  # b3 + a_m0[3] ready

        E("v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[10:11], v[96:111]")
        emit_fold4(112, acc_prev_m1, 12)
        E(f"v_lshlrev_b32_e32 v24, 23, v{sc_reg}")
        E("v_add_u32_e32 v22, s46, v28")
        E("v_add_u32_e32 v22, 2304, v22")
        E("ds_read2_b64 v[18:21], v22 offset0:0 offset1:2")
        if prefetch_next_w is not None:
            prefetch_next_w()

    # --- PHASE 2 (m=1 -> v[112:127]), fold cur m=0 (v[96:111]), ZERO decode, ZERO LDS bubbles ---
    E("s_waitcnt lgkmcnt(0)")  # a_m1[0..1] already back from m0 i=3 shadow

    E("v_mfma_f32_32x32x8bf16_1k v[112:127], v[18:19], v[4:5], 0")
    E("s_nop 2")               # guarantees >=19 cycles since m0 i=3 -> v[96:111] ready
    emit_fold4(96, acc_cur_m0, 0)
    E("v_add_u32_e32 v22, s46, v28")
    E("v_add_u32_e32 v22, 2304, v22")
    E("ds_read_b64 v[18:19], v22 offset:32")  # a_m1[2] prefetched 16+ cycles early

    E("v_mfma_f32_32x32x8bf16_1k v[112:127], v[20:21], v[6:7], v[112:127]")
    emit_fold4(96, acc_cur_m0, 4)
    E("v_add_u32_e32 v22, s46, v28")
    E("v_add_u32_e32 v22, 2304, v22")
    E("ds_read_b64 v[20:21], v22 offset:48")  # a_m1[3] prefetched 16+ cycles early
    E("s_waitcnt lgkmcnt(1)")  # a_m1[2] ready (0 stall)

    E("v_mfma_f32_32x32x8bf16_1k v[112:127], v[18:19], v[8:9], v[112:127]")
    emit_fold4(96, acc_cur_m0, 8)
    E("s_waitcnt lgkmcnt(0)")  # a_m1[3] ready (0 stall)

    E("v_mfma_f32_32x32x8bf16_1k v[112:127], v[20:21], v[10:11], v[112:127]")
    emit_fold4(96, acc_cur_m0, 12)


def emit_mxfp4_prefill_g1_asm(
    name: str,
    topk: int = 6,
    swap_xy: bool = True,
    wide_w9: bool = False,
    decode: str = "perm",
) -> str:
    """Prefill MXFP4 GEMM1 + SwiGLU (128 VGPR + 0 AGPR = 4 waves/SIMD).
    - wide_w9=False: block=192, grid=(3, max_t) if swap_xy else (max_t, 3)
    - wide_w9=True:  block=576, grid=(max_t, 1)
    """
    assert topk in (3, 6)
    assert decode in ("perm", "lut")
    LDS_TOK = 0
    LDS_LUT = 256
    LDS_XADDR1 = 1280
    LDS_A0 = 0x0800
    LDS_A1 = 0x1A00
    LDS_FLIP = LDS_A0 ^ LDS_A1  # 0x1200
    LDS_SIZE = LDS_A1 + 64 * 72  # 11,264 B

    ACC_BASE = 32
    num_vgpr = 128
    num_agpr = 0
    num_sgpr = 80 if decode == "perm" else 64
    block = 576 if wide_w9 else 192

    args = [
        ("x",        8, "global_buffer"),
        ("w13_p",    8, "global_buffer"),
        ("s13_p",    8, "global_buffer"),
        ("tile_exp", 8, "global_buffer"),
        ("tile_off", 8, "global_buffer"),
        ("tile_cnt", 8, "global_buffer"),
        ("order",    8, "global_buffer"),
        ("inter",    8, "global_buffer"),
        ("lut_ptr",  8, "global_buffer"),
        ("limit",    4, "by_value"),
    ]
    ab = AsmBuilder(
        name, num_vgpr, num_agpr, num_sgpr, LDS_SIZE, block, args,
        wg_id_x=1, wg_id_y=(0 if wide_w9 else 1),
    )
    E = ab.emit

    E("s_load_dwordx4 s[8:11],  s[4:5], 0x00")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x10")
    E("s_load_dwordx4 s[16:19], s[4:5], 0x20")
    E("s_load_dwordx4 s[20:23], s[4:5], 0x30")
    E("s_load_dwordx2 s[24:25], s[4:5], 0x40")
    E("s_load_dword   s26,      s[4:5], 0x48")
    E("s_waitcnt lgkmcnt(0)")

    m_reg = "s6" if wide_w9 else ("s7" if swap_xy else "s6")
    n_reg = "s6" if (not wide_w9 and swap_xy) else "s7"
    E(f"s_lshl_b32 s27, {m_reg}, 2")
    E("s_load_dword s28, s[14:15], s27")
    E("s_load_dword s29, s[16:17], s27")
    E("s_load_dword s30, s[18:19], s27")
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s28, 0")
    E("s_cbranch_scc1 .Lexit")

    E("v_mov_b32_e32 v18, v0")
    E("v_and_b32_e32 v19, 63, v18")
    E("v_lshlrev_b32_e32 v26, 3, v19")
    E("v_and_b32_e32 v27, 31, v19")
    E("v_lshrrev_b32_e32 v1, 6, v18")
    E("v_readfirstlane_b32 s33, v1")

    if decode == "perm":
        _emit_perm_const_init(E)
    else:
        if wide_w9:
            E("v_cmp_gt_u32_e32 vcc, 256, v18")
            E("s_and_saveexec_b64 s[34:35], vcc")
            E("v_lshlrev_b32_e32 v1, 2, v18")
            E("global_load_dword v2, v1, s[24:25]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
            E("s_mov_b64 exec, s[34:35]")
        else:
            E("v_lshlrev_b32_e32 v1, 2, v18")
            E("global_load_dword v2, v1, s[24:25]")
            E("v_cmp_gt_u32_e32 vcc, 64, v18")
            E("s_and_saveexec_b64 s[34:35], vcc")
            E("v_add_u32_e32 v3, 192, v18")
            E("v_lshlrev_b32_e32 v3, 2, v3")
            E("global_load_dword v4, v3, s[24:25]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v3, v4 offset:{LDS_LUT}")
            E("s_mov_b64 exec, s[34:35]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")

    # Load s_tok[0..63]
    E("v_cmp_gt_u32_e32 vcc, 64, v18")
    E("s_and_saveexec_b64 s[34:35], vcc")
    E("v_mov_b32_e32 v2, -1")
    E("v_cmp_gt_u32_e32 vcc, s30, v18")
    E("s_and_saveexec_b64 s[36:37], vcc")
    E("v_add_u32_e32 v3, s29, v18")
    E("v_lshlrev_b32_e32 v3, 2, v3")
    E("global_load_dword v2, v3, s[20:21]")
    E("s_waitcnt vmcnt(0)")
    magic = "0x2aaaaaab" if topk == 6 else "0x55555556"
    E(f"s_mov_b32 s38, {magic}")
    E("v_mul_hi_u32 v2, v2, s38")
    E("s_mov_b64 exec, s[36:37]")
    E("v_lshlrev_b32_e32 v1, 2, v18")
    E(f"ds_write_b32 v1, v2 offset:{LDS_TOK}")
    E("s_mov_b64 exec, s[34:35]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    E("s_mov_b32 s56, 72")
    if wide_w9:
        E("s_mov_b32 s57, 256")
        E("v_cmp_gt_u32_e64 s[50:51], s57, v18")
        E("v_mov_b32_e32 v20, -1")
        E("v_mov_b32_e32 v16, 0")
        E("v_mov_b32_e32 v17, 0")
        E("v_mov_b32_e32 v29, 0")
        E("s_and_saveexec_b64 s[34:35], s[50:51]")
        E("v_lshrrev_b32_e32 v1, 2, v18")
        E("v_and_b32_e32 v2, 3, v18")
        E("v_lshlrev_b32_e32 v3, 2, v1")
        E(f"ds_read_b32 v20, v3 offset:{LDS_TOK}")
        E("v_mul_lo_u32 v3, v1, s56")
        E("v_lshl_add_u32 v29, v2, 4, v3")
        E("s_waitcnt lgkmcnt(0)")
        E("v_cmp_le_i32_e32 vcc, 0, v20")
        E("s_and_saveexec_b64 s[36:37], vcc")
        E("v_mov_b32_e32 v4, 10240")
        E("v_mad_u64_u32 v[16:17], s[38:39], v20, v4, s[8:9]")
        E("v_lshlrev_b32_e32 v3, 4, v2")
        E("v_add_co_u32_e32 v16, vcc, v16, v3")
        E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")
        E("s_mov_b64 exec, s[36:37]")
        for r in (12, 13, 14, 15):
            E(f"v_mov_b32_e32 v{r}, 0")
        E("v_cmp_le_i32_e32 vcc, 0, v20")
        E("s_and_saveexec_b64 s[36:37], vcc")
        E("global_load_dwordx4 v[12:15], v[16:17], off")
        E("s_waitcnt vmcnt(0)")
        E("s_mov_b64 exec, s[36:37]")
        E(f"v_add_u32_e32 v3, {LDS_A0}, v29")
        E("ds_write_b128 v3, v[12:15]")
        E("s_mov_b64 exec, s[34:35]")
        E("v_add_co_u32_e32 v16, vcc, 64, v16")
        E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")
        E("v_cmp_ge_i32_e64 s[48:49], v20, 0")
        E("s_and_b64 s[48:49], s[48:49], s[50:51]")
    else:
        E("v_lshrrev_b32_e32 v1, 2, v18")
        E("v_and_b32_e32 v2, 3, v18")
        E("v_lshlrev_b32_e32 v3, 2, v1")
        E(f"ds_read_b32 v20, v3 offset:{LDS_TOK}")
        E("v_mul_lo_u32 v3, v1, s56")
        E("v_lshl_add_u32 v29, v2, 4, v3")
        E("s_waitcnt lgkmcnt(0)")
        E("v_cmp_ge_i32_e64 s[48:49], v20, 0")
        E("v_mov_b32_e32 v16, 0")
        E("v_mov_b32_e32 v17, 0")
        E("s_and_saveexec_b64 s[34:35], s[48:49]")
        E("v_mov_b32_e32 v4, 10240")
        E("v_mad_u64_u32 v[16:17], s[38:39], v20, v4, s[8:9]")
        E("v_lshlrev_b32_e32 v3, 4, v2")
        E("v_add_co_u32_e32 v16, vcc, v16, v3")
        E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")
        E("s_mov_b64 exec, s[34:35]")

        E("v_mov_b32_e32 v21, -1")
        E("v_cmp_gt_u32_e32 vcc, 64, v18")
        E("s_and_saveexec_b64 s[34:35], vcc")
        E("v_add_u32_e32 v1, 48, v1")
        E("v_lshlrev_b32_e32 v3, 2, v1")
        E(f"ds_read_b32 v21, v3 offset:{LDS_TOK}")
        E("s_waitcnt lgkmcnt(0)")
        E("v_mov_b32_e32 v22, 0")
        E("v_mov_b32_e32 v23, 0")
        E("v_cmp_le_i32_e32 vcc, 0, v21")
        E("s_and_saveexec_b64 s[36:37], vcc")
        E("v_mov_b32_e32 v4, 10240")
        E("v_mad_u64_u32 v[22:23], s[38:39], v21, v4, s[8:9]")
        E("v_lshlrev_b32_e32 v3, 4, v2")
        E("v_add_co_u32_e32 v22, vcc, v22, v3")
        E("v_addc_co_u32_e32 v23, vcc, 0, v23, vcc")
        E("s_mov_b64 exec, s[36:37]")
        E(f"ds_write_b64 v26, v[22:23] offset:{LDS_XADDR1}")
        E("s_waitcnt lgkmcnt(0)")
        E("s_mov_b64 exec, s[34:35]")

        E("s_mov_b32 s57, 64")
        E("v_cmp_gt_u32_e64 s[52:53], s57, v18")
        E("v_cmp_ge_i32_e64 s[50:51], v21, 0")
        E("s_and_b64 s[50:51], s[50:51], s[52:53]")

        for r in (12, 13, 14, 15):
            E(f"v_mov_b32_e32 v{r}, 0")
        E("s_and_saveexec_b64 s[34:35], s[48:49]")
        E("global_load_dwordx4 v[12:15], v[16:17], off")
        E("s_waitcnt vmcnt(0)")
        E("s_mov_b64 exec, s[34:35]")
        E(f"v_add_u32_e32 v3, {LDS_A0}, v29")
        E("ds_write_b128 v3, v[12:15]")

        E("s_and_saveexec_b64 s[34:35], s[52:53]")
        for r in (12, 13, 14, 15):
            E(f"v_mov_b32_e32 v{r}, 0")
        E("s_and_saveexec_b64 s[36:37], s[50:51]")
        E("global_load_dwordx4 v[12:15], v[22:23], off")
        E("s_waitcnt vmcnt(0)")
        E("s_mov_b64 exec, s[36:37]")
        E(f"v_add_u32_e32 v3, {LDS_A0 + 3456}, v29")
        E("ds_write_b128 v3, v[12:15]")
        E("s_mov_b64 exec, s[34:35]")
        E("v_add_co_u32_e32 v16, vcc, 64, v16")
        E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")
        E("s_mov_b32 s47, 64")

    # s_a_rd_m0 (v28)
    E("v_lshrrev_b32_e32 v1, 5, v19")
    E("v_mul_lo_u32 v2, v27, s56")
    E("v_lshl_add_u32 v28, v1, 3, v2")

    # Weight/scale ptrs
    if wide_w9:
        E("s_mov_b32 s44, s33")
        E("s_mul_i32 s35, s28, 18")
        E("s_add_u32 s35, s35, s33")
    else:
        E(f"s_mul_i32 s34, {n_reg}, 3")
        E("s_add_u32 s34, s34, s33")
        E("s_mov_b32 s44, s34")
        E("s_mul_i32 s35, s28, 18")
        E("s_add_u32 s35, s35, s34")
    E("s_mul_i32 s36, s35, 81920")
    E("s_mul_hi_u32 s37, s35, 81920")
    E("s_add_u32 s40, s10, s36")
    E("s_addc_u32 s41, s11, s37")
    E("s_mul_i32 s36, s35, 5120")
    E("s_mul_hi_u32 s37, s35, 5120")
    E("s_add_u32 s42, s12, s36")
    E("s_addc_u32 s43, s13, s37")

    E("v_mov_b32_e32 v24, 0")
    if decode == "lut":
        E("v_mov_b32_e32 v25, 2")
    for r in range(ACC_BASE, 96):
        E(f"v_mov_b32_e32 v{r}, 0")
    # CRITICAL: zero v[112:127] (initial prev_m1) so kb=0 deferred fold never sees NaN
    for r in range(112, 128):
        E(f"v_mov_b32_e32 v{r}, 0")

    W_UP = 9 * 81920
    S_UP = 9 * 5120

    def emit_load_w(is_up: bool, slot: int, kb_delta: int = 0) -> None:
        wr = 0 if slot == 0 else 2
        sr = 30 if slot == 0 else 31
        woff = (W_UP if is_up else 0) + kb_delta * 512
        soff = (S_UP if is_up else 0) + kb_delta * 32
        if woff == 0:
            E(f"global_load_dwordx2 v[{wr}:{wr+1}], v26, s[40:41]")
        else:
            E(f"v_add_u32_e32 v22, {woff}, v26")
            E(f"global_load_dwordx2 v[{wr}:{wr+1}], v22, s[40:41]")
        if soff == 0:
            E(f"global_load_ubyte v{sr}, v27, s[42:43]")
        else:
            E(f"v_add_u32_e32 v23, {soff}, v27")
            E(f"global_load_ubyte v{sr}, v23, s[42:43]")

    emit_load_w(False, slot=0, kb_delta=0)
    emit_load_w(True,  slot=1, kb_delta=0)
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    E("s_mov_b32 s45, 159")
    E(f"s_mov_b32 s46, {LDS_A0}")

    ab.label(".Lk_loop")
    E("s_waitcnt vmcnt(2)")
    for r in (12, 13, 14, 15):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("s_and_saveexec_b64 s[34:35], s[48:49]")
    E("global_load_dwordx4 v[12:15], v[16:17], off")
    E("s_mov_b64 exec, s[34:35]")
    E("v_add_co_u32_e32 v16, vcc, 64, v16")
    E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")

    _emit_dual_m_pass_v13(
        E, w_reg=0, sc_reg=30, acc_prev_m1=ACC_BASE + 48, acc_cur_m0=ACC_BASE,
        decode=decode, lds_lut=LDS_LUT,
        prefetch_next_w=lambda: emit_load_w(False, slot=0, kb_delta=1),
    )

    E("s_waitcnt vmcnt(2)")
    if not wide_w9:
        E(f"s_xor_b32 s58, s46, {LDS_FLIP}")
        E("v_add_u32_e32 v22, s58, v29")
        E("ds_write_b128 v22, v[12:15]")
        E("s_and_saveexec_b64 s[34:35], s[52:53]")
        for r in (12, 13, 14, 15):
            E(f"v_mov_b32_e32 v{r}, 0")
        E("s_and_saveexec_b64 s[36:37], s[50:51]")
        E(f"ds_read_b64 v[22:23], v26 offset:{LDS_XADDR1}")
        E("s_waitcnt lgkmcnt(0)")
        E("v_add_co_u32_e32 v22, vcc, s47, v22")
        E("v_addc_co_u32_e32 v23, vcc, 0, v23, vcc")
        E("global_load_dwordx4 v[12:15], v[22:23], off")
        E("s_mov_b64 exec, s[36:37]")
        E("s_mov_b64 exec, s[34:35]")
        E("s_add_u32 s47, s47, 64")

    _emit_dual_m_pass_v13(
        E, w_reg=2, sc_reg=31, acc_prev_m1=ACC_BASE + 16, acc_cur_m0=ACC_BASE + 32,
        decode=decode, lds_lut=LDS_LUT,
        prefetch_next_w=lambda: emit_load_w(True, slot=1, kb_delta=1),
    )

    E("s_add_u32 s40, s40, 512")
    E("s_addc_u32 s41, s41, 0")
    E("s_add_u32 s42, s42, 32")
    E("s_addc_u32 s43, s43, 0")
    E(f"s_xor_b32 s46, s46, {LDS_FLIP}")
    if wide_w9:
        E("s_and_saveexec_b64 s[34:35], s[50:51]")
        E("v_add_u32_e32 v22, s46, v29")
        E("ds_write_b128 v22, v[12:15]")
        E("s_mov_b64 exec, s[34:35]")
    else:
        E("s_waitcnt vmcnt(2)")
        E("s_and_saveexec_b64 s[34:35], s[52:53]")
        E("v_add_u32_e32 v22, s46, v29")
        E("v_add_u32_e32 v22, 3456, v22")
        E("ds_write_b128 v22, v[12:15]")
        E("s_mov_b64 exec, s[34:35]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")
    E("s_sub_u32 s45, s45, 1")
    E("s_cmp_gt_u32 s45, 0")
    E("s_cbranch_scc1 .Lk_loop")

    # Final iter (kb = 159)
    if wide_w9:
        E("s_waitcnt vmcnt(2)")
    _emit_dual_m_pass_v13(
        E, w_reg=0, sc_reg=30, acc_prev_m1=ACC_BASE + 48, acc_cur_m0=ACC_BASE,
        decode=decode, lds_lut=LDS_LUT, prefetch_next_w=None,
    )
    E("s_waitcnt vmcnt(0)")
    _emit_dual_m_pass_v13(
        E, w_reg=2, sc_reg=31, acc_prev_m1=ACC_BASE + 16, acc_cur_m0=ACC_BASE + 32,
        decode=decode, lds_lut=LDS_LUT, prefetch_next_w=None,
    )
    E("s_nop 15")
    E("s_nop 2")  # 19 wait states for final v[112:127] RAW
    for k in (0, 4, 8, 12):
        E(f"v_pk_fma_f32 v[{ACC_BASE+48+k}:{ACC_BASE+48+k+1}], v[24:25], v[{112+k}:{112+k+1}], v[{ACC_BASE+48+k}:{ACC_BASE+48+k+1}] op_sel_hi:[0,1,1]")
        E(f"v_pk_fma_f32 v[{ACC_BASE+48+k+2}:{ACC_BASE+48+k+3}], v[24:25], v[{112+k+2}:{112+k+3}], v[{ACC_BASE+48+k+2}:{ACC_BASE+48+k+3}] op_sel_hi:[0,1,1]")

    # Epilogue: SwiGLU + RNE BF16 -> inter (with fastpath when s30 == 64)
    E("s_xor_b32 s47, s26, 0x80000000")
    E("s_mov_b32 s48, 0xbfb8aa3b")
    E("s_mov_b32 s49, 0x7fff")
    E("v_lshrrev_b32_e32 v25, 8, v26")
    E("v_lshlrev_b32_e32 v25, 2, v25")
    E("s_lshl_b32 s50, s44, 5")
    E("v_add_u32_e32 v28, s50, v27")
    E("v_lshlrev_b32_e32 v28, 1, v28")
    E("v_mov_b32_e32 v1, 576")

    def emit_epi(full64: bool) -> None:
        sfx = "f" if full64 else "p"
        for m in (0, 1):
            for c in range(16):
                dr = m * 32 + (c >> 2) * 8 + (c & 3)
                E(f"v_add_u32_e32 v0, {dr}, v25")
                if not full64:
                    E("v_cmp_gt_u32_e32 vcc, s30, v0")
                    E("s_and_saveexec_b64 s[52:53], vcc")
                    E(f"s_cbranch_execz .Lskip_{sfx}_m{m}_c{c}")
                E("v_add_u32_e32 v0, s29, v0")
                E("v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]")
                E("v_add_co_u32_e32 v2, vcc, v2, v28")
                E("v_addc_co_u32_e32 v3, vcc, 0, v3, vcc")
                gr = ACC_BASE + m * 16 + c
                ur = ACC_BASE + 32 + m * 16 + c
                E(f"v_min_f32_e32 v4, s26, v{gr}")
                E(f"v_min_f32_e32 v5, s26, v{ur}")
                E("v_max_f32_e32 v5, s47, v5")
                E("v_mul_f32_e32 v6, s48, v4")
                E("v_exp_f32_e32 v6, v6")
                E("v_add_f32_e32 v6, 1.0, v6")
                E("v_rcp_f32_e32 v6, v6")
                E("v_mul_f32_e32 v4, v4, v6")
                E("v_mul_f32_e32 v4, v4, v5")
                E("v_bfe_u32 v6, v4, 16, 1")
                E("v_add_u32_e32 v6, s49, v6")
                E("v_add_u32_e32 v4, v4, v6")
                E("v_lshrrev_b32_e32 v4, 16, v4")
                E("global_store_short v[2:3], v4, off")
                if not full64:
                    ab.label(f".Lskip_{sfx}_m{m}_c{c}")
                    E("s_mov_b64 exec, s[52:53]")

    E("s_cmp_eq_u32 s30, 64")
    E("s_cbranch_scc1 .Lepi_full")
    emit_epi(full64=False)
    E("s_branch .Lexit")
    ab.label(".Lepi_full")
    emit_epi(full64=True)

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


def emit_mxfp4_prefill_g2_asm(
    name: str,
    n_waves: int = 8,
    use_atomic: bool = False,
    topk: int = 6,
    swap_xy: bool = True,
    slc_store: bool = False,
    decode: str = "perm",
) -> str:
    """Prefill MXFP4 GEMM2 (128 VGPR + 0 AGPR = 4 waves/SIMD)."""
    assert n_waves in (4, 8, 10)
    assert topk in (3, 6)
    assert decode in ("perm", "lut")
    BLOCK = n_waves * 64
    LDS_SLOT = 0
    LDS_SW = 256
    LDS_LUT = 512
    LDS_A0 = 0x0800
    LDS_A1 = 0x1A00
    LDS_FLIP = LDS_A0 ^ LDS_A1
    LDS_SIZE = LDS_A1 + 64 * 72  # 11,264 B

    ACC_BASE = 32
    num_vgpr = 128
    num_agpr = 0
    num_sgpr = 80 if decode == "perm" else 64

    args = [
        ("inter",    8, "global_buffer"),
        ("w2_p",     8, "global_buffer"),
        ("s2_p",     8, "global_buffer"),
        ("tile_exp", 8, "global_buffer"),
        ("tile_off", 8, "global_buffer"),
        ("tile_cnt", 8, "global_buffer"),
        ("order",    8, "global_buffer"),
        ("slot_w",   8, "global_buffer"),
        ("out_ptr",  8, "global_buffer"),
        ("lut_ptr",  8, "global_buffer"),
    ]
    ab = AsmBuilder(name, num_vgpr, num_agpr, num_sgpr, LDS_SIZE, BLOCK, args, wg_id_x=1, wg_id_y=1)
    E = ab.emit

    E("s_load_dwordx4 s[8:11],  s[4:5], 0x00")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x10")
    E("s_load_dwordx4 s[16:19], s[4:5], 0x20")
    E("s_load_dwordx4 s[20:23], s[4:5], 0x30")
    E("s_load_dwordx4 s[24:27], s[4:5], 0x40")
    E("s_waitcnt lgkmcnt(0)")

    m_reg = "s7" if swap_xy else "s6"
    n_reg = "s6" if swap_xy else "s7"
    E(f"s_lshl_b32 s32, {m_reg}, 2")
    E("s_load_dword s28, s[14:15], s32")
    E("s_load_dword s29, s[16:17], s32")
    E("s_load_dword s30, s[18:19], s32")
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s28, 0")
    E("s_cbranch_scc1 .Lexit")

    E("v_mov_b32_e32 v18, v0")
    E("v_and_b32_e32 v19, 63, v18")
    E("v_lshlrev_b32_e32 v26, 3, v19")
    E("v_and_b32_e32 v27, 31, v19")
    E("v_lshrrev_b32_e32 v1, 6, v18")
    E("v_readfirstlane_b32 s33, v1")

    if decode == "perm":
        _emit_perm_const_init(E)
    else:
        E("v_cmp_gt_u32_e32 vcc, 256, v18")
        E("s_and_saveexec_b64 s[34:35], vcc")
        E("v_lshlrev_b32_e32 v1, 2, v18")
        E("global_load_dword v2, v1, s[26:27]")
        E("s_waitcnt vmcnt(0)")
        E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
        E("s_mov_b64 exec, s[34:35]")

    # Preload s_slot[0..63] and s_sw[0..63]
    E("v_cmp_gt_u32_e32 vcc, 64, v18")
    E("s_and_saveexec_b64 s[34:35], vcc")
    E("v_mov_b32_e32 v2, 0")
    E("v_mov_b32_e32 v4, 0")
    E("v_cmp_gt_u32_e32 vcc, s30, v18")
    E("s_and_saveexec_b64 s[36:37], vcc")
    E("v_add_u32_e32 v3, s29, v18")
    E("v_lshlrev_b32_e32 v3, 2, v3")
    E("global_load_dword v2, v3, s[20:21]")
    E("s_waitcnt vmcnt(0)")
    E("v_lshlrev_b32_e32 v3, 2, v2")
    E("global_load_dword v4, v3, s[22:23]")
    E("s_waitcnt vmcnt(0)")
    if use_atomic:
        magic = "0x2aaaaaab" if topk == 6 else "0x55555556"
        E(f"s_mov_b32 s38, {magic}")
        E("v_mul_hi_u32 v2, v2, s38")
    E("s_mov_b64 exec, s[36:37]")
    E("v_lshlrev_b32_e32 v1, 2, v18")
    E(f"ds_write_b32 v1, v2 offset:{LDS_SLOT}")
    E(f"ds_write_b32 v1, v4 offset:{LDS_SW}")
    E("s_mov_b64 exec, s[34:35]")

    E("s_mov_b32 s56, 72")
    E("v_mov_b32_e32 v16, 0")
    E("v_mov_b32_e32 v17, 0")
    E("v_mov_b32_e32 v29, 0")
    E("s_mov_b32 s57, 256")
    E("v_cmp_gt_u32_e64 s[50:51], s57, v18")
    E("v_lshrrev_b32_e32 v1, 2, v18")
    E("v_and_b32_e32 v2, 3, v18")
    E("v_cmp_gt_u32_e64 s[48:49], s30, v1")
    E("s_and_b64 s[48:49], s[48:49], s[50:51]")
    E("s_and_saveexec_b64 s[34:35], s[50:51]")
    E("v_mul_lo_u32 v3, v1, s56")
    E("v_lshl_add_u32 v29, v2, 4, v3")
    E("s_and_saveexec_b64 s[36:37], s[48:49]")
    E("v_add_u32_e32 v3, s29, v1")
    E("v_mov_b32_e32 v4, 576")
    E("v_mad_u64_u32 v[16:17], s[38:39], v3, v4, s[8:9]")
    E("v_lshlrev_b32_e32 v3, 4, v2")
    E("v_add_co_u32_e32 v16, vcc, v16, v3")
    E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")
    E("s_mov_b64 exec, s[36:37]")
    for r in (12, 13, 14, 15):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("s_and_saveexec_b64 s[36:37], s[48:49]")
    E("global_load_dwordx4 v[12:15], v[16:17], off")
    E("s_waitcnt vmcnt(0)")
    E("s_mov_b64 exec, s[36:37]")
    E(f"v_add_u32_e32 v3, {LDS_A0}, v29")
    E("ds_write_b128 v3, v[12:15]")
    E("s_mov_b64 exec, s[34:35]")
    E("v_add_co_u32_e32 v16, vcc, 64, v16")
    E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")

    E("v_lshrrev_b32_e32 v1, 5, v19")
    E("v_mul_lo_u32 v2, v27, s56")
    E("v_lshl_add_u32 v28, v1, 3, v2")

    E(f"s_mul_i32 s34, {n_reg}, {2 * n_waves}")
    E("s_lshl_b32 s35, s33, 1")
    E("s_add_u32 s34, s34, s35")
    E("s_mov_b32 s44, s34")
    E("s_mul_i32 s35, s28, 160")
    E("s_add_u32 s35, s35, s34")
    E("s_mul_i32 s36, s35, 4608")
    E("s_mul_hi_u32 s37, s35, 4608")
    E("s_add_u32 s40, s10, s36")
    E("s_addc_u32 s41, s11, s37")
    E("s_mul_i32 s36, s35, 288")
    E("s_mul_hi_u32 s37, s35, 288")
    E("s_add_u32 s42, s12, s36")
    E("s_addc_u32 s43, s13, s37")

    E("v_mov_b32_e32 v24, 0")
    if decode == "lut":
        E("v_mov_b32_e32 v25, 2")
    for r in range(ACC_BASE, 96):
        E(f"v_mov_b32_e32 v{r}, 0")
    for r in range(112, 128):
        E(f"v_mov_b32_e32 v{r}, 0")

    W_N1 = 4608
    S_N1 = 288

    def emit_load_w(is_n1: bool, slot: int, kb_delta: int = 0) -> None:
        wr = 0 if slot == 0 else 2
        sr = 30 if slot == 0 else 31
        woff = (W_N1 if is_n1 else 0) + kb_delta * 512
        soff = (S_N1 if is_n1 else 0) + kb_delta * 32
        if woff == 0:
            E(f"global_load_dwordx2 v[{wr}:{wr+1}], v26, s[40:41]")
        else:
            E(f"v_add_u32_e32 v22, {woff}, v26")
            E(f"global_load_dwordx2 v[{wr}:{wr+1}], v22, s[40:41]")
        if soff == 0:
            E(f"global_load_ubyte v{sr}, v27, s[42:43]")
        else:
            E(f"v_add_u32_e32 v23, {soff}, v27")
            E(f"global_load_ubyte v{sr}, v23, s[42:43]")

    emit_load_w(False, slot=0, kb_delta=0)
    emit_load_w(True,  slot=1, kb_delta=0)
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    E("s_mov_b32 s45, 8")
    E(f"s_mov_b32 s46, {LDS_A0}")

    ab.label(".Lk_loop")
    E("s_waitcnt vmcnt(2)")
    for r in (12, 13, 14, 15):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("s_and_saveexec_b64 s[34:35], s[48:49]")
    E("global_load_dwordx4 v[12:15], v[16:17], off")
    E("s_mov_b64 exec, s[34:35]")
    E("v_add_co_u32_e32 v16, vcc, 64, v16")
    E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")

    _emit_dual_m_pass_v13(
        E, w_reg=0, sc_reg=30, acc_prev_m1=ACC_BASE + 48, acc_cur_m0=ACC_BASE,
        decode=decode, lds_lut=LDS_LUT,
        prefetch_next_w=lambda: emit_load_w(False, slot=0, kb_delta=1),
    )

    E("s_waitcnt vmcnt(2)")
    _emit_dual_m_pass_v13(
        E, w_reg=2, sc_reg=31, acc_prev_m1=ACC_BASE + 16, acc_cur_m0=ACC_BASE + 32,
        decode=decode, lds_lut=LDS_LUT,
        prefetch_next_w=lambda: emit_load_w(True, slot=1, kb_delta=1),
    )

    E("s_add_u32 s40, s40, 512")
    E("s_addc_u32 s41, s41, 0")
    E("s_add_u32 s42, s42, 32")
    E("s_addc_u32 s43, s43, 0")
    E(f"s_xor_b32 s46, s46, {LDS_FLIP}")
    E("s_and_saveexec_b64 s[34:35], s[50:51]")
    E("v_add_u32_e32 v22, s46, v29")
    E("ds_write_b128 v22, v[12:15]")
    E("s_mov_b64 exec, s[34:35]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")
    E("s_sub_u32 s45, s45, 1")
    E("s_cmp_gt_u32 s45, 0")
    E("s_cbranch_scc1 .Lk_loop")

    # Final iter (kb = 8)
    E("s_waitcnt vmcnt(2)")
    _emit_dual_m_pass_v13(
        E, w_reg=0, sc_reg=30, acc_prev_m1=ACC_BASE + 48, acc_cur_m0=ACC_BASE,
        decode=decode, lds_lut=LDS_LUT, prefetch_next_w=None,
    )
    E("s_waitcnt vmcnt(0)")
    _emit_dual_m_pass_v13(
        E, w_reg=2, sc_reg=31, acc_prev_m1=ACC_BASE + 16, acc_cur_m0=ACC_BASE + 32,
        decode=decode, lds_lut=LDS_LUT, prefetch_next_w=None,
    )
    E("s_nop 15")
    E("s_nop 2")
    for k in (0, 4, 8, 12):
        E(f"v_pk_fma_f32 v[{ACC_BASE+48+k}:{ACC_BASE+48+k+1}], v[24:25], v[{112+k}:{112+k+1}], v[{ACC_BASE+48+k}:{ACC_BASE+48+k+1}] op_sel_hi:[0,1,1]")
        E(f"v_pk_fma_f32 v[{ACC_BASE+48+k+2}:{ACC_BASE+48+k+3}], v[24:25], v[{112+k+2}:{112+k+3}], v[{ACC_BASE+48+k+2}:{ACC_BASE+48+k+3}] op_sel_hi:[0,1,1]")

    # Epilogue: packed v_pk_mul_f32 (32 vs 64) + full-64 fastpath
    E("v_lshrrev_b32_e32 v25, 8, v26")
    E("v_lshlrev_b32_e32 v25, 2, v25")
    E("s_lshl_b32 s50, s44, 5")
    E("v_add_u32_e32 v28, s50, v27")
    if use_atomic:
        E("v_lshlrev_b32_e32 v28, 2, v28")
        row_stride = 5120 * 4
        col1_off = 32 * 4
    else:
        E("v_lshlrev_b32_e32 v28, 1, v28")
        E("s_mov_b32 s49, 0x7fff")
        row_stride = 5120 * 2
        col1_off = 32 * 2
    E(f"v_mov_b32_e32 v2, {row_stride}")
    slc_mod = " slc" if slc_store else ""

    def emit_epi_g2(full64: bool) -> None:
        sfx = "f" if full64 else "p"
        for m in (0, 1):
            for grp in range(4):
                dr0 = m * 32 + grp * 8
                E(f"v_add_u32_e32 v0, {dr0}, v25")
                E("v_lshlrev_b32_e32 v1, 2, v0")
                E(f"ds_read_b128 v[12:15], v1 offset:{LDS_SLOT}")
                E(f"ds_read_b128 v[16:19], v1 offset:{LDS_SW}")
                E("s_waitcnt lgkmcnt(0)")
                r0_b = ACC_BASE + m * 16 + grp * 4
                r1_b = ACC_BASE + 32 + m * 16 + grp * 4
                # Packed FP32 scaling: 4 v_pk_mul_f32 instead of 8 scalar v_mul_f32
                E(f"v_pk_mul_f32 v[6:7],   v[{r0_b}:{r0_b+1}],     v[16:17]")
                E(f"v_pk_mul_f32 v[8:9],   v[{r0_b+2}:{r0_b+3}],   v[18:19]")
                E(f"v_pk_mul_f32 v[10:11], v[{r1_b}:{r1_b+1}],     v[16:17]")
                E(f"v_pk_mul_f32 v[20:21], v[{r1_b+2}:{r1_b+3}],   v[18:19]")
                out0_regs = (6, 7, 8, 9)
                out1_regs = (10, 11, 20, 21)
                for sub in range(4):
                    c = grp * 4 + sub
                    if not full64:
                        E(f"v_add_u32_e32 v1, {sub}, v0")
                        E("v_cmp_gt_u32_e32 vcc, s30, v1")
                        E("s_and_saveexec_b64 s[52:53], vcc")
                        E(f"s_cbranch_execz .Lskip_{sfx}_m{m}_c{c}")
                    E(f"v_mad_u64_u32 v[4:5], s[54:55], v{12+sub}, v2, s[24:25]")
                    E("v_add_co_u32_e32 v4, vcc, v4, v28")
                    E("v_addc_co_u32_e32 v5, vcc, 0, v5, vcc")
                    o0 = out0_regs[sub]
                    o1 = out1_regs[sub]
                    if use_atomic:
                        E(f"global_atomic_add_f32 v[4:5], v{o0}, off")
                        E(f"global_atomic_add_f32 v[4:5], v{o1}, off offset:{col1_off}")
                    else:
                        E(f"v_bfe_u32 v22, v{o0}, 16, 1")
                        E("v_add_u32_e32 v22, s49, v22")
                        E(f"v_add_u32_e32 v{o0}, v{o0}, v22")
                        E(f"v_lshrrev_b32_e32 v{o0}, 16, v{o0}")
                        E(f"global_store_short v[4:5], v{o0}, off{slc_mod}")
                        E(f"v_bfe_u32 v22, v{o1}, 16, 1")
                        E("v_add_u32_e32 v22, s49, v22")
                        E(f"v_add_u32_e32 v{o1}, v{o1}, v22")
                        E(f"v_lshrrev_b32_e32 v{o1}, 16, v{o1}")
                        E(f"global_store_short v[4:5], v{o1}, off offset:{col1_off}{slc_mod}")
                    if not full64:
                        ab.label(f".Lskip_{sfx}_m{m}_c{c}")
                        E("s_mov_b64 exec, s[52:53]")

    E("s_cmp_eq_u32 s30, 64")
    E("s_cbranch_scc1 .Lepi_full")
    emit_epi_g2(full64=False)
    E("s_branch .Lexit")
    ab.label(".Lepi_full")
    emit_epi_g2(full64=True)

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()
