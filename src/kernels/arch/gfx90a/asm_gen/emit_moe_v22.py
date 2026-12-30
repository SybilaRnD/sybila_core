#!/usr/bin/env python3
"""Wave 22 (Phase 4) Production AMDGCN MXFP4 MoE v22b Emitters (`dec_g1` & `dec_g2`, 0 Extra VRAM, 100% 0-ULP!).

Features (all 100% IEEE-754 RNE 0-ULP bit-exact on MI250 gfx90a, <=56 VGPR + 8 AGPR, 0 spills):
  1. Single-batch SMEM header fetch (exp_id, grp_off, grp_cnt loaded together -> deletes 1 SMEM RTT).
  2. Race-free HBM-overlapped LUT init:
     - Issues 1-op vectorized LUT load (dword / dwordx2 / dwordx4) BEFORE 64-bit w/s address math
     - Waits `s_waitcnt vmcnt(0)` (100% race-free, no mixed out-of-order vmcnt!)
     - Writes LUT to LDS, then IMMEDIATELY fires w[0]+w[1] cold HBM loads BEFORE `lgkmcnt(0)` + `s_barrier`.
  3. Workload-optimal decoupled scale cache hint (`use_slc_w=True`):
     - `dec_g1` & `dec_g2_at`: `use_slc_s=False` (2x cache-line reuse on 32B/KB scales -> `-1..3 us/L`).
     - `dec_g2_det`: `use_slc_s=True` + plain `global_store_dword` (prevents 2.5 MB scales from evicting
       1.23 MB dirty `ar.moe_cache3` slots out of L2 -> `-96..-158 us/40L` vs `slc_s=0`!).
  4. Dedicated zero-stall hazard-free `cnt=2..4` fast path (`s_load_dwordx16` + `a[0:3]/a[4:7]` ping-pong).
  5. Zero-barrier `w1` `dec_g2` (`Grid=(80, TL), Block=64`, 1x `global_load_dwordx4` + 1x `ds_write_b128` LUT,
     ZERO `s_barrier`!) + `w2` fallback, in BOTH atomic (`out_f32 [T, 5120]`) and deterministic fixed-slot
     (`ar.moe_cache3 [T, topk, 5120]` FP32, `orig_slot * 5120 + h` matching `v23` `in_mode=2/3` ABI!).
"""
from __future__ import annotations
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from build_mono_hsacos import AsmBuilder
from emit_moe_v21 import _emit_lut_addrs, _emit_lut_ds_reads, _emit_smem_fill_x_half


def _emit_wload_x2(E, wlo: int, whi: int, sb: int, w_off: int, s_off: int, slc_w: str, slc_s: str) -> None:
    E(f"global_load_dwordx2 v[{wlo}:{wlo+1}], v[52:53], off offset:{w_off}{slc_w}")
    E(f"global_load_dwordx2 v[{whi}:{whi+1}], v[52:53], off offset:{w_off + 256}{slc_w}")
    E(f"global_load_ubyte v{sb}, v[54:55], off offset:{s_off}{slc_s}")


def _emit_c1_step_v22(
    E, wlo_r: int, whi_r: int, sb_r: int, x_sbase: int,
    wlo_n: int, whi_n: int, sb_n: int, x_nsbase: int,
    w_off_n: int, s_off_n: int, x_off_n: int,
    do_wpref: bool, do_xpref: bool, rem_vm: int,
    acc_cur: str, acc_prev_a: str, do_accum_prev: bool,
    lds_lut: int, slc_w: str, slc_s: str,
) -> None:
    if do_wpref:
        _emit_wload_x2(E, wlo_n, whi_n, sb_n, w_off_n, s_off_n, slc_w, slc_s)
    E(f"s_waitcnt vmcnt({rem_vm})")

    E(f"v_lshlrev_b32_e32 v46, 23, v{sb_r}")
    _emit_lut_addrs(E, f"v{wlo_r}", 14, 15, 16, 17, "s55")
    _emit_lut_addrs(E, f"v{whi_r}", 30, 31, 32, 33, "s55")
    E("s_waitcnt lgkmcnt(0)")

    _emit_lut_ds_reads(E, 8, 10, 14, 15, 16, 17, lds_lut)
    _emit_lut_ds_reads(E, 26, 28, 30, 31, 32, 33, lds_lut)
    if do_accum_prev:
        E(f"v_accvgpr_read_b32 v14, {acc_prev_a}")
        E("v_fma_f32 v20, v14, v22, v20")
    _emit_lut_addrs(E, f"v{wlo_r + 1}", 14, 15, 16, 17, "s55")

    E("s_waitcnt lgkmcnt(4)")
    E(f"v_mov_b32_e32 v12, s{x_sbase + 0}"); E(f"v_mov_b32_e32 v13, s{x_sbase + 1}")
    E(f"v_mov_b32_e32 v24, s{x_sbase + 4}"); E(f"v_mov_b32_e32 v25, s{x_sbase + 5}")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[12:13], v[8:9], 0")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[24:25], v[10:11], {acc_cur}")

    _emit_lut_ds_reads(E, 34, 36, 14, 15, 16, 17, lds_lut)
    _emit_lut_addrs(E, f"v{whi_r + 1}", 30, 31, 32, 33, "s55")

    E("s_waitcnt lgkmcnt(4)")
    E(f"v_mov_b32_e32 v12, s{x_sbase + 2}"); E(f"v_mov_b32_e32 v13, s{x_sbase + 3}")
    E(f"v_mov_b32_e32 v24, s{x_sbase + 6}"); E(f"v_mov_b32_e32 v25, s{x_sbase + 7}")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[12:13], v[26:27], {acc_cur}")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[24:25], v[28:29], {acc_cur}")

    _emit_lut_ds_reads(E, 8, 10, 30, 31, 32, 33, lds_lut)

    E("s_waitcnt lgkmcnt(4)")
    E(f"v_mov_b32_e32 v12, s{x_sbase + 8}");  E(f"v_mov_b32_e32 v13, s{x_sbase + 9}")
    E(f"v_mov_b32_e32 v24, s{x_sbase + 12}"); E(f"v_mov_b32_e32 v25, s{x_sbase + 13}")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[12:13], v[34:35], {acc_cur}")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[24:25], v[36:37], {acc_cur}")

    E("s_waitcnt lgkmcnt(0)")
    if do_xpref:
        E(f"s_load_dwordx16 s[{x_nsbase}:{x_nsbase+15}], s[56:57], {x_off_n}")
    E(f"v_mov_b32_e32 v12, s{x_sbase + 10}"); E(f"v_mov_b32_e32 v13, s{x_sbase + 11}")
    E(f"v_mov_b32_e32 v24, s{x_sbase + 14}"); E(f"v_mov_b32_e32 v25, s{x_sbase + 15}")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[12:13], v[8:9], {acc_cur}")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[24:25], v[10:11], {acc_cur}")
    E("v_mov_b32_e32 v22, v46")


def _emit_c24_step_v22(
    ab: AsmBuilder,
    wlo_c: int, whi_c: int, sb_c: int,
    wlo_n: int, whi_n: int, sb_n: int,
    w_off_n: int, s_off_n: int, x_off_base: int,
    do_wpref: bool, rem_vm: int,
    acc_cur: str, acc_prev_base: int, do_accum_prev: bool,
    lds_lut: int, slc_w: str, slc_s: str, tag: str,
) -> None:
    E = ab.emit
    if do_wpref:
        _emit_wload_x2(E, wlo_n, whi_n, sb_n, w_off_n, s_off_n, slc_w, slc_s)

    E(f"s_load_dwordx16 s[80:95], s[60:61], {x_off_base}")
    E("s_waitcnt lgkmcnt(0)")
    for j in range(8):
        E(f"v_writelane_b32 v{28+j}, s{80+j}, 0")
    for j in range(8):
        E(f"v_writelane_b32 v{12+j}, s{88+j}, 0")

    E(f"s_load_dwordx16 s[80:95], s[62:63], {x_off_base}")
    if do_accum_prev:
        for i in range(4):
            E(f"v_accvgpr_read_b32 v36, a{acc_prev_base + i}")
            E(f"v_fma_f32 v{20 + i}, v36, v24, v{20 + i}")
    E("s_waitcnt lgkmcnt(0)")
    for j in range(8):
        E(f"v_writelane_b32 v{28+j}, s{80+j}, 1")
    for j in range(8):
        E(f"v_writelane_b32 v{12+j}, s{88+j}, 1")

    E("s_cmp_gt_u32 s38, 2")
    E(f"s_cbranch_scc0 .Lc24_{tag}_xok")
    E(f"s_load_dwordx16 s[80:95], s[64:65], {x_off_base}")
    E("s_waitcnt lgkmcnt(0)")
    for j in range(8):
        E(f"v_writelane_b32 v{28+j}, s{80+j}, 2")
    for j in range(8):
        E(f"v_writelane_b32 v{12+j}, s{88+j}, 2")

    E("s_cmp_gt_u32 s38, 3")
    E(f"s_cbranch_scc0 .Lc24_{tag}_xok")
    E(f"s_load_dwordx16 s[80:95], s[66:67], {x_off_base}")
    E("s_waitcnt lgkmcnt(0)")
    for j in range(8):
        E(f"v_writelane_b32 v{28+j}, s{80+j}, 3")
    for j in range(8):
        E(f"v_writelane_b32 v{12+j}, s{88+j}, 3")

    ab.label(f".Lc24_{tag}_xok")
    E(f"s_waitcnt vmcnt({rem_vm})")
    E(f"v_lshlrev_b32_e32 v46, 23, v{sb_c}")

    _emit_lut_addrs(E, f"v{wlo_c}", 36, 37, 42, 43, "s55")
    _emit_lut_ds_reads(E, 8, 10, 36, 37, 42, 43, lds_lut)
    _emit_lut_addrs(E, f"v{whi_c}", 36, 37, 42, 43, "s55")
    E(f"ds_read_b32 v36, v36 offset:{lds_lut}")
    E(f"ds_read_b32 v37, v37 offset:{lds_lut}")
    E(f"ds_read_b32 v42, v42 offset:{lds_lut}")
    E(f"ds_read_b32 v43, v43 offset:{lds_lut}")
    E("s_waitcnt lgkmcnt(4)")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[28:29], v[8:9], 0 cbsz:4")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[32:33], v[10:11], {acc_cur} cbsz:4")

    _emit_lut_addrs(E, f"v{wlo_c + 1}", 25, 26, 27, 48, "s55")
    E("s_waitcnt lgkmcnt(0)")
    _emit_lut_ds_reads(E, 8, 10, 25, 26, 27, 48, lds_lut)
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[30:31], v[36:37], {acc_cur} cbsz:4")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[34:35], v[42:43], {acc_cur} cbsz:4")

    _emit_lut_addrs(E, f"v{whi_c + 1}", 36, 37, 42, 43, "s55")
    E(f"ds_read_b32 v36, v36 offset:{lds_lut}")
    E(f"ds_read_b32 v37, v37 offset:{lds_lut}")
    E(f"ds_read_b32 v42, v42 offset:{lds_lut}")
    E(f"ds_read_b32 v43, v43 offset:{lds_lut}")
    E("s_waitcnt lgkmcnt(4)")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[12:13], v[8:9], {acc_cur} cbsz:4")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[16:17], v[10:11], {acc_cur} cbsz:4")

    E("s_waitcnt lgkmcnt(0)")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[14:15], v[36:37], {acc_cur} cbsz:4")
    E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[18:19], v[42:43], {acc_cur} cbsz:4")
    E("v_mov_b32_e32 v24, v46")


def _emit_gt58_step_v22(
    ab: AsmBuilder,
    wlo_c: int, whi_c: int, sb_c: int,
    wlo_n: int, whi_n: int, sb_n: int,
    w_off_n: int, s_off_n: int, x_off_base: int,
    do_wpref: bool, rem_vm: int,
    lds_lut: int, slc_w: str, slc_s: str, tag: str,
) -> None:
    E = ab.emit
    if do_wpref:
        _emit_wload_x2(E, wlo_n, whi_n, sb_n, w_off_n, s_off_n, slc_w, slc_s)

    _emit_smem_fill_x_half(ab, x_off_base, f"{tag}_h0")
    E(f"s_waitcnt vmcnt({rem_vm})")
    E(f"v_lshlrev_b32_e32 v46, 23, v{sb_c}")

    _emit_lut_addrs(E, f"v{wlo_c}", 36, 37, 42, 43, "s55")
    _emit_lut_ds_reads(E, 8, 10, 36, 37, 42, 43, lds_lut)
    _emit_lut_addrs(E, f"v{whi_c}", 36, 37, 42, 43, "s55")
    E(f"ds_read_b32 v36, v36 offset:{lds_lut}")
    E(f"ds_read_b32 v37, v37 offset:{lds_lut}")
    E(f"ds_read_b32 v42, v42 offset:{lds_lut}")
    E(f"ds_read_b32 v43, v43 offset:{lds_lut}")
    E("s_waitcnt lgkmcnt(4)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], 0 cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4")
    E("s_cmp_gt_u32 s38, 4")
    E(f"s_cbranch_scc0 .Lgt_{tag}_p0_lo")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0 cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4")
    ab.label(f".Lgt_{tag}_p0_lo")

    E("s_waitcnt lgkmcnt(0)")
    E(f"s_load_dwordx8 s[80:87], s[60:61], {x_off_base + 32}")
    E(f"s_load_dwordx8 s[88:95], s[62:63], {x_off_base + 32}")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4")
    E("s_cmp_gt_u32 s38, 4")
    E(f"s_cbranch_scc0 .Lgt_{tag}_p1_lo")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4")
    ab.label(f".Lgt_{tag}_p1_lo")

    _emit_smem_fill_x_half(ab, x_off_base + 32, f"{tag}_h1", t01_preloaded=True)

    _emit_lut_addrs(E, f"v{wlo_c + 1}", 36, 37, 42, 43, "s55")
    _emit_lut_ds_reads(E, 8, 10, 36, 37, 42, 43, lds_lut)
    _emit_lut_addrs(E, f"v{whi_c + 1}", 36, 37, 42, 43, "s55")
    E(f"ds_read_b32 v36, v36 offset:{lds_lut}")
    E(f"ds_read_b32 v37, v37 offset:{lds_lut}")
    E(f"ds_read_b32 v42, v42 offset:{lds_lut}")
    E(f"ds_read_b32 v43, v43 offset:{lds_lut}")
    E("s_waitcnt lgkmcnt(4)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], a[0:3] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4")
    E("s_cmp_gt_u32 s38, 4")
    E(f"s_cbranch_scc0 .Lgt_{tag}_p2_lo")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4")
    ab.label(f".Lgt_{tag}_p2_lo")

    E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4")
    E("s_cmp_gt_u32 s38, 4")
    E(f"s_cbranch_scc0 .Lgt_{tag}_p3_lo")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4")
    E("s_nop 5")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v36, a{i}")
        E(f"v_fma_f32 v{20+i}, v36, v46, v{20+i}")
        E(f"v_accvgpr_read_b32 v37, a{4+i}")
        E(f"v_fma_f32 v{24+i}, v37, v46, v{24+i}")
    E(f"s_branch .Lgt_{tag}_done")

    ab.label(f".Lgt_{tag}_p3_lo")
    E("s_nop 5")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v36, a{i}")
        E(f"v_fma_f32 v{20+i}, v36, v46, v{20+i}")
    ab.label(f".Lgt_{tag}_done")


def emit_dec_g1_v22_asm(
    name: str,
    topk: int = 6,
    use_slc_w: bool = True,
    use_slc_s: bool = False,
    fast_c24: bool = True,
    k_dim: int = 5120,
    i_dim: int = 288,
) -> str:
    waves = 8
    slc_w = " slc" if use_slc_w else ""
    slc_s = " slc" if use_slc_s else ""
    kb_total = k_dim // 32
    i_groups = i_dim // 32
    n_groups32 = 2 * i_groups
    iters_per_wave = kb_total // waves

    LDS_RED = 0
    LDS_LUT = waves * 256
    LDS_SIZE = LDS_LUT + 1024

    args = [
        ("x", 8, "global_buffer"), ("w_u", 8, "global_buffer"), ("s_u", 8, "global_buffer"),
        ("exp_ids", 8, "global_buffer"), ("grp_offs", 8, "global_buffer"), ("grp_cnts", 8, "global_buffer"),
        ("order", 8, "global_buffer"), ("out_ptr", 8, "global_buffer"), ("lut_ptr", 8, "global_buffer"),
        ("TL", 4, "by_value"), ("limit", 4, "by_value"),
    ]
    ab = AsmBuilder(name, 56, 8, 96, LDS_SIZE, waves * 64, args, wg_id_x=1, wg_id_y=1, kernarg_preload_dwords=10)
    E = ab.emit

    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")
    E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")
    E(f"s_mov_b32 s33, s{ab.wg_y_sgpr}")
    E("s_load_dwordx2 s[18:19], s[4:5], 0x28")
    E("s_load_dwordx4 s[20:23], s[4:5], 0x30")
    E("s_load_dwordx4 s[24:27], s[4:5], 0x40")
    E("s_mov_b64 s[16:17], s[14:15]")
    E("s_mov_b64 s[14:15], s[12:13]")
    E("s_mov_b64 s[12:13], s[10:11]")
    E("s_mov_b64 s[10:11], s[8:9]")
    E("s_mov_b64 s[8:9],   s[6:7]")

    E("s_lshl_b32 s35, s33, 2")
    E("s_waitcnt lgkmcnt(0)")
    E("s_load_dword s36, s[14:15], s35")
    E("s_load_dword s37, s[16:17], s35")
    E("s_load_dword s38, s[18:19], s35")
    E("v_and_b32_e32 v49, 63, v0")
    E("v_lshrrev_b32_e32 v51, 6, v0")
    E("v_readfirstlane_b32 s39, v51")
    E("v_lshrrev_b32_e32 v50, 5, v49")
    E("v_and_b32_e32 v48, 31, v49")
    E("v_lshlrev_b32_e32 v47, 3, v48")
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s36, 0")
    E("s_cbranch_scc1 .Lexit")
    E("s_cmp_le_i32 s38, 0")
    E("s_cbranch_scc1 .Lexit")

    E("v_cmp_gt_u32_e32 vcc, 256, v0")
    E("s_and_saveexec_b64 s[44:45], vcc")
    E("v_lshlrev_b32_e32 v9, 2, v0")
    E("global_load_dword v8, v9, s[24:25]")
    E("s_mov_b64 exec, s[44:45]")

    E("s_lshl_b32 s42, s37, 2")
    E("s_load_dword s43, s[20:21], s42")
    E(f"s_mul_i32 s41, s39, {iters_per_wave}")
    E(f"s_mul_i32 s42, s36, {n_groups32}")
    E("s_add_u32 s42, s42, s32")
    E(f"s_mul_i32 s42, s42, {kb_total}")
    E("s_add_u32 s42, s42, s41")
    E(f"v_mov_b32_e32 v2, {i_groups * kb_total}")
    E("v_mad_u32_u24 v1, v50, v2, s42")
    E("v_mov_b32_e32 v2, 512")
    E("v_mad_u64_u32 v[52:53], s[44:45], v1, v2, s[10:11]")
    E("v_add_co_u32_e32 v52, vcc, v52, v47")
    E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
    E("v_mov_b32_e32 v2, 32")
    E("v_mad_u64_u32 v[54:55], s[44:45], v1, v2, s[12:13]")
    E("v_add_co_u32_e32 v54, vcc, v54, v48")
    E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")

    E("s_waitcnt vmcnt(0)")
    E("v_cmp_gt_u32_e32 vcc, 256, v0")
    E("s_and_saveexec_b64 s[44:45], vcc")
    E(f"ds_write_b32 v9, v8 offset:{LDS_LUT}")
    E("s_mov_b64 exec, s[44:45]")
    _emit_wload_x2(E, 0, 2, 44, 0, 0, slc_w, slc_s)
    _emit_wload_x2(E, 4, 6, 45, 512, 32, slc_w, slc_s)
    E("s_mov_b32 s55, 0x000003FC")
    for r in range(20, 24):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    magic = "0x2aaaaaab" if topk == 6 else "0x55555556"
    E("s_cmp_eq_u32 s38, 1")
    E("s_cbranch_scc0 .Lcnt_gt1")

    E(f"s_mov_b32 s44, {magic}")
    E("s_mul_hi_u32 s43, s43, s44")
    E(f"s_mul_i32 s44, s43, {k_dim * 2}")
    E("s_lshl_b32 s45, s41, 6")
    E("s_add_u32 s44, s44, s45")
    E("s_add_u32 s56, s8, s44")
    E("s_addc_u32 s57, s9, 0")
    E("s_load_dwordx16 s[64:79], s[56:57], 0x00")
    E("v_accvgpr_write_b32 a4, v20")
    E("v_mov_b32_e32 v22, 0")

    w_bufs = [(0, 2, 44), (4, 6, 45), (38, 40, 21)]
    E("s_mov_b32 s58, 3")
    ab.label(".Lc1_loop")
    for j in range(6):
        wlo_r, whi_r, sb_r = w_bufs[j % 3]
        wlo_n, whi_n, sb_n = w_bufs[(j + 2) % 3]
        even = (j % 2 == 0)
        xs, xs_n = (64, 80) if even else (80, 64)
        acc_cur, acc_prev_a = ("a[0:3]", "a4") if even else ("a[4:7]", "a0")
        _emit_c1_step_v22(
            E, wlo_r, whi_r, sb_r, xs, wlo_n, whi_n, sb_n, xs_n,
            (j + 2) * 512, (j + 2) * 32, (j + 1) * 64,
            True, True, 6, acc_cur, acc_prev_a, True, LDS_LUT, slc_w, slc_s,
        )
    E("v_add_co_u32_e32 v52, vcc, 3072, v52"); E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
    E("v_add_co_u32_e32 v54, vcc, 192, v54");  E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
    E("s_add_u32 s56, s56, 384");              E("s_addc_u32 s57, s57, 0")
    E("s_sub_u32 s58, s58, 1")
    E("s_cmp_gt_u32 s58, 0")
    E("s_cbranch_scc1 .Lc1_loop")

    for t in range(2):
        wlo_r, whi_r, sb_r = w_bufs[t % 3]
        wlo_n, whi_n, sb_n = w_bufs[(t + 2) % 3]
        even = (t % 2 == 0)
        xs, xs_n = (64, 80) if even else (80, 64)
        acc_cur, acc_prev_a = ("a[0:3]", "a4") if even else ("a[4:7]", "a0")
        do_wpref = (t + 2 < 2)
        do_xpref = (t + 1 < 2)
        rem_vm = 3 * min(2, 1 - t)
        _emit_c1_step_v22(
            E, wlo_r, whi_r, sb_r, xs, wlo_n, whi_n, sb_n, xs_n,
            (t + 2) * 512, (t + 2) * 32, (t + 1) * 64,
            do_wpref, do_xpref, rem_vm, acc_cur, acc_prev_a, True, LDS_LUT, slc_w, slc_s,
        )

    E("s_nop 5")
    E("v_accvgpr_read_b32 v14, a4")
    E("v_fma_f32 v20, v14, v22, v20")

    E("v_lshlrev_b32_e32 v1, 8, v51")
    E("v_lshl_add_u32 v1, v49, 2, v1")
    E(f"ds_write_b32 v1, v20 offset:{LDS_RED}")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")
    E("s_cmp_eq_u32 s39, 0")
    E("s_cbranch_scc0 .Lexit")

    E("v_lshlrev_b32_e32 v1, 2, v49")
    E(f"ds_read_b32 v20, v1 offset:{LDS_RED}")
    for w0 in range(1, waves, 4):
        w_end = min(waves, w0 + 4)
        for wi, w in enumerate(range(w0, w_end)):
            E(f"ds_read_b32 v{12 + wi}, v1 offset:{LDS_RED + w * 256}")
        E("s_waitcnt lgkmcnt(0)")
        for wi in range(w_end - w0):
            E(f"v_add_f32_e32 v20, v20, v{12 + wi}")

    E("v_xor_b32_e32 v2, 32, v49")
    E("v_lshlrev_b32_e32 v2, 2, v2")
    E("ds_bpermute_b32 v21, v2, v20")
    E("s_waitcnt lgkmcnt(0)")
    E("v_cmp_eq_u32_e32 vcc, 0, v50")
    E("s_and_saveexec_b64 s[44:45], vcc")
    E("s_xor_b32 s46, s27, 0x80000000")
    E("s_mov_b32 s47, 0xbfb8aa3b")
    E("s_mov_b32 s48, 0x7fff")
    E("v_min_f32_e32 v20, s27, v20")
    E("v_min_f32_e32 v21, s27, v21")
    E("v_max_f32_e32 v21, s46, v21")
    E("v_mul_f32_e32 v22, s47, v20")
    E("v_exp_f32_e32 v22, v22")
    E("v_add_f32_e32 v22, 1.0, v22")
    E("v_rcp_f32_e32 v22, v22")
    E("v_mul_f32_e32 v20, v20, v22")
    E("v_mul_f32_e32 v20, v20, v21")
    E("v_bfe_u32 v22, v20, 16, 1")
    E("v_add_u32_e32 v22, s48, v22")
    E("v_add_u32_e32 v20, v20, v22")
    E("v_lshrrev_b32_e32 v20, 16, v20")
    E(f"s_mul_i32 s49, s37, {i_dim}")
    E("s_lshl_b32 s50, s32, 5")
    E("s_add_u32 s49, s49, s50")
    E("s_lshl_b32 s49, s49, 1")
    E("s_add_u32 s50, s22, s49")
    E("s_addc_u32 s51, s23, 0")
    E("v_lshlrev_b32_e32 v2, 1, v48")
    E("global_store_short v2, v20, s[50:51]")
    E("s_mov_b64 exec, s[44:45]")
    E("s_branch .Lexit")

    ab.label(".Lcnt_gt1")
    for r in [24, 25, 26, 27] + list(range(12, 20)) + list(range(28, 36)):
        E(f"v_mov_b32_e32 v{r}, 0")

    E("s_lshl_b32 s45, s41, 6")
    E(f"s_mov_b32 s46, {magic}")
    E("s_mul_hi_u32 s43, s43, s46")
    E(f"s_mul_i32 s44, s43, {k_dim * 2}")
    E("s_add_u32 s44, s44, s45")
    E("s_add_u32 s60, s8, s44")
    E("s_addc_u32 s61, s9, 0")
    for ti in range(1, 8):
        if ti == 2:
            E("s_mov_b64 s[66:67], s[60:61]")
            E("s_mov_b64 s[70:71], s[60:61]")
            E("s_mov_b64 s[74:75], s[60:61]")
        if ti >= 2:
            E(f"s_cmp_gt_u32 s38, {ti}")
            E("s_cbranch_scc0 .Lg1_ptrs_done")
        E(f"s_add_u32 s42, s37, {ti}")
        E("s_lshl_b32 s42, s42, 2")
        E("s_load_dword s43, s[20:21], s42")
        E("s_waitcnt lgkmcnt(0)")
        E("s_mul_hi_u32 s43, s43, s46")
        E(f"s_mul_i32 s44, s43, {k_dim * 2}")
        E("s_add_u32 s44, s44, s45")
        E(f"s_add_u32 s{60 + ti*2}, s8, s44")
        E(f"s_addc_u32 s{61 + ti*2}, s9, 0")
    ab.label(".Lg1_ptrs_done")

    w_bufs_gt = [(0, 2, 44), (4, 6, 45), (38, 40, 47)]
    if fast_c24:
        E("s_cmp_gt_u32 s38, 4")
        E("s_cbranch_scc1 .Lcnt_58")
        for ai in range(4, 8):
            E(f"v_accvgpr_write_b32 a{ai}, v20")
        E("v_mov_b32_e32 v24, 0")
        E("s_mov_b32 s58, 3")
        ab.label(".Lc24_loop")
        for j in range(6):
            wlo_c, whi_c, sb_c = w_bufs_gt[j % 3]
            wlo_n, whi_n, sb_n = w_bufs_gt[(j + 2) % 3]
            even = (j % 2 == 0)
            acc_cur, acc_prev_base = ("a[0:3]", 4) if even else ("a[4:7]", 0)
            _emit_c24_step_v22(
                ab, wlo_c, whi_c, sb_c, wlo_n, whi_n, sb_n,
                (j + 2) * 512, (j + 2) * 32, j * 64,
                True, 6, acc_cur, acc_prev_base, True,
                LDS_LUT, slc_w, slc_s, f"lp{j}",
            )
        E("v_add_co_u32_e32 v52, vcc, 3072, v52"); E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
        E("v_add_co_u32_e32 v54, vcc, 192, v54");  E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
        for ti in range(4):
            E(f"s_add_u32 s{60+ti*2}, s{60+ti*2}, 384"); E(f"s_addc_u32 s{61+ti*2}, s{61+ti*2}, 0")
        E("s_sub_u32 s58, s58, 1")
        E("s_cmp_gt_u32 s58, 0")
        E("s_cbranch_scc1 .Lc24_loop")

        for t in range(2):
            wlo_c, whi_c, sb_c = w_bufs_gt[t % 3]
            wlo_n, whi_n, sb_n = w_bufs_gt[(t + 2) % 3]
            even = (t % 2 == 0)
            acc_cur, acc_prev_base = ("a[0:3]", 4) if even else ("a[4:7]", 0)
            rem_vm = 3 * min(2, 1 - t)
            _emit_c24_step_v22(
                ab, wlo_c, whi_c, sb_c, wlo_n, whi_n, sb_n,
                (t + 2) * 512, (t + 2) * 32, t * 64,
                False, rem_vm, acc_cur, acc_prev_base, True,
                LDS_LUT, slc_w, slc_s, f"tl{t}",
            )
        E("s_nop 5")
        for i in range(4):
            E(f"v_accvgpr_read_b32 v36, a{4 + i}")
            E(f"v_fma_f32 v{20 + i}, v36, v24, v{20 + i}")
        E("s_branch .Lg_epilogue")
        ab.label(".Lcnt_58")

    E("s_mov_b32 s58, 6")
    ab.label(".Lg_loop")
    for j in range(3):
        wlo_c, whi_c, sb_c = w_bufs_gt[j % 3]
        wlo_n, whi_n, sb_n = w_bufs_gt[(j + 2) % 3]
        _emit_gt58_step_v22(
            ab, wlo_c, whi_c, sb_c, wlo_n, whi_n, sb_n,
            (j + 2) * 512, (j + 2) * 32, j * 64,
            True, 6, LDS_LUT, slc_w, slc_s, f"lp{j}",
        )
    E("v_add_co_u32_e32 v52, vcc, 1536, v52"); E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
    E("v_add_co_u32_e32 v54, vcc, 96, v54");   E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
    for ti in range(4):
        E(f"s_add_u32 s{60+ti*2}, s{60+ti*2}, 192"); E(f"s_addc_u32 s{61+ti*2}, s{61+ti*2}, 0")
    E("s_cmp_gt_u32 s38, 4")
    E("s_cbranch_scc0 .Lg_adv_lo")
    for ti in range(4, 8):
        E(f"s_add_u32 s{60+ti*2}, s{60+ti*2}, 192"); E(f"s_addc_u32 s{61+ti*2}, s{61+ti*2}, 0")
    ab.label(".Lg_adv_lo")
    E("s_sub_u32 s58, s58, 1")
    E("s_cmp_gt_u32 s58, 0")
    E("s_cbranch_scc1 .Lg_loop")

    for t in range(2):
        wlo_c, whi_c, sb_c = w_bufs_gt[t % 3]
        wlo_n, whi_n, sb_n = w_bufs_gt[(t + 2) % 3]
        rem_vm = 3 * min(2, 1 - t)
        _emit_gt58_step_v22(
            ab, wlo_c, whi_c, sb_c, wlo_n, whi_n, sb_n,
            (t + 2) * 512, (t + 2) * 32, t * 64,
            False, rem_vm, LDS_LUT, slc_w, slc_s, f"tl{t}",
        )

    ab.label(".Lg_epilogue")
    E("v_lshrrev_b32_e32 v50, 5, v49")
    E("v_and_b32_e32 v48, 31, v49")
    E("v_lshlrev_b32_e32 v28, 8, v51")
    E("v_lshl_add_u32 v28, v49, 2, v28")
    E("v_lshlrev_b32_e32 v29, 2, v49")
    E("s_xor_b32 s46, s27, 0x80000000")
    E("s_mov_b32 s47, 0xbfb8aa3b")
    E("s_mov_b32 s48, 0x7fff")
    E("v_xor_b32_e32 v30, 32, v49")
    E("v_lshlrev_b32_e32 v30, 2, v30")
    for i in range(8):
        E(f"s_cmp_le_u32 s38, {i}")
        E("s_cbranch_scc1 .Lexit")
        E(f"ds_write_b32 v28, v{20 + i} offset:{LDS_RED}")
        E("s_waitcnt lgkmcnt(0)")
        E("s_barrier")
        E("s_cmp_eq_u32 s39, 0")
        E(f"s_cbranch_scc0 .Lg_next_{i}")
        E(f"ds_read_b32 v32, v29 offset:{LDS_RED}")
        for w0 in range(1, waves, 4):
            w_end = min(waves, w0 + 4)
            for wi, w in enumerate(range(w0, w_end)):
                E(f"ds_read_b32 v{12 + wi}, v29 offset:{LDS_RED + w * 256}")
            E("s_waitcnt lgkmcnt(0)")
            for wi in range(w_end - w0):
                E(f"v_add_f32_e32 v32, v32, v{12 + wi}")
        if i == 0:
            E("s_mov_b32 s59, s37")
        else:
            E(f"s_add_u32 s59, s37, {i}")
        E("ds_bpermute_b32 v33, v30, v32")
        E("s_waitcnt lgkmcnt(0)")
        E("v_cmp_eq_u32_e32 vcc, 0, v50")
        E("s_and_saveexec_b64 s[44:45], vcc")
        E("v_min_f32_e32 v32, s27, v32")
        E("v_min_f32_e32 v33, s27, v33")
        E("v_max_f32_e32 v33, s46, v33")
        E("v_mul_f32_e32 v34, s47, v32")
        E("v_exp_f32_e32 v34, v34")
        E("v_add_f32_e32 v34, 1.0, v34")
        E("v_rcp_f32_e32 v34, v34")
        E("v_mul_f32_e32 v32, v32, v34")
        E("v_mul_f32_e32 v32, v32, v33")
        E("v_bfe_u32 v34, v32, 16, 1")
        E("v_add_u32_e32 v34, s48, v34")
        E("v_add_u32_e32 v32, v32, v34")
        E("v_lshrrev_b32_e32 v32, 16, v32")
        E(f"s_mul_i32 s49, s59, {i_dim}")
        E("s_lshl_b32 s50, s32, 5")
        E("s_add_u32 s49, s49, s50")
        E("s_lshl_b32 s49, s49, 1")
        E("s_add_u32 s50, s22, s49")
        E("s_addc_u32 s51, s23, 0")
        E("v_lshlrev_b32_e32 v2, 1, v48")
        E("global_store_short v2, v32, s[50:51]")
        E("s_mov_b64 exec, s[44:45]")
        ab.label(f".Lg_next_{i}")
        if i < 7:
            E("s_barrier")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


def emit_dec_g2_v22_asm(
    name: str,
    waves: int = 1,
    topk: int = 6,
    use_slc_w: bool = True,
    use_slc_s: bool = False,
    fast_c24: bool = True,
    det_slot_store: bool = False,
    k_dim: int = 288,
    n_dim: int = 5120,
) -> str:
    assert waves in (1, 2, 4)
    slc_w = " slc" if use_slc_w else ""
    slc_s = " slc" if use_slc_s else ""
    kb_total = k_dim // 32
    n_groups32 = n_dim // 32
    LDS_LUT = 0
    LDS_SIZE = 1024

    args = [
        ("inter", 8, "global_buffer"), ("w2_u", 8, "global_buffer"), ("s2_u", 8, "global_buffer"),
        ("exp_ids", 8, "global_buffer"), ("grp_offs", 8, "global_buffer"), ("grp_cnts", 8, "global_buffer"),
        ("order", 8, "global_buffer"), ("slot_w", 8, "global_buffer"), ("out_f32", 8, "global_buffer"),
        ("lut_ptr", 8, "global_buffer"),
    ]
    ab = AsmBuilder(name, 56, 8, 96, LDS_SIZE, waves * 64, args, wg_id_x=1, wg_id_y=1, kernarg_preload_dwords=10)
    E = ab.emit

    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")
    E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")
    E(f"s_mov_b32 s33, s{ab.wg_y_sgpr}")
    E("s_load_dwordx2 s[18:19], s[4:5], 0x28")
    E("s_load_dwordx4 s[20:23], s[4:5], 0x30")
    E("s_load_dwordx4 s[24:27], s[4:5], 0x40")
    E("s_mov_b64 s[16:17], s[14:15]")
    E("s_mov_b64 s[14:15], s[12:13]")
    E("s_mov_b64 s[12:13], s[10:11]")
    E("s_mov_b64 s[10:11], s[8:9]")
    E("s_mov_b64 s[8:9],   s[6:7]")

    E("s_lshl_b32 s35, s33, 2")
    E("s_waitcnt lgkmcnt(0)")
    E("s_load_dword s36, s[14:15], s35")
    E("s_load_dword s37, s[16:17], s35")
    E("s_load_dword s38, s[18:19], s35")
    if waves == 1:
        E("v_mov_b32_e32 v49, v0")
        E("s_mov_b32 s39, 0")
    else:
        E("v_and_b32_e32 v49, 63, v0")
        E("v_lshrrev_b32_e32 v51, 6, v0")
        E("v_readfirstlane_b32 s39, v51")
    E("v_lshrrev_b32_e32 v50, 5, v49")
    E("v_and_b32_e32 v48, 31, v49")
    E("v_lshlrev_b32_e32 v47, 3, v48")
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s36, 0")
    E("s_cbranch_scc1 .Lexit")
    E("s_cmp_le_i32 s38, 0")
    E("s_cbranch_scc1 .Lexit")

    if waves == 1:
        E("v_lshlrev_b32_e32 v12, 4, v0")
        E("global_load_dwordx4 v[8:11], v12, s[26:27]")
    elif waves == 2:
        E("v_lshlrev_b32_e32 v12, 3, v0")
        E("global_load_dwordx2 v[8:9], v12, s[26:27]")
    else:
        E("v_lshlrev_b32_e32 v12, 2, v0")
        E("global_load_dword v8, v12, s[26:27]")

    E("s_lshl_b32 s42, s37, 2")
    E("s_load_dword s58, s[20:21], s42")
    if waves == 1:
        E("s_mov_b32 s40, s32")
    else:
        E(f"s_mul_i32 s40, s32, {waves}")
        E("s_add_u32 s40, s40, s39")
    E(f"s_mul_i32 s42, s36, {n_groups32}")
    E("s_lshl_b32 s43, s40, 1")
    E("s_add_u32 s42, s42, s43")
    E(f"s_mul_i32 s42, s42, {kb_total}")
    E(f"v_mad_u32_u24 v1, v50, {kb_total}, s42")
    E("v_mov_b32_e32 v2, 512")
    E("v_mad_u64_u32 v[52:53], s[44:45], v1, v2, s[10:11]")
    E("v_add_co_u32_e32 v52, vcc, v52, v47")
    E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
    E("v_mov_b32_e32 v2, 32")
    E("v_mad_u64_u32 v[54:55], s[44:45], v1, v2, s[12:13]")
    E("v_add_co_u32_e32 v54, vcc, v54, v48")
    E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")

    E("s_waitcnt vmcnt(0)")
    if waves == 1:
        E(f"ds_write_b128 v12, v[8:11] offset:{LDS_LUT}")
    elif waves == 2:
        E(f"ds_write_b64 v12, v[8:9] offset:{LDS_LUT}")
    else:
        E(f"ds_write_b32 v12, v8 offset:{LDS_LUT}")
    _emit_wload_x2(E, 0, 2, 44, 0, 0, slc_w, slc_s)
    _emit_wload_x2(E, 4, 6, 45, 512, 32, slc_w, slc_s)
    E("s_mov_b32 s55, 0x000003FC")
    E("s_waitcnt lgkmcnt(0)")
    if waves > 1:
        E("s_barrier")

    magic = "0x2aaaaaab" if topk == 6 else "0x55555556"
    E("s_cmp_eq_u32 s38, 1")
    E("s_cbranch_scc0 .Lg2_cnt_gt1")

    E(f"s_mul_i32 s44, s37, {k_dim * 2}")
    E("s_add_u32 s56, s8, s44")
    E("s_addc_u32 s57, s9, 0")
    E("s_load_dwordx16 s[64:79], s[56:57], 0x00")
    E("s_lshl_b32 s42, s58, 2")
    E("s_load_dword s59, s[22:23], s42")
    if det_slot_store:
        E(f"s_mul_i32 s44, s58, {n_dim * 4}")
    else:
        E(f"s_mov_b32 s44, {magic}")
        E("s_mul_hi_u32 s58, s58, s44")
        E(f"s_mul_i32 s44, s58, {n_dim * 4}")
    E("s_lshl_b32 s45, s40, 8")
    E("s_add_u32 s44, s44, s45")
    E("s_add_u32 s60, s24, s44")
    E("s_addc_u32 s61, s25, 0")

    w_bufs = [(0, 2, 44), (4, 6, 45), (38, 40, 21)]
    E("v_mov_b32_e32 v20, 0")
    E("v_mov_b32_e32 v22, 0")
    E("v_accvgpr_write_b32 a4, v20")

    ptr_shifted = False
    for kb in range(kb_total):
        w0_lo, w0_hi, sb0 = w_bufs[kb % 3]
        even = (kb % 2 == 0)
        xs, xs_n = (64, 80) if even else (80, 64)
        acc_cur, acc_prev_a = ("a[0:3]", "a4") if even else ("a[4:7]", "a0")
        pref_kb = kb + 2
        has_wpref = (pref_kb < kb_total)
        has_xpref = (kb + 1 < kb_total)
        w0_lo_n, w0_hi_n, sb0_n = w_bufs[pref_kb % 3]
        if has_wpref and pref_kb >= 5 and not ptr_shifted:
            E("v_add_co_u32_e32 v52, vcc, 2048, v52"); E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
            E("v_add_co_u32_e32 v54, vcc, 128, v54");  E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
            ptr_shifted = True
        w_off_adj = pref_kb * 512 - (2048 if ptr_shifted else 0)
        s_off_adj = pref_kb * 32 - (128 if ptr_shifted else 0)
        rem_vm = 3 * min(2, kb_total - 1 - kb)
        _emit_c1_step_v22(
            E, w0_lo, w0_hi, sb0, xs, w0_lo_n, w0_hi_n, sb0_n, xs_n,
            w_off_adj, s_off_adj, (kb + 1) * 64,
            has_wpref, has_xpref, rem_vm, acc_cur, acc_prev_a, kb > 0, LDS_LUT, slc_w, slc_s,
        )
    E("s_nop 5")
    E("v_accvgpr_read_b32 v14, a0")
    E("v_fma_f32 v20, v14, v22, v20")
    E("v_lshlrev_b32_e32 v2, 2, v49")
    E("v_mul_f32_e32 v20, s59, v20")
    if det_slot_store:
        E("global_store_dword v2, v20, s[60:61]")
    else:
        E("global_atomic_add_f32 v2, v20, s[60:61]")
    E("s_branch .Lexit")

    ab.label(".Lg2_cnt_gt1")
    for r in list(range(12, 20)) + list(range(20, 28)) + list(range(28, 36)):
        E(f"v_mov_b32_e32 v{r}, 0")

    for ti in range(8):
        if ti == 2:
            E("s_mov_b64 s[66:67], s[60:61]")
            E("s_mov_b64 s[70:71], s[60:61]")
            E("s_mov_b64 s[74:75], s[60:61]")
        if ti >= 2:
            E(f"s_cmp_gt_u32 s38, {ti}")
            E("s_cbranch_scc0 .Lg2_ptrs_done")
        if ti == 0:
            E("s_mov_b32 s42, s37")
        else:
            E(f"s_add_u32 s42, s37, {ti}")
        E(f"s_mul_i32 s44, s42, {k_dim * 2}")
        E(f"s_add_u32 s{60 + ti*2}, s8, s44")
        E(f"s_addc_u32 s{61 + ti*2}, s9, 0")
    ab.label(".Lg2_ptrs_done")

    w_bufs_gt = [(0, 2, 44), (4, 6, 45), (38, 40, 47)]
    if fast_c24:
        E("s_cmp_gt_u32 s38, 4")
        E("s_cbranch_scc1 .Lg2_cnt_58")
        for ai in range(4, 8):
            E(f"v_accvgpr_write_b32 a{ai}, v20")
        E("v_mov_b32_e32 v24, 0")
        ptr_sh2 = False
        for kb in range(kb_total):
            wlo_c, whi_c, sb_c = w_bufs_gt[kb % 3]
            even = (kb % 2 == 0)
            acc_cur, acc_prev_base = ("a[0:3]", 4) if even else ("a[4:7]", 0)
            pref_kb = kb + 2
            has_wpref = (pref_kb < kb_total)
            wlo_n, whi_n, sb_n = w_bufs_gt[pref_kb % 3]
            if has_wpref and pref_kb >= 5 and not ptr_sh2:
                E("v_add_co_u32_e32 v52, vcc, 2048, v52"); E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
                E("v_add_co_u32_e32 v54, vcc, 128, v54");  E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
                ptr_sh2 = True
            w_off_adj = pref_kb * 512 - (2048 if ptr_sh2 else 0)
            s_off_adj = pref_kb * 32 - (128 if ptr_sh2 else 0)
            rem_vm = 3 * min(2, kb_total - 1 - kb)
            _emit_c24_step_v22(
                ab, wlo_c, whi_c, sb_c, wlo_n, whi_n, sb_n,
                w_off_adj, s_off_adj, kb * 64,
                has_wpref, rem_vm, acc_cur, acc_prev_base, kb > 0,
                LDS_LUT, slc_w, slc_s, f"g2c{kb}",
            )
        E("s_nop 5")
        for i in range(4):
            E(f"v_accvgpr_read_b32 v36, a{i}")
            E(f"v_fma_f32 v{20 + i}, v36, v24, v{20 + i}")
        E("s_branch .Lg2_store")
        ab.label(".Lg2_cnt_58")

    E("s_mov_b32 s58, 2")
    ab.label(".Lg2_gt_loop")
    for j in range(3):
        wlo_c, whi_c, sb_c = w_bufs_gt[j % 3]
        wlo_n, whi_n, sb_n = w_bufs_gt[(j + 2) % 3]
        _emit_gt58_step_v22(
            ab, wlo_c, whi_c, sb_c, wlo_n, whi_n, sb_n,
            (j + 2) * 512, (j + 2) * 32, j * 64,
            True, 6, LDS_LUT, slc_w, slc_s, f"g2l{j}",
        )
    E("v_add_co_u32_e32 v52, vcc, 1536, v52"); E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
    E("v_add_co_u32_e32 v54, vcc, 96, v54");   E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
    for ti in range(4):
        E(f"s_add_u32 s{60+ti*2}, s{60+ti*2}, 192"); E(f"s_addc_u32 s{61+ti*2}, s{61+ti*2}, 0")
    E("s_cmp_gt_u32 s38, 4")
    E("s_cbranch_scc0 .Lg2_adv_lo")
    for ti in range(4, 8):
        E(f"s_add_u32 s{60+ti*2}, s{60+ti*2}, 192"); E(f"s_addc_u32 s{61+ti*2}, s{61+ti*2}, 0")
    ab.label(".Lg2_adv_lo")
    E("s_sub_u32 s58, s58, 1")
    E("s_cmp_gt_u32 s58, 0")
    E("s_cbranch_scc1 .Lg2_gt_loop")

    for t in range(3):
        wlo_c, whi_c, sb_c = w_bufs_gt[t % 3]
        wlo_n, whi_n, sb_n = w_bufs_gt[(t + 2) % 3]
        do_wpref = (t + 2 < 3)
        rem_vm = 3 * min(2, 2 - t)
        _emit_gt58_step_v22(
            ab, wlo_c, whi_c, sb_c, wlo_n, whi_n, sb_n,
            (t + 2) * 512, (t + 2) * 32, t * 64,
            do_wpref, rem_vm, LDS_LUT, slc_w, slc_s, f"g2t{t}",
        )

    ab.label(".Lg2_store")
    E("v_lshlrev_b32_e32 v2, 2, v49")
    for i in range(8):
        E(f"s_cmp_gt_u32 s38, {i}")
        E("s_cbranch_scc0 .Lexit")
        if i == 0:
            E("s_mov_b32 s42, s37")
        else:
            E(f"s_add_u32 s42, s37, {i}")
        E("s_lshl_b32 s42, s42, 2")
        E("s_load_dword s80, s[20:21], s42")
        E("s_waitcnt lgkmcnt(0)")
        E("s_lshl_b32 s42, s80, 2")
        E("s_load_dword s81, s[22:23], s42")
        if det_slot_store:
            E(f"s_mul_i32 s44, s80, {n_dim * 4}")
        else:
            E(f"s_mov_b32 s44, {magic}")
            E("s_mul_hi_u32 s80, s80, s44")
            E(f"s_mul_i32 s44, s80, {n_dim * 4}")
        E("s_lshl_b32 s45, s40, 8")
        E("s_add_u32 s44, s44, s45")
        E("s_add_u32 s82, s24, s44")
        E("s_addc_u32 s83, s25, 0")
        E("s_waitcnt lgkmcnt(0)")
        E(f"v_mul_f32_e32 v14, s81, v{20 + i}")
        if det_slot_store:
            E("global_store_dword v2, v14, s[82:83]")
        else:
            E("global_atomic_add_f32 v2, v14, s[82:83]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()
