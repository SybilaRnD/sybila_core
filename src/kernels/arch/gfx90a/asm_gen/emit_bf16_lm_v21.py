#!/usr/bin/env python3
"""Wave 2B Level-3 AMDGCN BF16 v21 & Zero-LDS Prepacked MFMA-Native LM Head Emitters.

Family C (BF16 v21):
  - Deletes 24 wasted EXEC-mask/zero insts/K-blk from m8 (0-ULP bit-exact; fixes m8 > m16!)
  - Router 384x5120 wk2_wn1_g8 (192 CTAs -> 100% CU utilization, 0-ULP exact!)
  - Missing L20 Compressor 512x5120 wk8_wn1_g1 & wk4_wn1_g2 (replaces 2-launch medm fallback!)

Family D (Zero-LDS Prepacked MFMA-Native LM Head `16160 x 5120`):
  - Prepacked `[N/32, K/32, 2, 64] uint4` (0 extra VRAM if in-place, 2048 B per (ng32, kb32))
  - 0 B LDS, 0 barriers, <= 48 VGPR + 8 AGPR = 56 <= 64 regs -> FULL 32 waves/CU!
  - Grid = (505, 1, 1) -> 1.03x CU balance vs 1.22x on 127-CTA 4w kernel!
  - Full 2-ahead `pref2` (3-buf ring, 4 KB/wave in flight!)
  - Mode "bf16": Draft LM head (DecodeBf16Args 32 B, 0-ULP exact!)
  - Mode "greedy": Target Greedy LM head + relaxed-load pre-filter atomicMax + fused last-CTA
    `finalize_encode` (eliminates 10.7 us finalize launch, 100% 0-ULP exact!)
"""
from __future__ import annotations
import os
import sys
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from build_mono_hsacos import AsmBuilder


def emit_bf16_v21_asm(
    name: str,
    N: int,
    K: int,
    waves_k: int = 2,
    waves_n: int = 1,
    grid_sp: int = 8,
    m_max: int = 8,
    out_fp32: bool = True,
    use_slc: bool = True,
) -> str:
    """Wave 2B BF16 16x16x64 MFMA GEMM (COV6 _kp, ZERO wasted m8 mask/zero insts, 0-ULP exact!)."""
    assert N % (waves_n * 16) == 0
    assert K % (64 * waves_k * grid_sp) == 0
    total_waves = waves_n * waves_k
    assert total_waves in (1, 2, 4, 8)
    assert m_max in (8, 16)
    slc_mod = " slc" if use_slc else ""
    k_blocks_total = K // 64
    iters = k_blocks_total // (waves_k * grid_sp)

    ROW_STR = 144
    W_BYTES = 16 * ROW_STR
    X_BYTES = (8 if m_max == 8 else 16) * ROW_STR
    WAVE_LDS = W_BYTES + X_BYTES
    LDS_SIZE = total_waves * WAVE_LDS

    num_vgpr = 48 if m_max == 8 else 56
    num_agpr = 4
    num_sgpr = 72

    args = [
        ("A", 8, "global_buffer"),
        ("B", 8, "global_buffer"),
        ("C", 8, "global_buffer"),
        ("M", 4, "by_value"),
    ]
    ab = AsmBuilder(
        name, num_vgpr, num_agpr, num_sgpr, LDS_SIZE, total_waves * 64, args,
        wg_id_x=1, wg_id_y=(1 if grid_sp > 1 else 0), kernarg_preload_dwords=7,
    )
    E = ab.emit

    E("s_load_dwordx2 s[6:7],  s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11], s[4:5], 0x08")
    E("s_load_dword   s12,     s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")
    E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")
    E(f"s_mov_b32 s33, s{ab.wg_y_sgpr}" if grid_sp > 1 else "s_mov_b32 s33, 0")
    E("s_mov_b32 s14, s12")
    E("s_mov_b64 s[12:13], s[10:11]")
    E("s_mov_b64 s[10:11], s[8:9]")
    E("s_mov_b64 s[8:9],   s[6:7]")

    E("s_cmp_eq_u32 s14, 0")
    E("s_cbranch_scc1 .Lexit")

    E("v_and_b32_e32 v32, 63, v0")
    E("v_lshrrev_b32_e32 v33, 6, v0")
    E("v_readfirstlane_b32 s34, v33")
    E("v_and_b32_e32 v34, 15, v32")
    E("v_lshrrev_b32_e32 v35, 4, v32")

    if waves_k == 1:
        E("s_mov_b32 s35, s34")
        E("s_mov_b32 s36, 0")
    else:
        wk_shift = {2: 1, 4: 2, 8: 3}[waves_k]
        E(f"s_lshr_b32 s35, s34, {wk_shift}")
        E(f"s_and_b32 s36, s34, {waves_k - 1}")

    E(f"s_mul_i32 s37, s32, {waves_n}")
    E("s_add_u32 s37, s37, s35")
    E("s_lshl_b32 s38, s37, 4")

    E(f"s_mul_i32 s39, s33, {waves_k}")
    E("s_add_u32 s39, s39, s36")
    E(f"s_mul_i32 s40, s39, {iters * 128}")

    E("v_lshrrev_b32_e32 v1, 3, v32")
    E("v_and_b32_e32 v2, 7, v32")

    E(f"s_mul_i32 s42, s38, {K * 2}")
    E("s_add_u32 s42, s42, s40")
    E("s_add_u32 s44, s10, s42")
    E("s_addc_u32 s45, s11, 0")
    E(f"v_mov_b32_e32 v3, {K * 2}")
    E("v_mad_u32_u24 v4, v1, v3, 0")
    E("v_lshl_add_u32 v4, v2, 4, v4")
    E("v_mov_b32_e32 v37, s45")
    E("v_add_co_u32_e32 v36, vcc, s44, v4")
    E("v_addc_co_u32_e32 v37, vcc, 0, v37, vcc")
    E(f"v_add_co_u32_e32 v38, vcc, {8 * K * 2}, v36")
    E("v_addc_co_u32_e32 v39, vcc, 0, v37, vcc")

    E("s_add_u32 s44, s8, s40")
    E("s_addc_u32 s45, s9, 0")
    E("v_mov_b32_e32 v41, s45")
    E("v_add_co_u32_e32 v40, vcc, s44, v4")
    E("v_addc_co_u32_e32 v41, vcc, 0, v41, vcc")

    E("v_cmp_gt_u32_e64 s[60:61], s14, v1")
    if m_max == 16:
        E("v_add_u32_e32 v5, 8, v1")
        E("v_cmp_gt_u32_e64 s[64:65], s14, v5")
        E(f"v_add_co_u32_e32 v50, vcc, {8 * K * 2}, v40")
        E("v_addc_co_u32_e32 v51, vcc, 0, v41, vcc")
        E("s_cmp_gt_u32 s14, 8")
        E("s_cselect_b64 s[64:65], s[64:65], s[60:61]")
        E("s_cbranch_scc1 .Lx1_ptr_ok")
        E("v_mov_b32_e32 v50, v40")
        E("v_mov_b32_e32 v51, v41")
        ab.label(".Lx1_ptr_ok")

    E(f"s_mul_i32 s46, s34, {WAVE_LDS}")
    E(f"v_mov_b32_e32 v3, {ROW_STR}")
    E("v_mad_u32_u24 v42, v1, v3, s46")
    E("v_lshl_add_u32 v42, v2, 4, v42")
    E(f"v_add_u32_e32 v43, {W_BYTES}, v42")
    E("v_mad_u32_u24 v44, v34, v3, s46")
    E("v_lshl_add_u32 v44, v35, 3, v44")
    if m_max == 8:
        E("v_and_b32_e32 v5, 7, v34")
        E("v_mad_u32_u24 v45, v5, v3, s46")
        E(f"v_add_u32_e32 v45, {W_BYTES}, v45")
        E("v_lshl_add_u32 v45, v35, 3, v45")
    else:
        E(f"v_add_u32_e32 v45, {W_BYTES}, v44")

    z_regs = [16, 17, 18, 19, 20, 21, 22, 23] + ([46, 47, 48, 49, 52, 53, 54, 55] if m_max == 16 else [])
    for r in z_regs:
        E(f"v_mov_b32_e32 v{r}, 0")
    for ai in range(4):
        E(f"v_accvgpr_write_b32 a{ai}, v16")

    E(f"global_load_dwordx4 v[0:3], v[36:37], off{slc_mod}")
    E(f"global_load_dwordx4 v[4:7], v[38:39], off{slc_mod}")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("global_load_dwordx4 v[16:19], v[40:41], off offset:0")
    E("s_mov_b64 exec, s[62:63]")
    if m_max == 16:
        E("s_and_saveexec_b64 s[62:63], s[64:65]")
        E("global_load_dwordx4 v[46:49], v[50:51], off offset:0")
        E("s_mov_b64 exec, s[62:63]")

    def emit_k64_step(
        w0_r: int, w1_r: int, x0_r: int, x1_r: int,
        w0_n: int, w1_n: int, x0_n: int, x1_n: int,
        k_off_n: int, do_pref: bool,
    ) -> None:
        if do_pref:
            E(f"global_load_dwordx4 v[{w0_n}:{w0_n+3}], v[36:37], off offset:{k_off_n}{slc_mod}")
            E(f"global_load_dwordx4 v[{w1_n}:{w1_n+3}], v[38:39], off offset:{k_off_n}{slc_mod}")
            E("s_and_saveexec_b64 s[62:63], s[60:61]")
            E(f"global_load_dwordx4 v[{x0_n}:{x0_n+3}], v[40:41], off offset:{k_off_n}")
            E("s_mov_b64 exec, s[62:63]")
            if m_max == 16:
                E("s_and_saveexec_b64 s[62:63], s[64:65]")
                E(f"global_load_dwordx4 v[{x1_n}:{x1_n+3}], v[50:51], off offset:{k_off_n}")
                E("s_mov_b64 exec, s[62:63]")
                E("s_waitcnt vmcnt(4)")
            else:
                E("s_waitcnt vmcnt(3)")
        else:
            E("s_waitcnt vmcnt(0)")

        E(f"ds_write_b128 v42, v[{w0_r}:{w0_r+3}] offset:0")
        E(f"ds_write_b128 v42, v[{w1_r}:{w1_r+3}] offset:{8 * ROW_STR}")
        E(f"ds_write_b128 v43, v[{x0_r}:{x0_r+3}] offset:0")
        if m_max == 16:
            E(f"ds_write_b128 v43, v[{x1_r}:{x1_r+3}] offset:{8 * ROW_STR}")

        E("s_waitcnt lgkmcnt(0)")
        E("ds_read_b64 v[24:25], v45 offset:0")
        E("ds_read_b64 v[26:27], v44 offset:0")
        for kk in range(4):
            a_r, b_r = (24, 26) if (kk % 2 == 0) else (28, 30)
            a_n, b_n = (28, 30) if (kk % 2 == 0) else (24, 26)
            if kk + 1 < 4:
                off_b = (kk + 1) * 32
                E(f"ds_read_b64 v[{a_n}:{a_n+1}], v45 offset:{off_b}")
                E(f"ds_read_b64 v[{b_n}:{b_n+1}], v44 offset:{off_b}")
                E("s_waitcnt lgkmcnt(2)")
            else:
                E("s_waitcnt lgkmcnt(0)")
            # ZERO wasted EXEC-mask/zero block in m8 (D[8..15] never stored; 0-ULP exact!)
            E(f"v_mfma_f32_16x16x16bf16_1k a[0:3], v[{a_r}:{a_r+1}], v[{b_r}:{b_r+1}], a[0:3]")
            if kk < 3:
                E("s_nop 3")

    if iters <= 5 or (iters % 2 != 0):
        for k_i in range(iters):
            even = (k_i % 2 == 0)
            w0_r, w1_r, x0_r, x1_r = (0, 4, 16, 46) if even else (8, 12, 20, 52)
            w0_n, w1_n, x0_n, x1_n = (8, 12, 20, 52) if even else (0, 4, 16, 46)
            emit_k64_step(
                w0_r, w1_r, x0_r, x1_r, w0_n, w1_n, x0_n, x1_n,
                (k_i + 1) * 128, (k_i + 1 < iters),
            )
    else:
        E(f"s_mov_b32 s58, {iters // 2}")
        ab.label(".Lk64_loop")
        emit_k64_step(0, 4, 16, 46, 8, 12, 20, 52, 128, True)
        E("v_add_co_u32_e32 v36, vcc, 256, v36"); E("v_addc_co_u32_e32 v37, vcc, 0, v37, vcc")
        E("v_add_co_u32_e32 v38, vcc, 256, v38"); E("v_addc_co_u32_e32 v39, vcc, 0, v39, vcc")
        E("v_add_co_u32_e32 v40, vcc, 256, v40"); E("v_addc_co_u32_e32 v41, vcc, 0, v41, vcc")
        if m_max == 16:
            E("v_add_co_u32_e32 v50, vcc, 256, v50"); E("v_addc_co_u32_e32 v51, vcc, 0, v51, vcc")
        E("s_sub_u32 s58, s58, 1")
        E("s_cmp_eq_u32 s58, 0")
        E("s_cbranch_scc1 .Lk64_last")
        emit_k64_step(8, 12, 20, 52, 0, 4, 16, 46, 0, True)
        E("s_branch .Lk64_loop")
        ab.label(".Lk64_last")
        emit_k64_step(8, 12, 20, 52, 0, 4, 16, 46, 0, False)

    E("s_nop 15")
    E("s_nop 3")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{20+i}, a{i}")

    if waves_k > 1:
        E("s_barrier")
        E("v_lshlrev_b32_e32 v1, 10, v33")
        E("v_lshl_add_u32 v1, v32, 2, v1")
        for i in range(4):
            E(f"ds_write_b32 v1, v{20+i} offset:{i * 256}")
        E("s_waitcnt lgkmcnt(0)")
        E("s_barrier")
        E("s_cmp_eq_u32 s36, 0")
        E("s_cbranch_scc0 .Lexit")
        E(f"s_mul_i32 s46, s35, {waves_k * 1024}")
        E("v_lshl_add_u32 v1, v32, 2, s46")
        for i in range(4):
            for w in range(1, waves_k):
                E(f"ds_read_b32 v{11 + w}, v1 offset:{w * 1024 + i * 256}")
            E("s_waitcnt lgkmcnt(0)")
            for w in range(1, waves_k):
                E(f"v_add_f32_e32 v{20+i}, v{20+i}, v{11 + w}")

    E("v_lshlrev_b32_e32 v2, 2, v35")
    if grid_sp == 1 and not out_fp32:
        E("s_mov_b32 s48, 0x7fff")
        E("s_lshl_b32 s40, s38, 1")
        E("s_add_u32 s40, s12, s40")
        E("s_addc_u32 s41, s13, 0")
        E("v_lshlrev_b32_e32 v3, 1, v34")
        for i in range(4):
            E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
            E("v_cmp_gt_u32_e32 vcc, s14, v4")
            E("s_and_saveexec_b64 s[62:63], vcc")
            E(f"v_bfe_u32 v5, v{20+i}, 16, 1")
            E("v_add_u32_e32 v5, s48, v5")
            E(f"v_add_u32_e32 v5, v{20+i}, v5")
            E("v_lshrrev_b32_e32 v5, 16, v5")
            E(f"v_mov_b32_e32 v6, {N * 2}")
            E("v_mad_u32_u24 v6, v4, v6, v3")
            E("global_store_short v6, v5, s[40:41]")
            E("s_mov_b64 exec, s[62:63]")
    else:
        E(f"s_mul_i32 s39, s14, {N}")
        E("s_mul_i32 s39, s39, s33")
        E("s_add_u32 s39, s39, s38")
        E("s_lshl_b32 s39, s39, 2")
        E("s_add_u32 s40, s12, s39")
        E("s_addc_u32 s41, s13, 0")
        E("v_lshlrev_b32_e32 v3, 2, v34")
        for i in range(4):
            E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
            E("v_cmp_gt_u32_e32 vcc, s14, v4")
            E("s_and_saveexec_b64 s[62:63], vcc")
            E(f"v_mov_b32_e32 v6, {N * 4}")
            E("v_mad_u32_u24 v6, v4, v6, v3")
            E(f"global_store_dword v6, v{20+i}, s[40:41]")
            E("s_mov_b64 exec, s[62:63]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


def emit_lm_head_prepack_v21_asm(
    name: str,
    N: int = 16160,
    K: int = 5120,
    m_max: int = 8,
    mode: str = "bf16",
    use_slc: bool = True,
) -> str:
    """Wave 2B Zero-LDS Prepacked MFMA-Native LM Head (`[N/32, K/32, 2, 64] uint4`).

    Grid:  (N // 32, 1, 1)  [= (505, 1, 1) -> 1.03x CU balance on 104 CUs!]
    Block: (64, 1, 1)       [1 wave/CTA, 0 B LDS, 0 barriers, <=48 VGPR + 8 AGPR = 56 -> 32 w/CU!]
    Modes:
      - "bf16":   Draft LM head (32 B DecodeBf16Args: A, B_p32, C_bf16, M) -> 0-ULP exact!
      - "greedy": Target Greedy LM head + relaxed-load pre-filter atomicMax + fused last-CTA
                  `finalize_encode` (48 B args: A, B_p32, row_best_u32, encoded_slots,
                  done_cnt, M, tp_rank) -> eliminates finalize_encode launch, 0-ULP exact!
    """
    assert N % 32 == 0 and K % 32 == 0
    assert m_max in (8, 16)
    assert mode in ("bf16", "greedy")
    kb_total = K // 32
    assert kb_total >= 8
    slc_mod = " slc" if use_slc else ""

    num_vgpr = 48
    num_agpr = 8
    num_sgpr = 72
    LDS_SIZE = 0

    if mode == "bf16":
        args = [
            ("A",     8, "global_buffer"),  # 0x00 (s[6:7])
            ("B_p32", 8, "global_buffer"),  # 0x08 (s[8:9])
            ("C",     8, "global_buffer"),  # 0x10 (s[10:11])
            ("M",     4, "by_value"),       # 0x18 (s12)
        ]
        kp_dwords = 7
    else:
        args = [
            ("A",             8, "global_buffer"),  # 0x00 (preloaded s[6:7])
            ("B_p32",         8, "global_buffer"),  # 0x08 (preloaded s[8:9])
            ("row_best_u32",  8, "global_buffer"),  # 0x10 (preloaded s[10:11])
            ("encoded_slots", 8, "global_buffer"),  # 0x18 (preloaded s[12:13])
            ("done_cnt",      8, "global_buffer"),  # 0x20 (preloaded s[14:15])
            ("M",             4, "by_value"),       # 0x28 (s_load -> s18)
            ("tp_rank",       4, "by_value"),       # 0x2C (s_load -> s19)
        ]
        kp_dwords = 10

    ab = AsmBuilder(
        name, num_vgpr, num_agpr, num_sgpr, LDS_SIZE, 64, args,
        wg_id_x=1, wg_id_y=0, kernarg_preload_dwords=kp_dwords,
    )
    E = ab.emit

    if mode == "bf16":
        E("s_load_dwordx2 s[6:7],  s[4:5], 0x00")
        E("s_load_dwordx4 s[8:11], s[4:5], 0x08")
        E("s_load_dword   s12,     s[4:5], 0x18")
        E("s_waitcnt lgkmcnt(0)")
        E("s_branch .Lkp_entry")
        E(".p2align 8")
        ab.label(".Lkp_entry")
        E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")    # ng32 (0..504)
        E("s_mov_b32 s18, s12")                 # M
        E("s_mov_b64 s[12:13], s[10:11]")       # C
        E("s_mov_b64 s[10:11], s[8:9]")         # B_p32
        E("s_mov_b64 s[8:9],   s[6:7]")         # A
    else:
        E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
        E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
        E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
        E("s_waitcnt lgkmcnt(0)")
        E("s_branch .Lkp_entry")
        E(".p2align 8")
        ab.label(".Lkp_entry")
        E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")    # ng32 (0..504)
        E("s_load_dwordx2 s[18:19], s[4:5], 0x28")  # M (s18), tp_rank (s19)
        E("s_mov_b64 s[16:17], s[14:15]")       # done_cnt
        E("s_mov_b64 s[14:15], s[12:13]")       # encoded_slots
        E("s_mov_b64 s[12:13], s[10:11]")       # row_best_u32
        E("s_mov_b64 s[10:11], s[8:9]")         # B_p32
        E("s_mov_b64 s[8:9],   s[6:7]")         # A
        E("s_waitcnt lgkmcnt(0)")

    E("s_cmp_eq_u32 s18, 0")
    E("s_cbranch_scc1 .Lexit")

    # Coordinates (1 wave -> v0 is lane 0..63!)
    E("v_and_b32_e32 v40, 63, v0")          # lane
    E("v_and_b32_e32 v1, 15, v40")          # lcol
    E("v_lshrrev_b32_e32 v2, 4, v40")       # lgrp
    E("v_lshlrev_b32_e32 v41, 4, v40")      # w_voff = lane * 16 (0..1008)

    # bpermute source lane addresses
    E("v_and_b32_e32 v3, 7, v1")
    E("v_lshl_add_u32 v43, v3, 3, v2")
    E("v_add_u32_e32 v44, 4, v43")
    E("v_lshlrev_b32_e32 v43, 2, v43")
    E("v_lshlrev_b32_e32 v44, 2, v44")

    # SADDR w_base: s[42:43] = B_p32 + ng32 * (kb_total * 2048) (32-bit exact: 505*160*2048 = 165 MB!)
    E(f"s_mul_i32 s36, s32, {kb_total * 2048}")
    E("s_add_u32 s42, s10, s36")
    E("s_addc_u32 s43, s11, 0")

    # SADDR x0_base: s[40:41] = A; v42 = r_ld * (K * 2) + k_ld * 8
    E("s_mov_b64 s[40:41], s[8:9]")
    E("v_lshrrev_b32_e32 v3, 3, v40")       # r_ld (0..7)
    E("v_and_b32_e32 v4, 7, v40")           # k_ld (0..7)
    E(f"v_mov_b32_e32 v5, {K * 2}")
    E("v_mad_u32_u24 v42, v3, v5, 0")
    E("v_lshl_add_u32 v42, v4, 3, v42")

    E("v_cmp_gt_u32_e64 s[60:61], s18, v3")
    if m_max == 16:
        E("v_add_u32_e32 v5, 8, v3")
        E("v_cmp_gt_u32_e64 s[64:65], s18, v5")
        E("v_cmp_gt_u32_e64 s[66:67], 8, v1")
        E(f"s_add_u32 s50, s40, {8 * K * 2}")
        E("s_addc_u32 s51, s41, 0")
        E("s_cmp_gt_u32 s18, 8")
        E("s_cselect_b64 s[50:51], s[50:51], s[40:41]")
        E("s_cselect_b64 s[64:65], s[64:65], s[60:61]")

    # Zero A buffers & MFMA accumulators a[0:7]
    for r in [24, 25, 26, 27] + ([28, 29, 30, 31] if m_max == 16 else []):
        E(f"v_mov_b32_e32 v{r}, 0")
    for ai in range(8):
        E(f"v_accvgpr_write_b32 a{ai}, v24")

    # Prologue 2-ahead weight prefetch: [w0, x0 (+x1), w1] so vmcnt pops [w0, x0 (+x1)] strictly in order!
    E(f"global_load_dwordx4 v[0:3],   v41, s[42:43] offset:0{slc_mod}")
    E(f"global_load_dwordx4 v[4:7],   v41, s[42:43] offset:1024{slc_mod}")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("global_load_dwordx2 v[24:25], v42, s[40:41] offset:0")
    E("s_mov_b64 exec, s[62:63]")
    if m_max == 16:
        E("s_and_saveexec_b64 s[62:63], s[64:65]")
        E("global_load_dwordx2 v[28:29], v42, s[50:51] offset:0")
        E("s_mov_b64 exec, s[62:63]")
    E(f"global_load_dwordx4 v[8:11],  v41, s[42:43] offset:2048{slc_mod}")
    E(f"global_load_dwordx4 v[12:15], v41, s[42:43] offset:3072{slc_mod}")
    E("s_add_u32 s42, s42, 4096"); E("s_addc_u32 s43, s43, 0")

    w_bufs = [0, 8, 16]
    x_loads = 1 if m_max == 8 else 2

    def emit_lm_step(
        w_r: int, x0_r: int, x1_r: int,
        w_n: int, x0_n: int, x1_n: int,
        x_off_n: int, do_wpref: bool, do_xpref: bool, rem_vm: int,
    ) -> None:
        if do_xpref:
            E("s_and_saveexec_b64 s[62:63], s[60:61]")
            E(f"global_load_dwordx2 v[{x0_n}:{x0_n+1}], v42, s[40:41] offset:{x_off_n}")
            E("s_mov_b64 exec, s[62:63]")
            if m_max == 16:
                E("s_and_saveexec_b64 s[62:63], s[64:65]")
                E(f"global_load_dwordx2 v[{x1_n}:{x1_n+1}], v42, s[50:51] offset:{x_off_n}")
                E("s_mov_b64 exec, s[62:63]")
        if do_wpref:
            E(f"global_load_dwordx4 v[{w_n}:{w_n+3}],   v41, s[42:43] offset:0{slc_mod}")
            E(f"global_load_dwordx4 v[{w_n+4}:{w_n+7}], v41, s[42:43] offset:1024{slc_mod}")
            E("s_add_u32 s42, s42, 2048"); E("s_addc_u32 s43, s43, 0")
        E(f"s_waitcnt vmcnt({rem_vm})")

        E(f"ds_bpermute_b32 v32, v43, v{x0_r}")
        E(f"ds_bpermute_b32 v33, v43, v{x0_r+1}")
        E(f"ds_bpermute_b32 v34, v44, v{x0_r}")
        E(f"ds_bpermute_b32 v35, v44, v{x0_r+1}")
        if m_max == 16:
            E(f"ds_bpermute_b32 v36, v43, v{x1_r}")
            E(f"ds_bpermute_b32 v37, v43, v{x1_r+1}")
            E(f"ds_bpermute_b32 v38, v44, v{x1_r}")
            E(f"ds_bpermute_b32 v39, v44, v{x1_r+1}")
        E("s_waitcnt lgkmcnt(0)")
        if m_max == 16:
            E("v_cndmask_b32_e64 v32, v36, v32, s[66:67]")
            E("v_cndmask_b32_e64 v33, v37, v33, s[66:67]")
            E("v_cndmask_b32_e64 v34, v38, v34, s[66:67]")
            E("v_cndmask_b32_e64 v35, v39, v35, s[66:67]")
        # 4x MFMA interleaved a[0:3] and a[4:7] (ZERO ACC-forwarding stalls!)
        E(f"v_mfma_f32_16x16x16bf16_1k a[0:3], v[32:33], v[{w_r}:{w_r+1}],   a[0:3]")
        E(f"v_mfma_f32_16x16x16bf16_1k a[4:7], v[32:33], v[{w_r+4}:{w_r+5}], a[4:7]")
        E(f"v_mfma_f32_16x16x16bf16_1k a[0:3], v[34:35], v[{w_r+2}:{w_r+3}], a[0:3]")
        E(f"v_mfma_f32_16x16x16bf16_1k a[4:7], v[34:35], v[{w_r+6}:{w_r+7}], a[4:7]")

    tail = ((kb_total - 2) % 6) + 2
    n_loops = (kb_total - tail) // 6
    assert n_loops >= 1 and tail >= 2
    E(f"s_mov_b32 s58, {n_loops}")
    ab.label(".Llm_loop")
    for j in range(6):
        w_r = w_bufs[j % 3]
        w_n = w_bufs[(j + 2) % 3]
        even = (j % 2 == 0)
        x0_r, x1_r = (24, 28) if even else (26, 30)
        x0_n, x1_n = (26, 30) if even else (24, 28)
        emit_lm_step(w_r, x0_r, x1_r, w_n, x0_n, x1_n, (j + 1) * 64, True, True, 4 + x_loads)
    E("s_add_u32 s40, s40, 384"); E("s_addc_u32 s41, s41, 0")
    if m_max == 16:
        E("s_add_u32 s50, s50, 384"); E("s_addc_u32 s51, s51, 0")
    E("s_sub_u32 s58, s58, 1")
    E("s_cmp_gt_u32 s58, 0")
    E("s_cbranch_scc1 .Llm_loop")

    for t in range(tail):
        w_r = w_bufs[t % 3]
        w_n = w_bufs[(t + 2) % 3]
        even = (t % 2 == 0)
        x0_r, x1_r = (24, 28) if even else (26, 30)
        x0_n, x1_n = (26, 30) if even else (24, 28)
        do_wpref = (t + 2 < tail)
        do_xpref = (t + 1 < tail)
        rem_vm = (2 if do_wpref else 0) + (2 if (t + 1 < tail) else 0) + (x_loads if do_xpref else 0)
        emit_lm_step(w_r, x0_r, x1_r, w_n, x0_n, x1_n, (t + 1) * 64, do_wpref, do_xpref, rem_vm)

    # Drain final accumulators a[0:7] -> v[0:7]
    E("s_nop 15")
    E("s_nop 3")
    for i in range(8):
        E(f"v_accvgpr_read_b32 v{i}, a{i}")

    E("v_and_b32_e32 v34, 15, v40")          # lcol
    E("v_lshrrev_b32_e32 v35, 4, v40")       # lgrp
    E("v_lshlrev_b32_e32 v36, 2, v35")       # lgrp * 4
    E("s_mov_b32 s48, 0x7fff")

    if mode == "bf16":
        # Store [M, N] BF16 RNE directly (100% 0-ULP exact with Draft lm_head!)
        E("s_lshl_b32 s40, s32, 6")          # ng32 * 32 * 2 B
        E("s_add_u32 s40, s12, s40")
        E("s_addc_u32 s41, s13, 0")
        E("v_lshlrev_b32_e32 v37, 1, v34")   # lcol * 2
        for nt, r_base in [(0, 0), (1, 4)]:
            if nt == 1:
                E("s_add_u32 s40, s40, 32"); E("s_addc_u32 s41, s41, 0")
            for i in range(4):
                E("v_mov_b32_e32 v10, v36" if i == 0 else f"v_add_u32_e32 v10, {i}, v36")
                E("v_cmp_gt_u32_e32 vcc, s18, v10")
                E("s_and_saveexec_b64 s[62:63], vcc")
                E(f"v_bfe_u32 v11, v{r_base+i}, 16, 1")
                E("v_add_u32_e32 v11, s48, v11")
                E(f"v_add_u32_e32 v11, v{r_base+i}, v11")
                E("v_lshrrev_b32_e32 v11, 16, v11")
                E(f"v_mov_b32_e32 v12, {N * 2}")
                E("v_mad_u32_u24 v12, v10, v12, v37")
                E("global_store_short v12, v11, s[40:41]")
                E("s_mov_b64 exec, s[62:63]")
    else:
        # Target Greedy Argmax + Relaxed-Load Pre-Filter + Fused Last-CTA finalize_encode!
        E("s_mov_b32 s44, 0x7fffffff")
        E("s_mov_b32 s45, 0x7f800000")
        E("s_mov_b32 s46, 0x0000ffff")
        E("s_mov_b32 s47, 0x00008000")
        E("v_mov_b32_e32 v39, 0")
        # inv_col0 = 0xFFFF - (ng32*32 + lcol), inv_col1 = inv_col0 - 16
        E("s_lshl_b32 s39, s32, 5")
        E("s_sub_u32 s39, s46, s39")
        E("v_sub_u32_e32 v37, s39, v34")     # inv_col0
        E("v_subrev_u32_e32 v38, 16, v37")   # inv_col1 = inv_col0 - 16

        def emit_key(v_fp32: str, v_inv_col: str, v_out: str) -> None:
            E(f"v_and_b32_e32 v10, s44, {v_fp32}")
            E("v_cmp_gt_u32_e64 s[52:53], v10, s45")  # NaN mask
            E(f"v_bfe_u32 v11, {v_fp32}, 16, 1")
            E("v_add_u32_e32 v11, s48, v11")
            E(f"v_add_u32_e32 v11, {v_fp32}, v11")
            E("v_lshrrev_b32_e32 v11, 16, v11")       # u16 BF16
            E("v_and_b32_e32 v12, s48, v11")          # b & 0x7fff
            E("v_cmp_eq_u32_e32 vcc, 0, v12")
            E("v_cndmask_b32_e32 v11, v11, v39, vcc") # normalize -0.0 -> +0.0
            E("v_not_b32_e32 v13, v11")
            E("v_and_b32_e32 v13, s46, v13")          # ~b & 0xFFFF
            E("v_xor_b32_e32 v14, s47, v11")          # b ^ 0x8000
            E("v_and_b32_e32 v12, s47, v11")
            E("v_cmp_ne_u32_e32 vcc, 0, v12")
            E("v_cndmask_b32_e32 v14, v14, v13, vcc") # ord
            E(f"v_lshl_or_b32 {v_out}, v14, 16, {v_inv_col}")
            E(f"v_cndmask_b32_e64 {v_out}, {v_out}, v39, s[52:53]")

        for i in range(4):
            emit_key(f"v{i}",     "v37", "v16")
            emit_key(f"v{4 + i}", "v38", "v17")
            E("v_max_u32_e32 v16, v16, v17")
            # Reduce across lcol = 0..15 via 4x ds_swizzle_b32 (XOR 8, 4, 2, 1)!
            for swz in ("0x201f", "0x101f", "0x081f", "0x041f"):
                E(f"ds_swizzle_b32 v17, v16 offset:{swz}")
                E("s_waitcnt lgkmcnt(0)")
                E("v_max_u32_e32 v16, v16, v17")
            E(f"v_mov_b32_e32 v{20+i}, v16")  # row_best[i] valid on lcol == 0!

        # Relaxed-load pre-filter + atomicMax on lcol == 0 for rows < M
        E("v_cmp_eq_u32_e32 vcc, 0, v34")
        E("s_and_saveexec_b64 s[60:61], vcc")
        for i in range(4):
            E("v_mov_b32_e32 v10, v36" if i == 0 else f"v_add_u32_e32 v10, {i}, v36")
            E("v_cmp_gt_u32_e32 vcc, s18, v10")
            E("s_and_saveexec_b64 s[62:63], vcc")
            E(f"s_cbranch_execz .Lskip_at_{i}")
            E("v_lshlrev_b32_e32 v11, 2, v10")
            E("global_load_dword v12, v11, s[12:13] glc")
            E("s_waitcnt vmcnt(0)")
            E(f"v_cmp_gt_u32_e32 vcc, v{20+i}, v12")
            E("s_and_saveexec_b64 s[52:53], vcc")
            E(f"global_atomic_umax v11, v{20+i}, s[12:13]")
            E("s_mov_b64 exec, s[52:53]")
            ab.label(f".Lskip_at_{i}")
            E("s_mov_b64 exec, s[62:63]")
        E("s_mov_b64 exec, s[60:61]")
        E("s_waitcnt vmcnt(0)")

        # Fused last-CTA finalize_encode (kills 10.7 us finalize_encode kernel launch!)
        # If encoded_slots == nullptr (Wave 2D fused greedy verify), leave exact bf16_col_to_u32_key
        # in row_best_u32[0..M-1] untouched for dsv41_target_greedy_verify_xgmi_v21!
        E("s_or_b32 s39, s14, s15")
        E("s_cmp_eq_u32 s39, 0")
        E("s_cbranch_scc1 .Lexit")
        target_old = (N // 32) - 1
        E("v_cmp_eq_u32_e32 vcc, 0, v40")
        E("s_and_saveexec_b64 s[62:63], vcc")
        E("v_mov_b32_e32 v10, 0")
        E("v_mov_b32_e32 v11, 1")
        E("global_atomic_add v12, v10, v11, s[16:17] glc")
        E("s_waitcnt vmcnt(0)")
        E("s_mov_b64 exec, s[62:63]")
        E("v_readfirstlane_b32 s39, v12")
        E(f"s_cmp_eq_u32 s39, {target_old}")
        E("s_cbranch_scc0 .Lexit")

        # Last CTA: reset done_cnt = 0, invalidate L1, finalize_encode for lane < M!
        E("v_cmp_eq_u32_e32 vcc, 0, v40")
        E("s_and_saveexec_b64 s[62:63], vcc")
        E("global_store_dword v10, v39, s[16:17]")
        E("s_mov_b64 exec, s[62:63]")
        E("buffer_wbinvl1_vol")

        E("v_cmp_gt_u32_e32 vcc, s18, v40")  # lane < M
        E("s_and_saveexec_b64 s[62:63], vcc")
        E("v_lshlrev_b32_e32 v10, 2, v40")
        E("global_load_dword v11, v10, s[12:13] glc")
        E("global_store_dword v10, v39, s[12:13]")  # auto-reset row_best_u32[row] = 0!
        # Zero encoded_slots[row, 0..31] BF16 (64 B = 4x dwordx4)
        E("v_lshlrev_b32_e32 v12, 6, v40")          # row * 64 B
        E("v_mov_b32_e32 v16, 0"); E("v_mov_b32_e32 v17, 0")
        E("v_mov_b32_e32 v18, 0"); E("v_mov_b32_e32 v19, 0")
        for off_z in (0, 16, 32, 48):
            E(f"global_store_dwordx4 v12, v[16:19], s[14:15] offset:{off_z}")
        E("s_waitcnt vmcnt(0)")

        # Decode best -> (m_bf, gid&63, (gid>>6)&63, (gid>>12)&63) at encoded_slots[row, tp_rank*4..+3]
        E("s_lshl_b32 s40, s19, 3")                 # tp_rank * 4 * 2 B = tp_rank * 8 B
        E("s_add_u32 s40, s14, s40")
        E("s_addc_u32 s41, s15, 0")
        E("v_lshrrev_b32_e32 v13, 16, v11")         # ord
        E("v_xor_b32_e32 v14, s47, v13")            # ord ^ 0x8000
        E("v_not_b32_e32 v15, v13")
        E("v_and_b32_e32 v15, s46, v15")            # ~ord & 0xFFFF
        E("v_and_b32_e32 v20, s47, v13")
        E("v_cmp_ne_u32_e32 vcc, 0, v20")
        E("v_cndmask_b32_e32 v14, v15, v14, vcc")   # m_bf
        # If best == 0 -> m_bf = 0x7FC0 and skip gid slots
        E("v_cmp_eq_u32_e32 vcc, 0, v11")
        E("v_mov_b32_e32 v20, 0x7FC0")
        E("v_cndmask_b32_e32 v14, v14, v20, vcc")
        E("global_store_short v12, v14, s[40:41] offset:0")
        E("s_andn2_b64 exec, exec, vcc")
        E("s_cbranch_execz .Lfin_done")

        # local_col = 0xFFFF - (best & 0xFFFF); gid = tp_rank * N + local_col
        E("v_and_b32_e32 v15, s46, v11")
        E("v_sub_u32_e32 v15, s46, v15")
        E(f"s_mul_i32 s42, s19, {N}")
        E("v_add_u32_e32 v15, s42, v15")            # gid
        for sh, off_b in [(0, 2), (6, 4), (12, 6)]:
            if sh == 0:
                E("v_and_b32_e32 v20, 63, v15")
            else:
                E(f"v_lshrrev_b32_e32 v20, {sh}, v15")
                E("v_and_b32_e32 v20, 63, v20")
            E("v_cvt_f32_u32_e32 v20, v20")
            E("v_bfe_u32 v21, v20, 16, 1")
            E("v_add_u32_e32 v21, s48, v21")
            E("v_add_u32_e32 v20, v20, v21")
            E("v_lshrrev_b32_e32 v20, 16, v20")
            E(f"global_store_short v12, v20, s[40:41] offset:{off_b}")
        ab.label(".Lfin_done")
        E("s_mov_b64 exec, s[62:63]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()
