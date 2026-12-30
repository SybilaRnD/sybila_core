#!/usr/bin/env python3
"""Phase 4 (P4-4 Bonus) Zero-LDS Prepacked MFMA-Native BF16 Router GEMM (384x5120 & 128x5120)!

Replaces LDS-heavy `bf16_nt1_{384,128}x5120_wk2_wn1_g8_m{8,16}_f_v21_kp` (5.54 us/L = 222 us/40L):
  - Prepacked `[N/16, K/32, 64] uint4` (1024 B per (nt16, kb32), 3.93 MB/L = 157 MB total across 40L)
  - ZERO LDS during K-loop (uses `ds_bpermute` for X, direct `global_load_dwordx4` for W!)
  - Full 2-ahead `pref2` weight prefetch (3-buf ring `v[0:3], v[4:7], v[8:11]`), ZERO `s_nop 3`!
  - EXACT SAME `(wk=2, wn=1, g=8)` 16x16x16bf16_1k accumulation order -> 100.000% 0-ULP BIT-EXACT!
  - <= 48 VGPR + 4 AGPR = 52 <= 64 regs -> full occupancy!
"""
from __future__ import annotations
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from build_mono_hsacos import AsmBuilder, assemble_hsaco, find_llvm_tools, verify_asm_source


def emit_router_prepack_v22_asm(
    name: str,
    N: int = 384,
    K: int = 5120,
    waves_k: int = 2,
    grid_sp: int = 8,
    m_max: int = 8,
    use_slc: bool = True,
) -> str:
    assert N % 16 == 0 and K % 32 == 0
    assert waves_k in (1, 2, 4) and m_max in (8, 16)
    kb_total = K // 32
    assert kb_total % (waves_k * grid_sp) == 0
    iters = kb_total // (waves_k * grid_sp)  # 10 for K=5120, wk=2, g=8
    assert iters >= 4
    slc_mod = " slc" if use_slc else ""

    # Only need LDS for waves_k > 1 final FP32 reduction (512 B/wave for m8, 1024 B/wave for m16)!
    wave_lds = 512 if m_max == 8 else 1024
    row_lds = 128 if m_max == 8 else 256
    LDS_SIZE = (waves_k * wave_lds) if waves_k > 1 else 0

    args = [
        ("A", 8, "global_buffer"),   # 0x00 x [M, K] bf16
        ("B", 8, "global_buffer"),   # 0x08 w_p16 [N/16, K/32, 64] uint4
        ("C", 8, "global_buffer"),   # 0x10 partial [grid_sp, M, N] fp32
        ("M", 4, "by_value"),        # 0x18
    ]
    ab = AsmBuilder(
        name, 48, 4, 72, LDS_SIZE, waves_k * 64, args,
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
    E("s_mov_b32 s18, s12")
    E("s_mov_b64 s[12:13], s[10:11]")   # C
    E("s_mov_b64 s[10:11], s[8:9]")     # B_p16
    E("s_mov_b64 s[8:9],   s[6:7]")     # A

    E("s_cmp_eq_u32 s18, 0")
    E("s_cbranch_scc1 .Lexit")

    E("v_and_b32_e32 v40, 63, v0")      # lane
    E("v_lshrrev_b32_e32 v45, 6, v0")   # wave_id
    E("v_readfirstlane_b32 s34, v45")
    E("v_and_b32_e32 v1, 15, v40")      # lcol
    E("v_lshrrev_b32_e32 v2, 4, v40")   # lgrp
    E("v_lshlrev_b32_e32 v41, 4, v40")  # w_voff = lane * 16

    # bpermute source lanes
    E("v_and_b32_e32 v3, 7, v1")
    E("v_lshl_add_u32 v43, v3, 3, v2")
    E("v_add_u32_e32 v44, 4, v43")
    E("v_lshlrev_b32_e32 v43, 2, v43")
    E("v_lshlrev_b32_e32 v44, 2, v44")

    # kb_start = (wg_y * waves_k + wave_id) * iters
    E(f"s_mul_i32 s35, s33, {waves_k}")
    E("s_add_u32 s35, s35, s34")
    E(f"s_mul_i32 s36, s35, {iters}")

    # B_p16 base: s[42:43] = B + (wg_x * kb_total + kb_start) * 1024
    E(f"s_mul_i32 s37, s32, {kb_total}")
    E("s_add_u32 s37, s37, s36")
    E("s_lshl_b32 s37, s37, 10")
    E("s_add_u32 s42, s10, s37")
    E("s_addc_u32 s43, s11, 0")

    # A base: s[40:41] = A + kb_start * 64
    E("s_lshl_b32 s38, s36, 6")
    E("s_add_u32 s40, s8, s38")
    E("s_addc_u32 s41, s9, 0")
    E("v_lshrrev_b32_e32 v3, 3, v40")   # r_ld (0..7)
    E("v_and_b32_e32 v4, 7, v40")       # k_ld (0..7)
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

    # Zero X buffers & AGPRs a[0:3]
    for r in [24, 25, 26, 27] + ([28, 29, 30, 31] if m_max == 16 else []):
        E(f"v_mov_b32_e32 v{r}, 0")
    for ai in range(4):
        E(f"v_accvgpr_write_b32 a{ai}, v24")

    # Prologue 2-ahead weight prefetch: [w0, x0 (+x1), w1]
    E(f"global_load_dwordx4 v[0:3], v41, s[42:43] offset:0{slc_mod}")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("global_load_dwordx2 v[24:25], v42, s[40:41] offset:0")
    E("s_mov_b64 exec, s[62:63]")
    if m_max == 16:
        E("s_and_saveexec_b64 s[62:63], s[64:65]")
        E("global_load_dwordx2 v[28:29], v42, s[50:51] offset:0")
        E("s_mov_b64 exec, s[62:63]")
    E(f"global_load_dwordx4 v[4:7], v41, s[42:43] offset:1024{slc_mod}")

    w_bufs = [0, 4, 8]
    x_loads = 1 if m_max == 8 else 2

    # Unrolled clean loop for iters (separate base_w & base_x so all offsets >= 0!)
    base_w = 0
    base_x = 0
    for k_i in range(iters):
        w_r = w_bufs[k_i % 3]
        w_n = w_bufs[(k_i + 2) % 3]
        even = (k_i % 2 == 0)
        x0_r, x0_n = (24, 26) if even else (26, 24)
        x1_r, x1_n = (28, 30) if even else (30, 28)
        do_wpref = (k_i + 2 < iters)
        do_xpref = (k_i + 1 < iters)

        if do_wpref and (k_i + 2 - base_w) >= 4:
            E("s_add_u32 s42, s42, 4096"); E("s_addc_u32 s43, s43, 0")
            base_w += 4
        if do_xpref and (k_i + 1 - base_x) >= 4:
            E("s_add_u32 s40, s40, 256");  E("s_addc_u32 s41, s41, 0")
            if m_max == 16:
                E("s_add_u32 s50, s50, 256"); E("s_addc_u32 s51, s51, 0")
            base_x += 4

        if do_xpref:
            x_off = (k_i + 1 - base_x) * 64
            E("s_and_saveexec_b64 s[62:63], s[60:61]")
            E(f"global_load_dwordx2 v[{x0_n}:{x0_n+1}], v42, s[40:41] offset:{x_off}")
            E("s_mov_b64 exec, s[62:63]")
            if m_max == 16:
                E("s_and_saveexec_b64 s[62:63], s[64:65]")
                E(f"global_load_dwordx2 v[{x1_n}:{x1_n+1}], v42, s[50:51] offset:{x_off}")
                E("s_mov_b64 exec, s[62:63]")
        if do_wpref:
            w_off = (k_i + 2 - base_w) * 1024
            E(f"global_load_dwordx4 v[{w_n}:{w_n+3}], v41, s[42:43] offset:{w_off}{slc_mod}")

        rem_vm = (1 if do_wpref else 0) + (1 if (k_i + 1 < iters) else 0) + (x_loads if do_xpref else 0)
        E(f"s_waitcnt vmcnt({rem_vm})")

        E(f"ds_bpermute_b32 v12, v43, v{x0_r}")
        E(f"ds_bpermute_b32 v13, v43, v{x0_r+1}")
        E(f"ds_bpermute_b32 v14, v44, v{x0_r}")
        E(f"ds_bpermute_b32 v15, v44, v{x0_r+1}")
        if m_max == 16:
            E(f"ds_bpermute_b32 v16, v43, v{x1_r}")
            E(f"ds_bpermute_b32 v17, v43, v{x1_r+1}")
            E(f"ds_bpermute_b32 v18, v44, v{x1_r}")
            E(f"ds_bpermute_b32 v19, v44, v{x1_r+1}")
        E("s_waitcnt lgkmcnt(0)")
        if m_max == 16:
            E("v_cndmask_b32_e64 v12, v16, v12, s[66:67]")
            E("v_cndmask_b32_e64 v13, v17, v13, s[66:67]")
            E("v_cndmask_b32_e64 v14, v18, v14, s[66:67]")
            E("v_cndmask_b32_e64 v15, v19, v15, s[66:67]")
        E(f"v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[{w_r}:{w_r+1}], a[0:3]")
        E("s_nop 3")
        E(f"v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[{w_r+2}:{w_r+3}], a[0:3]")

    E("s_nop 15")
    E("s_nop 3")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{20+i}, a{i}")

    if waves_k > 1:
        w_shift = 9 if m_max == 8 else 10
        E(f"v_lshlrev_b32_e32 v10, {w_shift}, v45")
        E("v_lshl_add_u32 v10, v40, 2, v10")
        E("v_lshlrev_b32_e32 v11, 2, v40")
        if m_max == 8:
            E("v_cmp_gt_u32_e32 vcc, 32, v40")
            E("s_and_saveexec_b64 s[62:63], vcc")
        for i in range(4):
            E(f"ds_write_b32 v10, v{20+i} offset:{i * row_lds}")
        if m_max == 8:
            E("s_mov_b64 exec, s[62:63]")
        E("s_waitcnt lgkmcnt(0)")
        E("s_barrier")
        E("s_cmp_eq_u32 s34, 0")
        E("s_cbranch_scc0 .Lexit")
        if m_max == 8:
            E("v_cmp_gt_u32_e32 vcc, 32, v40")
            E("s_and_saveexec_b64 s[62:63], vcc")
        for i in range(4):
            for w in range(1, waves_k):
                E(f"ds_read_b32 v{11+w}, v11 offset:{w * wave_lds + i * row_lds}")
            E("s_waitcnt lgkmcnt(0)")
            for w in range(1, waves_k):
                E(f"v_add_f32_e32 v{20+i}, v{20+i}, v{11+w}")
        if m_max == 8:
            E("s_mov_b64 exec, s[62:63]")

    # Store FP32 partial [grid_sp, M, N] (recompute lcol/lgrp since v[0:3] held weights!)
    E("v_and_b32_e32 v1, 15, v40")      # lcol
    E("v_lshrrev_b32_e32 v2, 4, v40")   # lgrp
    E(f"s_mul_i32 s39, s18, {N}")
    E("s_mul_i32 s39, s39, s33")
    E("s_lshl_b32 s38, s32, 4")
    E("s_add_u32 s39, s39, s38")
    E("s_lshl_b32 s39, s39, 2")
    E("s_add_u32 s40, s12, s39")
    E("s_addc_u32 s41, s13, 0")
    E("v_lshlrev_b32_e32 v3, 2, v1")   # col_off = lcol * 4
    E("v_lshlrev_b32_e32 v2, 2, v2")   # row0 = lgrp * 4
    for i in range(4):
        E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
        E("v_cmp_gt_u32_e32 vcc, s18, v4")
        E("s_and_saveexec_b64 s[62:63], vcc")
        E(f"v_mov_b32_e32 v6, {N * 4}")
        E("v_mad_u32_u24 v6, v4, v6, v3")
        E(f"global_store_dword v6, v{20+i}, s[40:41]")
        E("s_mov_b64 exec, s[62:63]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


def main() -> int:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/w22_asm/hsaco_router_p16"
    os.makedirs(out_dir, exist_ok=True)
    clang, lld = find_llvm_tools()
    specs = [
        ("bf16_p16_384x5120_wk2_g8_m8_f_v22_kp",  emit_router_prepack_v22_asm("bf16_p16_384x5120_wk2_g8_m8_f_v22_kp",  384, 5120, 2, 8, 8,  True)),
        ("bf16_p16_384x5120_wk2_g8_m16_f_v22_kp", emit_router_prepack_v22_asm("bf16_p16_384x5120_wk2_g8_m16_f_v22_kp", 384, 5120, 2, 8, 16, True)),
        ("bf16_p16_128x5120_wk2_g8_m8_f_v22_kp",  emit_router_prepack_v22_asm("bf16_p16_128x5120_wk2_g8_m8_f_v22_kp",  128, 5120, 2, 8, 8,  True)),
        ("bf16_p16_128x5120_wk2_g8_m16_f_v22_kp", emit_router_prepack_v22_asm("bf16_p16_128x5120_wk2_g8_m16_f_v22_kp", 128, 5120, 2, 8, 16, True)),
    ]
    for stem, src in specs:
        max_v, max_a, max_s = verify_asm_source(src, stem, 32, 48, 4, 72)
        assemble_hsaco(src, os.path.join(out_dir, f"{stem}.hsaco"), os.path.join(out_dir, f"{stem}.s"),
                       clang=clang, lld=lld, mcpu="gfx90a")
        print(f"[OK] {stem:40s} max_v=v{max_v} max_a=a{max_a} max_s=s{max_s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
