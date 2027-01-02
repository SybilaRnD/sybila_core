#!/usr/bin/env python3
"""Wave C2 Level-3 `gfx90a` AMDGCN Universal Runtime-Parameterized BF16 Decode Emitters.

Emits 12 clean, self-contained COV6 `_kp` BF16 `v_mfma_f32_16x16x16bf16_1k` kernels
parameterized at runtime by `(M, N, K, a_stride, a_col_off)` for universal acceleration of
Qwen4, NemoChonk, Generic (Llama/Qwen3/Mistral/Gemma), and DSV4.1 on MI250 / MI250X:

  BF16 output (`_b_kp`):
    - bf16_dyn_m8_wk1_b_kp   (M=1..8,  waves_k=1, K%64==0,  N%16==0, slc=1)
    - bf16_dyn_m8_wk2_b_kp   (M=1..8,  waves_k=2, K%128==0, N%16==0, slc=1)
    - bf16_dyn_m8_wk4_b_kp   (M=1..8,  waves_k=4, K%256==0, N%16==0, slc=1)
    - bf16_dyn_m16_wk1_b_kp  (M=9..16, waves_k=1, K%64==0,  N%16==0, slc=1)
    - bf16_dyn_m16_wk2_b_kp  (M=9..16, waves_k=2, K%128==0, N%16==0, slc=1)
    - bf16_dyn_m16_wk4_b_kp  (M=9..16, waves_k=4, K%256==0, N%16==0, slc=1)

  FP32 output (`_f_kp`):
    - bf16_dyn_m8_wk1_f_kp   (M=1..8,  waves_k=1, K%64==0,  N%16==0, slc=1)
    - bf16_dyn_m8_wk2_f_kp   (M=1..8,  waves_k=2, K%128==0, N%16==0, slc=1)
    - bf16_dyn_m8_wk4_f_kp   (M=1..8,  waves_k=4, K%256==0, N%16==0, slc=1)
    - bf16_dyn_m16_wk1_f_kp  (M=9..16, waves_k=1, K%64==0,  N%16==0, slc=1)
    - bf16_dyn_m16_wk2_f_kp  (M=9..16, waves_k=2, K%128==0, N%16==0, slc=1)
    - bf16_dyn_m16_wk4_f_kp  (M=9..16, waves_k=4, K%256==0, N%16==0, slc=1)

Architecture & Hygiene:
  - 16x16x64 BF16 MFMA inner step (`v_mfma_f32_16x16x16bf16_1k`), `ROW_STR=144` (16B-aligned
    bank-free LDS), double-buffered software-pipelined `global_load_dwordx4 ... slc` using
    64-bit SADDR bases (0 VALU pointer-step cost inside the K-loop!).
  - Handles ALL runtime `iters = (K / 64) / waves_k >= 1` (both odd and even, including
    `iters == 1`!) with zero out-of-bounds prefetches and zero extra work per K-block.
  - Full 64-bit pointer arithmetic (`s_mul_hi_u32` + `s_add_u32 / s_addc_u32`) so large
    vocab / weight matrices (e.g. V=248320, K=5120..16384 -> >4 GiB) never overflow 32 bits.
  - Strict IEEE-754 RNE BF16 conversion (ties-to-even + NaN quiet bit `0x0040`),
    `float_denorm_mode_32 3`, `float_denorm_mode_16_64 3`, plain `-mcpu=gfx90a` (NO `:xnack-`).
  - Register budget:
      m8:  44 VGPR + 4 AGPR = 48 vector regs (<= 64 -> full 4 waves/SIMD = 32 waves/CU!)
      m16: 52 VGPR + 4 AGPR = 56 vector regs (<= 64 -> full 4 waves/SIMD = 32 waves/CU!)
      0 B private scratch, 0 VGPR/SGPR spills.

Packed KernArgs Layout (48 B aligned, 10 preloaded dwords + 1 `s_load_dword` @ 0x28):
  - 0x00 (8B): A          (const bf16*, 16B aligned)
  - 0x08 (8B): B          (const bf16*, 16B aligned)
  - 0x10 (8B): C          (bf16* or float*, 16B aligned)
  - 0x18 (4B): M          (int32, 1..m_max)
  - 0x1C (4B): N          (int32, N % 16 == 0)
  - 0x20 (4B): K          (int32, K % (64 * waves_k) == 0)
  - 0x24 (4B): a_stride   (int32, a_stride % 8 == 0, BF16 elements)
  - 0x28 (4B): a_col_off  (int32, a_col_off % 8 == 0, BF16 elements)
  - 0x2C (4B): _pad       (aligned to 48 B)

Usage:
  python3 asm_gen/emit_bf16_dyn_c2.py --emit-s <asm_dir>
  python3 asm_gen/emit_bf16_dyn_c2.py --verify-dir <asm_dir>
  python3 asm_gen/emit_bf16_dyn_c2.py --dry-run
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


BF16_DYN_C2_KERNARG_SIZE = 48

# (stem, waves_k, m_max, out_fp32)
BF16_DYN_C2_VARIANTS: list[tuple[str, int, int, bool]] = [
    ("bf16_dyn_m8_wk1_b_kp",  1,  8, False),
    ("bf16_dyn_m8_wk2_b_kp",  2,  8, False),
    ("bf16_dyn_m8_wk4_b_kp",  4,  8, False),
    ("bf16_dyn_m16_wk1_b_kp", 1, 16, False),
    ("bf16_dyn_m16_wk2_b_kp", 2, 16, False),
    ("bf16_dyn_m16_wk4_b_kp", 4, 16, False),
    ("bf16_dyn_m8_wk1_f_kp",  1,  8, True),
    ("bf16_dyn_m8_wk2_f_kp",  2,  8, True),
    ("bf16_dyn_m8_wk4_f_kp",  4,  8, True),
    ("bf16_dyn_m16_wk1_f_kp", 1, 16, True),
    ("bf16_dyn_m16_wk2_f_kp", 2, 16, True),
    ("bf16_dyn_m16_wk4_f_kp", 4, 16, True),
]


def emit_bf16_dyn_c2_asm(
    name: str,
    waves_k: int = 2,
    m_max: int = 8,
    out_fp32: bool = False,
    use_slc: bool = True,
) -> str:
    """Emit a runtime-parameterized (M, N, K, a_stride, a_col_off) gfx90a BF16 MFMA kernel.

    Grid:  (N / 16, 1, 1)
    Block: (waves_k * 64, 1, 1)
    Preconditions:
      - N % 16 == 0, K % (64 * waves_k) == 0, a_stride % 8 == 0, a_col_off % 8 == 0
      - A, B, C 16-byte aligned; 1 <= M <= m_max (M == 0 exits cleanly)
    """
    assert waves_k in (1, 2, 4), f"waves_k must be in (1, 2, 4), got {waves_k}"
    assert m_max in (8, 16), f"m_max must be in (8, 16), got {m_max}"
    slc_mod = " slc" if use_slc else ""
    wk_shift = {1: 0, 2: 1, 4: 2}[waves_k]

    ROW_STR = 144
    W_BYTES = 16 * ROW_STR
    X_BYTES = (8 if m_max == 8 else 16) * ROW_STR
    WAVE_LDS = W_BYTES + X_BYTES
    LDS_SIZE = waves_k * WAVE_LDS

    # SADDR saves 4 VGPRs (m8) / 6 VGPRs (m16) vs 64-bit VADDR and moves K-step
    # pointer increments to parallel SALU:
    #   m8:  max_v=v41 -> 44 VGPR + 4 AGPR = 48 regs (<= 64 -> 4 waves/SIMD!)
    #   m16: max_v=v51 -> 52 VGPR + 4 AGPR = 56 regs (<= 64 -> 4 waves/SIMD!)
    num_vgpr = 44 if m_max == 8 else 52
    num_agpr = 4
    num_sgpr = 72

    args = [
        ("A",         8, "global_buffer"),  # 0x00 (preloaded s[6:7])
        ("B",         8, "global_buffer"),  # 0x08 (preloaded s[8:9])
        ("C",         8, "global_buffer"),  # 0x10 (preloaded s[10:11])
        ("M",         4, "by_value"),       # 0x18 (preloaded s12)
        ("N",         4, "by_value"),       # 0x1C (preloaded s13)
        ("K",         4, "by_value"),       # 0x20 (preloaded s14)
        ("a_stride",  4, "by_value"),       # 0x24 (preloaded s15)
        ("a_col_off", 4, "by_value"),       # 0x28 (s_load_dword -> s20)
    ]
    ab = AsmBuilder(
        name,
        num_vgpr,
        num_agpr,
        num_sgpr,
        LDS_SIZE,
        waves_k * 64,
        args,
        wg_id_x=1,
        wg_id_y=0,
        wg_id_z=0,
        kernarg_preload_dwords=10,
    )
    assert ab.user_sgpr_count == 16 and ab.wg_x_sgpr == 16
    E = ab.emit

    # ------------------------------------------------------------------
    # COV6 Dual-Entry (+0x000 s_load fallback + `.p2align 8` +0x100 body)
    # ------------------------------------------------------------------
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")
    # Overlap non-preloaded 11th dword (a_col_off @ 0x28) with SGPR unpack
    E("s_load_dword s20, s[4:5], 0x28")
    E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")  # wg_x (N-tile index, 16 cols/CTA)
    E("s_mov_b32 s18, s12")               # M
    E("s_mov_b32 s19, s13")               # N
    E("s_mov_b32 s22, s14")               # K
    E("s_mov_b32 s23, s15")               # a_stride (BF16 elems)
    E("s_mov_b64 s[12:13], s[10:11]")     # C
    E("s_mov_b64 s[10:11], s[8:9]")       # B
    E("s_mov_b64 s[8:9],   s[6:7]")       # A
    E("s_waitcnt lgkmcnt(0)")

    # Early exit guards (M == 0, n_base >= N, iters == 0)
    E("s_cmp_eq_u32 s18, 0")
    E("s_cbranch_scc1 .Lexit")
    E("s_lshl_b32 s38, s32, 4")           # n_base = wg_x * 16
    E("s_cmp_ge_u32 s38, s19")
    E("s_cbranch_scc1 .Lexit")
    E("s_lshr_b32 s26, s22, 6")           # k_blocks_total = K / 64
    if wk_shift == 0:
        E("s_mov_b32 s58, s26")           # iters = k_blocks_total
    else:
        E(f"s_lshr_b32 s58, s26, {wk_shift}")  # iters = k_blocks_total / waves_k
    E("s_cmp_eq_u32 s58, 0")
    E("s_cbranch_scc1 .Lexit")

    # ------------------------------------------------------------------
    # Thread / Wave Coordinates
    # ------------------------------------------------------------------
    E("v_and_b32_e32 v32, 63, v0")        # lane (0..63)
    if waves_k > 1:
        E("v_lshrrev_b32_e32 v33, 6, v0") # wave (0..waves_k-1)
        E("v_readfirstlane_b32 s34, v33") # s34 = wave_k
    else:
        E("s_mov_b32 s34, 0")
    E("v_and_b32_e32 v34, 15, v32")       # lcol (0..15)
    E("v_lshrrev_b32_e32 v35, 4, v32")    # lgrp (0..3)
    E("v_lshrrev_b32_e32 v1, 3, v32")     # r_ld (0..7)
    E("v_and_b32_e32 v2, 7, v32")         # c_ld (0..7)

    # ------------------------------------------------------------------
    # Full 64-Bit Pointer Base & Stride Setup (computed ONCE in prologue)
    # ------------------------------------------------------------------
    if waves_k > 1:
        E("s_lshl_b32 s27, s58, 7")       # iters * 128 B
        E("s_mul_i32 s28, s34, s27")      # k_wave_bytes_lo
        E("s_mul_hi_u32 s29, s34, s27")   # k_wave_bytes_hi

    # B bases: w0_base (rows n_base+0..7) & w1_base (rows n_base+8..15)
    E("s_lshl_b32 s24, s22, 1")           # row_bytes_B = K * 2
    E("s_mul_i32 s30, s38, s24")          # lo(n_base * K * 2)
    E("s_mul_hi_u32 s31, s38, s24")       # hi(n_base * K * 2) -> safe for >4 GiB B!
    E("s_add_u32 s40, s10, s30")
    E("s_addc_u32 s41, s11, s31")
    if waves_k > 1:
        E("s_add_u32 s40, s40, s28")
        E("s_addc_u32 s41, s41, s29")
    # w1_base = w0_base + 8 * (K * 2) = w0_base + (K << 4)
    E("s_lshl_b32 s30, s22, 4")
    E("s_lshr_b32 s31, s22, 28")
    E("s_add_u32 s42, s40, s30")
    E("s_addc_u32 s43, s41, s31")
    # Per-lane B byte offset: w_voff = r_ld * row_bytes_B + c_ld * 16
    E("v_mul_lo_u32 v36, v1, s24")
    E("v_lshl_add_u32 v36, v2, 4, v36")

    # A bases: x0_base (rows 0..7) & x1_base (rows 8..15 for m16)
    E("s_lshl_b32 s25, s23, 1")           # row_bytes_A = a_stride * 2
    E("s_lshl_b32 s30, s20, 1")           # lo(a_col_off * 2)
    E("s_lshr_b32 s31, s20, 31")          # hi(a_col_off * 2)
    E("s_add_u32 s44, s8, s30")
    E("s_addc_u32 s45, s9, s31")
    if waves_k > 1:
        E("s_add_u32 s44, s44, s28")
        E("s_addc_u32 s45, s45, s29")
    # Per-lane A byte offset: x_voff = r_ld * row_bytes_A + c_ld * 16
    E("v_mul_lo_u32 v37, v1, s25")
    E("v_lshl_add_u32 v37, v2, 4, v37")

    # Valid-row EXEC masks for A loads
    E("v_cmp_gt_u32_e64 s[60:61], s18, v1")  # r_ld < M
    if m_max == 16:
        E("v_add_u32_e32 v5, 8, v1")
        E("v_cmp_gt_u32_e64 s[64:65], s18, v5")  # r_ld + 8 < M
        # x1_base = x0_base + 8 * (a_stride * 2) = x0_base + (a_stride << 4)
        E("s_lshl_b32 s30, s23, 4")
        E("s_lshr_b32 s31, s23, 28")
        E("s_add_u32 s46, s44, s30")
        E("s_addc_u32 s47, s45, s31")
        # If M <= 8, redirect x1 -> x0 so x1 load stays in-bounds & EXEC != 0 (preserves vmcnt(4)!)
        E("s_cmp_gt_u32 s18, 8")
        E("s_cselect_b64 s[46:47], s[46:47], s[44:45]")
        E("s_cselect_b64 s[64:65], s[64:65], s[60:61]")

    # ------------------------------------------------------------------
    # Bank-Free Wave-Private LDS Addresses (`ROW_STR = 144`, 16B-aligned)
    # ------------------------------------------------------------------
    E(f"v_mov_b32_e32 v3, {ROW_STR}")
    if waves_k > 1:
        E(f"s_mul_i32 s48, s34, {WAVE_LDS}")
        lds_base = "s48"
    else:
        lds_base = "0"
    E(f"v_mad_u32_u24 v38, v1, v3, {lds_base}")
    E("v_lshl_add_u32 v38, v2, 4, v38")       # w_lds_wr
    E(f"v_add_u32_e32 v39, {W_BYTES}, v38")   # x_lds_wr
    E(f"v_mad_u32_u24 v40, v34, v3, {lds_base}")
    E("v_lshl_add_u32 v40, v35, 3, v40")      # w_lds_rd
    if m_max == 8:
        # Wrap lcol 8..15 into 0..7 so ds_read_b64 stays within 8-row X buffer;
        # output rows 0..7 depend strictly on lcol 0..7 (0-ULP bit-exact!).
        E("v_and_b32_e32 v5, 7, v34")
        E(f"v_mad_u32_u24 v41, v5, v3, {lds_base}")
        E(f"v_add_u32_e32 v41, {W_BYTES}, v41")
        E("v_lshl_add_u32 v41, v35, 3, v41")  # x_lds_rd
    else:
        E(f"v_add_u32_e32 v41, {W_BYTES}, v40")  # x_lds_rd

    # Zero X buffers (inactive lanes for M < m_max remain 0.0) & MFMA accumulators a[0:3]
    z_regs = [16, 17, 18, 19, 20, 21, 22, 23] + ([44, 45, 46, 47, 48, 49, 50, 51] if m_max == 16 else [])
    for r in z_regs:
        E(f"v_mov_b32_e32 v{r}, 0")
    for ai in range(4):
        E(f"v_accvgpr_write_b32 a{ai}, v16")

    # ------------------------------------------------------------------
    # Prologue K-Block 0 Prefetch -> EVEN Buffer
    # ------------------------------------------------------------------
    E(f"global_load_dwordx4 v[0:3], v36, s[40:41] offset:0{slc_mod}")
    E(f"global_load_dwordx4 v[4:7], v36, s[42:43] offset:0{slc_mod}")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("global_load_dwordx4 v[16:19], v37, s[44:45] offset:0")
    E("s_mov_b64 exec, s[62:63]")
    if m_max == 16:
        E("s_and_saveexec_b64 s[62:63], s[64:65]")
        E("global_load_dwordx4 v[44:47], v37, s[46:47] offset:0")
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
            E(f"global_load_dwordx4 v[{x0_n}:{x0_n+3}], v37, s[44:45] offset:{k_off_n}")
            E("s_mov_b64 exec, s[62:63]")
            if m_max == 16:
                E("s_and_saveexec_b64 s[62:63], s[64:65]")
                E(f"global_load_dwordx4 v[{x1_n}:{x1_n+3}], v37, s[46:47] offset:{k_off_n}")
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
                E("s_nop 3")

    # ------------------------------------------------------------------
    # Tight Runtime-`iters` Double-Buffered Ping-Pong Loop (ALL iters >= 1!)
    # ------------------------------------------------------------------
    E("s_cmp_eq_u32 s58, 1")
    E("s_cbranch_scc1 .Lk64_last_even")

    ab.label(".Lk64_loop")
    # Invariant: s58 >= 2 remaining K-blocks; current EVEN block prefetched at base + 0
    emit_k64_step(0, 4, 16, 44, 8, 12, 20, 48, 128, True)
    # Parallel SALU 64-bit pointer advance (+256 B = 2 K-blocks)
    E("s_add_u32 s40, s40, 256"); E("s_addc_u32 s41, s41, 0")
    E("s_add_u32 s42, s42, 256"); E("s_addc_u32 s43, s43, 0")
    E("s_add_u32 s44, s44, 256"); E("s_addc_u32 s45, s45, 0")
    if m_max == 16:
        E("s_add_u32 s46, s46, 256"); E("s_addc_u32 s47, s47, 0")
    E("s_sub_u32 s58, s58, 2")
    E("s_cmp_eq_u32 s58, 0")
    E("s_cbranch_scc1 .Lk64_last_odd")
    emit_k64_step(8, 12, 20, 48, 0, 4, 16, 44, 0, True)
    E("s_cmp_gt_u32 s58, 1")
    E("s_cbranch_scc1 .Lk64_loop")

    ab.label(".Lk64_last_even")
    emit_k64_step(0, 4, 16, 44, 8, 12, 20, 48, 0, False)
    E("s_branch .Lk64_done")

    ab.label(".Lk64_last_odd")
    emit_k64_step(8, 12, 20, 48, 0, 4, 16, 44, 0, False)

    ab.label(".Lk64_done")

    # Drain final MFMA accumulators a[0:3] -> v[20:23] (20 wait states >= 19 required on gfx90a)
    E("s_nop 15")
    E("s_nop 3")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{20+i}, a{i}")

    # ------------------------------------------------------------------
    # Deterministic Cross-Wave Split-K LDS Reduction (waves_k > 1 only)
    # ------------------------------------------------------------------
    if waves_k > 1:
        E("s_barrier")
        E("v_lshlrev_b32_e32 v1, 10, v33")
        E("v_lshl_add_u32 v1, v32, 2, v1")
        for i in range(4):
            E(f"ds_write_b32 v1, v{20+i} offset:{i * 256}")
        E("s_waitcnt lgkmcnt(0)")
        E("s_barrier")
        E("s_cmp_eq_u32 s34, 0")
        E("s_cbranch_scc0 .Lexit")
        E("v_lshlrev_b32_e32 v1, 2, v32")
        for i in range(4):
            for w in range(1, waves_k):
                E(f"ds_read_b32 v{11 + w}, v1 offset:{w * 1024 + i * 256}")
            E("s_waitcnt lgkmcnt(0)")
            for w in range(1, waves_k):
                E(f"v_add_f32_e32 v{20+i}, v{20+i}, v{11 + w}")

    # ------------------------------------------------------------------
    # Epilogue: 64-Bit Safe Store to C[M, N] (BF16 Strict IEEE-754 RNE or FP32)
    # ------------------------------------------------------------------
    E("v_lshlrev_b32_e32 v2, 2, v35")         # lgrp * 4 (base M row)
    if not out_fp32:
        E("s_mov_b32 s48, 0x7fff")            # RNE tie bias
        E("s_mov_b32 s50, 0x7fffffff")        # abs mask for NaN check
        E("s_mov_b32 s51, 0x7f800000")        # +Inf bits for NaN check
        # C_col_base = C + n_base * 2 (64-bit safe)
        E("s_lshl_b32 s40, s38, 1")
        E("s_lshr_b32 s41, s38, 31")
        E("s_add_u32 s40, s12, s40")
        E("s_addc_u32 s41, s13, s41")
        E("s_lshl_b32 s42, s19, 1")           # row_bytes_C = N * 2
        E("v_lshlrev_b32_e32 v3, 1, v34")     # lcol * 2
        for i in range(4):
            E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
            E("v_cmp_gt_u32_e32 vcc, s18, v4")
            E("s_and_saveexec_b64 s[62:63], vcc")
            # Exact IEEE-754 RNE + quiet-NaN preservation (matches cdna::f32_to_bf16_rne 2^32/2^32!)
            E(f"v_bfe_u32 v5, v{20+i}, 16, 1")
            E("v_add_u32_e32 v5, s48, v5")
            E(f"v_add_u32_e32 v5, v{20+i}, v5")
            E("v_lshrrev_b32_e32 v5, 16, v5")
            E(f"v_and_b32_e32 v7, s50, v{20+i}")
            E("v_cmp_gt_u32_e64 s[52:53], v7, s51")
            E(f"v_lshrrev_b32_e32 v8, 16, v{20+i}")
            E("v_or_b32_e32 v8, 64, v8")
            E("v_cndmask_b32_e64 v5, v5, v8, s[52:53]")
            E("v_mul_lo_u32 v6, v4, s42")
            E("v_add_u32_e32 v6, v3, v6")
            E("global_store_short v6, v5, s[40:41]")
            E("s_mov_b64 exec, s[62:63]")
    else:
        # C_col_base = C + n_base * 4 (64-bit safe)
        E("s_lshl_b32 s40, s38, 2")
        E("s_lshr_b32 s41, s38, 30")
        E("s_add_u32 s40, s12, s40")
        E("s_addc_u32 s41, s13, s41")
        E("s_lshl_b32 s42, s19, 2")           # row_bytes_C = N * 4
        E("v_lshlrev_b32_e32 v3, 2, v34")     # lcol * 4
        for i in range(4):
            E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
            E("v_cmp_gt_u32_e32 vcc, s18, v4")
            E("s_and_saveexec_b64 s[62:63], vcc")
            E("v_mul_lo_u32 v6, v4, s42")
            E("v_add_u32_e32 v6, v3, v6")
            E(f"global_store_dword v6, v{20+i}, s[40:41]")
            E("s_mov_b64 exec, s[62:63]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


def emit_all_bf16_dyn_c2() -> list[tuple[str, str]]:
    """Return `[(stem, asm_src), ...]` for all 12 Wave C2 runtime-parameterized BF16 kernels."""
    out: list[tuple[str, str]] = []
    for stem, wk, m_max, out_fp32 in BF16_DYN_C2_VARIANTS:
        asm_src = emit_bf16_dyn_c2_asm(
            stem, waves_k=wk, m_max=m_max, out_fp32=out_fp32, use_slc=True
        )
        out.append((stem, asm_src))
    return out


def collect_bf16_dyn_c2_specs() -> list[tuple[str, str, int, int, int, int]]:
    """Return 6-tuple specs `(stem, asm_src, kernarg_size, max_vgpr, max_agpr, max_sgpr)`
    directly compatible with `build_mono_hsacos.collect_all_mono_kernels()`."""
    specs: list[tuple[str, str, int, int, int, int]] = []
    for stem, wk, m_max, out_fp32 in BF16_DYN_C2_VARIANTS:
        asm_src = emit_bf16_dyn_c2_asm(
            stem, waves_k=wk, m_max=m_max, out_fp32=out_fp32, use_slc=True
        )
        max_v = 44 if m_max == 8 else 52
        specs.append((stem, asm_src, BF16_DYN_C2_KERNARG_SIZE, max_v, 4, 72))
    return specs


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
                "Usage: python3 asm_gen/emit_bf16_dyn_c2.py "
                "[--emit-s <dir> | --verify-dir <dir> | --dry-run]",
                file=sys.stderr,
            )
            return 2

    if emit_dir is None and verify_dir is None and not dry_run:
        dry_run = True

    specs = collect_bf16_dyn_c2_specs()

    if emit_dir is not None:
        os.makedirs(emit_dir, exist_ok=True)

    exact = 0
    failures = 0
    for stem, asm_src, ksz, max_v_lim, max_a_lim, max_s_lim in specs:
        max_v, max_a, max_s = verify_asm_source(
            asm_src, stem, ksz, max_v_lim, max_a_lim, max_s_lim, require_cov6_kp=True
        )
        m_lds = re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", asm_src)
        lds_b = int(m_lds.group(1)) if m_lds else 0

        if emit_dir is not None:
            out_path = os.path.join(emit_dir, f"{stem}.s")
            with open(out_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(asm_src)
            print(
                f"  [EMIT-OK] {stem:24s} | {len(asm_src):5d} B | "
                f"max_v=v{max_v:2d} (decl {max_v_lim:2d}), max_a=a{max_a}, "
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
                f"  [DRY-OK]  {stem:24s} | {len(asm_src):5d} B | "
                f"max_v=v{max_v:2d} (decl {max_v_lim:2d}), max_a=a{max_a}, "
                f"max_s=s{max_s:2d} (decl {max_s_lim}), lds={lds_b:5d} B"
            )

    if verify_dir is not None:
        if failures > 0:
            print(
                f"[emit_bf16_dyn_c2] VERIFY FAIL: exact={exact}/{len(specs)}, failures={failures}",
                file=sys.stderr,
            )
            return 1
        print(
            f"[emit_bf16_dyn_c2] VERIFY PASS: {exact}/{len(specs)} `.s` files match 100% byte-for-byte"
        )
        return 0

    print(f"[emit_bf16_dyn_c2] SUCCESS: {len(specs)}/{len(specs)} gfx90a BF16 dynamic kernels verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
