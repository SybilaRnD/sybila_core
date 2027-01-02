#!/usr/bin/env python3
"""Wave C4 Level-3 AMDGCN (gfx90a / CDNA2) Long-Context MLA Microkernel Emitters.

100% self-contained offline Python 3 generator (ZERO external dependencies, ZERO Python
at CMake build or runtime) emitting 2 hand-assembled COV6 `_kp` AMDGCN microkernels
targeting MI250 / MI250X (`-mcpu=gfx90a`, NO `:xnack-`, strict IEEE-754 RNE, FTZ=0,
0 B private scratch, 0 VGPR/SGPR spills, MI200 ISA Table 26 hazard-safe):

  1. `dsv41_c4_mla_idx_logits_t1_kp.s`:
     - `sybila_mla_decode_indexer_logits` when `rows == 1`, `next_n == 1`,
       `block_size == 32`, `ctx_per_row == 1`, `stride_q_h == 128`,
       `stride_kv_blk == 4096`, `stride_sc_blk == 32`.
     - 4-wave (256-thread) persistent CTA where ALL 4 waves work 100% independently on
       4 separate 16-key sub-blocks (64 keys/CTA-iter = 2 full 32-token blocks) with
       ZERO `s_barrier` in the entire kernel!
     - Prologue caches all 32 heads x 128 dims of `q_fp8` unpacked to normal FP16 in
       `v[0:31]` + wave-private 128 B LDS copy of `weights[32]`.
     - Branchless 256/256-matching OCP FP8 E4M3FN -> normal FP16 unpack via
       `v_and_or_b32` + 1-cycle `v_pk_mul_f16(..., 256.0h)` (FTZ=0 preserves all 14
       E4M3FN subnormals exactly into normal FP16 >= 2^-9!).
     - 1-ahead software-pipelined coalesced 16B `global_load_dwordx4 ... slc` (2048 B
       per wave = 8 x 256 B tiled chunks) + `lgrp == 0` `global_load_dword ... slc`
       (`kv_sc`), staged through wave-private 2 KiB LDS (`4 * 2176 B = 8704 B` total),
       16 x `v_mfma_f32_16x16x16f16`, ReLU * weight, 3 x `ds_bpermute_b32` 4-`lgrp`
       tree sum, `* kv_sc`, and masked `global_store_dword`.
     - Full 64-bit `pg * 4096` / `pg * 128` / `sub * 64` addressing + exact `oob_flag`
       `global_atomic_smax` + clamping.
     - 56 VGPR + 8 AGPR = 64 vector regs -> FULL 4 waves/SIMD (16 waves/CU, 4 CTAs/CU)!

  2. `dsv41_c4_mla_mask_cand_kp.s`:
     - `sybila_mla_mask_logits_candidates` (`block_size == 8`, 16B-aligned `logits`,
       `stride0 % 4 == 0`, `topk_blocks <= 131072`).
     - Multi-CTA 2D grid `(num_rows, grid_y, 1)` (`cu_count`-scaled), 4 waves/CTA
       (256 threads), 16 KiB LDS bitset `s_bits[4096]` (covers up to 1,048,576 tokens
       with 0 global scratch), 100% preloaded 40 B COV6 kernargs (0 kernarg `s_load`s!).
     - Vectorized `ds_write_b128` bitset zeroing, coalesced `cand_blocks` `ds_or_b32`
       population, and 1024 B/wave coalesced `global_store_dwordx4` writing `-INFINITY`
       (`0xFF800000`) ONLY for masked blocks (`bit == 0`) with fast all-kept skip and
       exact partial-tail handling.
     - 16 VGPR + 0 AGPR, 48 SGPR, 16384 B LDS -> 4 CTAs/CU (16 waves/CU)!

Usage:
  python3 src/kernels/arch/gfx90a/asm_gen/emit_dsv41_mla_c4.py --emit-s src/kernels/arch/gfx90a/asm
  python3 src/kernels/arch/gfx90a/asm_gen/emit_dsv41_mla_c4.py --verify-dir src/kernels/arch/gfx90a/asm
  python3 src/kernels/arch/gfx90a/asm_gen/emit_dsv41_mla_c4.py --dry-run
  python3 src/kernels/arch/gfx90a/asm_gen/emit_dsv41_mla_c4.py --self-test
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

DSV41_C4_MLA_IDX_T1_KERNARG_SIZE   = 80
DSV41_C4_MLA_MASK_CAND_KERNARG_SIZE = 40


# ============================================================================
# Shared FP8 E4M3FN -> Normal FP16x4 (Even/Odd Paired) Unpack Helper
# ============================================================================

def _emit_unpack4_fp8_to_fp16x2_pair(
    E,
    w_v: int,
    dst_ev: int,
    dst_od: int,
    t0: int,
    t1: int,
    s_m_s0: str,
    s_m_e0: str,
    s_k256: str,
) -> None:
    """Branchless OCP FP8 E4M3FN x4 (`v{w_v}`) -> FP16x4 `{b0, b2}` in `v{dst_ev}`,
    `{b1, b3}` in `v{dst_od}` using 9 VALU instructions & 2 temp VGPRs (`t0, t1`).
    Requires FTZ=0 (`float_denorm_mode_16_64 3`). Normalizes ALL 14 E4M3FN subnormals
    into normal IEEE FP16 (>= 2^-9) so `v_mfma_f32_16x16x16f16` preserves them 100%.
    """
    assert dst_ev not in (t0, t1) and dst_od not in (t0, t1) and t0 != t1
    assert w_v not in (t0, t1, dst_ev, dst_od)
    # Even bytes {b0, b2} -> v{dst_ev}
    E(f"v_lshlrev_b32_e32 v{t0}, 8, v{w_v}")
    E(f"v_and_b32_e32     v{t0}, {s_m_s0}, v{t0}")
    E(f"v_lshlrev_b32_e32 v{t1}, 7, v{w_v}")
    E(f"v_and_or_b32      v{dst_ev}, v{t1}, {s_m_e0}, v{t0}")
    E(f"v_pk_mul_f16      v{dst_ev}, v{dst_ev}, {s_k256}")
    # Odd bytes {b1, b3} -> v{dst_od}
    E(f"v_and_b32_e32     v{t0}, {s_m_s0}, v{w_v}")
    E(f"v_lshrrev_b32_e32 v{t1}, 1, v{w_v}")
    E(f"v_and_or_b32      v{dst_od}, v{t1}, {s_m_e0}, v{t0}")
    E(f"v_pk_mul_f16      v{dst_od}, v{dst_od}, {s_k256}")


# ============================================================================
# 1. `dsv41_c4_mla_idx_logits_t1_kp` (T=1 4-Wave Zero-Barrier FP16 MFMA Indexer)
# ============================================================================

def emit_dsv41_c4_mla_idx_logits_t1_asm(
    name: str = "dsv41_c4_mla_idx_logits_t1_kp",
    use_slc: bool = True,
) -> str:
    """Emit COV6 `_kp` 4-wave zero-barrier FP8->FP16 MFMA decode indexer logits kernel.

    Preconditions (verified by Tier-2 dispatcher in `dsv41_gfx90a_ops.hip`):
      rows == 1, next_n == 1, block_size == 32, ctx_per_row == 1,
      stride_q_h == 128, stride_kv_blk == 4096, stride_sc_blk == 32,
      kv_val 16B-aligned, all other non-null pointers 4B-aligned.

    Grid  : (grid_x, 1, 1)  [up to 4 * cu_count persistent CTAs]
    Block : (256, 1, 1)     [4 independent waves/CTA, ZERO s_barrier!]
    Regs  : 56 VGPR + 8 AGPR = 64 vector regs (4 waves/SIMD), 64 SGPR, 8704 B LDS, 0 B scratch

    KernArgs (80 bytes, 10 preloaded dwords -> s[6:15], wg_x = s16):
      0x00 (8B): q_fp8        (const uint8_t* [32, 128])     -> preloaded s[6:7]
      0x08 (8B): kv_val       (const uint8_t* [num_blk,4096])-> preloaded s[8:9]
      0x10 (8B): kv_sc        (const float*   [num_blk, 32]) -> preloaded s[10:11]
      0x18 (8B): weights      (const float*   [32])          -> preloaded s[12:13]
      0x20 (8B): ctx_lens     (const int32_t* [1])           -> preloaded s[14:15]
      0x28 (8B): block_tables (const int32_t* [max_blocks])  -> s_load s[20:21]
      0x30 (8B): out_logits   (float*         [>= cap_len])  -> s_load s[22:23]
      0x38 (8B): oob_flag     (int32_t*       [1], nullable) -> s_load s[24:25]
      0x40 (4B): cap_len      (int32, min(max_model_len, max_blocks*32)) -> s_load s27
      0x44 (4B): num_blocks   (int32, > 0)                   -> s_load s28
      0x48 (4B): step_subs    (int32, grid_x * 4)            -> s_load s29
      0x4C (4B): _pad         (uint32)                       -> s_load s30 (overwritten)
    """
    slc_mod = " slc" if use_slc else ""
    WAVE_LDS_STRIDE = 2176  # 2048 B K tile + 128 B wave-private weights[32] (16B aligned!)
    LDS_SIZE = 4 * WAVE_LDS_STRIDE  # 8704 B -> <= 7 CTAs/CU (NOT LDS-limited!)

    args = [
        ("q_fp8",        8, "global_buffer"),  # 0x00 (preloaded s[6:7])
        ("kv_val",       8, "global_buffer"),  # 0x08 (preloaded s[8:9])
        ("kv_sc",        8, "global_buffer"),  # 0x10 (preloaded s[10:11])
        ("weights",      8, "global_buffer"),  # 0x18 (preloaded s[12:13])
        ("ctx_lens",     8, "global_buffer"),  # 0x20 (preloaded s[14:15])
        ("block_tables", 8, "global_buffer"),  # 0x28
        ("out_logits",   8, "global_buffer"),  # 0x30
        ("oob_flag",     8, "global_buffer"),  # 0x38
        ("cap_len",      4, "by_value"),       # 0x40
        ("num_blocks",   4, "by_value"),       # 0x44
        ("step_subs",    4, "by_value"),       # 0x48
        ("_pad",         4, "by_value"),       # 0x4C
    ]

    ab = AsmBuilder(
        name=name,
        vgpr_count=56,
        agpr_count=8,
        sgpr_count=64,
        lds_bytes=LDS_SIZE,
        max_flat_wg=256,
        args=args,
        wg_id_x=1,
        wg_id_y=0,
        wg_id_z=0,
        kernarg_preload_dwords=10,
    )
    assert ab.user_sgpr_count == 16 and ab.wg_x_sgpr == 16 and ab.wg_y_sgpr == -1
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

    # Immediately launch scalar loads for remaining kernargs + ctx_lens[0]
    E("s_load_dword   s18,      s[14:15], 0x00")  # s18 = ctx_lens[0]
    E("s_load_dwordx4 s[20:23], s[4:5],   0x28")  # s[20:21]=block_tables, s[22:23]=out_logits
    E("s_load_dwordx2 s[24:25], s[4:5],   0x38")  # s[24:25]=oob_flag
    E("s_load_dwordx4 s[28:31], s[4:5],   0x40")  # s28=cap_len, s29=num_blocks, s30=step_subs, s31=_pad

    # Extract thread coordinates from v0 BEFORE v[0:31] is populated with Q
    E("v_and_b32_e32     v52, 63, v0")            # lane (0..63)
    E("v_lshrrev_b32_e32 v53, 6, v0")             # wave (0..3)
    E("v_and_b32_e32     v47, 15, v52")           # lcol (0..15)
    E("v_lshrrev_b32_e32 v54, 4, v52")            # lgrp (0..3)
    E("v_readfirstlane_b32 s17, v53")             # s17 = wave (2 VALUs after v53 write >= 1!)

    # sub_cur = wg_x * 4 + wave
    E("s_lshl_b32 s26, s16, 2")
    E("s_add_u32  s26, s26, s17")                 # s26 = sub_cur

    # Wait for ctx_lens[0] & remaining kernargs
    E("s_waitcnt lgkmcnt(0)")

    # Unpack s[28:31] -> s27=cap_len, s28=num_blocks, s29=step_subs, s30=num_blocks-1, s31=has_oob
    E("s_mov_b32 s27, s28")                       # cap_len
    E("s_mov_b32 s28, s29")                       # num_blocks
    E("s_mov_b32 s29, s30")                       # step_subs
    E("s_sub_u32 s30, s28, 1")                    # num_blocks - 1
    E("s_or_b32  s31, s24, s25")                  # has_oob_flag (!= 0 iff oob_flag != nullptr)

    # Clamp live_end = clamp(ctx_lens[0], 0, cap_len); early exit if live_end <= 0
    E("s_max_i32 s18, s18, 0")
    E("s_min_i32 s18, s18, s27")
    E("s_cmp_le_i32 s18, 0")
    E("s_cbranch_scc1 .Lexit")

    # total_subs = (live_end + 15) >> 4; independent per-wave early exit (ZERO barriers!)
    E("s_add_u32  s19, s18, 15")
    E("s_lshr_b32 s19, s19, 4")
    E("s_cmp_lt_u32 s26, s19")
    E("s_cbranch_scc0 .Lexit")

    # ------------------------------------------------------------------
    # Prologue: Permanent Addresses, Constants, Wave-Private Weights & Q
    # ------------------------------------------------------------------
    E("s_mov_b32 s32, 0x80008000")                # FP8->FP16 sign mask
    E("s_mov_b32 s33, 0x3F803F80")                # FP8->FP16 exp+mant mask
    E("s_mov_b32 s34, 0x5C005C00")                # FP16x2 {256.0h, 256.0h}
    E(f"s_mul_i32 s35, s17, {WAVE_LDS_STRIDE}")   # wave_lds_base
    E("s_add_u32 s44, s35, 2048")                 # wave_weights_lds_base
    E("s_mov_b32 s36, 0xFFFF")                    # s[36:37] = lgrp == 0 mask (lanes 0..15)
    E("s_mov_b32 s37, 0")

    E("v_lshlrev_b32_e32 v42, 4, v52")            # v42 = lane * 16 (global_load_dwordx4 off)
    E("v_add_u32_e32     v43, s35, v42")          # v43 = wave_lds_base + lane * 16 (ds_write_b128)
    E("v_lshlrev_b32_e32 v45, 2, v47")            # v45 = lcol * 4 (kv_sc / out_logits / bperm base)
    E("v_lshlrev_b32_e32 v55, 4, v47")            # lcol * 16
    E("v_lshl_add_u32    v44, v54, 2, v55")       # lcol * 16 + lgrp * 4
    E("v_add_u32_e32     v44, s35, v44")          # v44 = wave_lds_base + lcol*16 + lgrp*4 (ds_read)
    E("v_lshlrev_b32_e32 v46, 4, v54")            # lgrp * 16
    E("v_add_u32_e32     v46, s44, v46")          # v46 = wave_weights_lds_base + lgrp*16 (ds_read_b128)
    E("v_mov_b32_e32     v40, 0")                 # clean init for inactive lgrp!=0 lanes of ksc_nxt

    # Q byte base per lane: lcol * 128 + lgrp * 4 (in v50 during prologue)
    E("v_lshlrev_b32_e32 v50, 7, v47")
    E("v_lshl_add_u32    v50, v54, 2, v50")

    # Load weights[0..31] on lanes 0..31 and store to wave-private LDS[wave*2176 + 2048..2175]
    E("v_cmp_gt_u32_e32  vcc, 32, v52")
    E("s_and_saveexec_b64 s[38:39], vcc")
    E("v_lshlrev_b32_e32 v48, 2, v52")
    E("global_load_dword v49, v48, s[12:13]")
    E("s_waitcnt vmcnt(0)")
    E("v_add_u32_e32     v48, s44, v48")
    E("ds_write_b32 v48, v49 offset:0")
    E("s_mov_b64 exec, s[38:39]")

    # Load & unpack all 32 heads x 128 dims of q_fp8 -> v[0:15] (q0) & v[16:31] (q1) in 4x4 batches
    q_batches = [
        (0,    0),     # q0[0..3] -> v[0:7]
        (64,   8),     # q0[4..7] -> v[8:15]
        (2048, 16),    # q1[0..3] -> v[16:23]
        (2112, 24),    # q1[4..7] -> v[24:31]
    ]
    for base_off, v_dst_base in q_batches:
        for b in range(4):
            E(f"global_load_dword v{52 + b}, v50, s[6:7] offset:{base_off + b * 16}")
        E("s_waitcnt vmcnt(0)")
        for b in range(4):
            _emit_unpack4_fp8_to_fp16x2_pair(
                E, 52 + b, v_dst_base + 2 * b, v_dst_base + 2 * b + 1, 48, 49, "s32", "s33", "s34"
            )

    # Ensure wave-private weights LDS write completed before entering K-loop
    E("s_waitcnt lgkmcnt(0)")

    # ------------------------------------------------------------------
    # Helper: Prefetch 16-Key Sub-Block (K 2048B + kv_sc 64B) w/ OOB Guard
    # ------------------------------------------------------------------
    def emit_prefetch_sub(sub_s: str, sfx: str) -> None:
        E(f"s_lshr_b32 s44, {sub_s}, 1")          # blk_idx = sub >> 1
        E(f"s_and_b32  s45, {sub_s}, 1")          # in_blk_sub = sub & 1
        E("s_lshl_b32  s46, s44, 2")              # blk_idx * 4
        E("s_load_dword s44, s[20:21], s46")      # pg = block_tables[blk_idx]
        E("s_waitcnt lgkmcnt(0)")
        # Single unsigned range check: (uint32)pg < num_blocks iff 0 <= pg < num_blocks
        E("s_cmp_lt_u32 s44, s28")
        E(f"s_cbranch_scc1 .Lpg_ok_{sfx}")
        # Cold OOB path: clamp pg to [0, num_blocks - 1] and atomicMax(&oob_flag[0], 1)
        E("s_cmp_lt_i32 s44, 0")
        E("s_cselect_b32 s44, 0, s30")
        E("s_cmp_eq_u32 s31, 0")
        E(f"s_cbranch_scc1 .Lpg_ok_{sfx}")
        E("v_cmp_eq_u32_e32 vcc, 0, v42")         # lane == 0 (v42 == lane*16)
        E("s_and_saveexec_b64 s[38:39], vcc")
        E("v_mov_b32_e32 v48, 0")
        E("v_mov_b32_e32 v49, 1")
        E("global_atomic_smax v48, v49, s[24:25]")
        E("s_waitcnt vmcnt(0)")
        E("s_mov_b64 exec, s[38:39]")
        ab.label(f".Lpg_ok_{sfx}")
        # 64-bit kv_val base = kv_val + (int64(pg) << 12) + (in_blk_sub << 11)
        E("s_lshl_b32 s46, s44, 12")
        E("s_lshr_b32 s47, s44, 20")
        E("s_lshl_b32 s45, s45, 11")              # in_blk_sub * 2048
        E("s_or_b32   s46, s46, s45")             # disjoint bits 12..31 and bit 11
        E("s_add_u32  s40, s8, s46")
        E("s_addc_u32 s41, s9, s47")
        # 64-bit kv_sc base = kv_sc + (int64(pg) << 7) + (in_blk_sub << 6)
        E("s_lshl_b32 s46, s44, 7")
        E("s_lshr_b32 s47, s44, 25")
        E("s_lshr_b32 s45, s45, 5")               # in_blk_sub * 64 B
        E("s_or_b32   s46, s46, s45")             # disjoint bits 7..31 and bit 6
        E("s_add_u32  s42, s10, s46")
        E("s_addc_u32 s43, s11, s47")
        # Coalesced 2048 B K load (2x dwordx4) + 64 B kv_sc load (lgrp == 0)
        E(f"global_load_dwordx4 v[32:35], v42, s[40:41] offset:0{slc_mod}")
        E(f"global_load_dwordx4 v[36:39], v42, s[40:41] offset:1024{slc_mod}")
        E("s_and_saveexec_b64 s[38:39], s[36:37]")
        E(f"global_load_dword   v40, v45, s[42:43]{slc_mod}")
        E("s_mov_b64 exec, s[38:39]")

    # Prologue prefetch of initial sub_cur
    emit_prefetch_sub("s26", "pro")

    # ------------------------------------------------------------------
    # Main Persistent K-Loop (1-Ahead Software Pipelined, ZERO Barriers!)
    # ------------------------------------------------------------------
    ab.label(".Lk_loop")
    E("s_waitcnt vmcnt(0)")
    # Stage current 16-key sub-block (2048 B) into wave-private LDS & latch ksc_cur
    E("ds_write_b128 v43, v[32:35] offset:0")
    E("ds_write_b128 v43, v[36:39] offset:1024")
    E("v_mov_b32_e32 v41, v40")
    E("s_waitcnt lgkmcnt(0)")

    # Fire next iteration's HBM loads BEFORE running 16 MFMAs (hides HBM latency!)
    E("s_add_u32 s27, s26, s29")                  # sub_nxt = sub_cur + step_subs
    E("s_mov_b32 s50, 0")
    E("s_cmp_lt_u32 s27, s19")
    E("s_cbranch_scc0 .Lno_pref")
    E("s_mov_b32 s50, 1")
    emit_prefetch_sub("s27", "nxt")
    ab.label(".Lno_pref")

    # Prime dt=0 K chunk -> v[48:49], issue dt=1 ds_read
    E("ds_read_b32 v52, v44 offset:0")
    E("s_waitcnt lgkmcnt(0)")
    _emit_unpack4_fp8_to_fp16x2_pair(E, 52, 48, 49, 53, 54, "s32", "s33", "s34")
    E("ds_read_b32 v52, v44 offset:256")
    E("s_nop 1")                                  # >= 2 wait states for v49 -> MFMA SrcB

    # 8 chunks x 2 MFMAs = 16 x v_mfma_f32_16x16x16f16 (ping-pong v[48:49] <-> v[50:51])
    for dt in range(8):
        kb_cur = 48 if (dt % 2 == 0) else 50
        kb_nxt = 50 if (dt % 2 == 0) else 48
        q0_r   = 2 * dt
        q1_r   = 16 + 2 * dt
        acc0_c = "0" if dt == 0 else "a[0:3]"
        acc1_c = "0" if dt == 0 else "a[4:7]"

        E(f"v_mfma_f32_16x16x16f16 a[0:3], v[{q0_r}:{q0_r+1}], v[{kb_cur}:{kb_cur+1}], {acc0_c}")
        if dt + 1 < 8:
            E("s_waitcnt lgkmcnt(0)")
            _emit_unpack4_fp8_to_fp16x2_pair(E, 52, kb_nxt, kb_nxt + 1, 53, 54, "s32", "s33", "s34")
        else:
            # dt == 7: no unpack between a[0:3] and a[4:7]; wait >= 2 so dt=6->dt=7 a[4:7] gap >= 4!
            E("s_nop 1")
        E(f"v_mfma_f32_16x16x16f16 a[4:7], v[{q1_r}:{q1_r+1}], v[{kb_cur}:{kb_cur+1}], {acc1_c}")
        if dt + 2 < 8:
            E(f"ds_read_b32 v52, v44 offset:{(dt + 2) * 256}")
        elif dt == 6:
            # Ensure >= 2 cycles after kb_nxt+1 write before dt=7 MFMA SrcB
            E("s_nop 0")

    # Drain final 4-pass MFMA (clears SrcB WAR on v[50:51] AND >= 19 wait states for accvgpr_read!)
    E("s_nop 15")
    E("s_nop 2")

    # Epilogue: overlap ds_read_b128(weights) with v_accvgpr_read_b32 + ReLU!
    E("ds_read_b128 v[48:51], v46 offset:0")      # w0[0..3]
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{52 + i}, a{i}")
    for i in range(4):
        E(f"v_max_f32_e32 v{52 + i}, 0, v{52 + i}")
    E("s_waitcnt lgkmcnt(0)")
    E("v_mul_f32_e32 v52, v52, v48")
    E("v_fma_f32     v52, v53, v49, v52")
    E("v_fma_f32     v52, v54, v50, v52")
    E("v_fma_f32     v52, v55, v51, v52")

    E("ds_read_b128 v[48:51], v46 offset:64")     # w1[0..3]
    for i in range(3):
        E(f"v_accvgpr_read_b32 v{53 + i}, a{4 + i}")
    for i in range(3):
        E(f"v_max_f32_e32 v{53 + i}, 0, v{53 + i}")
    E("s_waitcnt lgkmcnt(0)")
    E("v_fma_f32     v52, v53, v48, v52")
    E("v_fma_f32     v52, v54, v49, v52")
    E("v_fma_f32     v52, v55, v50, v52")
    E("v_accvgpr_read_b32 v53, a7")
    E("v_max_f32_e32 v53, 0, v53")
    E("v_fma_f32     v52, v53, v51, v52")

    # 4-lgrp pairwise tree sum via 3 overlapped ds_bpermute_b32 (1 waitcnt!)
    E("v_add_u32_e32   v48, 64, v45")             # (lcol + 16) * 4
    E("v_add_u32_e32   v49, 64, v48")             # (lcol + 32) * 4
    E("v_add_u32_e32   v50, 64, v49")             # (lcol + 48) * 4
    E("ds_bpermute_b32 v53, v48, v52")
    E("ds_bpermute_b32 v54, v49, v52")
    E("ds_bpermute_b32 v55, v50, v52")
    E("s_waitcnt lgkmcnt(0)")
    E("v_add_f32_e32   v52, v52, v53")            # s0 + s1
    E("v_add_f32_e32   v54, v54, v55")            # s2 + s3
    E("v_add_f32_e32   v52, v52, v54")            # (s0 + s1) + (s2 + s3)
    E("v_mul_f32_e32   v52, v52, v41")            # * ksc_cur

    # Masked store to out_logits[sub_cur * 16 + lcol] for lgrp == 0 && pos < live_end
    E("s_lshl_b32 s44, s26, 4")                   # pos_base = sub_cur * 16
    E("s_sub_u32  s45, s18, s44")                 # rem = live_end - pos_base (> 0)
    E("s_lshl_b32 s46, s26, 6")                   # (sub_cur * 64) lo
    E("s_lshr_b32 s47, s26, 26")                  # (sub_cur * 64) hi
    E("s_add_u32  s40, s22, s46")
    E("s_addc_u32 s41, s23, s47")
    E("v_cmp_gt_u32_e32 vcc, s45, v47")           # lcol < rem
    E("s_and_b64 s[48:49], vcc, s[36:37]")        # (lcol < rem) & (lgrp == 0)
    E("s_and_saveexec_b64 s[38:39], s[48:49]")
    E("global_store_dword v45, v52, s[40:41]")
    E("s_mov_b64 exec, s[38:39]")

    # Advance to prefetched sub_nxt if has_next == 1
    E("s_mov_b32 s26, s27")
    E("s_cmp_eq_u32 s50, 1")
    E("s_cbranch_scc1 .Lk_loop")

    E("s_waitcnt vmcnt(0)")
    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


# ============================================================================
# 2. `dsv41_c4_mla_mask_cand_kp` (Multi-CTA 4-Wave 16 KiB Bitset Candidate Mask)
# ============================================================================

def emit_dsv41_c4_mla_mask_cand_asm(
    name: str = "dsv41_c4_mla_mask_cand_kp",
) -> str:
    """Emit COV6 `_kp` multi-CTA 4-wave candidate-block logit masking kernel (`block_size == 8`).

    Preconditions (verified by Tier-2 dispatcher in `dsv41_gfx90a_ops.hip`):
      block_size == 8, stride0 > 0, (stride0 & 3) == 0,
      topk_blocks in [1, 131072], logits 16B-aligned, seq_lens/cand_blocks 4B-aligned.

    Grid  : (num_rows, grid_y, 1)  [cu_count-scaled multi-CTA parallelism!]
    Block : (256, 1, 1)            [4 waves/CTA]
    Regs  : 16 VGPR + 0 AGPR, 48 SGPR, 16384 B LDS (4 CTAs/CU = 16 waves/CU), 0 B scratch

    KernArgs (40 bytes, 100% preloaded in s[6:15], wg_x = s16, wg_y = s17):
      0x00 (8B): logits      (float*         [num_rows, stride0], 16B aligned) -> s[6:7]
      0x08 (8B): seq_lens    (const int32_t* [num_rows])                       -> s[8:9]
      0x10 (8B): cand_blocks (const int32_t* [num_rows, topk_blocks])          -> s[10:11]
      0x18 (8B): stride0     (int64_t, elements/row, % 4 == 0)                 -> s[12:13]
      0x20 (4B): topk_blocks (int32_t, 1..131072)                              -> s14
      0x24 (4B): grid_y      (int32_t, >= 1)                                   -> s15
    """
    LDS_SIZE = 16384  # 4096 uint32 words = 131,072 blocks = 1,048,576 tokens @ bs=8

    args = [
        ("logits",      8, "global_buffer"),  # 0x00 (preloaded s[6:7])
        ("seq_lens",    8, "global_buffer"),  # 0x08 (preloaded s[8:9])
        ("cand_blocks", 8, "global_buffer"),  # 0x10 (preloaded s[10:11])
        ("stride0",     8, "by_value"),       # 0x18 (preloaded s[12:13])
        ("topk_blocks", 4, "by_value"),       # 0x20 (preloaded s14)
        ("grid_y",      4, "by_value"),       # 0x24 (preloaded s15)
    ]

    ab = AsmBuilder(
        name=name,
        vgpr_count=16,
        agpr_count=0,
        sgpr_count=48,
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

    # Save tid, lane, wave before repurposing v[0:3]
    E("v_mov_b32_e32     v4, v0")                 # tid (0..255)
    E("v_and_b32_e32     v5, 63, v4")             # lane (0..63)
    E("v_lshrrev_b32_e32 v6, 6, v4")              # wave (0..3)

    # Load live_end = seq_lens[row_idx]
    E("s_lshl_b32 s34, s16, 2")                   # row_idx * 4
    E("s_load_dword s18, s[8:9], s34")
    E("v_readfirstlane_b32 s21, v6")              # s21 = wave (after v6 write >= 1!)
    E("s_waitcnt lgkmcnt(0)")

    # Clamp live_end to [0, stride0]; early exit if live_end <= 0
    E("s_cmp_le_i32 s18, 0")
    E("s_cbranch_scc1 .Lexit")
    E("s_cmp_eq_u32 s13, 0")                      # stride0 < 2^32?
    E("s_cbranch_scc0 .Llive_ok")
    E("s_min_u32 s18, s18, s12")
    E("s_cmp_eq_u32 s18, 0")
    E("s_cbranch_scc1 .Lexit")
    ab.label(".Llive_ok")

    # live_blocks = ((live_end - 1) >> 3) + 1 (overflow-free for all positive int32!)
    E("s_sub_u32  s19, s18, 1")
    E("s_lshr_b32 s19, s19, 3")
    E("s_add_u32  s19, s19, 1")
    E("s_min_u32  s19, s19, 131072")              # eff_blocks = min(live_blocks, kMaxBitBlocks)
    E("s_add_u32  s20, s19, 31")
    E("s_lshr_b32 s20, s20, 5")                   # num_words in 1..4096

    # CTA-wide early exit before zeroing LDS if cta_y * 4 >= num_words
    E("s_lshl_b32 s34, s17, 2")
    E("s_cmp_lt_u32 s34, s20")
    E("s_cbranch_scc0 .Lexit")

    # ------------------------------------------------------------------
    # Phase 1: Vectorized ds_write_b128 Zeroing of s_bits[0..num_words-1]
    # ------------------------------------------------------------------
    E("v_mov_b32_e32 v0, 0")
    E("v_mov_b32_e32 v1, 0")
    E("v_mov_b32_e32 v2, 0")
    E("v_mov_b32_e32 v3, 0")

    E("s_add_u32  s35, s20, 3")
    E("s_and_b32  s35, s35, -4")                  # align4(num_words) <= 4096
    E("s_lshl_b32 s35, s35, 2")                   # zero_bytes <= 16384
    E("v_lshlrev_b32_e32 v10, 4, v4")             # tid * 16 (0..4080)
    E("s_mov_b32 s31, 0")

    ab.label(".Lzero_loop")
    E("v_add_u32_e32 v11, s31, v10")
    E("v_cmp_gt_u32_e32 vcc, s35, v11")           # v11 < zero_bytes
    E("s_and_saveexec_b64 s[32:33], vcc")
    E("ds_write_b128 v11, v[0:3] offset:0")
    E("s_mov_b64 exec, s[32:33]")
    E("s_add_u32 s31, s31, 4096")
    E("s_cmp_lt_u32 s31, s35")
    E("s_cbranch_scc1 .Lzero_loop")

    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    # ------------------------------------------------------------------
    # Phase 2: Populate 16 KiB LDS Bitset from cand_blocks[row_idx, :]
    # ------------------------------------------------------------------
    # 64-bit cand_row = cand_blocks + uint64(row_idx) * uint64(topk_blocks) * 4
    E("s_mul_i32    s34, s16, s14")
    E("s_mul_hi_u32 s35, s16, s14")
    E("s_lshr_b32   s36, s34, 30")
    E("s_lshl_b32   s35, s35, 2")
    E("s_or_b32     s35, s35, s36")
    E("s_lshl_b32   s34, s34, 2")
    E("s_add_u32    s24, s10, s34")
    E("s_addc_u32   s25, s11, s35")

    E("v_mov_b32_e32 v12, 1")                     # VGPR 1 for v_lshlrev_b32_e32
    E("s_mov_b32 s31, 0")

    ab.label(".Lcand_loop")
    E("v_add_u32_e32 v10, s31, v4")               # i = s31 + tid
    E("v_cmp_gt_u32_e32 vcc, s14, v10")           # i < topk_blocks
    E("s_and_saveexec_b64 s[32:33], vcc")
    E("v_lshlrev_b32_e32 v11, 2, v10")            # i * 4
    E("global_load_dword v13, v11, s[24:25]")     # b = cand_row[i]
    E("s_waitcnt vmcnt(0)")
    # Unsigned (uint32)b < eff_blocks checks b >= 0 && b < live_blocks && b < 131072!
    E("v_cmp_gt_u32_e32 vcc, s19, v13")
    E("s_and_b64 exec, exec, vcc")
    E("v_lshrrev_b32_e32 v14, 5, v13")            # b >> 5
    E("v_lshlrev_b32_e32 v14, 2, v14")            # (b >> 5) * 4 (LDS byte addr)
    E("v_and_b32_e32     v15, 31, v13")           # b & 31
    E("v_lshlrev_b32_e32 v15, v15, v12")          # 1u << (b & 31)
    E("ds_or_b32 v14, v15")
    E("s_mov_b64 exec, s[32:33]")
    E("s_add_u32 s31, s31, 256")
    E("s_cmp_lt_u32 s31, s14")
    E("s_cbranch_scc1 .Lcand_loop")

    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    # ------------------------------------------------------------------
    # Phase 3: Multi-CTA 4-Wave Coalesced global_store_dwordx4 Masking
    # ------------------------------------------------------------------
    # 64-bit row_ptr = logits + uint64(row_idx) * uint64(stride0) * 4
    E("s_mul_i32    s34, s16, s12")
    E("s_mul_hi_u32 s35, s16, s12")
    E("s_mul_i32    s36, s16, s13")
    E("s_add_u32    s35, s35, s36")
    E("s_lshr_b32   s36, s34, 30")
    E("s_lshl_b32   s35, s35, 2")
    E("s_or_b32     s35, s35, s36")
    E("s_lshl_b32   s34, s34, 2")
    E("s_add_u32    s26, s6, s34")
    E("s_addc_u32   s27, s7, s35")

    # v[0:3] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY} (0xFF800000)
    E("s_mov_b32 s34, 0xFF800000")
    E("v_mov_b32_e32 v0, s34")
    E("v_mov_b32_e32 v1, s34")
    E("v_mov_b32_e32 v2, s34")
    E("v_mov_b32_e32 v3, s34")

    # Precompute lane masks & byte offsets (2 lanes/block x 32 blocks/word = 64 lanes = 1024 B/wave!)
    E("v_lshrrev_b32_e32 v10, 1, v5")             # lane >> 1 (0..31)
    E("v_lshlrev_b32_e32 v7, v10, v12")           # v7 = 1u << (lane >> 1)
    E("v_lshlrev_b32_e32 v8, 4, v5")              # v8 = lane * 16 (bytes)
    E("v_lshlrev_b32_e32 v9, 2, v5")              # v9 = lane * 4 (elements)

    # w_idx = cta_y * 4 + wave; step_words = grid_y * 4
    E("s_lshl_b32 s22, s17, 2")
    E("s_add_u32  s22, s22, s21")
    E("s_lshl_b32 s23, s15, 2")

    ab.label(".Lmask_loop")
    E("s_cmp_lt_u32 s22, s20")                    # w_idx < num_words?
    E("s_cbranch_scc0 .Lmask_done")

    # Broadcast s_bits[w_idx] -> scalar s30
    E("s_lshl_b32 s34, s22, 2")
    E("v_mov_b32_e32 v10, s34")
    E("ds_read_b32 v11, v10 offset:0")
    E("s_waitcnt lgkmcnt(0)")
    E("v_readfirstlane_b32 s30, v11")

    # Fast skip if all 32 blocks are kept (s30 == 0xFFFFFFFF)
    E("s_cmp_eq_u32 s30, -1")
    E("s_cbranch_scc1 .Lmask_next")

    # vcc = 1 iff block (lane >> 1) is masked (bit == 0)
    E("v_and_b32_e32    v10, s30, v7")
    E("v_cmp_eq_u32_e32 vcc, 0, v10")

    # chunk_ptr = row_ptr + w_idx * 1024 (max 4095 * 1024 < 2^22!)
    E("s_lshl_b32 s34, s22, 10")
    E("s_add_u32  s28, s26, s34")
    E("s_addc_u32 s29, s27, 0")

    # Fast path iff rem = live_end - w_idx * 256 >= 256
    E("s_lshl_b32 s35, s22, 8")
    E("s_sub_u32  s36, s18, s35")
    E("s_cmp_lt_u32 s36, 256")
    E("s_cbranch_scc1 .Lmask_tail")

    # Full 1024 B/wave coalesced global_store_dwordx4!
    E("s_and_saveexec_b64 s[32:33], vcc")
    E("global_store_dwordx4 v8, v[0:3], s[28:29]")
    E("s_mov_b64 exec, s[32:33]")
    E("s_branch .Lmask_next")

    ab.label(".Lmask_tail")
    # Partial tail chunk (only executes on at most 1 wave when live_end % 256 != 0)
    E("s_and_saveexec_b64 s[32:33], vcc")
    for c in range(4):
        if c == 0:
            E("v_mov_b32_e32 v10, v9")
        else:
            E(f"v_add_u32_e32 v10, {c}, v9")
        E("v_cmp_gt_u32_e32 vcc, s36, v10")       # lane*4 + c < rem
        E("s_and_saveexec_b64 s[38:39], vcc")
        E(f"global_store_dword v8, v0, s[28:29] offset:{c * 4}")
        E("s_mov_b64 exec, s[38:39]")
    E("s_mov_b64 exec, s[32:33]")

    ab.label(".Lmask_next")
    E("s_add_u32 s22, s22, s23")
    E("s_branch .Lmask_loop")

    ab.label(".Lmask_done")
    E("s_waitcnt vmcnt(0)")
    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


# ============================================================================
# 3. Spec Collector & Strict MI200 ISA Table 26 Static Verifier
# ============================================================================

def collect_dsv41_mla_c4_specs() -> list[tuple[str, str, int, int, int, int]]:
    """Return all 2 Wave C4 MLA AMDGCN kernel specs for `build_mono_hsacos.py`."""
    return [
        (
            "dsv41_c4_mla_idx_logits_t1_kp",
            emit_dsv41_c4_mla_idx_logits_t1_asm("dsv41_c4_mla_idx_logits_t1_kp", use_slc=True),
            DSV41_C4_MLA_IDX_T1_KERNARG_SIZE,
            56,
            8,
            64,
        ),
        (
            "dsv41_c4_mla_mask_cand_kp",
            emit_dsv41_c4_mla_mask_cand_asm("dsv41_c4_mla_mask_cand_kp"),
            DSV41_C4_MLA_MASK_CAND_KERNARG_SIZE,
            16,
            0,
            48,
        ),
    ]


_INLINE_FLOATS = {"0.5", "-0.5", "1.0", "-1.0", "2.0", "-2.0", "4.0", "-4.0"}
_ALLOWED_MNEMONICS = {
    "ds_bpermute_b32", "ds_or_b32", "ds_read_b128", "ds_read_b32",
    "ds_write_b128", "ds_write_b32",
    "global_atomic_smax", "global_load_dword", "global_load_dwordx4",
    "global_store_dword", "global_store_dwordx4",
    "s_add_u32", "s_addc_u32", "s_and_b32", "s_and_b64", "s_and_saveexec_b64",
    "s_barrier", "s_branch", "s_cbranch_scc0", "s_cbranch_scc1",
    "s_cmp_eq_u32", "s_cmp_le_i32", "s_cmp_lt_i32", "s_cmp_lt_u32",
    "s_cselect_b32", "s_endpgm",
    "s_load_dword", "s_load_dwordx2", "s_load_dwordx4",
    "s_lshl_b32", "s_lshr_b32", "s_max_i32", "s_min_i32", "s_min_u32",
    "s_mov_b32", "s_mov_b64", "s_mul_hi_u32", "s_mul_i32",
    "s_nop", "s_or_b32", "s_sub_u32", "s_waitcnt",
    "v_accvgpr_read_b32", "v_add_f32_e32", "v_add_u32_e32",
    "v_and_b32_e32", "v_and_or_b32",
    "v_cmp_eq_u32_e32", "v_cmp_gt_u32_e32",
    "v_fma_f32", "v_lshl_add_u32", "v_lshlrev_b32_e32", "v_lshrrev_b32_e32",
    "v_max_f32_e32", "v_mfma_f32_16x16x16f16", "v_mov_b32_e32",
    "v_mul_f32_e32", "v_pk_mul_f16", "v_readfirstlane_b32",
}
_VOP2_E32_OPS = {
    "v_add_f32_e32", "v_add_u32_e32", "v_and_b32_e32", "v_cndmask_b32_e32",
    "v_lshlrev_b32_e32", "v_lshrrev_b32_e32", "v_max_f32_e32", "v_mul_f32_e32",
}
_VOP3_NO_LITERAL_OPS = {
    "v_and_or_b32", "v_fma_f32", "v_lshl_add_u32", "v_pk_mul_f16",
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


def _parse_aregs(tok: str) -> set[int]:
    m = re.match(r"^a\[(\d+):(\d+)\]$", tok)
    if m:
        return set(range(int(m.group(1)), int(m.group(2)) + 1))
    m = re.match(r"^a(\d+)$", tok)
    if m:
        return {int(m.group(1))}
    return set()


def _parse_sregs(tok: str) -> tuple[str, ...]:
    if tok.startswith("s[") or re.match(r"^s\d+$", tok):
        return (tok,)
    return ()


def verify_dsv41_c4_strict(
    asm_src: str,
    stem: str,
    expected_kernarg_size: int,
    max_vgpr_limit: int,
    max_agpr_limit: int,
    max_sgpr_limit: int,
) -> tuple[int, int, int, dict[str, int]]:
    """Run `verify_asm_source` PLUS strict gfx90a alignment, constant-bus, and MI200 Table 26 checks.
    Returns (max_v, max_a, max_s, stats_dict).
    """
    max_v, max_a, max_s = verify_asm_source(
        asm_src,
        stem,
        expected_kernarg_size,
        max_vgpr_limit,
        max_agpr_limit,
        max_sgpr_limit,
        require_cov6_kp=True,
    )
    assert max_vgpr_limit + max_agpr_limit <= 64, (
        f"{stem}: vector reg total {max_vgpr_limit + max_agpr_limit} > 64 (4 waves/SIMD cap)"
    )
    assert ".amdhsa_private_segment_fixed_size 0\n" in asm_src, f"{stem}: non-zero scratch"

    start_marker = f"{stem}:\n"
    end_marker = f".Lfunc_end_{stem}:"
    body = asm_src[asm_src.index(start_marker) + len(start_marker):asm_src.index(end_marker)]

    # CFG integrity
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

    # MI200 ISA Table 26 hazard tracking
    cycles = 0
    valu_write_cyc: dict[int, int] = {}
    mfma_agpr_write_cyc: dict[int, int] = {}
    mfma_vsrc_read_cyc: dict[int, int] = {}
    barrier_cnt = 0
    mfma_cnt = 0
    inst_cnt = 0
    min_valu_to_mfma = 999
    min_mfma_to_mfma_same = 999
    min_mfma_to_read = 999
    min_mfma_vsrc_war = 999

    for lineno, raw in enumerate(body.splitlines(), 1):
        code = raw.split(";", 1)[0].strip()
        if not code or code.startswith("."):
            if code.endswith(":"):
                valu_write_cyc.clear()
                mfma_vsrc_read_cyc.clear()
            continue

        inst_cnt += 1
        toks = code.split(None, 1)
        mnem = toks[0]
        rest = toks[1] if len(toks) > 1 else ""
        assert mnem in _ALLOWED_MNEMONICS, f"{stem}:{lineno}: unverified mnemonic `{mnem}` in `{code}`"

        if mnem == "s_barrier":
            barrier_cnt += 1

        # 1. gfx90a even alignment on ALL multi-VGPR/AGPR tuples + SGPR alignment on s_load!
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

        ops = [p.strip().split()[0] for p in rest.split(",")] if rest else []

        # 2. VOP2 _e32 / VOPC _e32 src1 MUST be VGPR
        if mnem in _VOP2_E32_OPS:
            assert len(ops) >= 3 and ops[2].startswith("v"), (
                f"{stem}:{lineno}: VOP2 _e32 src1 must be VGPR (`{code}`)"
            )
        if mnem.startswith("v_cmp_") and mnem.endswith("_e32"):
            assert len(ops) == 3 and ops[0] == "vcc" and ops[2].startswith("v"), (
                f"{stem}:{lineno}: VOPC _e32 src1 must be VGPR (`{code}`)"
            )

        # 3. gfx90a VALU constant bus rule: <= 1 distinct SGPR/literal (incl. vcc on v_cndmask)
        if mnem.startswith("v_") and mnem not in ("v_readlane_b32", "v_readfirstlane_b32"):
            src_ops = ops[1:]
            const_sources: set[str] = set()
            if mnem.startswith("v_cndmask_b32"):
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

        # 4. Check WAR hazard against 4-pass MFMA VGPR SrcA/SrcB reads (>= 3 wait states)
        dst_vregs: set[int] = set()
        if mnem.startswith(("ds_read_", "ds_bpermute_", "global_load_")):
            dst_vregs = _parse_vregs(ops[0])
        elif mnem.startswith("v_") and not mnem.startswith(("v_cmp_", "v_mfma_", "v_read")):
            dst_vregs = _parse_vregs(ops[0])
        for dv in dst_vregs:
            if dv in mfma_vsrc_read_cyc:
                gap = cycles - mfma_vsrc_read_cyc[dv]
                min_mfma_vsrc_war = min(min_mfma_vsrc_war, gap)
                assert gap >= 3, (
                    f"{stem}:{lineno}: MFMA SrcA/B WAR hazard on v{dv} (gap={gap} < 3) in `{code}`"
                )

        # 5. MI200 Table 26 timing
        if mnem == "s_nop":
            cycles += int(ops[0], 0) + 1
            continue

        if mnem == "v_mfma_f32_16x16x16f16":
            mfma_cnt += 1
            vsrcs = _parse_vregs(ops[1]) | _parse_vregs(ops[2])
            for src_r in vsrcs:
                if src_r in valu_write_cyc:
                    gap = cycles - valu_write_cyc[src_r]
                    min_valu_to_mfma = min(min_valu_to_mfma, gap)
                    assert gap >= 2, (
                        f"{stem}:{lineno}: VALU->MFMA hazard on v{src_r} (gap={gap} < 2) in `{code}`"
                    )
            adst = _parse_aregs(ops[0])
            asrc = _parse_aregs(ops[3])
            for ar in adst | asrc:
                if ar in mfma_agpr_write_cyc:
                    gap = cycles - mfma_agpr_write_cyc[ar]
                    min_mfma_to_mfma_same = min(min_mfma_to_mfma_same, gap)
                    assert gap >= 4, (
                        f"{stem}:{lineno}: MFMA->MFMA same-AGPR hazard on a{ar} (gap={gap} < 4) in `{code}`"
                    )
            for ar in adst:
                mfma_agpr_write_cyc[ar] = cycles
            for vr in vsrcs:
                mfma_vsrc_read_cyc[vr] = cycles
            cycles += 1
            continue

        if mnem == "v_accvgpr_read_b32":
            for ar in _parse_aregs(ops[1]):
                if ar in mfma_agpr_write_cyc:
                    gap = cycles - mfma_agpr_write_cyc[ar]
                    min_mfma_to_read = min(min_mfma_to_read, gap)
                    assert gap >= 19, (
                        f"{stem}:{lineno}: MFMA->accvgpr_read hazard on a{ar} (gap={gap} < 19) in `{code}`"
                    )
            for dv in _parse_vregs(ops[0]):
                valu_write_cyc[dv] = cycles
            cycles += 1
            continue

        if mnem == "v_readfirstlane_b32":
            for src_r in _parse_vregs(ops[1]):
                if src_r in valu_write_cyc:
                    gap = cycles - valu_write_cyc[src_r]
                    assert gap >= 1, (
                        f"{stem}:{lineno}: VALU->readfirstlane hazard on v{src_r} (gap={gap} < 1) in `{code}`"
                    )
            cycles += 1
            continue

        if mnem.startswith("v_") and not mnem.startswith("v_cmp_"):
            for dv in _parse_vregs(ops[0]):
                valu_write_cyc[dv] = cycles

        cycles += 1

    if stem == "dsv41_c4_mla_idx_logits_t1_kp":
        assert barrier_cnt == 0, f"{stem}: expected 0 s_barrier, found {barrier_cnt}"
        assert mfma_cnt == 16, f"{stem}: expected 16 v_mfma_f32_16x16x16f16, found {mfma_cnt}"

    m_lds = re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", asm_src)
    lds_b = int(m_lds.group(1)) if m_lds else 0
    stats = {
        "insts": inst_cnt,
        "barriers": barrier_cnt,
        "mfmas": mfma_cnt,
        "lds_bytes": lds_b,
        "min_valu_to_mfma": min_valu_to_mfma,
        "min_mfma_to_mfma_same": min_mfma_to_mfma_same,
        "min_mfma_to_read": min_mfma_to_read,
        "min_mfma_vsrc_war": min_mfma_vsrc_war,
    }
    return max_v, max_a, max_s, stats


# ============================================================================
# 4. Comprehensive Numerical & Behavioral Self-Test
# ============================================================================

def _fp16_bits_to_f32(u16: int) -> float:
    return struct.unpack("<e", struct.pack("<H", u16 & 0xFFFF))[0]


def _f32_to_fp16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(x)))[0]


def _fp8_e4m3fn_to_f32_ref(b: int) -> float:
    """Reference matching `cdna/hip/mla.hip:decode4_fp8_e4m3fn` (256/256)."""
    f_bits = ((b & 0x80) << 24) | ((b & 0x7F) << 20)
    f_val = struct.unpack("<f", struct.pack("<I", f_bits))[0]
    return struct.unpack("<f", struct.pack("<f", f_val * (2.0 ** 120)))[0]


def _asm_unpack4_fp8_to_fp16_pair(w_u32: int) -> tuple[list[float], list[float]]:
    """Exact bit-level model of `_emit_unpack4_fp8_to_fp16x2_pair` with FTZ=0."""
    m_s0 = 0x80008000
    m_e0 = 0x3F803F80
    # ev = (((w << 7) & 0x3F803F80) | ((w << 8) & 0x80008000)) * 256.0h
    ev_raw = (((w_u32 << 7) & m_e0) | ((w_u32 << 8) & m_s0)) & 0xFFFFFFFF
    od_raw = (((w_u32 >> 1) & m_e0) | (w_u32 & m_s0)) & 0xFFFFFFFF

    def mul256_pk_f16(u32: int) -> list[float]:
        lo = _fp16_bits_to_f32(u32 & 0xFFFF) * 256.0
        hi = _fp16_bits_to_f32((u32 >> 16) & 0xFFFF) * 256.0
        # Verify exact round-trip through normal FP16 (no subnormal flush in MFMA!)
        lo16 = _fp16_bits_to_f32(_f32_to_fp16_bits(lo))
        hi16 = _fp16_bits_to_f32(_f32_to_fp16_bits(hi))
        return [lo16, hi16]

    return mul256_pk_f16(ev_raw), mul256_pk_f16(od_raw)


def _run_self_test() -> None:
    import random

    rng = random.Random(20270102)

    # 1. Verify 256/256 OCP FP8 E4M3FN byte parity (normal + zero + all 14 subnormals + 0x7F/0xFF)
    fp8_lut = [0.0] * 256
    for b0 in range(256):
        b1 = (b0 * 37 + 13) & 0xFF
        b2 = (b0 * 91 + 7) & 0xFF
        b3 = (b0 * 173 + 29) & 0xFF
        w = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        ev, od = _asm_unpack4_fp8_to_fp16_pair(w)
        got = [ev[0], od[0], ev[1], od[1]]
        ref = [_fp8_e4m3fn_to_f32_ref(b) for b in (b0, b1, b2, b3)]
        fp8_lut[b0] = got[0]
        for idx, (g, r) in enumerate(zip(got, ref)):
            assert g == r and math.copysign(1.0, g) == math.copysign(1.0, r), (
                f"FP8->FP16 mismatch at byte {[b0,b1,b2,b3][idx]:#04x}: got={g} ref={r}"
            )
            # Confirm non-zero E4M3FN values become NORMAL FP16 (>= 2^-14)
            if r != 0.0:
                assert abs(g) >= 2.0 ** -14, f"Subnormal FP16 produced for {r}"

    # 2. Simulate full tiled kv_val layout + 4-wave MFMA indexer across heterogeneous live_end & OOB
    num_blocks = 16
    max_blocks = 20
    q_bytes = [rng.randint(0, 255) & 0xFE for _ in range(32 * 128)]  # avoid 0x7F/0xFF NaNs
    # Inject explicit subnormals (0x01..0x07, 0x81..0x87)
    for i in range(0, 32 * 128, 31):
        q_bytes[i] = rng.choice([0x00, 0x80, 0x01, 0x03, 0x07, 0x81, 0x84, 0x87])
    q_f = [fp8_lut[b] for b in q_bytes]
    weights = [rng.uniform(0.1, 1.5) for _ in range(32)]
    kv_val = bytearray(num_blocks * 4096)
    kv_sc = [rng.uniform(0.25, 4.0) for _ in range(num_blocks * 32)]
    for i in range(len(kv_val)):
        kv_val[i] = rng.randint(0, 255) & 0xFE
    bt = [rng.randint(0, num_blocks - 1) for _ in range(max_blocks)]
    bt[3] = -5          # negative OOB -> clamp to 0 + oob_flag=1
    bt[7] = num_blocks  # >= num_blocks OOB -> clamp to num_blocks-1 + oob_flag=1

    for live_end in (0, 1, 15, 16, 17, 63, 64, 200, 257):
        max_model_len = 300
        cap_len = min(max_model_len, max_blocks * 32)
        eff_live = max(0, min(live_end, cap_len))
        total_subs = (eff_live + 15) >> 4
        out_asm = [-999.0] * max_model_len
        oob_asm = 0

        # Simulate 4-wave persistent kernel
        grid_x = max(1, min((total_subs + 3) // 4, 4))
        step_subs = grid_x * 4
        for cta in range(grid_x):
            for wave in range(4):
                sub = cta * 4 + wave
                while sub < total_subs:
                    blk_idx = sub >> 1
                    in_blk_sub = sub & 1
                    pg = bt[blk_idx]
                    if (pg & 0xFFFFFFFF) >= num_blocks:
                        pg = 0 if pg < 0 else (num_blocks - 1)
                        oob_asm = 1
                    base = pg * 4096 + in_blk_sub * 2048
                    # Verify 2x dwordx4 load + LDS write + dt/lgrp/lcol read matches tiled layout
                    lds = kv_val[base : base + 2048]
                    for lcol in range(16):
                        pos = sub * 16 + lcol
                        if pos >= eff_live:
                            continue
                        # Build unpacked even/odd pairs per (dt, g) matching hardware unpack
                        k_dt = [
                            fp8_lut[lds[dt * 256 + lcol * 16 + g * 4 + c]]
                            for dt in range(8)
                            for g in range(4)
                            for c in (0, 2, 1, 3)
                        ]
                        s_lgrp = [0.0, 0.0, 0.0, 0.0]
                        for lgrp in range(4):
                            for h_off in (0, 16):
                                for i in range(4):
                                    h = h_off + lgrp * 4 + i
                                    hb = h * 128
                                    acc = 0.0
                                    idx_k = 0
                                    for dt in range(8):
                                        for g in range(4):
                                            qb = hb + dt * 16 + g * 4
                                            acc += q_f[qb + 0] * k_dt[idx_k + 0] + q_f[qb + 2] * k_dt[idx_k + 1]
                                            acc += q_f[qb + 1] * k_dt[idx_k + 2] + q_f[qb + 3] * k_dt[idx_k + 3]
                                            idx_k += 4
                                    s_lgrp[lgrp] += max(acc, 0.0) * weights[h]
                        tot = (s_lgrp[0] + s_lgrp[1]) + (s_lgrp[2] + s_lgrp[3])
                        out_asm[pos] = tot * kv_sc[pg * 32 + in_blk_sub * 16 + lcol]
                    sub += step_subs

        # Reference direct calculation matching mla.hip
        oob_ref = 0
        for pos in range(max_model_len):
            if pos >= eff_live:
                assert out_asm[pos] == -999.0, f"Untouched tail overwritten at pos={pos}"
                continue
            blk_idx = pos >> 5
            in_blk = pos & 31
            tb, to = in_blk >> 4, in_blk & 15
            pg = bt[blk_idx]
            if pg < 0 or pg >= num_blocks:
                oob_ref = 1
                pg = 0 if pg < 0 else (num_blocks - 1)
            sb = pg * 4096 + tb * 2048 + to * 16
            kvec = [_fp8_e4m3fn_to_f32_ref(kv_val[sb + (d >> 4) * 256 + (d & 15)]) for d in range(128)]
            tot = 0.0
            for h in range(32):
                dot = sum(_fp8_e4m3fn_to_f32_ref(q_bytes[h * 128 + d]) * kvec[d] for d in range(128))
                tot += weights[h] * max(0.0, dot)
            ref_v = tot * kv_sc[pg * 32 + in_blk]
            assert abs(out_asm[pos] - ref_v) <= 1e-4 * max(1.0, abs(ref_v)), (
                f"Indexer mismatch at live_end={live_end} pos={pos}: asm={out_asm[pos]} ref={ref_v}"
            )
        assert oob_asm == oob_ref, f"OOB flag mismatch at live_end={live_end}: {oob_asm} vs {oob_ref}"

    # 3. Simulate multi-CTA mask_cand kernel across edge cases (incl. tail, empty, all-kept, OOB cands)
    for live_end, stride0, cands in [
        (0, 64, [0, 1]),
        (1, 16, [0]),
        (1, 16, [5, -1]),
        (7, 16, [0]),
        (200, 256, [-1, 0, 24, 99999]),
        (257, 512, list(range(33))),  # all-kept fast skip + tail
        (4099, 4112, [0, 1, 511, 512, -3, 131072]),
    ]:
        arr_asm = [float(i + 1) for i in range(stride0)]
        arr_ref = list(arr_asm)
        eff_live = max(0, min(live_end, stride0))
        # Reference
        live_blks = (eff_live + 7) // 8 if eff_live > 0 else 0
        kept = {b for b in cands if 0 <= b < live_blks and b < 131072}
        for pos in range(eff_live):
            b = pos >> 3
            if b < 131072 and b not in kept:
                arr_ref[pos] = float("-inf")
        # Multi-CTA ASM model
        if eff_live > 0:
            eff_blocks = min(((eff_live - 1) >> 3) + 1, 131072)
            num_words = (eff_blocks + 31) >> 5
            grid_y = max(1, min((num_words + 3) // 4, 7))
            for cta_y in range(grid_y):
                if cta_y * 4 >= num_words:
                    continue
                s_bits = [0] * num_words
                for b in cands:
                    if (b & 0xFFFFFFFF) < eff_blocks:
                        s_bits[b >> 5] |= 1 << (b & 31)
                for wave in range(4):
                    w_idx = cta_y * 4 + wave
                    while w_idx < num_words:
                        bw = s_bits[w_idx]
                        if bw != 0xFFFFFFFF:
                            pos_base = w_idx * 256
                            rem = eff_live - pos_base
                            for lane in range(64):
                                if (bw & (1 << (lane >> 1))) == 0:
                                    if rem >= 256:
                                        for c in range(4):
                                            arr_asm[pos_base + lane * 4 + c] = float("-inf")
                                    else:
                                        for c in range(4):
                                            if lane * 4 + c < rem:
                                                arr_asm[pos_base + lane * 4 + c] = float("-inf")
                        w_idx += grid_y * 4
        assert arr_asm == arr_ref, f"Mask mismatch at live_end={live_end}, stride0={stride0}"

    print(
        "[emit_dsv41_mla_c4] SELF-TEST PASS: 256/256 FP8->FP16 unpack, "
        "tiled KV MFMA indexer (+OOB/tails), and multi-CTA candidate bitmask verified!"
    )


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
                "Usage: python3 asm_gen/emit_dsv41_mla_c4.py "
                "[--emit-s <dir> | --verify-dir <dir> | --dry-run] [--self-test]",
                file=sys.stderr,
            )
            return 2

    if emit_dir is None and verify_dir is None and not dry_run and not self_test:
        dry_run = True

    if self_test:
        _run_self_test()

    specs = collect_dsv41_mla_c4_specs()
    if emit_dir is not None:
        os.makedirs(emit_dir, exist_ok=True)

    exact = 0
    failures = 0
    for stem, asm_src, ksz, max_v_lim, max_a_lim, max_s_lim in specs:
        max_v, max_a, max_s, st = verify_dsv41_c4_strict(
            asm_src, stem, ksz, max_v_lim, max_a_lim, max_s_lim
        )
        a_str = f"a{max_a}" if max_a >= 0 else "--"
        if emit_dir is not None:
            out_path = os.path.join(emit_dir, f"{stem}.s")
            with open(out_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(asm_src)
            print(
                f"  [EMIT-OK] {stem:34s} | {len(asm_src):6d} B | "
                f"max_v=v{max_v:2d} (decl {max_v_lim:2d}), max_a={a_str:2s} (decl {max_a_lim}), "
                f"max_s=s{max_s:2d} (decl {max_s_lim}), lds={st['lds_bytes']:5d} B | "
                f"insts={st['insts']} bar={st['barriers']} mfma={st['mfmas']} "
                f"min_gaps(v2m={st['min_valu_to_mfma']},m2m={st['min_mfma_to_mfma_same']},"
                f"m2r={st['min_mfma_to_read']},war={st['min_mfma_vsrc_war']})"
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
                f"max_s=s{max_s:2d} (decl {max_s_lim}), lds={st['lds_bytes']:5d} B | "
                f"insts={st['insts']} bar={st['barriers']} mfma={st['mfmas']} "
                f"min_gaps(v2m={st['min_valu_to_mfma']},m2m={st['min_mfma_to_mfma_same']},"
                f"m2r={st['min_mfma_to_read']},war={st['min_mfma_vsrc_war']})"
            )

    if verify_dir is not None:
        if failures > 0:
            print(
                f"[emit_dsv41_mla_c4] VERIFY FAIL: exact={exact}/{len(specs)}, failures={failures}",
                file=sys.stderr,
            )
            return 1
        print(
            f"[emit_dsv41_mla_c4] VERIFY PASS: {exact}/{len(specs)} `.s` files match 100% byte-for-byte"
        )
        return 0

    print(
        f"[emit_dsv41_mla_c4] SUCCESS: {len(specs)}/{len(specs)} Wave C4 MLA gfx90a kernels verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
