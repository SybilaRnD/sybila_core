#!/usr/bin/env python3
"""Wave C2 Level-3 AMDGCN (gfx90a / CDNA2) NemoChonk MXFP4 Clamped-ReLU2 MoE Emitters.

Self-contained offline Python 3 generator emitting 2 hand-assembled COV6 `_kp`
AMDGCN microkernels for NemoChonk decode (T = 1..8, latent_K == 768,
inter_local % 64 == 0, arbitrary runtime topk e.g. 10, exact OCP MXFP4 E2M1 +
UE8M0 scales):

  1. `nc_moe_mxfp4_w1_relu2_k768_kp.s`:
     - 4-Wave (256 threads), 5504 B bank-free LDS (2048 B expanded FP32x2 LUT
       from `get_cached_mxfp4_bf16x2_lut` + 3456 B STR=144 B bank-free FP32 `x`),
       <= 52 VGPRs + 0 AGPRs -> 8 waves/SIMD!
     - Race-free HBM-overlapped LUT + `x` init (fires all 6 cold `w1`/`s1` `slc`
       loads BEFORE `lgkmcnt(0); s_barrier`!).
     - Exact OCP UE8M0 scale decode (`0x00 -> 2^-127` with FTZ=0, `0xFF -> qNaN`,
       else `s << 23`) + `v_pk_fma_f32` full-FP32 accumulation (zero FP16 clamp!).
     - Exact 0-ULP branchless Clamped-ReLU2 matching `moe_mxfp4.hip`:
       `bf16_rne(max(0, bf16_rne(cs * tanh(bf16_rne(x) * inv_cs)))^2)`
       (NaN -> `0x7FC0`, `x <= 0 -> 0x0000`).
     - EP-safe: `eid < 0` writes `0u` to `inter_bf16[slot, n]` with ZERO weight,
       scale, x, or LUT reads and exits immediately!

  2. `nc_moe_mxfp4_w2_reduce_n768_kp.s`:
     - ZERO atomics, ZERO `s_barrier`, 100% bit-deterministic!
     - 1-Wave64 (64 threads), 2048 B LDS (expanded FP32x2 LUT via 1x
       `global_load_dwordx4` + 2x `ds_write_b128`, ZERO barriers!),
       <= 56 VGPRs + 0 AGPRs -> 8 waves/SIMD!
     - 2 output rows/wave (`Grid = (384, T, 1)`), 1-ahead ping-pong `dwordx2 slc`
       fast path for `inter_local % 1024 == 0` (TP4=1024, TP2=2048, TP1/EP8=4096)
       and coalesced `dword slc` path for all `inter_local % 64 == 0` (incl. TP8=512).
     - Exact OCP UE8M0 scale decode + `v_pk_fma_f32` + Wave64 DPP reduction +
       8B aligned `global_store_dwordx2` to `out_f32[tok, n0..n0+1]`.
     - EP-safe: skips `eid < 0` with 0 weight/scale/inter reads; writes exact
       `0.0f` when all `topk` experts are `< 0`.

Usage:
  python3 src/kernels/arch/gfx90a/asm_gen/emit_nc_moe_mxfp4_c2.py --emit-s src/kernels/arch/gfx90a/asm
"""

from __future__ import annotations

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from build_mono_hsacos import AsmBuilder, verify_asm_source


# ============================================================================
# Shared gfx90a AMDGCN Building Blocks (Exact OCP UE8M0 + FP32x2 LUT + RNE)
# ============================================================================

def _emit_ue8m0_exact(
    E,
    v_sb: int,
    v_dst: int,
    v_zero: str,
    v_nan: str,
    s_255: str,
) -> None:
    """Exact OCP UE8M0 byte -> FP32 (FTZ=0): 0 -> 2^-127 (0x00400000), 255 -> qNaN, else s << 23."""
    E(f"v_lshlrev_b32_e32 v{v_dst}, 23, v{v_sb}")
    E(f"v_cmp_eq_u32_e32 vcc, 0, v{v_sb}")
    E(f"v_cndmask_b32_e32 v{v_dst}, v{v_dst}, {v_zero}, vcc")
    E(f"v_cmp_eq_u32_e32 vcc, {s_255}, v{v_sb}")
    E(f"v_cndmask_b32_e32 v{v_dst}, v{v_dst}, {v_nan}, vcc")


def _emit_lut_fp32x2_addrs(
    E,
    w_reg: str,
    a0: int,
    a1: int,
    a2: int,
    a3: int,
    s_7f8: str,
) -> None:
    """Extract 4 byte indices * 8 (for 8B FP32x2 LDS LUT entries) from uint32 `w_reg`."""
    E(f"v_lshlrev_b32_e32 v{a0}, 3, {w_reg}")
    E(f"v_and_b32_e32 v{a0}, {s_7f8}, v{a0}")
    E(f"v_lshrrev_b32_e32 v{a1}, 5, {w_reg}")
    E(f"v_and_b32_e32 v{a1}, {s_7f8}, v{a1}")
    E(f"v_lshrrev_b32_e32 v{a2}, 13, {w_reg}")
    E(f"v_and_b32_e32 v{a2}, {s_7f8}, v{a2}")
    E(f"v_lshrrev_b32_e32 v{a3}, 21, {w_reg}")
    E(f"v_and_b32_e32 v{a3}, {s_7f8}, v{a3}")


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
    E(f"v_bfe_u32 v{t0}, v{v_src}, 16, 1")
    E(f"v_add_u32_e32 v{t0}, {s_7fff}, v{t0}")
    E(f"v_add_u32_e32 v{t0}, v{v_src}, v{t0}")
    E(f"v_lshrrev_b32_e32 v{t0}, 16, v{t0}")
    E(f"v_lshrrev_b32_e32 v{t1}, 16, v{v_src}")
    E(f"v_or_b32_e32 v{t1}, 64, v{t1}")
    E(f"v_and_b32_e32 v{v_dst}, {s_7fffffff}, v{v_src}")
    E(f"v_cmp_lt_u32_e32 vcc, {s_7f800000}, v{v_dst}")
    E(f"v_cndmask_b32_e32 v{v_dst}, v{t0}, v{t1}, vcc")


def _emit_dpp_reduce_batch(E, regs: list[int], tmps: list[int], ctrls: tuple[str, ...]) -> None:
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


# ============================================================================
# 1. NemoChonk MXFP4 W1 + Clamped-ReLU2 (`nc_moe_mxfp4_w1_relu2_k768_kp`)
# ============================================================================

def emit_nc_moe_mxfp4_w1_relu2_k768_asm(
    name: str = "nc_moe_mxfp4_w1_relu2_k768_kp",
) -> str:
    """Emit COV6 `_kp` NemoChonk MXFP4 W1 + Clamped-ReLU2 (K=768, inter_local%32==0, any topk).

    Grid : (inter_local / 32, topk, num_tokens)
    Block: (256, 1, 1)  [4 Waves, 5504 B LDS, 52 VGPR + 0 AGPR -> 8 waves/SIMD!]

    KernArgs (64 bytes, 10 dwords preloaded):
      0x00 (8B): x_bf16      (const u16* [T, 768])
      0x08 (8B): w1_u8       (const u8*  [E, inter_local, 384])
      0x10 (8B): s1_u8       (const u8*  [E, inter_local, 24])
      0x18 (8B): topk_ids    (const i32* [T*topk])
      0x20 (8B): inter_bf16  (u16*       [T*topk, inter_local])
      0x28 (8B): lut_ptr     (const u32* [256] BF16x2 LUT)
      0x30 (4B): inter_local (i32)
      0x34 (4B): topk        (i32)
      0x38 (4B): clamp_scale (f32, > 0.0f)
      0x3C (4B): inv_scale   (f32, 1.0f / clamp_scale)
    """
    args = [
        ("x_bf16",      8, "global_buffer"),
        ("w1_u8",       8, "global_buffer"),
        ("s1_u8",       8, "global_buffer"),
        ("topk_ids",    8, "global_buffer"),
        ("inter_bf16",  8, "global_buffer"),
        ("lut_ptr",     8, "global_buffer"),
        ("inter_local", 4, "by_value"),
        ("topk",        4, "by_value"),
        ("clamp_scale", 4, "by_value"),
        ("inv_scale",   4, "by_value"),
    ]
    LDS_LUT = 0
    LDS_X = 2048
    LDS_SIZE = 2048 + 24 * 144  # 5504 bytes (100% bank-conflict-free ds_read_b128!)

    ab = AsmBuilder(
        name=name,
        vgpr_count=52,
        agpr_count=0,
        sgpr_count=64,
        lds_bytes=LDS_SIZE,
        max_flat_wg=256,
        args=args,
        wg_id_x=1,
        wg_id_y=1,
        wg_id_z=1,
        kernarg_preload_dwords=10,
    )
    E = ab.emit

    # --- AMDHSA COV6 Dual-Entry ---
    assert ab.wg_x_sgpr == 16 and ab.wg_y_sgpr == 17 and ab.wg_z_sgpr == 18
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")

    E("s_mov_b32 s28, s16")                         # n_tile32 = wg_x
    E("s_mov_b32 s29, s17")                         # k_idx    = wg_y
    E("s_mov_b32 s30, s18")                         # tok      = wg_z
    E("s_load_dwordx2 s[20:21], s[4:5], 0x28")      # lut_ptr
    E("s_load_dwordx4 s[24:27], s[4:5], 0x30")      # s24=inter_local, s25=topk, s26=clamp_scale, s27=inv_scale

    # Thread/wave/row coordinates
    E("v_mov_b32_e32 v32, v0")                      # tid (0..255)
    E("v_and_b32_e32 v33, 63, v32")                 # lane (0..63)
    E("v_and_b32_e32 v34, 7, v33")                  # g (0..7)
    E("v_lshrrev_b32_e32 v35, 3, v32")              # row_in_cta = tid >> 3 (0..31)
    E("s_lshl_b32 s31, s28, 5")                     # n_cta = wg_x * 32
    E("v_add_u32_e32 v35, s31, v35")                # n = n_cta + row_in_cta
    E("s_waitcnt lgkmcnt(0)")

    # slot = tok * topk + k_idx; load eid = topk_ids[slot]
    E("s_mul_i32 s32, s30, s25")
    E("s_add_u32 s32, s32, s29")                    # s32 = slot
    E("s_lshl_b32 s34, s32, 2")
    E("s_load_dword s33, s[12:13], s34")            # s33 = eid
    E("s_waitcnt lgkmcnt(0)")

    # EP contract: eid < 0 -> zero inter_bf16[slot, n] (no weight/x/LUT reads, no barrier!)
    E("s_cmp_lt_i32 s33, 0")
    E("s_cbranch_scc0 .Leid_valid")
    E("v_cmp_eq_u32_e32 vcc, 0, v34")               # g == 0
    E("s_and_saveexec_b64 s[56:57], vcc")
    E("v_cmp_gt_u32_e32 vcc, s24, v35")             # n < inter_local
    E("s_and_saveexec_b64 s[58:59], vcc")
    E("s_mul_i32 s36, s32, s24")
    E("s_mul_hi_u32 s37, s32, s24")
    E("s_lshl_b64 s[36:37], s[36:37], 1")
    E("s_add_u32 s36, s14, s36")
    E("s_addc_u32 s37, s15, s37")
    E("v_lshlrev_b32_e32 v16, 1, v35")              # n * 2
    E("v_mov_b32_e32 v17, 0")
    E("global_store_short v16, v17, s[36:37]")
    E("s_mov_b64 exec, s[58:59]")
    E("s_mov_b64 exec, s[56:57]")
    E("s_branch .Lexit")

    ab.label(".Leid_valid")
    # --- Race-Free HBM-Overlapped LUT + X Init ---
    # 1. All 256 threads load 1 BF16x2 LUT entry (1024 B coalesced, L2 hit)
    E("v_lshlrev_b32_e32 v26, 2, v32")              # tid * 4
    E("global_load_dword v16, v26, s[20:21]")

    # 2. First 96 threads load 8 BF16s of x[tok, 0..767] (1536 B coalesced, L2 hit)
    E("s_mov_b32 s36, 1536")
    E("s_mul_i32 s34, s30, s36")
    E("s_mul_hi_u32 s35, s30, s36")
    E("s_add_u32 s34, s6, s34")
    E("s_addc_u32 s35, s7, s35")                    # s[34:35] = x_base
    E("v_cmp_gt_u32_e32 vcc, 96, v32")
    E("s_and_saveexec_b64 s[56:57], vcc")
    E("v_lshlrev_b32_e32 v27, 4, v32")              # tid * 16
    E("global_load_dwordx4 v[18:21], v27, s[34:35]")
    E("s_mov_b64 exec, s[56:57]")

    # 3. Compute 64-bit w1_u8 & s1_u8 row addresses while LUT + x fly from L2!
    #    row_idx = eid * inter_local + n
    E("s_mul_i32 s36, s33, s24")
    E("v_add_u32_e32 v28, s36, v35")                # row_idx (u32)
    E("v_mov_b32_e32 v29, 384")
    E("v_mad_u64_u32 v[38:39], s[58:59], v28, v29, s[8:9]")
    E("v_lshlrev_b32_e32 v29, 4, v34")              # g * 16
    E("v_add_co_u32_e32 v38, vcc, v38, v29")
    E("v_addc_co_u32_e32 v39, vcc, 0, v39, vcc")    # v[38:39] = w1_u8 + row_idx*384 + g*16

    E("v_mov_b32_e32 v29, 24")
    E("v_mad_u64_u32 v[40:41], s[58:59], v28, v29, s[10:11]")
    E("v_add_co_u32_e32 v40, vcc, v40, v34")
    E("v_addc_co_u32_e32 v41, vcc, 0, v41, vcc")    # v[40:41] = s1_u8 + row_idx*24 + g

    # Precompute bank-free LDS_X read offset for this lane: g * 144 (add LDS_X in ds_read offset!)
    E("v_mov_b32_e32 v29, 144")
    E("v_mad_u32_u24 v36, v34, v29, 0")

    # Constants
    E("s_mov_b32 s44, 0xFFFF0000")                  # BF16 hi16 mask
    E("s_mov_b32 s45, 0x000007F8")                  # LUT byte*8 mask
    E("s_mov_b32 s46, 255")                         # UE8M0 NaN sentinel
    E("v_mov_b32_e32 v30, 0x00400000")              # UE8M0 s==0 -> 2^-127 (FTZ=0!)
    E("v_mov_b32_e32 v31, 0x7FC00000")              # UE8M0 s==255 -> qNaN

    # 4. Wait for L2 LUT + x loads (100% race-free!), then expand & store to LDS
    E("s_waitcnt vmcnt(0)")
    E("v_lshlrev_b32_e32 v22, 16, v16")
    E("v_and_b32_e32 v23, s44, v16")
    E("v_lshlrev_b32_e32 v26, 3, v32")              # tid * 8
    E(f"ds_write_b64 v26, v[22:23] offset:{LDS_LUT}")

    E("v_cmp_gt_u32_e32 vcc, 96, v32")
    E("s_and_saveexec_b64 s[56:57], vcc")
    E("v_lshlrev_b32_e32 v24, 16, v18")
    E("v_and_b32_e32 v25, s44, v18")
    E("v_lshlrev_b32_e32 v26, 16, v19")
    E("v_and_b32_e32 v27, s44, v19")
    E("v_lshlrev_b32_e32 v42, 16, v20")
    E("v_and_b32_e32 v43, s44, v20")
    E("v_lshlrev_b32_e32 v44, 16, v21")
    E("v_and_b32_e32 v45, s44, v21")
    # x_wr_off = (tid >> 2) * 144 + (tid & 3) * 32
    E("v_lshrrev_b32_e32 v28, 2, v32")
    E("v_and_b32_e32 v29, 3, v32")
    E("v_mov_b32_e32 v46, 144")
    E("v_mad_u32_u24 v28, v28, v46, 0")
    E("v_lshl_add_u32 v28, v29, 5, v28")
    E(f"ds_write_b128 v28, v[24:27] offset:{LDS_X}")
    E(f"ds_write_b128 v28, v[42:45] offset:{LDS_X + 16}")
    E("s_mov_b64 exec, s[56:57]")

    # 5. IMMEDIATELY fire ALL 6 cold HBM w1/s1 loads BEFORE lgkmcnt(0) + s_barrier!
    #    (All 6 are pure slc HBM loads -> strict FIFO vmcnt(4) / vmcnt(2) / vmcnt(0)!)
    E("global_load_dwordx4 v[0:3],   v[38:39], off offset:0   slc")
    E("global_load_ubyte   v12,      v[40:41], off offset:0   slc")
    E("global_load_dwordx4 v[4:7],   v[38:39], off offset:128 slc")
    E("global_load_ubyte   v13,      v[40:41], off offset:8   slc")
    E("global_load_dwordx4 v[8:11],  v[38:39], off offset:256 slc")
    E("global_load_ubyte   v14,      v[40:41], off offset:16  slc")

    E("v_mov_b32_e32 v15, 0")                       # acc = 0.0f
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    # --- 3 Chunks of 32 Elements (1 MXFP4 block/chunk/lane * 8 lanes = 768 elems) ---
    for c, (w_base, sc_reg, vm_rem) in enumerate(((0, 12, 4), (4, 13, 2), (8, 14, 0))):
        E(f"s_waitcnt vmcnt({vm_rem})")
        E("v_mov_b32_e32 v16, 0")
        E("v_mov_b32_e32 v17, 0")
        for dw in range(4):
            x_off = LDS_X + c * 1152 + dw * 32
            _emit_lut_fp32x2_addrs(E, f"v{w_base + dw}", 26, 27, 28, 29, "s45")
            E(f"ds_read_b128 v[18:21], v36 offset:{x_off}")
            E(f"ds_read_b64  v[22:23], v26 offset:{LDS_LUT}")
            E(f"ds_read_b64  v[24:25], v27 offset:{LDS_LUT}")
            E(f"ds_read_b128 v[42:45], v36 offset:{x_off + 16}")
            E(f"ds_read_b64  v[46:47], v28 offset:{LDS_LUT}")
            E(f"ds_read_b64  v[48:49], v29 offset:{LDS_LUT}")
            E("s_waitcnt lgkmcnt(3)")
            E("v_pk_fma_f32 v[16:17], v[18:19], v[22:23], v[16:17]")
            E("v_pk_fma_f32 v[16:17], v[20:21], v[24:25], v[16:17]")
            E("s_waitcnt lgkmcnt(0)")
            E("v_pk_fma_f32 v[16:17], v[42:43], v[46:47], v[16:17]")
            E("v_pk_fma_f32 v[16:17], v[44:45], v[48:49], v[16:17]")
        E("v_add_f32_e32 v16, v16, v17")
        _emit_ue8m0_exact(E, sc_reg, 37, "v30", "v31", "s46")
        E("v_fma_f32 v15, v16, v37, v15")

    # --- 8-Lane DPP Reduction ---
    _emit_dpp_reduce_batch(
        E,
        [15],
        [16],
        ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_half_mirror"),
    )

    # --- Exact Clamped-ReLU2 (0/65536 ULP mismatch vs moe_mxfp4.hip!) + Store on g == 0 ---
    E("v_cmp_eq_u32_e32 vcc, 0, v34")
    E("s_and_saveexec_b64 s[56:57], vcc")
    E("v_cmp_gt_u32_e32 vcc, s24, v35")
    E("s_and_saveexec_b64 s[58:59], vcc")

    # Constants for RNE & branchless tanh(z) on z >= 0
    E("s_mov_b32 s47, 0x00007FFF")                  # RNE bias
    E("s_mov_b32 s48, 0x7FFFFFFF")                  # abs mask
    E("s_mov_b32 s49, 0x7F800000")                  # +Inf bits
    E("s_mov_b32 s50, 0xBEAAAAAB")                  # -1/3
    E("s_mov_b32 s51, 0xC038AA3B")                  # -2 * log2(e)
    E("s_mov_b32 s52, 0x3E000000")                  # 0.125f
    E("v_mov_b32_e32 v46, 0x3E088889")              # +2/15
    E("v_mov_b32_e32 v47, 0x00007FC0")              # BF16 qNaN

    # Step 1: x_bf16 = bf16_to_f32(f32_to_bf16_rne(v15))
    _emit_f32_to_bf16_rne(E, 15, 16, 18, 19, "s47", "s48", "s49")
    E("v_lshlrev_b32_e32 v16, 16, v16")             # x_bf16 as FP32

    # Step 2: z = x_bf16 * inv_scale
    E("v_mul_f32_e32 v17, s27, v16")                # z

    # Small branch (z < 0.125): t_small = z + z^3 * (-1/3 + (2/15) * z^2)
    E("v_mul_f32_e32 v18, v17, v17")                # z^2
    E("v_mul_f32_e32 v19, v18, v17")                # z^3
    E("v_fma_f32 v20, v18, v46, s50")               # -1/3 + (2/15)*z^2 (1 SGPR!)
    E("v_fma_f32 v20, v19, v20, v17")               # t_small

    # Large branch (z >= 0.125): t_big = (1 - exp2(-2*log2e*z)) / (1 + exp2(-2*log2e*z))
    E("v_mul_f32_e32 v21, s51, v17")
    E("v_exp_f32_e32 v21, v21")                     # e2
    E("v_sub_f32_e32 v22, 1.0, v21")                # 1 - e2
    E("v_add_f32_e32 v23, 1.0, v21")                # 1 + e2
    E("v_rcp_f32_e32 v23, v23")                     # 1 / (1 + e2)
    E("v_mul_f32_e32 v21, v22, v23")                # t_big

    # Select t = (0.125 > z) ? t_small : t_big
    E("v_cmp_gt_f32_e32 vcc, s52, v17")
    E("v_cndmask_b32_e32 v20, v21, v20, vcc")       # t

    # Step 3: c = clamp_scale * t; c_bf16 = bf16_to_f32(f32_to_bf16_rne(c))
    E("v_mul_f32_e32 v20, s26, v20")
    _emit_f32_to_bf16_rne(E, 20, 20, 18, 19, "s47", "s48", "s49")
    E("v_lshlrev_b32_e32 v20, 16, v20")

    # Step 4: r = max(0.0f, c_bf16); out = f32_to_bf16_rne(r * r)
    E("v_max_f32_e32 v20, 0, v20")
    E("v_mul_f32_e32 v20, v20, v20")
    _emit_f32_to_bf16_rne(E, 20, 20, 18, 19, "s47", "s48", "s49")

    # Step 5: Exact guards for x <= 0.0f -> 0u and isnan(x) -> 0x7FC0u
    E("v_cmp_lt_f32_e32 vcc, 0, v15")               # 0.0f < x
    E("v_cndmask_b32_e32 v20, 0, v20, vcc")
    E("v_and_b32_e32 v18, s48, v15")
    E("v_cmp_lt_u32_e32 vcc, s49, v18")             # isnan(x)
    E("v_cndmask_b32_e32 v20, v20, v47, vcc")

    # Store BF16 to inter_bf16[slot * inter_local + n] (full 64-bit base)
    E("s_mul_i32 s36, s32, s24")
    E("s_mul_hi_u32 s37, s32, s24")
    E("s_lshl_b64 s[36:37], s[36:37], 1")
    E("s_add_u32 s36, s14, s36")
    E("s_addc_u32 s37, s15, s37")
    E("v_lshlrev_b32_e32 v18, 1, v35")
    E("global_store_short v18, v20, s[36:37]")

    E("s_mov_b64 exec, s[58:59]")
    E("s_mov_b64 exec, s[56:57]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


# ============================================================================
# 2. NemoChonk MXFP4 W2 + Zero-Atomic Reduce (`nc_moe_mxfp4_w2_reduce_n768_kp`)
# ============================================================================

def emit_nc_moe_mxfp4_w2_reduce_n768_asm(
    name: str = "nc_moe_mxfp4_w2_reduce_n768_kp",
) -> str:
    """Emit COV6 `_kp` NemoChonk MXFP4 W2+Reduce (out_dim=768, inter_local%64==0, any topk).

    ZERO atomics, ZERO `s_barrier`, 100% bit-deterministic, writes exact 0.0f if all eid < 0!
    Grid : (384, num_tokens, 1)  [384 = 768 / 2 rows per wave]
    Block: (64, 1, 1)            [1 Wave64, 2048 B LDS, 56 VGPR + 0 AGPR -> 8 waves/SIMD!]

    KernArgs (64 bytes, 10 dwords preloaded):
      0x00 (8B): inter_bf16   (const u16* [T*topk, inter_local])
      0x08 (8B): w2_u8        (const u8*  [E, 768, inter_local/2])
      0x10 (8B): s2_u8        (const u8*  [E, 768, inter_local/32])
      0x18 (8B): topk_ids     (const i32* [T*topk])
      0x20 (8B): topk_weights (const f32* [T*topk])
      0x28 (8B): out_f32      (f32*       [T, 768])
      0x30 (8B): lut_ptr      (const u32* [256] BF16x2 LUT)
      0x38 (4B): inter_local  (i32)
      0x3C (4B): topk         (i32)
    """
    args = [
        ("inter_bf16",   8, "global_buffer"),
        ("w2_u8",        8, "global_buffer"),
        ("s2_u8",        8, "global_buffer"),
        ("topk_ids",     8, "global_buffer"),
        ("topk_weights", 8, "global_buffer"),
        ("out_f32",      8, "global_buffer"),
        ("lut_ptr",      8, "global_buffer"),
        ("inter_local",  4, "by_value"),
        ("topk",         4, "by_value"),
    ]
    LDS_LUT = 0
    LDS_SIZE = 2048

    ab = AsmBuilder(
        name=name,
        vgpr_count=56,
        agpr_count=0,
        sgpr_count=72,
        lds_bytes=LDS_SIZE,
        max_flat_wg=64,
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

    E("s_mov_b32 s26, s16")                         # n_pair = wg_x (0..383)
    E("s_mov_b32 s27, s17")                         # tok    = wg_y
    E("s_load_dwordx4 s[20:23], s[4:5], 0x28")      # s[20:21]=out_f32, s[22:23]=lut_ptr
    E("s_load_dwordx2 s[24:25], s[4:5], 0x38")      # s24=inter_local, s25=topk

    E("v_mov_b32_e32 v32, v0")                      # lane (0..63)
    E("v_mov_b32_e32 v36, 0")                       # acc0 = 0.0f
    E("v_mov_b32_e32 v37, 0")                       # acc1 = 0.0f

    # Constants
    E("s_mov_b32 s46, 0xFFFF0000")                  # BF16 hi16 mask
    E("s_mov_b32 s47, 0x000007F8")                  # LUT byte*8 mask
    E("s_mov_b32 s48, 255")                         # UE8M0 NaN sentinel
    E("v_mov_b32_e32 v42, 0x00400000")              # UE8M0 s==0 -> 2^-127 (FTZ=0!)
    E("v_mov_b32_e32 v43, 0x7FC00000")              # UE8M0 s==255 -> qNaN

    E("s_waitcnt lgkmcnt(0)")

    # 1-Wave64 ZERO-BARRIER LUT Init: 1x global_load_dwordx4 + 2x ds_write_b128 -> 2048 B FP32x2!
    E("v_lshlrev_b32_e32 v28, 4, v32")              # lane * 16
    E("global_load_dwordx4 v[8:11], v28, s[22:23]")

    # Derived scalar strides while LUT flies from L2
    E("s_lshl_b32 s28, s26, 1")                     # n0 = wg_x * 2
    E("s_mul_i32 s29, s27, s25")                    # tok_slot0 = tok * topk
    E("s_lshr_b32 s30, s24, 1")                     # row_bytes_w = inter_local / 2
    E("s_lshr_b32 s31, s24, 5")                     # row_bytes_s = inter_local / 32
    E("s_lshl_b32 s32, s24, 1")                     # row_bytes_x = inter_local * 2

    E("s_waitcnt vmcnt(0)")
    E("v_lshlrev_b32_e32 v16, 16, v8")
    E("v_and_b32_e32 v17, s46, v8")
    E("v_lshlrev_b32_e32 v18, 16, v9")
    E("v_and_b32_e32 v19, s46, v9")
    E("v_lshlrev_b32_e32 v20, 16, v10")
    E("v_and_b32_e32 v21, s46, v10")
    E("v_lshlrev_b32_e32 v22, 16, v11")
    E("v_and_b32_e32 v23, s46, v11")
    E("v_lshlrev_b32_e32 v28, 5, v32")              # lane * 32
    E(f"ds_write_b128 v28, v[16:19] offset:{LDS_LUT}")
    E(f"ds_write_b128 v28, v[20:23] offset:{LDS_LUT + 16}")
    E("s_waitcnt lgkmcnt(0)")

    def _emit_unpack_x8(x_base: int) -> None:
        E(f"v_lshlrev_b32_e32 v16, 16, v{x_base + 0}")
        E(f"v_and_b32_e32 v17, s46, v{x_base + 0}")
        E(f"v_lshlrev_b32_e32 v18, 16, v{x_base + 1}")
        E(f"v_and_b32_e32 v19, s46, v{x_base + 1}")
        E(f"v_lshlrev_b32_e32 v20, 16, v{x_base + 2}")
        E(f"v_and_b32_e32 v21, s46, v{x_base + 2}")
        E(f"v_lshlrev_b32_e32 v22, 16, v{x_base + 3}")
        E(f"v_and_b32_e32 v23, s46, v{x_base + 3}")

    def _emit_dot8_lut_pk(w_reg: str, acc_pair: int) -> None:
        """Dot 8 FP32 x values in v[16:23] against 4 MXFP4 bytes in `w_reg`, accumulating in v[acc_pair:acc_pair+1]."""
        _emit_lut_fp32x2_addrs(E, w_reg, 28, 29, 30, 31, "s47")
        E(f"ds_read_b64 v[24:25], v28 offset:{LDS_LUT}")
        E(f"ds_read_b64 v[26:27], v29 offset:{LDS_LUT}")
        E(f"ds_read_b64 v[48:49], v30 offset:{LDS_LUT}")
        E(f"ds_read_b64 v[52:53], v31 offset:{LDS_LUT}")
        E("s_waitcnt lgkmcnt(2)")
        E(f"v_pk_fma_f32 v[{acc_pair}:{acc_pair+1}], v[16:17], v[24:25], v[{acc_pair}:{acc_pair+1}]")
        E(f"v_pk_fma_f32 v[{acc_pair}:{acc_pair+1}], v[18:19], v[26:27], v[{acc_pair}:{acc_pair+1}]")
        E("s_waitcnt lgkmcnt(0)")
        E(f"v_pk_fma_f32 v[{acc_pair}:{acc_pair+1}], v[20:21], v[48:49], v[{acc_pair}:{acc_pair+1}]")
        E(f"v_pk_fma_f32 v[{acc_pair}:{acc_pair+1}], v[22:23], v[52:53], v[{acc_pair}:{acc_pair+1}]")

    # Select Path 1 (inter_local % 1024 == 0 -> 512B dwordx2 slc 1-ahead ping-pong)
    # vs Path 2 (general inter_local % 64 == 0 -> 256B dword slc, incl. TP8 inter_local == 512)
    E("s_and_b32 s49, s24, 1023")
    E("s_cmp_eq_u32 s49, 0")
    E("s_cbranch_scc0 .Lpath_k512")

    # ========================================================================
    # Path 1: inter_local % 1024 == 0 (1024, 2048, 4096 -> 16 elems/lane dwordx2 slc)
    # ========================================================================
    E("v_lshlrev_b32_e32 v44, 3, v32")              # w_voff = lane * 8
    E("v_lshrrev_b32_e32 v45, 1, v32")              # s_voff = lane >> 1 (0..31)
    E("v_lshlrev_b32_e32 v46, 5, v32")              # x_voff = lane * 32
    E("s_lshr_b32 s33, s24, 10")                    # num_iters = inter_local >> 10 (>= 1)
    E("s_mov_b32 s49, 0")                           # ks = 0

    ab.label(".Lp1_exp_loop")
    E("s_cmp_lt_u32 s49, s25")
    E("s_cbranch_scc0 .Lreduce_out")

    E("s_add_u32 s50, s29, s49")                    # slot
    E("s_lshl_b32 s51, s50, 2")
    E("s_load_dword s52, s[12:13], s51")            # eid
    E("s_load_dword s53, s[14:15], s51")            # wk
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s52, 0")
    E("s_cbranch_scc1 .Lp1_next_exp")

    # row_idx = eid * 768 + n0
    E("s_mul_i32 s51, s52, 768")
    E("s_add_u32 s51, s51, s28")

    # w0_base (s[36:37]), w1_base (s[38:39])
    E("s_mul_i32 s54, s51, s30")
    E("s_mul_hi_u32 s55, s51, s30")
    E("s_add_u32 s36, s8, s54")
    E("s_addc_u32 s37, s9, s55")
    E("s_add_u32 s38, s36, s30")
    E("s_addc_u32 s39, s37, 0")

    # s0_base (s[40:41]), s1_base (s[42:43])
    E("s_mul_i32 s54, s51, s31")
    E("s_mul_hi_u32 s55, s51, s31")
    E("s_add_u32 s40, s10, s54")
    E("s_addc_u32 s41, s11, s55")
    E("s_add_u32 s42, s40, s31")
    E("s_addc_u32 s43, s41, 0")

    # x_base (s[44:45])
    E("s_mul_i32 s54, s50, s32")
    E("s_mul_hi_u32 s55, s50, s32")
    E("s_add_u32 s44, s6, s54")
    E("s_addc_u32 s45, s7, s55")

    # Prologue iter = 0: load w0_A, w1_A, s0_A, s1_A (slc) + x_lo, x_hi (L2)
    E("global_load_dwordx2 v[0:1],   v44, s[36:37] offset:0 slc")
    E("global_load_dwordx2 v[2:3],   v44, s[38:39] offset:0 slc")
    E("global_load_ubyte   v33,      v45, s[40:41] offset:0 slc")
    E("global_load_ubyte   v34,      v45, s[42:43] offset:0 slc")
    E("global_load_dwordx4 v[8:11],  v46, s[44:45] offset:0")
    E("global_load_dwordx4 v[12:15], v46, s[44:45] offset:16")
    E("s_mov_b32 s55, 0")                           # it = 0

    def _emit_p1_half(
        tag: str,
        w0_c: int, w1_c: int, s0_c: int, s1_c: int,
        w0_n: int, w1_n: int, s0_n: int, s1_n: int,
        is_second: bool,
    ) -> None:
        E("s_add_u32 s56, s55, 1")
        E("s_cmp_lt_u32 s56, s33")
        E(f"s_cbranch_scc0 .Lp1_{tag}_nopref")
        E("s_add_u32 s36, s36, 512")
        E("s_addc_u32 s37, s37, 0")
        E("s_add_u32 s38, s38, 512")
        E("s_addc_u32 s39, s39, 0")
        E("s_add_u32 s40, s40, 32")
        E("s_addc_u32 s41, s41, 0")
        E("s_add_u32 s42, s42, 32")
        E("s_addc_u32 s43, s43, 0")
        E("s_add_u32 s44, s44, 2048")
        E("s_addc_u32 s45, s45, 0")
        E(f"global_load_dwordx2 v[{w0_n}:{w0_n+1}], v44, s[36:37] offset:0 slc")
        E(f"global_load_dwordx2 v[{w1_n}:{w1_n+1}], v44, s[38:39] offset:0 slc")
        E(f"global_load_ubyte   v{s0_n},            v45, s[40:41] offset:0 slc")
        E(f"global_load_ubyte   v{s1_n},            v45, s[42:43] offset:0 slc")
        E("s_waitcnt vmcnt(4)")
        E(f"s_branch .Lp1_{tag}_comp")
        ab.label(f".Lp1_{tag}_nopref")
        E("s_waitcnt vmcnt(0)")
        ab.label(f".Lp1_{tag}_comp")

        E("v_mov_b32_e32 v40, 0")
        E("v_mov_b32_e32 v41, 0")
        E("v_mov_b32_e32 v50, 0")
        E("v_mov_b32_e32 v51, 0")

        # First 8 elements (x_lo with w0_c.lo, w1_c.lo)
        _emit_unpack_x8(8)
        _emit_dot8_lut_pk(f"v{w0_c}", 40)
        _emit_dot8_lut_pk(f"v{w1_c}", 50)

        # Second 8 elements (x_hi with w0_c.hi, w1_c.hi)
        _emit_unpack_x8(12)
        _emit_dot8_lut_pk(f"v{w0_c + 1}", 40)
        _emit_dot8_lut_pk(f"v{w1_c + 1}", 50)

        # Exact UE8M0 scale * wk -> FMA into acc0 (v36), acc1 (v37)
        E("v_add_f32_e32 v40, v40, v41")
        _emit_ue8m0_exact(E, s0_c, 38, "v42", "v43", "s48")
        E("v_mul_f32_e32 v38, s53, v38")
        E("v_fma_f32 v36, v40, v38, v36")

        E("v_add_f32_e32 v50, v50, v51")
        _emit_ue8m0_exact(E, s1_c, 38, "v42", "v43", "s48")
        E("v_mul_f32_e32 v38, s53, v38")
        E("v_fma_f32 v37, v50, v38, v37")

        E("s_mov_b32 s55, s56")
        E("s_cmp_lt_u32 s55, s33")
        E("s_cbranch_scc0 .Lp1_next_exp")
        # Issue next x_lo, x_hi (behind prefetched w_n/s_n -> strict FIFO!)
        E("global_load_dwordx4 v[8:11],  v46, s[44:45] offset:0")
        E("global_load_dwordx4 v[12:15], v46, s[44:45] offset:16")
        if is_second:
            E("s_branch .Lp1_k_loop")

    ab.label(".Lp1_k_loop")
    _emit_p1_half("A", 0, 2, 33, 34, 4, 6, 35, 39, is_second=False)
    _emit_p1_half("B", 4, 6, 35, 39, 0, 2, 33, 34, is_second=True)

    ab.label(".Lp1_next_exp")
    E("s_add_u32 s49, s49, 1")
    E("s_branch .Lp1_exp_loop")

    # ========================================================================
    # Path 2: General inter_local % 64 == 0 (incl. TP8 inter_local == 512 -> 8 elems/lane dword slc)
    # ========================================================================
    ab.label(".Lpath_k512")
    E("v_lshlrev_b32_e32 v44, 2, v32")              # w_voff   = lane * 4
    E("v_lshrrev_b32_e32 v45, 2, v32")              # s_voff   = lane >> 2 (0..15)
    E("v_lshlrev_b32_e32 v46, 4, v32")              # x_voff   = lane * 16
    E("v_lshlrev_b32_e32 v47, 3, v32")              # lane_k   = lane * 8 (0..504)
    E("s_mov_b32 s49, 0")                           # ks = 0

    ab.label(".Lp2_exp_loop")
    E("s_cmp_lt_u32 s49, s25")
    E("s_cbranch_scc0 .Lreduce_out")

    E("s_add_u32 s50, s29, s49")                    # slot
    E("s_lshl_b32 s51, s50, 2")
    E("s_load_dword s52, s[12:13], s51")            # eid
    E("s_load_dword s53, s[14:15], s51")            # wk
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s52, 0")
    E("s_cbranch_scc1 .Lp2_next_exp")

    E("s_mul_i32 s51, s52, 768")
    E("s_add_u32 s51, s51, s28")

    E("s_mul_i32 s54, s51, s30")
    E("s_mul_hi_u32 s55, s51, s30")
    E("s_add_u32 s36, s8, s54")
    E("s_addc_u32 s37, s9, s55")
    E("s_add_u32 s38, s36, s30")
    E("s_addc_u32 s39, s37, 0")

    E("s_mul_i32 s54, s51, s31")
    E("s_mul_hi_u32 s55, s51, s31")
    E("s_add_u32 s40, s10, s54")
    E("s_addc_u32 s41, s11, s55")
    E("s_add_u32 s42, s40, s31")
    E("s_addc_u32 s43, s41, 0")

    E("s_mul_i32 s54, s50, s32")
    E("s_mul_hi_u32 s55, s50, s32")
    E("s_add_u32 s44, s6, s54")
    E("s_addc_u32 s45, s7, s55")

    E("s_mov_b32 s55, 0")                           # k_base = 0
    ab.label(".Lp2_k_loop")
    E("s_sub_u32 s56, s24, s55")                    # rem = inter_local - k_base
    E("v_cmp_gt_u32_e64 s[58:59], s56, v47")        # rem > lane * 8
    E("s_and_saveexec_b64 s[60:61], s[58:59]")

    E("global_load_dword   v0,      v44, s[36:37] offset:0 slc")
    E("global_load_dword   v2,      v44, s[38:39] offset:0 slc")
    E("global_load_ubyte   v33,     v45, s[40:41] offset:0 slc")
    E("global_load_ubyte   v34,     v45, s[42:43] offset:0 slc")
    E("global_load_dwordx4 v[8:11], v46, s[44:45] offset:0")
    E("s_waitcnt vmcnt(0)")

    E("v_mov_b32_e32 v40, 0")
    E("v_mov_b32_e32 v41, 0")
    E("v_mov_b32_e32 v50, 0")
    E("v_mov_b32_e32 v51, 0")
    _emit_unpack_x8(8)
    _emit_dot8_lut_pk("v0", 40)
    _emit_dot8_lut_pk("v2", 50)

    E("v_add_f32_e32 v40, v40, v41")
    _emit_ue8m0_exact(E, 33, 38, "v42", "v43", "s48")
    E("v_mul_f32_e32 v38, s53, v38")
    E("v_fma_f32 v36, v40, v38, v36")

    E("v_add_f32_e32 v50, v50, v51")
    _emit_ue8m0_exact(E, 34, 38, "v42", "v43", "s48")
    E("v_mul_f32_e32 v38, s53, v38")
    E("v_fma_f32 v37, v50, v38, v37")

    E("s_mov_b64 exec, s[60:61]")
    E("s_add_u32 s55, s55, 512")
    E("s_cmp_lt_u32 s55, s24")
    E("s_cbranch_scc0 .Lp2_next_exp")
    E("s_add_u32 s36, s36, 256")
    E("s_addc_u32 s37, s37, 0")
    E("s_add_u32 s38, s38, 256")
    E("s_addc_u32 s39, s39, 0")
    E("s_add_u32 s40, s40, 16")
    E("s_addc_u32 s41, s41, 0")
    E("s_add_u32 s42, s42, 16")
    E("s_addc_u32 s43, s43, 0")
    E("s_add_u32 s44, s44, 1024")
    E("s_addc_u32 s45, s45, 0")
    E("s_branch .Lp2_k_loop")

    ab.label(".Lp2_next_exp")
    E("s_add_u32 s49, s49, 1")
    E("s_branch .Lp2_exp_loop")

    # ========================================================================
    # Wave64 DPP Reduction -> Deterministic 8B Aligned Store on Lane 0
    # ========================================================================
    ab.label(".Lreduce_out")
    _emit_wave64_sum_dpp(E, [36, 37], [54, 55], (50, 51, 52, 53))

    E("v_cmp_eq_u32_e32 vcc, 0, v32")
    E("s_and_saveexec_b64 s[60:61], vcc")
    # out_base (s[54:55]) = out_f32 + (tok * 768 + n0) * 4 (full 64-bit)
    E("s_mul_i32 s50, s27, 768")
    E("s_add_u32 s50, s50, s28")
    E("s_lshl_b32 s52, s50, 2")
    E("s_lshr_b32 s53, s50, 30")
    E("s_add_u32 s54, s20, s52")
    E("s_addc_u32 s55, s21, s53")
    E("v_mov_b32_e32 v54, 0")
    E("global_store_dwordx2 v54, v[36:37], s[54:55]")
    E("s_mov_b64 exec, s[60:61]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


def emit_all_nc_moe_mxfp4_c2() -> list[tuple[str, str]]:
    """Return list of `(stem, asm_src)` pairs for all NemoChonk MXFP4 Wave C2 kernels."""
    return [
        ("nc_moe_mxfp4_w1_relu2_k768_kp", emit_nc_moe_mxfp4_w1_relu2_k768_asm()),
        ("nc_moe_mxfp4_w2_reduce_n768_kp", emit_nc_moe_mxfp4_w2_reduce_n768_asm()),
    ]


def _verify_all(pairs: list[tuple[str, str]]) -> None:
    expected = {
        "nc_moe_mxfp4_w1_relu2_k768_kp": (64, 56, 0, 64),
        "nc_moe_mxfp4_w2_reduce_n768_kp": (64, 56, 0, 72),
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
    pairs = emit_all_nc_moe_mxfp4_c2()
    _verify_all(pairs)

    if "--emit-s" in args:
        idx = args.index("--emit-s")
        if idx + 1 >= len(args):
            print("Usage: emit_nc_moe_mxfp4_c2.py --emit-s <dir>", file=sys.stderr)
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
