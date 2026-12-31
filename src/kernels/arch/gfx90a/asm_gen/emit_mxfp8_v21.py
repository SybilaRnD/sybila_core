#!/usr/bin/env python3
"""Wave 2B Level-3 AMDGCN MXFP8 v21 Emitters (NT=2 & NT=1).

Upgrades over v20:
  - SADDR scalar bases for BOTH m8 and m16
  - Compact 2-unroll .Lk_loop when iters > unroll_max (eliminates 12 KB cold I-cache fetch!)
  - Zero-stall m8 & m16 ds_bpermute (hides 100% of 20-cycle ds_bpermute behind FP8 decode;
    deletes 7 wasted mask/zero insts/K-blk in m8 and uses 4-cycle v_cndmask_b32_e64 in m16!)
  - Optional 256-entry LDS-LUT FP8 decode (`decode="lut_pack"`) computed in prologue (0 ABI change,
    256/256 bit-exact match to pkmul, cuts 76 VALU -> 40 VALU/K-blk in NT=2!)
  - Full 2-ahead weight prefetch (`pref2=True`) for NT=1 (m8 & m16) and NT=2 (m8)
  - Batched Q-RoPE epilogue (`fuse_qrope=True` for BOTH NT=2 & NT=1 wq_b: 3 waits vs 16!)
  - Single-launch per-N-tile fused Split-K (`fused_sk=True`) + optional Fused SwiGLU (`fuse_swiglu=True`)
"""
from __future__ import annotations
import os
import sys
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from build_mono_hsacos import AsmBuilder, _emit_decode4_fp8_pkmul


def _emit_fp8_lut_init(E, waves: int, s_sgn: str, s_mag: str, s_2p120: str) -> None:
    """Compute exact 256-entry FP8 E4M3FN -> BF16 LUT in LDS[0..1023] (stride 4 B).
    Uses exact same float math as _emit_decode4_fp8_pkmul -> 256/256 0-ULP bit-exact!
    Clobbers v1, v2, v3, vcc, s[62:63]. Must be called before v0 is overwritten.
    """
    n_thr = waves * 64
    if n_thr >= 256:
        if n_thr > 256:
            E("v_cmp_gt_u32_e32 vcc, 256, v0")
            E("s_and_saveexec_b64 s[62:63], vcc")
        E("v_lshlrev_b32_e32 v1, 24, v0")
        E(f"v_and_b32_e32 v2, {s_sgn}, v1")
        E("v_lshlrev_b32_e32 v1, 20, v0")
        E(f"v_and_or_b32 v1, v1, {s_mag}, v2")
        E(f"v_mul_f32_e32 v1, {s_2p120}, v1")
        E("v_lshrrev_b32_e32 v1, 16, v1")
        E("v_lshlrev_b32_e32 v2, 2, v0")
        E("ds_write_b32 v2, v1 offset:0")
        if n_thr > 256:
            E("s_mov_b64 exec, s[62:63]")
    else:
        for base in range(0, 256, n_thr):
            if base == 0:
                E("v_mov_b32_e32 v3, v0")
            else:
                E(f"v_add_u32_e32 v3, {base}, v0")
            need_mask = (base + n_thr > 256)
            if need_mask:
                E("v_cmp_gt_u32_e32 vcc, 256, v3")
                E("s_and_saveexec_b64 s[62:63], vcc")
            E("v_lshlrev_b32_e32 v1, 24, v3")
            E(f"v_and_b32_e32 v2, {s_sgn}, v1")
            E("v_lshlrev_b32_e32 v1, 20, v3")
            E(f"v_and_or_b32 v1, v1, {s_mag}, v2")
            E(f"v_mul_f32_e32 v1, {s_2p120}, v1")
            E("v_lshrrev_b32_e32 v1, 16, v1")
            E("v_lshlrev_b32_e32 v2, 2, v3")
            E("ds_write_b32 v2, v1 offset:0")
            if need_mask:
                E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt lgkmcnt(0)")
    if waves > 1:
        E("s_barrier")


def _emit_lut_issue_u16(
    E, w_reg: str, dst_lo: int, hi0: int, hi1: int, addr_base: int, s_3fc: str
) -> None:
    """Issue 4x ds_read_u16 for 4 FP8 bytes in w_reg -> lo16 in (dst_lo, dst_lo+1), hi16 in (hi0, hi1).
    Uses 4 temp addr VGPRs at addr_base..addr_base+3 (dead immediately after ds_read_u16 issue).
    """
    a0, a1, a2, a3 = [f"v{addr_base + i}" for i in range(4)]
    E(f"v_lshlrev_b32_e32 {a0}, 2, {w_reg}")
    E(f"v_and_b32_e32 {a0}, {s_3fc}, {a0}")
    E(f"v_lshrrev_b32_e32 {a1}, 6, {w_reg}")
    E(f"v_and_b32_e32 {a1}, {s_3fc}, {a1}")
    E(f"v_lshrrev_b32_e32 {a2}, 14, {w_reg}")
    E(f"v_and_b32_e32 {a2}, {s_3fc}, {a2}")
    E(f"v_lshrrev_b32_e32 {a3}, 22, {w_reg}")
    E(f"v_and_b32_e32 {a3}, {s_3fc}, {a3}")
    E(f"ds_read_u16 v{dst_lo},   {a0} offset:0")
    E(f"ds_read_u16 v{hi0},      {a1} offset:0")
    E(f"ds_read_u16 v{dst_lo+1}, {a2} offset:0")
    E(f"ds_read_u16 v{hi1},      {a3} offset:0")


def emit_mxfp8_v21_nt2_asm(
    name: str,
    N: int,
    K: int,
    waves: int = 4,
    grid_sp: int = 1,
    m_max: int = 8,
    use_slc: bool = True,
    fuse_qrope: bool = False,
    decode: str = "pkmul",
    pref2: bool = False,
    unroll_max: int = 5,
) -> str:
    """Wave 2B SADDR Low-VGPR MXFP8 NT=2 (<= 56 VGPR + 8 AGPR = 64 regs -> full 4 waves/SIMD)."""
    assert N % 32 == 0 and K % 32 == 0
    assert waves in (1, 2, 3, 4, 5, 8, 10, 16)
    assert grid_sp in (1, 2, 4, 5, 8, 10, 16)
    assert m_max in (8, 16)
    assert decode in ("pkmul", "lut_pack")
    if pref2:
        assert m_max == 8, "NT=2 pref2 fits <=56 VGPRs on m8 (use NT=1 for m16 pref2)"
    if fuse_qrope:
        assert N == 4096 and K == 1280 and grid_sp == 1

    kb_total = K // 32
    total_w = waves * grid_sp
    assert kb_total % total_w == 0, f"kb_total={kb_total} not div by {total_w}"
    iters = kb_total // total_w
    if pref2 and iters < 3:
        pref2 = False
    slc_mod = " slc" if use_slc else ""

    wave_lds_bytes = 512 if m_max == 8 else 1024
    row_lds_bytes = 128 if m_max == 8 else 256
    lds_red_bytes = (waves * wave_lds_bytes) if waves > 1 else 0
    LDS_SIZE = max(lds_red_bytes, 1024 if decode == "lut_pack" else 0)

    num_vgpr = 56
    num_agpr = 8
    num_sgpr = 80

    if fuse_qrope:
        args = [
            ("x",         8, "global_buffer"),
            ("w_p",       8, "global_buffer"),
            ("s_p",       8, "global_buffer"),
            ("out_ptr",   8, "global_buffer"),
            ("M",         4, "by_value"),
            ("cs_stride", 4, "by_value"),
            ("positions", 8, "global_buffer"),
            ("cos_sin",   8, "global_buffer"),
        ]
        kp_dwords = 10
    else:
        args = [
            ("x",       8, "global_buffer"),
            ("w_p",     8, "global_buffer"),
            ("s_p",     8, "global_buffer"),
            ("out_ptr", 8, "global_buffer"),
            ("M",       4, "by_value"),
        ]
        kp_dwords = 9

    ab = AsmBuilder(
        name, num_vgpr, num_agpr, num_sgpr, LDS_SIZE, waves * 64, args,
        wg_id_x=1, wg_id_y=(1 if grid_sp > 1 else 0), kernarg_preload_dwords=kp_dwords,
    )
    E = ab.emit

    if fuse_qrope:
        E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
        E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
        E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
        E("s_waitcnt lgkmcnt(0)")
        E("s_branch .Lkp_entry")
        E(".p2align 8")
        ab.label(".Lkp_entry")
        E("s_mov_b64 s[24:25], s[4:5]")
        E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")
        E("s_mov_b32 s33, 0")
        E("s_mov_b32 s19, s15")
        E("s_mov_b32 s18, s14")
        E("s_mov_b64 s[14:15], s[12:13]")
        E("s_mov_b64 s[12:13], s[10:11]")
        E("s_mov_b64 s[10:11], s[8:9]")
        E("s_mov_b64 s[8:9],   s[6:7]")
    else:
        E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
        E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
        E("s_load_dwordx2 s[12:13], s[4:5], 0x18")
        E("s_load_dword   s14,      s[4:5], 0x20")
        E("s_waitcnt lgkmcnt(0)")
        E("s_branch .Lkp_entry")
        E(".p2align 8")
        ab.label(".Lkp_entry")
        E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")
        E(f"s_mov_b32 s33, s{ab.wg_y_sgpr}" if grid_sp > 1 else "s_mov_b32 s33, 0")
        E("s_mov_b32 s18, s14")
        E("s_mov_b64 s[14:15], s[12:13]")
        E("s_mov_b64 s[12:13], s[10:11]")
        E("s_mov_b64 s[10:11], s[8:9]")
        E("s_mov_b64 s[8:9],   s[6:7]")

    E("s_cmp_eq_u32 s18, 0")
    E("s_cbranch_scc1 .Lexit")

    E("s_mov_b32 s44, 0x80000000")
    E("s_mov_b32 s45, 0x07F00000")
    E("s_mov_b32 s46, 0x07060302")
    E("s_mov_b32 s48, 0x7B800000")
    E("s_mov_b32 s49, 0x7B800000")

    if decode == "lut_pack":
        _emit_fp8_lut_init(E, waves, "s44", "s45", "s48")
        E("s_mov_b32 s44, 0x000003FC")

    E("v_and_b32_e32 v32, 63, v0")
    E("v_lshrrev_b32_e32 v33, 6, v0")
    E("v_readfirstlane_b32 s34, v33")
    E("v_and_b32_e32 v34, 15, v32")
    E("v_lshrrev_b32_e32 v35, 4, v32")

    E(f"s_mul_i32 s35, s33, {waves}")
    E("s_add_u32 s35, s35, s34")
    E(f"s_mul_i32 s36, s35, {iters}")

    E(f"s_mul_i32 s37, s32, {kb_total}")
    E("s_add_u32 s37, s37, s36")
    E("s_lshl_b32 s38, s37, 10")
    E("s_add_u32 s42, s10, s38")
    E("s_addc_u32 s43, s11, 0")
    E("v_lshlrev_b32_e32 v36, 4, v32")

    E("s_lshl_b32 s38, s37, 5")
    E("s_add_u32 s50, s12, s38")
    E("s_addc_u32 s51, s13, 0")
    E("v_lshlrev_b32_e32 v37, 1, v34")

    x_voff = "v55" if pref2 else "v40"
    E("s_lshl_b32 s38, s36, 6")
    E("s_add_u32 s40, s8, s38")
    E("s_addc_u32 s41, s9, 0")
    E("v_lshrrev_b32_e32 v1, 3, v32")
    E("v_and_b32_e32 v2, 7, v32")
    E(f"v_mov_b32_e32 v3, {K * 2}")
    E(f"v_mad_u32_u24 {x_voff}, v1, v3, 0")
    E(f"v_lshl_add_u32 {x_voff}, v2, 3, {x_voff}")

    E("v_cmp_gt_u32_e64 s[60:61], s18, v1")
    if m_max == 16:
        E("v_add_u32_e32 v5, 8, v1")
        E("v_cmp_gt_u32_e64 s[64:65], s18, v5")
        E("v_cmp_gt_u32_e64 s[66:67], 8, v34")
        E(f"s_add_u32 s70, s40, {8 * K * 2}")
        E("s_addc_u32 s71, s41, 0")
        E("s_cmp_gt_u32 s18, 8")
        E("s_cselect_b64 s[70:71], s[70:71], s[40:41]")
        E("s_cselect_b64 s[64:65], s[64:65], s[60:61]")

    E("v_and_b32_e32 v1, 7, v34")
    E("v_lshl_add_u32 v50, v1, 3, v35")
    E("v_add_u32_e32 v51, 4, v50")
    E("v_lshlrev_b32_e32 v50, 2, v50")
    E("v_lshlrev_b32_e32 v51, 2, v51")

    c_regs = {"sgn": "s44", "mag": "s45", "pbf": "s46", "2p120": "s[48:49]"}
    E("v_mov_b32_e32 v46, 0x00400000")
    E("v_mov_b32_e32 v47, 0x7FC00000")

    z_regs = [8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 26, 27, 52, 53]
    if m_max == 16:
        z_regs += [38, 39, 54, 55]
    for r in z_regs:
        E(f"v_mov_b32_e32 v{r}, 0")

    E(f"global_load_dwordx4 v[0:3], v36, s[42:43] offset:0{slc_mod}")
    E(f"global_load_ushort v30, v37, s[50:51] offset:0{slc_mod}")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E(f"global_load_dwordx2 v[8:9], {x_voff}, s[40:41] offset:0")
    E("s_mov_b64 exec, s[62:63]")
    if m_max == 16:
        E("s_and_saveexec_b64 s[62:63], s[64:65]")
        E(f"global_load_dwordx2 v[38:39], {x_voff}, s[70:71] offset:0")
        E("s_mov_b64 exec, s[62:63]")
    if pref2:
        E(f"global_load_dwordx4 v[4:7], v36, s[42:43] offset:1024{slc_mod}")
        E(f"global_load_ushort v31, v37, s[50:51] offset:32{slc_mod}")

    def emit_e8m0(sb_src_v: str, shift_bits: int, dst_v: str, tmp_v: str = "v28") -> None:
        if shift_bits == 0:
            E(f"v_and_b32_e32 {tmp_v}, 255, {sb_src_v}")
        else:
            E(f"v_lshrrev_b32_e32 {tmp_v}, {shift_bits}, {sb_src_v}")
        E(f"v_lshlrev_b32_e32 {dst_v}, 23, {tmp_v}")
        E(f"v_cmp_eq_u32_e32 vcc, 0, {tmp_v}")
        E(f"v_cndmask_b32_e32 {dst_v}, {dst_v}, v46, vcc")
        E(f"v_cmp_eq_u32_e32 vcc, 255, {tmp_v}")
        E(f"v_cndmask_b32_e32 {dst_v}, {dst_v}, v47, vcc")

    def emit_kb_step(
        w_r: int, sb_r: int, x0_r: int, x1_r: int,
        w_n: int, sb_n: int, x0_n: int, x1_n: int,
        w_off_n: int, s_off_n: int, x_off_n: int,
        do_wpref: bool, do_xpref: bool, rem_vm: int,
        do_accum_prev: bool,
    ) -> None:
        if do_xpref:
            E("s_and_saveexec_b64 s[62:63], s[60:61]")
            E(f"global_load_dwordx2 v[{x0_n}:{x0_n+1}], {x_voff}, s[40:41] offset:{x_off_n}")
            E("s_mov_b64 exec, s[62:63]")
            if m_max == 16:
                E("s_and_saveexec_b64 s[62:63], s[64:65]")
                E(f"global_load_dwordx2 v[{x1_n}:{x1_n+1}], {x_voff}, s[70:71] offset:{x_off_n}")
                E("s_mov_b64 exec, s[62:63]")
        if do_wpref:
            E(f"global_load_dwordx4 v[{w_n}:{w_n+3}], v36, s[42:43] offset:{w_off_n}{slc_mod}")
            E(f"global_load_ushort v{sb_n}, v37, s[50:51] offset:{s_off_n}{slc_mod}")
        E(f"s_waitcnt vmcnt({rem_vm})")

        E(f"ds_bpermute_b32 v12, v50, v{x0_r}")
        E(f"ds_bpermute_b32 v13, v50, v{x0_r+1}")
        E(f"ds_bpermute_b32 v14, v51, v{x0_r}")
        E(f"ds_bpermute_b32 v15, v51, v{x0_r+1}")
        if m_max == 16:
            E(f"ds_bpermute_b32 v33, v50, v{x1_r}")
            E(f"ds_bpermute_b32 v34, v50, v{x1_r+1}")
            E(f"ds_bpermute_b32 v35, v51, v{x1_r}")
            E(f"ds_bpermute_b32 v41, v51, v{x1_r+1}")

        if decode == "pkmul":
            _emit_decode4_fp8_pkmul(E, f"v{w_r + 0}", 42, 16, 28, c_regs)
            if do_accum_prev:
                E("v_mov_b32_e32 v48, v52")
                E("v_mov_b32_e32 v49, v52")
                for i in range(4):
                    E(f"v_accvgpr_read_b32 v{16+i}, a{i}")
                E("v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]")
                E("v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]")
            E("s_waitcnt lgkmcnt(0)")
            if m_max == 16:
                E("v_cndmask_b32_e64 v12, v33, v12, s[66:67]")
                E("v_cndmask_b32_e64 v13, v34, v13, s[66:67]")
                E("v_cndmask_b32_e64 v14, v35, v14, s[66:67]")
                E("v_cndmask_b32_e64 v15, v41, v15, s[66:67]")
            elif not do_accum_prev:
                E("s_nop 1")
            E("v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0")

            _emit_decode4_fp8_pkmul(E, f"v{w_r + 2}", 44, 16, 28, c_regs)
            if do_accum_prev:
                E("v_mov_b32_e32 v48, v53")
                E("v_mov_b32_e32 v49, v53")
                for i in range(4):
                    E(f"v_accvgpr_read_b32 v{16+i}, a{4+i}")
                E("v_pk_fma_f32 v[24:25], v[16:17], v[48:49], v[24:25]")
                E("v_pk_fma_f32 v[26:27], v[18:19], v[48:49], v[26:27]")
            else:
                E("s_nop 1")
            E("v_mfma_f32_16x16x16bf16_1k a[4:7], v[12:13], v[44:45], 0")

            _emit_decode4_fp8_pkmul(E, f"v{w_r + 1}", 42, 16, 28, c_regs)
            emit_e8m0(f"v{sb_r}", 0, "v52", "v28")
            E("v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[42:43], a[0:3]")

            _emit_decode4_fp8_pkmul(E, f"v{w_r + 3}", 44, 16, 28, c_regs)
            emit_e8m0(f"v{sb_r}", 8, "v53", "v28")
            E("v_mfma_f32_16x16x16bf16_1k a[4:7], v[14:15], v[44:45], a[4:7]")
        else:
            _emit_lut_issue_u16(E, f"v{w_r + 0}", 42, 28, 29, 16, "s44")
            _emit_lut_issue_u16(E, f"v{w_r + 2}", 44, 48, 49, 16, "s44")
            E("s_waitcnt lgkmcnt(4)")
            if m_max == 16:
                E("v_cndmask_b32_e64 v12, v33, v12, s[66:67]")
                E("v_cndmask_b32_e64 v13, v34, v13, s[66:67]")
                E("v_cndmask_b32_e64 v14, v35, v14, s[66:67]")
                E("v_cndmask_b32_e64 v15, v41, v15, s[66:67]")
            E("v_lshl_or_b32 v42, v28, 16, v42")
            E("v_lshl_or_b32 v43, v29, 16, v43")
            if do_accum_prev:
                E("v_mov_b32_e32 v28, v52")
                E("v_mov_b32_e32 v29, v52")
                for i in range(4):
                    E(f"v_accvgpr_read_b32 v{16+i}, a{i}")
                E("v_pk_fma_f32 v[20:21], v[16:17], v[28:29], v[20:21]")
                E("v_pk_fma_f32 v[22:23], v[18:19], v[28:29], v[22:23]")
            else:
                E("s_nop 1")
            E("v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0")

            E("s_waitcnt lgkmcnt(0)")
            E("v_lshl_or_b32 v44, v48, 16, v44")
            E("v_lshl_or_b32 v45, v49, 16, v45")
            if do_accum_prev:
                E("v_mov_b32_e32 v48, v53")
                E("v_mov_b32_e32 v49, v53")
                for i in range(4):
                    E(f"v_accvgpr_read_b32 v{16+i}, a{4+i}")
                E("v_pk_fma_f32 v[24:25], v[16:17], v[48:49], v[24:25]")
                E("v_pk_fma_f32 v[26:27], v[18:19], v[48:49], v[26:27]")
            else:
                E("s_nop 1")
            E("v_mfma_f32_16x16x16bf16_1k a[4:7], v[12:13], v[44:45], 0")

            _emit_lut_issue_u16(E, f"v{w_r + 1}", 42, 28, 29, 16, "s44")
            _emit_lut_issue_u16(E, f"v{w_r + 3}", 44, 48, 49, 16, "s44")
            emit_e8m0(f"v{sb_r}", 0, "v52", "v16")
            E("s_waitcnt lgkmcnt(4)")
            E("v_lshl_or_b32 v42, v28, 16, v42")
            E("v_lshl_or_b32 v43, v29, 16, v43")
            E("s_nop 1")
            E("v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[42:43], a[0:3]")

            emit_e8m0(f"v{sb_r}", 8, "v53", "v16")
            E("s_waitcnt lgkmcnt(0)")
            E("v_lshl_or_b32 v44, v48, 16, v44")
            E("v_lshl_or_b32 v45, v49, 16, v45")
            E("s_nop 1")
            E("v_mfma_f32_16x16x16bf16_1k a[4:7], v[14:15], v[44:45], a[4:7]")

    if pref2:
        w_bufs = [(0, 30), (4, 31), (38, 54)]
        if iters <= unroll_max or iters < 8:
            base_w = 0
            base_x = 0
            for k_i in range(iters):
                w_r, sb_r = w_bufs[k_i % 3]
                w_n, sb_n = w_bufs[(k_i + 2) % 3]
                even = (k_i % 2 == 0)
                x0_r, x0_n = (8, 10) if even else (10, 8)
                do_wpref = (k_i + 2 < iters)
                do_xpref = (k_i + 1 < iters)
                if do_wpref and (k_i + 2 - base_w) >= 4:
                    E("s_add_u32 s42, s42, 2048"); E("s_addc_u32 s43, s43, 0")
                    E("s_add_u32 s50, s50, 64");   E("s_addc_u32 s51, s51, 0")
                    base_w += 2
                if do_xpref and (k_i + 1 - base_x) >= 4:
                    E("s_add_u32 s40, s40, 256");  E("s_addc_u32 s41, s41, 0")
                    base_x += 4
                rem_vm = (2 if do_wpref else 0) + (2 if (k_i + 1 < iters) else 0) + (1 if do_xpref else 0)
                emit_kb_step(
                    w_r, sb_r, x0_r, 0, w_n, sb_n, x0_n, 0,
                    (k_i + 2 - base_w) * 1024, (k_i + 2 - base_w) * 32, (k_i + 1 - base_x) * 64,
                    do_wpref, do_xpref, rem_vm, k_i > 0,
                )
        else:
            tail = ((iters - 2) % 6) + 2
            n_loops = (iters - tail) // 6
            assert n_loops >= 1 and tail >= 2
            for ai in range(8):
                E(f"v_accvgpr_write_b32 a{ai}, v20")
            E(f"s_mov_b32 s58, {n_loops}")
            ab.label(".Lk_loop")
            for j in range(6):
                w_r, sb_r = w_bufs[j % 3]
                w_n, sb_n = w_bufs[(j + 2) % 3]
                even = (j % 2 == 0)
                x0_r, x0_n = (8, 10) if even else (10, 8)
                if j in (2, 5):
                    E("s_add_u32 s42, s42, 3072"); E("s_addc_u32 s43, s43, 0")
                    E("s_add_u32 s50, s50, 96");   E("s_addc_u32 s51, s51, 0")
                    E("s_add_u32 s40, s40, 192");  E("s_addc_u32 s41, s41, 0")
                base_j = 0 if j < 2 else (3 if j < 5 else 6)
                dw = (j + 2) - base_j
                dx = (j + 1) - base_j
                emit_kb_step(
                    w_r, sb_r, x0_r, 0, w_n, sb_n, x0_n, 0,
                    dw * 1024, dw * 32, dx * 64,
                    True, True, 5, True,
                )
            E("s_sub_u32 s58, s58, 1")
            E("s_cmp_gt_u32 s58, 0")
            E("s_cbranch_scc1 .Lk_loop")
            base_w = 0
            for t in range(tail):
                w_r, sb_r = w_bufs[t % 3]
                w_n, sb_n = w_bufs[(t + 2) % 3]
                even = (t % 2 == 0)
                x0_r, x0_n = (8, 10) if even else (10, 8)
                do_wpref = (t + 2 < tail)
                do_xpref = (t + 1 < tail)
                if do_wpref and (t + 2 - base_w) >= 4:
                    E("s_add_u32 s42, s42, 2048"); E("s_addc_u32 s43, s43, 0")
                    E("s_add_u32 s50, s50, 64");   E("s_addc_u32 s51, s51, 0")
                    base_w += 2
                rem_vm = (2 if do_wpref else 0) + (2 if (t + 1 < tail) else 0) + (1 if do_xpref else 0)
                emit_kb_step(
                    w_r, sb_r, x0_r, 0, w_n, sb_n, x0_n, 0,
                    (t + 2 - base_w) * 1024, (t + 2 - base_w) * 32, (t + 1) * 64,
                    do_wpref, do_xpref, rem_vm, True,
                )
    else:
        loads_per_kb = 3 if m_max == 8 else 4
        if iters <= unroll_max or (iters % 2 != 0):
            base_k = 0
            for k_i in range(iters):
                even = (k_i % 2 == 0)
                w_r, sb_r, x0_r, x1_r = (0, 30, 8, 38) if even else (4, 31, 10, 54)
                w_n, sb_n, x0_n, x1_n = (4, 31, 10, 54) if even else (0, 30, 8, 38)
                has_next = (k_i + 1 < iters)
                if has_next and (k_i + 1 - base_k) >= 4:
                    E("s_add_u32 s42, s42, 4096"); E("s_addc_u32 s43, s43, 0")
                    E("s_add_u32 s50, s50, 128");  E("s_addc_u32 s51, s51, 0")
                    E("s_add_u32 s40, s40, 256");  E("s_addc_u32 s41, s41, 0")
                    if m_max == 16:
                        E("s_add_u32 s70, s70, 256"); E("s_addc_u32 s71, s71, 0")
                    base_k += 4
                dk = (k_i + 1) - base_k
                emit_kb_step(
                    w_r, sb_r, x0_r, x1_r, w_n, sb_n, x0_n, x1_n,
                    dk * 1024, dk * 32, dk * 64,
                    has_next, has_next, loads_per_kb if has_next else 0, k_i > 0,
                )
        else:
            E(f"s_mov_b32 s58, {iters // 2}")
            for ai in range(8):
                E(f"v_accvgpr_write_b32 a{ai}, v20")
            ab.label(".Lk_loop")
            emit_kb_step(0, 30, 8, 38, 4, 31, 10, 54, 1024, 32, 64, True, True, loads_per_kb, True)
            E("s_add_u32 s42, s42, 2048"); E("s_addc_u32 s43, s43, 0")
            E("s_add_u32 s50, s50, 64");   E("s_addc_u32 s51, s51, 0")
            E("s_add_u32 s40, s40, 128");  E("s_addc_u32 s41, s41, 0")
            if m_max == 16:
                E("s_add_u32 s70, s70, 128"); E("s_addc_u32 s71, s71, 0")
            E("s_sub_u32 s58, s58, 1")
            E("s_cmp_eq_u32 s58, 0")
            E("s_cbranch_scc1 .Lk_last")
            emit_kb_step(4, 31, 10, 54, 0, 30, 8, 38, 0, 0, 0, True, True, loads_per_kb, True)
            E("s_branch .Lk_loop")
            ab.label(".Lk_last")
            emit_kb_step(4, 31, 10, 54, 0, 30, 8, 38, 0, 0, 0, False, False, 0, True)

    # Drain final MFMA accumulators a[0:7] -> v[20:27]
    E("s_nop 15")
    E("s_nop 3")
    E("v_mov_b32_e32 v48, v52")
    E("v_mov_b32_e32 v49, v52")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{16+i}, a{i}")
    E("v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]")
    E("v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]")
    E("v_mov_b32_e32 v48, v53")
    E("v_mov_b32_e32 v49, v53")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{16+i}, a{4+i}")
    E("v_pk_fma_f32 v[24:25], v[16:17], v[48:49], v[24:25]")
    E("v_pk_fma_f32 v[26:27], v[18:19], v[48:49], v[26:27]")

    E("v_mov_b32_e32 v33, s34")
    E("v_and_b32_e32 v34, 15, v32")
    E("v_lshrrev_b32_e32 v35, 4, v32")
    E("s_mov_b32 s48, 0x7fff")
    E("v_lshlrev_b32_e32 v2, 2, v35")

    if waves > 1:
        if decode == "lut_pack":
            E("s_barrier")
        w_shift = 9 if m_max == 8 else 10
        E(f"v_lshlrev_b32_e32 v10, {w_shift}, v33")
        E("v_lshl_add_u32 v10, v32, 2, v10")
        E("v_lshlrev_b32_e32 v11, 2, v32")

    for nt, r_base in [(0, 20), (1, 24)]:
        if waves > 1:
            if m_max == 8:
                E("v_cmp_gt_u32_e32 vcc, 32, v32")
                E("s_and_saveexec_b64 s[62:63], vcc")
            for i in range(4):
                E(f"ds_write_b32 v10, v{r_base+i} offset:{i * row_lds_bytes}")
            if m_max == 8:
                E("s_mov_b64 exec, s[62:63]")
            E("s_waitcnt lgkmcnt(0)")
            E("s_barrier")
            E("s_cmp_eq_u32 s34, 0")
            E(f"s_cbranch_scc0 .Lnt_skip_{nt}")
            if m_max == 8:
                E("v_cmp_gt_u32_e32 vcc, 32, v32")
                E("s_and_saveexec_b64 s[62:63], vcc")
            for i in range(4):
                for w0 in range(1, waves, 4):
                    w_end = min(waves, w0 + 4)
                    for wi, w in enumerate(range(w0, w_end)):
                        E(f"ds_read_b32 v{12 + wi}, v11 offset:{w * wave_lds_bytes + i * row_lds_bytes}")
                    E("s_waitcnt lgkmcnt(0)")
                    for wi in range(w_end - w0):
                        E(f"v_add_f32_e32 v{r_base+i}, v{r_base+i}, v{12 + wi}")
            if m_max == 8:
                E("s_mov_b64 exec, s[62:63]")

        if grid_sp == 1:
            E("s_lshl_b32 s40, s32, 6")
            if nt == 1:
                E("s_add_u32 s40, s40, 32")
            E("s_add_u32 s40, s14, s40")
            E("s_addc_u32 s41, s15, 0")
            E("v_lshlrev_b32_e32 v3, 1, v34")

            if fuse_qrope:
                E("s_and_b32 s39, s32, 15")
                E("s_cmp_ge_u32 s39, 14")
                E(f"s_cbranch_scc0 .Lno_rope_{nt}")

                if nt == 0:
                    E("s_load_dwordx4 s[20:23], s[24:25], 0x28")
                    E("s_waitcnt lgkmcnt(0)")
                    for i in range(4):
                        E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
                        E("v_cmp_gt_u32_e32 vcc, s18, v4")
                        E("s_and_saveexec_b64 s[62:63], vcc")
                        E("v_lshlrev_b32_e32 v6, 3, v4")
                        E(f"global_load_dwordx2 v[{40+i*2}:{41+i*2}], v6, s[20:21]")
                        E("s_mov_b64 exec, s[62:63]")
                    E("s_waitcnt vmcnt(0)")
                    for i in range(4):
                        E(f"v_cmp_le_i32_e32 vcc, 0, v{41+i*2}")
                        E(f"v_cndmask_b32_e32 v{40+i*2}, 0, v{40+i*2}, vcc")
                        E(f"v_mul_lo_u32 v{36+i}, v{40+i*2}, s19")
                    E("v_and_b32_e32 v18, 1, v34")
                    E("s_mov_b32 s47, 0xFFFF0000")

                E("s_and_b32 s39, s32, 1")
                E("s_lshl_b32 s39, s39, 4")
                if nt == 1:
                    E("s_add_u32 s39, s39, 8")
                E("v_lshrrev_b32_e32 v19, 1, v34")
                E("v_add_u32_e32 v19, s39, v19")

                for i in range(4):
                    E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
                    E("v_cmp_gt_u32_e32 vcc, s18, v4")
                    E("s_and_saveexec_b64 s[62:63], vcc")
                    E(f"v_add_u32_e32 v6, v{36+i}, v19")
                    E("v_lshlrev_b32_e32 v6, 2, v6")
                    E(f"global_load_dword v{40+i}, v6, s[22:23] offset:0")
                    E(f"global_load_dword v{44+i}, v6, s[22:23] offset:128")
                    E("s_mov_b64 exec, s[62:63]")
                E("s_waitcnt vmcnt(0)")

                for i in range(4):
                    E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
                    E("v_cmp_gt_u32_e32 vcc, s18, v4")
                    E("s_and_saveexec_b64 s[62:63], vcc")
                    E(f"s_cbranch_execz .Lrope_skip_{nt}_{i}")
                    E(f"v_bfe_u32 v5, v{r_base+i}, 16, 1")
                    E("v_add_u32_e32 v5, s48, v5")
                    E(f"v_add_u32_e32 v5, v{r_base+i}, v5")
                    E("v_and_b32_e32 v5, s47, v5")
                    E("s_nop 1")
                    E("v_mov_b32_dpp v7, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf")
                    E(f"v_mul_f32_e32 v14, v5, v{40+i}")
                    E(f"v_mul_f32_e32 v15, v7, v{44+i}")
                    E("v_sub_f32_e32 v16, v14, v15")
                    E("v_add_f32_e32 v17, v14, v15")
                    E("v_cmp_eq_u32_e32 vcc, 1, v18")
                    E("v_cndmask_b32_e32 v14, v16, v17, vcc")
                    E("v_bfe_u32 v5, v14, 16, 1")
                    E("v_add_u32_e32 v5, s48, v5")
                    E("v_add_u32_e32 v5, v14, v5")
                    E("v_lshrrev_b32_e32 v5, 16, v5")
                    E(f"v_mov_b32_e32 v6, {N * 2}")
                    E("v_mad_u32_u24 v6, v4, v6, v3")
                    E("global_store_short v6, v5, s[40:41]")
                    ab.label(f".Lrope_skip_{nt}_{i}")
                    E("s_mov_b64 exec, s[62:63]")
                E(f"s_branch .Lrope_done_{nt}")
                ab.label(f".Lno_rope_{nt}")

            for i in range(4):
                E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
                E("v_cmp_gt_u32_e32 vcc, s18, v4")
                E("s_and_saveexec_b64 s[62:63], vcc")
                E(f"v_bfe_u32 v5, v{r_base+i}, 16, 1")
                E("v_add_u32_e32 v5, s48, v5")
                E(f"v_add_u32_e32 v5, v{r_base+i}, v5")
                E("v_lshrrev_b32_e32 v5, 16, v5")
                E(f"v_mov_b32_e32 v6, {N * 2}")
                E("v_mad_u32_u24 v6, v4, v6, v3")
                E("global_store_short v6, v5, s[40:41]")
                E("s_mov_b64 exec, s[62:63]")

            if fuse_qrope:
                ab.label(f".Lrope_done_{nt}")
        else:
            E(f"s_mul_i32 s39, s18, {N}")
            E("s_mul_i32 s39, s39, s33")
            E("s_lshl_b32 s40, s32, 5")
            if nt == 1:
                E("s_add_u32 s40, s40, 16")
            E("s_add_u32 s39, s39, s40")
            E("s_lshl_b32 s39, s39, 2")
            E("s_add_u32 s40, s14, s39")
            E("s_addc_u32 s41, s15, 0")
            E("v_lshlrev_b32_e32 v3, 2, v34")
            for i in range(4):
                E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
                E("v_cmp_gt_u32_e32 vcc, s18, v4")
                E("s_and_saveexec_b64 s[62:63], vcc")
                E(f"v_mov_b32_e32 v6, {N * 4}")
                E("v_mad_u32_u24 v6, v4, v6, v3")
                E(f"global_store_dword v6, v{r_base+i}, s[40:41]")
                E("s_mov_b64 exec, s[62:63]")

        if waves > 1:
            ab.label(f".Lnt_skip_{nt}")
            if nt == 0:
                E("s_barrier")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


def emit_mxfp8_v21_nt1_asm(
    name: str,
    N: int,
    K: int,
    waves: int = 8,
    grid_sp: int = 1,
    m_max: int = 8,
    use_slc: bool = True,
    fuse_qrope: bool = False,
    decode: str = "pkmul",
    pref2: bool = True,
    unroll_max: int = 5,
    fused_sk: bool = False,
    fuse_swiglu: bool = False,
) -> str:
    """Wave 2B SADDR MXFP8 NT=1 (<= 56 VGPR + 4 AGPR = 60 <= 64 regs -> FULL 8 waves/SIMD!)."""
    assert N % 16 == 0 and K % 32 == 0
    assert waves in (1, 2, 3, 4, 5, 8, 10, 16)
    assert grid_sp in (1, 2, 4, 5, 8, 10, 16)
    assert m_max in (8, 16)
    assert decode in ("pkmul", "lut_pack")
    assert not (fuse_qrope and fused_sk)
    if fuse_qrope:
        assert N == 4096 and K == 1280 and grid_sp == 1
    if fuse_swiglu:
        assert fused_sk and grid_sp > 1 and N % 32 == 0
    if fused_sk:
        assert grid_sp in (2, 4, 5, 8)

    kb_total = K // 32
    total_w = waves * grid_sp
    assert kb_total % total_w == 0, f"kb_total={kb_total} not div by {total_w}"
    iters = kb_total // total_w
    assert (N // 16) * kb_total * 512 < (1 << 32)
    if pref2 and iters < 3:
        pref2 = False
    slc_mod = " slc" if use_slc else ""

    wave_lds_bytes = 512 if m_max == 8 else 1024
    row_lds_bytes = 128 if m_max == 8 else 256
    lds_red_bytes = (waves * wave_lds_bytes) if waves > 1 else 0
    LDS_SIZE = max(lds_red_bytes, 1024 if decode == "lut_pack" else 0)

    num_vgpr = 56
    num_agpr = 4
    num_sgpr = 80

    if fuse_qrope:
        args = [
            ("x",         8, "global_buffer"),
            ("w_p",       8, "global_buffer"),
            ("s_p",       8, "global_buffer"),
            ("out_ptr",   8, "global_buffer"),
            ("M",         4, "by_value"),
            ("cs_stride", 4, "by_value"),
            ("positions", 8, "global_buffer"),
            ("cos_sin",   8, "global_buffer"),
        ]
    elif fused_sk:
        args = [
            ("x",           8, "global_buffer"),
            ("w_p",         8, "global_buffer"),
            ("s_p",         8, "global_buffer"),
            ("out_ptr",     8, "global_buffer"),
            ("M",           4, "by_value"),
            ("_pad",        4, "by_value"),
            ("partial_ptr", 8, "global_buffer"),
            ("done_cnt",    8, "global_buffer"),
        ]
    else:
        args = [
            ("x",       8, "global_buffer"),
            ("w_p",     8, "global_buffer"),
            ("s_p",     8, "global_buffer"),
            ("out_ptr", 8, "global_buffer"),
            ("M",       4, "by_value"),
        ]

    ab = AsmBuilder(
        name, num_vgpr, num_agpr, num_sgpr, LDS_SIZE, waves * 64, args,
        wg_id_x=1, wg_id_y=(1 if grid_sp > 1 else 0), kernarg_preload_dwords=10,
    )
    E = ab.emit

    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")
    if fuse_qrope or fused_sk:
        E("s_mov_b64 s[24:25], s[4:5]")
    E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")
    E(f"s_mov_b32 s33, s{ab.wg_y_sgpr}" if grid_sp > 1 else "s_mov_b32 s33, 0")
    if fuse_qrope:
        E("s_mov_b32 s19, s15")
    E("s_mov_b32 s18, s14")
    E("s_mov_b64 s[14:15], s[12:13]")
    E("s_mov_b64 s[12:13], s[10:11]")
    E("s_mov_b64 s[10:11], s[8:9]")
    E("s_mov_b64 s[8:9],   s[6:7]")

    E("s_cmp_eq_u32 s18, 0")
    E("s_cbranch_scc1 .Lexit")

    E("s_mov_b32 s44, 0x80000000")
    E("s_mov_b32 s45, 0x07F00000")
    E("s_mov_b32 s46, 0x07060302")
    E("s_mov_b32 s48, 0x7B800000")
    E("s_mov_b32 s49, 0x7B800000")

    if decode == "lut_pack":
        _emit_fp8_lut_init(E, waves, "s44", "s45", "s48")
        E("s_mov_b32 s44, 0x000003FC")

    E("v_and_b32_e32 v32, 63, v0")
    E("v_lshrrev_b32_e32 v33, 6, v0")
    E("v_readfirstlane_b32 s34, v33")
    E("v_and_b32_e32 v34, 15, v32")
    E("v_lshrrev_b32_e32 v35, 4, v32")

    E(f"s_mul_i32 s35, s33, {waves}")
    E("s_add_u32 s35, s35, s34")
    E(f"s_mul_i32 s36, s35, {iters}")

    E(f"s_mul_i32 s37, s32, {kb_total}")
    E("s_add_u32 s37, s37, s36")
    E("s_lshl_b32 s38, s37, 9")
    E("s_add_u32 s42, s10, s38")
    E("s_addc_u32 s43, s11, 0")
    E("v_lshlrev_b32_e32 v36, 3, v32")

    E("s_lshl_b32 s38, s37, 4")
    E("s_add_u32 s50, s12, s38")
    E("s_addc_u32 s51, s13, 0")

    E("s_lshl_b32 s38, s36, 6")
    E("s_add_u32 s40, s8, s38")
    E("s_addc_u32 s41, s9, 0")
    E("v_lshrrev_b32_e32 v1, 3, v32")
    E("v_and_b32_e32 v2, 7, v32")
    E(f"v_mov_b32_e32 v3, {K * 2}")
    E("v_mad_u32_u24 v40, v1, v3, 0")
    E("v_lshl_add_u32 v40, v2, 3, v40")

    E("v_cmp_gt_u32_e64 s[60:61], s18, v1")
    if m_max == 16:
        E("v_add_u32_e32 v5, 8, v1")
        E("v_cmp_gt_u32_e64 s[64:65], s18, v5")
        E("v_cmp_gt_u32_e64 s[66:67], 8, v34")
        E(f"s_add_u32 s70, s40, {8 * K * 2}")
        E("s_addc_u32 s71, s41, 0")
        E("s_cmp_gt_u32 s18, 8")
        E("s_cselect_b64 s[70:71], s[70:71], s[40:41]")
        E("s_cselect_b64 s[64:65], s[64:65], s[60:61]")

    E("v_and_b32_e32 v1, 7, v34")
    E("v_lshl_add_u32 v50, v1, 3, v35")
    E("v_add_u32_e32 v51, 4, v50")
    E("v_lshlrev_b32_e32 v50, 2, v50")
    E("v_lshlrev_b32_e32 v51, 2, v51")

    c_regs = {"sgn": "s44", "mag": "s45", "pbf": "s46", "2p120": "s[48:49]"}
    E("v_mov_b32_e32 v46, 0x00400000")
    E("v_mov_b32_e32 v47, 0x7FC00000")

    z_regs = [8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 52]
    if m_max == 16:
        z_regs += [38, 39, 54, 55]
    for r in z_regs:
        E(f"v_mov_b32_e32 v{r}, 0")

    E(f"global_load_dwordx2 v[0:1], v36, s[42:43] offset:0{slc_mod}")
    E(f"global_load_ubyte v30, v34, s[50:51] offset:0{slc_mod}")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("global_load_dwordx2 v[8:9], v40, s[40:41] offset:0")
    E("s_mov_b64 exec, s[62:63]")
    if m_max == 16:
        E("s_and_saveexec_b64 s[62:63], s[64:65]")
        E("global_load_dwordx2 v[38:39], v40, s[70:71] offset:0")
        E("s_mov_b64 exec, s[62:63]")
    if pref2:
        E(f"global_load_dwordx2 v[2:3], v36, s[42:43] offset:512{slc_mod}")
        E(f"global_load_ubyte v31, v34, s[50:51] offset:16{slc_mod}")

    def emit_e8m0_u8(sb_src_v: str, dst_v: str) -> None:
        E(f"v_lshlrev_b32_e32 {dst_v}, 23, {sb_src_v}")
        E(f"v_cmp_eq_u32_e32 vcc, 0, {sb_src_v}")
        E(f"v_cndmask_b32_e32 {dst_v}, {dst_v}, v46, vcc")
        E(f"v_cmp_eq_u32_e32 vcc, 255, {sb_src_v}")
        E(f"v_cndmask_b32_e32 {dst_v}, {dst_v}, v47, vcc")

    def emit_kb_step(
        w_r: int, sb_r: int, x0_r: int, x1_r: int,
        w_n: int, sb_n: int, x0_n: int, x1_n: int,
        w_off_n: int, s_off_n: int, x_off_n: int,
        do_wpref: bool, do_xpref: bool, rem_vm: int,
        do_accum_prev: bool,
    ) -> None:
        if do_xpref:
            E("s_and_saveexec_b64 s[62:63], s[60:61]")
            E(f"global_load_dwordx2 v[{x0_n}:{x0_n+1}], v40, s[40:41] offset:{x_off_n}")
            E("s_mov_b64 exec, s[62:63]")
            if m_max == 16:
                E("s_and_saveexec_b64 s[62:63], s[64:65]")
                E(f"global_load_dwordx2 v[{x1_n}:{x1_n+1}], v40, s[70:71] offset:{x_off_n}")
                E("s_mov_b64 exec, s[62:63]")
        if do_wpref:
            E(f"global_load_dwordx2 v[{w_n}:{w_n+1}], v36, s[42:43] offset:{w_off_n}{slc_mod}")
            E(f"global_load_ubyte v{sb_n}, v34, s[50:51] offset:{s_off_n}{slc_mod}")
        E(f"s_waitcnt vmcnt({rem_vm})")

        E(f"ds_bpermute_b32 v12, v50, v{x0_r}")
        E(f"ds_bpermute_b32 v13, v50, v{x0_r+1}")
        E(f"ds_bpermute_b32 v14, v51, v{x0_r}")
        E(f"ds_bpermute_b32 v15, v51, v{x0_r+1}")
        if m_max == 16:
            E(f"ds_bpermute_b32 v24, v50, v{x1_r}")
            E(f"ds_bpermute_b32 v25, v50, v{x1_r+1}")
            E(f"ds_bpermute_b32 v26, v51, v{x1_r}")
            E(f"ds_bpermute_b32 v27, v51, v{x1_r+1}")

        if decode == "pkmul":
            _emit_decode4_fp8_pkmul(E, f"v{w_r + 0}", 42, 16, 28, c_regs)
            if do_accum_prev:
                E("v_mov_b32_e32 v48, v52")
                E("v_mov_b32_e32 v49, v52")
                for i in range(4):
                    E(f"v_accvgpr_read_b32 v{16+i}, a{i}")
                E("v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]")
                E("v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]")
            E("s_waitcnt lgkmcnt(0)")
            if m_max == 16:
                E("v_cndmask_b32_e64 v12, v24, v12, s[66:67]")
                E("v_cndmask_b32_e64 v13, v25, v13, s[66:67]")
                E("v_cndmask_b32_e64 v14, v26, v14, s[66:67]")
                E("v_cndmask_b32_e64 v15, v27, v15, s[66:67]")
            elif not do_accum_prev:
                E("s_nop 1")
            E("v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0")

            _emit_decode4_fp8_pkmul(E, f"v{w_r + 1}", 44, 16, 28, c_regs)
            emit_e8m0_u8(f"v{sb_r}", "v52")
            E("v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]")
        else:
            _emit_lut_issue_u16(E, f"v{w_r + 0}", 42, 28, 29, 16, "s44")
            _emit_lut_issue_u16(E, f"v{w_r + 1}", 44, 48, 49, 16, "s44")
            E("s_waitcnt lgkmcnt(4)")
            if m_max == 16:
                E("v_cndmask_b32_e64 v12, v24, v12, s[66:67]")
                E("v_cndmask_b32_e64 v13, v25, v13, s[66:67]")
                E("v_cndmask_b32_e64 v14, v26, v14, s[66:67]")
                E("v_cndmask_b32_e64 v15, v27, v15, s[66:67]")
            E("v_lshl_or_b32 v42, v28, 16, v42")
            E("v_lshl_or_b32 v43, v29, 16, v43")
            if do_accum_prev:
                E("v_mov_b32_e32 v28, v52")
                E("v_mov_b32_e32 v29, v52")
                for i in range(4):
                    E(f"v_accvgpr_read_b32 v{16+i}, a{i}")
                E("v_pk_fma_f32 v[20:21], v[16:17], v[28:29], v[20:21]")
                E("v_pk_fma_f32 v[22:23], v[18:19], v[28:29], v[22:23]")
            else:
                E("s_nop 1")
            E("v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0")

            emit_e8m0_u8(f"v{sb_r}", "v52")
            E("s_waitcnt lgkmcnt(0)")
            E("v_lshl_or_b32 v44, v48, 16, v44")
            E("v_lshl_or_b32 v45, v49, 16, v45")
            E("s_nop 1")
            E("v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]")

    x_loads = 1 if m_max == 8 else 2
    if pref2:
        w_bufs = [(0, 30), (2, 31), (4, 35)]
        if iters <= unroll_max or iters < 8:
            base_w = 0
            for k_i in range(iters):
                w_r, sb_r = w_bufs[k_i % 3]
                w_n, sb_n = w_bufs[(k_i + 2) % 3]
                even = (k_i % 2 == 0)
                x0_r, x1_r = (8, 38) if even else (10, 54)
                x0_n, x1_n = (10, 54) if even else (8, 38)
                do_wpref = (k_i + 2 < iters)
                do_xpref = (k_i + 1 < iters)
                if do_wpref and (k_i + 2 - base_w) >= 8:
                    E("s_add_u32 s42, s42, 4096"); E("s_addc_u32 s43, s43, 0")
                    E("s_add_u32 s50, s50, 128");  E("s_addc_u32 s51, s51, 0")
                    base_w += 8
                rem_vm = (2 if do_wpref else 0) + (2 if (k_i + 1 < iters) else 0) + (x_loads if do_xpref else 0)
                emit_kb_step(
                    w_r, sb_r, x0_r, x1_r, w_n, sb_n, x0_n, x1_n,
                    (k_i + 2 - base_w) * 512, (k_i + 2 - base_w) * 16, (k_i + 1) * 64,
                    do_wpref, do_xpref, rem_vm, k_i > 0,
                )
        else:
            tail = ((iters - 2) % 6) + 2
            n_loops = (iters - tail) // 6
            assert n_loops >= 1 and tail >= 2
            for ai in range(4):
                E(f"v_accvgpr_write_b32 a{ai}, v20")
            E(f"s_mov_b32 s58, {n_loops}")
            ab.label(".Lk_loop")
            for j in range(6):
                w_r, sb_r = w_bufs[j % 3]
                w_n, sb_n = w_bufs[(j + 2) % 3]
                even = (j % 2 == 0)
                x0_r, x1_r = (8, 38) if even else (10, 54)
                x0_n, x1_n = (10, 54) if even else (8, 38)
                emit_kb_step(
                    w_r, sb_r, x0_r, x1_r, w_n, sb_n, x0_n, x1_n,
                    (j + 2) * 512, (j + 2) * 16, (j + 1) * 64,
                    True, True, 4 + x_loads, True,
                )
            E("s_add_u32 s42, s42, 3072"); E("s_addc_u32 s43, s43, 0")
            E("s_add_u32 s50, s50, 96");   E("s_addc_u32 s51, s51, 0")
            E("s_add_u32 s40, s40, 384");  E("s_addc_u32 s41, s41, 0")
            if m_max == 16:
                E("s_add_u32 s70, s70, 384"); E("s_addc_u32 s71, s71, 0")
            E("s_sub_u32 s58, s58, 1")
            E("s_cmp_gt_u32 s58, 0")
            E("s_cbranch_scc1 .Lk_loop")
            for t in range(tail):
                w_r, sb_r = w_bufs[t % 3]
                w_n, sb_n = w_bufs[(t + 2) % 3]
                even = (t % 2 == 0)
                x0_r, x1_r = (8, 38) if even else (10, 54)
                x0_n, x1_n = (10, 54) if even else (8, 38)
                do_wpref = (t + 2 < tail)
                do_xpref = (t + 1 < tail)
                rem_vm = (2 if do_wpref else 0) + (2 if (t + 1 < tail) else 0) + (x_loads if do_xpref else 0)
                emit_kb_step(
                    w_r, sb_r, x0_r, x1_r, w_n, sb_n, x0_n, x1_n,
                    (t + 2) * 512, (t + 2) * 16, (t + 1) * 64,
                    do_wpref, do_xpref, rem_vm, True,
                )
    else:
        loads_per_kb = 2 + x_loads
        if iters <= unroll_max or (iters % 2 != 0):
            base_k = 0
            for k_i in range(iters):
                even = (k_i % 2 == 0)
                w_r, sb_r, x0_r, x1_r = (0, 30, 8, 38) if even else (2, 31, 10, 54)
                w_n, sb_n, x0_n, x1_n = (2, 31, 10, 54) if even else (0, 30, 8, 38)
                has_next = (k_i + 1 < iters)
                if has_next and (k_i + 1 - base_k) >= 8:
                    E("s_add_u32 s42, s42, 4096"); E("s_addc_u32 s43, s43, 0")
                    E("s_add_u32 s50, s50, 128");  E("s_addc_u32 s51, s51, 0")
                    E("s_add_u32 s40, s40, 512");  E("s_addc_u32 s41, s41, 0")
                    if m_max == 16:
                        E("s_add_u32 s70, s70, 512"); E("s_addc_u32 s71, s71, 0")
                    base_k += 8
                dk = (k_i + 1) - base_k
                emit_kb_step(
                    w_r, sb_r, x0_r, x1_r, w_n, sb_n, x0_n, x1_n,
                    dk * 512, dk * 16, dk * 64,
                    has_next, has_next, loads_per_kb if has_next else 0, k_i > 0,
                )
        else:
            E(f"s_mov_b32 s58, {iters // 2}")
            for ai in range(4):
                E(f"v_accvgpr_write_b32 a{ai}, v20")
            ab.label(".Lk_loop")
            emit_kb_step(0, 30, 8, 38, 2, 31, 10, 54, 512, 16, 64, True, True, loads_per_kb, True)
            E("s_add_u32 s42, s42, 1024"); E("s_addc_u32 s43, s43, 0")
            E("s_add_u32 s50, s50, 32");   E("s_addc_u32 s51, s51, 0")
            E("s_add_u32 s40, s40, 128");  E("s_addc_u32 s41, s41, 0")
            if m_max == 16:
                E("s_add_u32 s70, s70, 128"); E("s_addc_u32 s71, s71, 0")
            E("s_sub_u32 s58, s58, 1")
            E("s_cmp_eq_u32 s58, 0")
            E("s_cbranch_scc1 .Lk_last")
            emit_kb_step(2, 31, 10, 54, 0, 30, 8, 38, 0, 0, 0, True, True, loads_per_kb, True)
            E("s_branch .Lk_loop")
            ab.label(".Lk_last")
            emit_kb_step(2, 31, 10, 54, 0, 30, 8, 38, 0, 0, 0, False, False, 0, True)

    E("s_nop 15")
    E("s_nop 3")
    E("v_mov_b32_e32 v48, v52")
    E("v_mov_b32_e32 v49, v52")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{16+i}, a{i}")
    E("v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]")
    E("v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]")

    E("v_mov_b32_e32 v33, s34")
    E("v_lshrrev_b32_e32 v35, 4, v32")
    E("s_mov_b32 s48, 0x7fff")
    E("v_lshlrev_b32_e32 v2, 2, v35")

    if waves > 1:
        if decode == "lut_pack":
            E("s_barrier")
        w_shift = 9 if m_max == 8 else 10
        E(f"v_lshlrev_b32_e32 v10, {w_shift}, v33")
        E("v_lshl_add_u32 v10, v32, 2, v10")
        E("v_lshlrev_b32_e32 v11, 2, v32")
        if m_max == 8:
            E("v_cmp_gt_u32_e32 vcc, 32, v32")
            E("s_and_saveexec_b64 s[62:63], vcc")
        for i in range(4):
            E(f"ds_write_b32 v10, v{20+i} offset:{i * row_lds_bytes}")
        if m_max == 8:
            E("s_mov_b64 exec, s[62:63]")
        E("s_waitcnt lgkmcnt(0)")
        E("s_barrier")
        E("s_cmp_eq_u32 s34, 0")
        E("s_cbranch_scc0 .Lexit")
        if m_max == 8:
            E("v_cmp_gt_u32_e32 vcc, 32, v32")
            E("s_and_saveexec_b64 s[62:63], vcc")
        for i in range(4):
            for w0 in range(1, waves, 4):
                w_end = min(waves, w0 + 4)
                for wi, w in enumerate(range(w0, w_end)):
                    E(f"ds_read_b32 v{12 + wi}, v11 offset:{w * wave_lds_bytes + i * row_lds_bytes}")
                E("s_waitcnt lgkmcnt(0)")
                for wi in range(w_end - w0):
                    E(f"v_add_f32_e32 v{20+i}, v{20+i}, v{12 + wi}")
        if m_max == 8:
            E("s_mov_b64 exec, s[62:63]")

    if grid_sp == 1:
        E("s_lshl_b32 s40, s32, 5")
        E("s_add_u32 s40, s14, s40")
        E("s_addc_u32 s41, s15, 0")
        E("v_lshlrev_b32_e32 v3, 1, v34")

        if fuse_qrope:
            E("s_and_b32 s39, s32, 31")
            E("s_cmp_ge_u32 s39, 28")
            E("s_cbranch_scc0 .Lno_rope")
            E("s_load_dwordx4 s[20:23], s[24:25], 0x28")
            E("s_waitcnt lgkmcnt(0)")
            for i in range(4):
                E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
                E("v_cmp_gt_u32_e32 vcc, s18, v4")
                E("s_and_saveexec_b64 s[62:63], vcc")
                E("v_lshlrev_b32_e32 v6, 3, v4")
                E(f"global_load_dwordx2 v[{40+i*2}:{41+i*2}], v6, s[20:21]")
                E("s_mov_b64 exec, s[62:63]")
            E("s_waitcnt vmcnt(0)")
            for i in range(4):
                E(f"v_cmp_le_i32_e32 vcc, 0, v{41+i*2}")
                E(f"v_cndmask_b32_e32 v{40+i*2}, 0, v{40+i*2}, vcc")
                E(f"v_mul_lo_u32 v{36+i}, v{40+i*2}, s19")
            E("s_and_b32 s39, s32, 3")
            E("s_lshl_b32 s39, s39, 3")
            E("v_lshrrev_b32_e32 v19, 1, v34")
            E("v_add_u32_e32 v19, s39, v19")
            E("v_and_b32_e32 v18, 1, v34")
            E("s_mov_b32 s47, 0xFFFF0000")
            for i in range(4):
                E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
                E("v_cmp_gt_u32_e32 vcc, s18, v4")
                E("s_and_saveexec_b64 s[62:63], vcc")
                E(f"v_add_u32_e32 v6, v{36+i}, v19")
                E("v_lshlrev_b32_e32 v6, 2, v6")
                E(f"global_load_dword v{40+i}, v6, s[22:23] offset:0")
                E(f"global_load_dword v{44+i}, v6, s[22:23] offset:128")
                E("s_mov_b64 exec, s[62:63]")
            E("s_waitcnt vmcnt(0)")
            for i in range(4):
                E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
                E("v_cmp_gt_u32_e32 vcc, s18, v4")
                E("s_and_saveexec_b64 s[62:63], vcc")
                E(f"s_cbranch_execz .Lrope_skip_{i}")
                E(f"v_bfe_u32 v5, v{20+i}, 16, 1")
                E("v_add_u32_e32 v5, s48, v5")
                E(f"v_add_u32_e32 v5, v{20+i}, v5")
                E("v_and_b32_e32 v5, s47, v5")
                E("s_nop 1")
                E("v_mov_b32_dpp v7, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf")
                E(f"v_mul_f32_e32 v14, v5, v{40+i}")
                E(f"v_mul_f32_e32 v15, v7, v{44+i}")
                E("v_sub_f32_e32 v16, v14, v15")
                E("v_add_f32_e32 v17, v14, v15")
                E("v_cmp_eq_u32_e32 vcc, 1, v18")
                E("v_cndmask_b32_e32 v14, v16, v17, vcc")
                E("v_bfe_u32 v5, v14, 16, 1")
                E("v_add_u32_e32 v5, s48, v5")
                E("v_add_u32_e32 v5, v14, v5")
                E("v_lshrrev_b32_e32 v5, 16, v5")
                E(f"v_mov_b32_e32 v6, {N * 2}")
                E("v_mad_u32_u24 v6, v4, v6, v3")
                E("global_store_short v6, v5, s[40:41]")
                ab.label(f".Lrope_skip_{i}")
                E("s_mov_b64 exec, s[62:63]")
            E("s_branch .Lexit")
            ab.label(".Lno_rope")

        for i in range(4):
            E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
            E("v_cmp_gt_u32_e32 vcc, s18, v4")
            E("s_and_saveexec_b64 s[62:63], vcc")
            E(f"v_bfe_u32 v5, v{20+i}, 16, 1")
            E("v_add_u32_e32 v5, s48, v5")
            E(f"v_add_u32_e32 v5, v{20+i}, v5")
            E("v_lshrrev_b32_e32 v5, 16, v5")
            E(f"v_mov_b32_e32 v6, {N * 2}")
            E("v_mad_u32_u24 v6, v4, v6, v3")
            E("global_store_short v6, v5, s[40:41]")
            E("s_mov_b64 exec, s[62:63]")
    elif not fused_sk:
        E(f"s_mul_i32 s39, s18, {N}")
        E("s_mul_i32 s39, s39, s33")
        E("s_lshl_b32 s40, s32, 4")
        E("s_add_u32 s39, s39, s40")
        E("s_lshl_b32 s39, s39, 2")
        E("s_add_u32 s40, s14, s39")
        E("s_addc_u32 s41, s15, 0")
        E("v_lshlrev_b32_e32 v3, 2, v34")
        for i in range(4):
            E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
            E("v_cmp_gt_u32_e32 vcc, s18, v4")
            E("s_and_saveexec_b64 s[62:63], vcc")
            E(f"v_mov_b32_e32 v6, {N * 4}")
            E("v_mad_u32_u24 v6, v4, v6, v3")
            E(f"global_store_dword v6, v{20+i}, s[40:41]")
            E("s_mov_b64 exec, s[62:63]")
    else:
        E("s_load_dwordx4 s[20:23], s[24:25], 0x28")
        E("s_waitcnt lgkmcnt(0)")
        E(f"s_mul_i32 s45, s18, {N * 4}")
        E("s_mul_i32 s39, s45, s33")
        E("s_lshl_b32 s40, s32, 6")
        E("s_add_u32 s39, s39, s40")
        E("s_add_u32 s40, s20, s39")
        E("s_addc_u32 s41, s21, 0")
        E("v_lshlrev_b32_e32 v3, 2, v34")
        for i in range(4):
            E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
            E("v_cmp_gt_u32_e32 vcc, s18, v4")
            E("s_and_saveexec_b64 s[62:63], vcc")
            E(f"v_mov_b32_e32 v6, {N * 4}")
            E("v_mad_u32_u24 v6, v4, v6, v3")
            E(f"global_store_dword v6, v{20+i}, s[40:41]")
            E("s_mov_b64 exec, s[62:63]")
        E("s_waitcnt vmcnt(0)")

        if fuse_swiglu:
            half_tiles = (N // 2) // 16
            E(f"s_sub_u32 s44, s32, {half_tiles}")
            E(f"s_cmp_ge_u32 s32, {half_tiles}")
            E("s_cselect_b32 s44, s44, s32")
            target_old = 2 * grid_sp - 1
        else:
            E("s_mov_b32 s44, s32")
            target_old = grid_sp - 1

        E("s_lshl_b32 s46, s44, 2")
        E("v_cmp_eq_u32_e32 vcc, 0, v32")
        E("s_and_saveexec_b64 s[62:63], vcc")
        E("v_mov_b32_e32 v7, 1")
        E("v_mov_b32_e32 v8, s46")
        E("global_atomic_add v9, v8, v7, s[22:23] glc")
        E("s_waitcnt vmcnt(0)")
        E("s_mov_b64 exec, s[62:63]")
        E("v_readfirstlane_b32 s39, v9")
        E(f"s_cmp_eq_u32 s39, {target_old}")
        E("s_cbranch_scc0 .Lexit")

        E("v_cmp_eq_u32_e32 vcc, 0, v32")
        E("s_and_saveexec_b64 s[62:63], vcc")
        E("v_mov_b32_e32 v7, 0")
        E("global_store_dword v8, v7, s[22:23] glc")
        E("s_mov_b64 exec, s[62:63]")
        E("buffer_wbinvl1_vol")

        if not fuse_swiglu:
            E("s_lshl_b32 s39, s44, 6")
            E("s_add_u32 s40, s20, s39")
            E("s_addc_u32 s41, s21, 0")
            E("s_lshl_b32 s39, s44, 5")
            E("s_add_u32 s42, s14, s39")
            E("s_addc_u32 s43, s15, 0")
            E("v_lshlrev_b32_e32 v29, 1, v34")
            for i in range(4):
                E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
                E("v_cmp_gt_u32_e32 vcc, s18, v4")
                E("s_and_saveexec_b64 s[62:63], vcc")
                E(f"v_mov_b32_e32 v6, {N * 4}")
                E("v_mad_u32_u24 v6, v4, v6, v3")
                for sp in range(grid_sp):
                    if sp > 0:
                        E("v_add_u32_e32 v6, s45, v6")
                    E(f"global_load_dword v{8+sp}, v6, s[40:41] glc")
                E("s_waitcnt vmcnt(0)")
                for sp in range(1, grid_sp):
                    E(f"v_add_f32_e32 v8, v8, v{8+sp}")
                E("v_bfe_u32 v5, v8, 16, 1")
                E("v_add_u32_e32 v5, s48, v5")
                E("v_add_u32_e32 v5, v8, v5")
                E("v_lshrrev_b32_e32 v5, 16, v5")
                E(f"v_mov_b32_e32 v6, {N * 2}")
                E("v_mad_u32_u24 v6, v4, v6, v29")
                E("global_store_short v6, v5, s[42:43]")
                E("s_mov_b64 exec, s[62:63]")
        else:
            half_n = N // 2
            E("s_mov_b32 s47, 0xbfb8aa3b")
            E("s_lshl_b32 s39, s44, 6")
            E("s_add_u32 s40, s20, s39")
            E("s_addc_u32 s41, s21, 0")
            E(f"s_add_u32 s50, s40, {half_n * 4}")
            E("s_addc_u32 s51, s41, 0")
            E("s_lshl_b32 s39, s44, 5")
            E("s_add_u32 s42, s14, s39")
            E("s_addc_u32 s43, s15, 0")
            E("v_lshlrev_b32_e32 v29, 1, v34")
            for i in range(4):
                E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
                E("v_cmp_gt_u32_e32 vcc, s18, v4")
                E("s_and_saveexec_b64 s[62:63], vcc")
                E(f"v_mov_b32_e32 v6, {N * 4}")
                E("v_mad_u32_u24 v6, v4, v6, v3")
                for sp in range(grid_sp):
                    if sp > 0:
                        E("v_add_u32_e32 v6, s45, v6")
                    E(f"global_load_dword v{8+sp}, v6, s[40:41] glc")
                    E(f"global_load_dword v{16+sp}, v6, s[50:51] glc")
                E("s_waitcnt vmcnt(0)")
                for sp in range(1, grid_sp):
                    E(f"v_add_f32_e32 v8, v8, v{8+sp}")
                    E(f"v_add_f32_e32 v16, v16, v{16+sp}")
                # DSV4.1 swiglu_limit=10.0: gate = min(gate, 10.0), up = clamp(up, -10.0, 10.0)
                E("v_min_f32_e32 v8, 0x41200000, v8")
                E("v_min_f32_e32 v16, 0x41200000, v16")
                E("v_max_f32_e32 v16, 0xc1200000, v16")
                E("v_mul_f32_e32 v20, s47, v8")
                E("v_exp_f32_e32 v20, v20")
                E("v_add_f32_e32 v20, 1.0, v20")
                E("v_rcp_f32_e32 v20, v20")
                E("v_mul_f32_e32 v8, v8, v20")
                E("v_mul_f32_e32 v8, v8, v16")
                E("v_bfe_u32 v5, v8, 16, 1")
                E("v_add_u32_e32 v5, s48, v5")
                E("v_add_u32_e32 v5, v8, v5")
                E("v_lshrrev_b32_e32 v5, 16, v5")
                E(f"v_mov_b32_e32 v6, {half_n * 2}")
                E("v_mad_u32_u24 v6, v4, v6, v29")
                E("global_store_short v6, v5, s[42:43]")
                E("s_mov_b64 exec, s[62:63]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


def emit_mxfp8_nt1_sig_v21_asm(
    name: str,
    N: int = 5120,
    K: int = 288,
    waves: int = 3,
    m_max: int = 8,
    use_slc: bool = True,
    pref2: bool = True,
) -> str:
    """Phase 3B: NT=1 MXFP8 GEMM (shared_dn 5120x288) with fused last-CTA epoch-stamp epilogue!
    Exact 0-ULP match to mxfp8_nt1_5120x288_w3_g1_m{8,16}_v21_kp; eliminates all 43 separate
    dsv41_stamp_done_flag_v21 launches on aux_stream (-43 HIPGraph nodes!).
    ABI (DecodeMxfp8SigArgs, 64 B):
      0x00 x, 0x08 w_p, 0x10 s_p, 0x18 out_ptr, 0x20 M, 0x24 _pad,
      0x28 done_cnt_ptr (u32*[1] auto-reset to 0),
      0x30 aux_flag_ptr (&v21_aux_done_flags[slot*32]; nullptr skips signal),
      0x38 step_epoch_ptr (v21_step_epoch; non-null => *aux_flag=*step_epoch; null => atomicAdd(+1)).
    """
    assert N % 16 == 0 and K % 32 == 0
    num_ctas = N // 16
    kb_total = K // 32
    assert kb_total % waves == 0
    iters = kb_total // waves
    assert iters == 3 and pref2
    slc_mod = " slc" if use_slc else ""

    wave_lds_bytes = 512 if m_max == 8 else 1024
    row_lds_bytes = 128 if m_max == 8 else 256
    LDS_SIZE = (waves * wave_lds_bytes) if waves > 1 else 0

    args = [
        ("x",              8, "global_buffer"),  # 0x00
        ("w_p",            8, "global_buffer"),  # 0x08
        ("s_p",            8, "global_buffer"),  # 0x10
        ("out_ptr",        8, "global_buffer"),  # 0x18
        ("M",              4, "by_value"),       # 0x20
        ("_pad",           4, "by_value"),       # 0x24
        ("done_cnt_ptr",   8, "global_buffer"),  # 0x28
        ("aux_flag_ptr",   8, "global_buffer"),  # 0x30
        ("step_epoch_ptr", 8, "global_buffer"),  # 0x38
    ]
    ab = AsmBuilder(
        name, 56, 4, 80, LDS_SIZE, waves * 64, args,
        wg_id_x=1, wg_id_y=0, kernarg_preload_dwords=10,
    )
    E = ab.emit

    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")
    E("s_mov_b64 s[24:25], s[4:5]")
    E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")
    E("s_mov_b32 s33, 0")
    E("s_mov_b32 s18, s14")
    E("s_mov_b64 s[14:15], s[12:13]")
    E("s_mov_b64 s[12:13], s[10:11]")
    E("s_mov_b64 s[10:11], s[8:9]")
    E("s_mov_b64 s[8:9],   s[6:7]")

    E("s_cmp_eq_u32 s18, 0")
    E("s_cbranch_scc1 .Lexit")

    E("s_mov_b32 s44, 0x80000000")
    E("s_mov_b32 s45, 0x07F00000")
    E("s_mov_b32 s46, 0x07060302")
    E("s_mov_b32 s48, 0x7B800000")
    E("s_mov_b32 s49, 0x7B800000")

    E("v_and_b32_e32 v32, 63, v0")
    E("v_lshrrev_b32_e32 v33, 6, v0")
    E("v_readfirstlane_b32 s34, v33")
    E("v_and_b32_e32 v34, 15, v32")
    E("v_lshrrev_b32_e32 v35, 4, v32")

    E(f"s_mul_i32 s36, s34, {iters}")
    E(f"s_mul_i32 s37, s32, {kb_total}")
    E("s_add_u32 s37, s37, s36")
    E("s_lshl_b32 s38, s37, 9")
    E("s_add_u32 s42, s10, s38")
    E("s_addc_u32 s43, s11, 0")
    E("v_lshlrev_b32_e32 v36, 3, v32")

    E("s_lshl_b32 s38, s37, 4")
    E("s_add_u32 s50, s12, s38")
    E("s_addc_u32 s51, s13, 0")

    E("s_lshl_b32 s38, s36, 6")
    E("s_add_u32 s40, s8, s38")
    E("s_addc_u32 s41, s9, 0")
    E("v_lshrrev_b32_e32 v1, 3, v32")
    E("v_and_b32_e32 v2, 7, v32")
    E(f"v_mov_b32_e32 v3, {K * 2}")
    E("v_mad_u32_u24 v40, v1, v3, 0")
    E("v_lshl_add_u32 v40, v2, 3, v40")

    E("v_cmp_gt_u32_e64 s[60:61], s18, v1")
    if m_max == 16:
        E("v_add_u32_e32 v5, 8, v1")
        E("v_cmp_gt_u32_e64 s[64:65], s18, v5")
        E("v_cmp_gt_u32_e64 s[66:67], 8, v34")
        E(f"s_add_u32 s70, s40, {8 * K * 2}")
        E("s_addc_u32 s71, s41, 0")
        E("s_cmp_gt_u32 s18, 8")
        E("s_cselect_b64 s[70:71], s[70:71], s[40:41]")
        E("s_cselect_b64 s[64:65], s[64:65], s[60:61]")

    E("v_and_b32_e32 v1, 7, v34")
    E("v_lshl_add_u32 v50, v1, 3, v35")
    E("v_add_u32_e32 v51, 4, v50")
    E("v_lshlrev_b32_e32 v50, 2, v50")
    E("v_lshlrev_b32_e32 v51, 2, v51")

    c_regs = {"sgn": "s44", "mag": "s45", "pbf": "s46", "2p120": "s[48:49]"}
    E("v_mov_b32_e32 v46, 0x00400000")
    E("v_mov_b32_e32 v47, 0x7FC00000")

    z_regs = [8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 52] + ([38, 39, 54, 55] if m_max == 16 else [])
    for r in z_regs:
        E(f"v_mov_b32_e32 v{r}, 0")

    E(f"global_load_dwordx2 v[0:1], v36, s[42:43] offset:0{slc_mod}")
    E(f"global_load_ubyte v30, v34, s[50:51] offset:0{slc_mod}")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("global_load_dwordx2 v[8:9], v40, s[40:41] offset:0")
    E("s_mov_b64 exec, s[62:63]")
    if m_max == 16:
        E("s_and_saveexec_b64 s[62:63], s[64:65]")
        E("global_load_dwordx2 v[38:39], v40, s[70:71] offset:0")
        E("s_mov_b64 exec, s[62:63]")
    E(f"global_load_dwordx2 v[2:3], v36, s[42:43] offset:512{slc_mod}")
    E(f"global_load_ubyte v31, v34, s[50:51] offset:16{slc_mod}")

    def emit_e8m0_u8(sb_src_v: str, dst_v: str) -> None:
        E(f"v_lshlrev_b32_e32 {dst_v}, 23, {sb_src_v}")
        E(f"v_cmp_eq_u32_e32 vcc, 0, {sb_src_v}")
        E(f"v_cndmask_b32_e32 {dst_v}, {dst_v}, v46, vcc")
        E(f"v_cmp_eq_u32_e32 vcc, 255, {sb_src_v}")
        E(f"v_cndmask_b32_e32 {dst_v}, {dst_v}, v47, vcc")

    w_bufs = [(0, 30), (2, 31), (4, 53)]
    for k_i in range(iters):
        w_r, sb_r = w_bufs[k_i % 3]
        w_n, sb_n = w_bufs[(k_i + 2) % 3]
        even = (k_i % 2 == 0)
        x0_r, x0_n = (8, 10) if even else (10, 8)
        x1_r, x1_n = (38, 54) if even else (54, 38)
        do_wpref = (k_i + 2 < iters)
        do_xpref = (k_i + 1 < iters)
        if do_xpref:
            E("s_and_saveexec_b64 s[62:63], s[60:61]")
            E(f"global_load_dwordx2 v[{x0_n}:{x0_n+1}], v40, s[40:41] offset:{(k_i+1)*64}")
            E("s_mov_b64 exec, s[62:63]")
            if m_max == 16:
                E("s_and_saveexec_b64 s[62:63], s[64:65]")
                E(f"global_load_dwordx2 v[{x1_n}:{x1_n+1}], v40, s[70:71] offset:{(k_i+1)*64}")
                E("s_mov_b64 exec, s[62:63]")
        if do_wpref:
            E(f"global_load_dwordx2 v[{w_n}:{w_n+1}], v36, s[42:43] offset:{(k_i+2)*512}{slc_mod}")
            E(f"global_load_ubyte v{sb_n}, v34, s[50:51] offset:{(k_i+2)*16}{slc_mod}")
        x_cnt = (2 if m_max == 16 else 1) if do_xpref else 0
        rem_vm = (2 if do_wpref else 0) + (2 if (k_i + 1 < iters) else 0) + x_cnt
        E(f"s_waitcnt vmcnt({rem_vm})")

        E(f"ds_bpermute_b32 v12, v50, v{x0_r}")
        E(f"ds_bpermute_b32 v13, v50, v{x0_r+1}")
        E(f"ds_bpermute_b32 v14, v51, v{x0_r}")
        E(f"ds_bpermute_b32 v15, v51, v{x0_r+1}")
        if m_max == 16:
            E(f"ds_bpermute_b32 v24, v50, v{x1_r}")
            E(f"ds_bpermute_b32 v25, v50, v{x1_r+1}")
            E(f"ds_bpermute_b32 v26, v51, v{x1_r}")
            E(f"ds_bpermute_b32 v27, v51, v{x1_r+1}")

        _emit_decode4_fp8_pkmul(E, f"v{w_r + 0}", 42, 16, 28, c_regs)
        if k_i > 0:
            E("v_mov_b32_e32 v48, v52")
            E("v_mov_b32_e32 v49, v52")
            for i in range(4):
                E(f"v_accvgpr_read_b32 v{16+i}, a{i}")
            E("v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]")
            E("v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]")
        E("s_waitcnt lgkmcnt(0)")
        if m_max == 16:
            E("v_cndmask_b32_e64 v12, v24, v12, s[66:67]")
            E("v_cndmask_b32_e64 v13, v25, v13, s[66:67]")
            E("v_cndmask_b32_e64 v14, v26, v14, s[66:67]")
            E("v_cndmask_b32_e64 v15, v27, v15, s[66:67]")
        elif k_i == 0:
            E("s_nop 1")
        E("v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0")
        _emit_decode4_fp8_pkmul(E, f"v{w_r + 1}", 44, 16, 28, c_regs)
        emit_e8m0_u8(f"v{sb_r}", "v52")
        E("v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]")

    E("s_nop 15")
    E("s_nop 3")
    E("v_mov_b32_e32 v48, v52")
    E("v_mov_b32_e32 v49, v52")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{16+i}, a{i}")
    E("v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]")
    E("v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]")

    E("v_mov_b32_e32 v33, s34")
    E("v_lshrrev_b32_e32 v35, 4, v32")
    E("s_mov_b32 s48, 0x7fff")
    E("v_lshlrev_b32_e32 v2, 2, v35")
    w_shift = 9 if m_max == 8 else 10
    E(f"v_lshlrev_b32_e32 v10, {w_shift}, v33")
    E("v_lshl_add_u32 v10, v32, 2, v10")
    E("v_lshlrev_b32_e32 v11, 2, v32")
    if m_max == 8:
        E("v_cmp_gt_u32_e32 vcc, 32, v32")
        E("s_and_saveexec_b64 s[62:63], vcc")
    for i in range(4):
        E(f"ds_write_b32 v10, v{20+i} offset:{i * row_lds_bytes}")
    if m_max == 8:
        E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")
    E("s_cmp_eq_u32 s34, 0")
    E("s_cbranch_scc0 .Lexit")

    if m_max == 8:
        E("v_cmp_gt_u32_e32 vcc, 32, v32")
        E("s_and_saveexec_b64 s[62:63], vcc")
    for i in range(4):
        E(f"ds_read_b32 v12, v11 offset:{1 * wave_lds_bytes + i * row_lds_bytes}")
        E(f"ds_read_b32 v13, v11 offset:{2 * wave_lds_bytes + i * row_lds_bytes}")
        E("s_waitcnt lgkmcnt(0)")
        E(f"v_add_f32_e32 v{20+i}, v{20+i}, v12")
        E(f"v_add_f32_e32 v{20+i}, v{20+i}, v13")
    if m_max == 8:
        E("s_mov_b64 exec, s[62:63]")

    # Preload done_cnt_ptr (s[20:21]), aux_flag_ptr (s[22:23]), step_epoch_ptr (s[26:27]) behind BF16 stores!
    E("s_load_dwordx4 s[20:23], s[24:25], 0x28")
    E("s_load_dwordx2 s[26:27], s[24:25], 0x38")

    E("s_lshl_b32 s40, s32, 5")
    E("s_add_u32 s40, s14, s40")
    E("s_addc_u32 s41, s15, 0")
    E("v_lshlrev_b32_e32 v3, 1, v34")
    for i in range(4):
        E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
        E("v_cmp_gt_u32_e32 vcc, s18, v4")
        E("s_and_saveexec_b64 s[62:63], vcc")
        E(f"v_bfe_u32 v5, v{20+i}, 16, 1")
        E("v_add_u32_e32 v5, s48, v5")
        E(f"v_add_u32_e32 v5, v{20+i}, v5")
        E("v_lshrrev_b32_e32 v5, 16, v5")
        E(f"v_mov_b32_e32 v6, {N * 2}")
        E("v_mad_u32_u24 v6, v4, v6, v3")
        E("global_store_short v6, v5, s[40:41]")
        E("s_mov_b64 exec, s[62:63]")

    E("s_waitcnt vmcnt(0) lgkmcnt(0)")
    E("s_or_b64 s[44:45], s[22:23], s[22:23]")
    E("s_cbranch_scc0 .Lexit")

    E("v_cmp_eq_u32_e32 vcc, 0, v32")
    E("s_and_saveexec_b64 s[62:63], vcc")
    E("v_mov_b32_e32 v7, 1")
    E("v_mov_b32_e32 v8, 0")
    E("global_atomic_add v9, v8, v7, s[20:21] glc")
    E("s_waitcnt vmcnt(0)")
    E("s_mov_b64 exec, s[62:63]")
    E("v_readfirstlane_b32 s39, v9")
    E(f"s_cmp_eq_u32 s39, {num_ctas - 1}")
    E("s_cbranch_scc0 .Lexit")

    E("v_cmp_eq_u32_e32 vcc, 0, v32")
    E("s_and_saveexec_b64 s[62:63], vcc")
    E("v_mov_b32_e32 v6, 0")
    E("global_store_dword v8, v6, s[20:21] glc")
    E("s_or_b64 s[44:45], s[26:27], s[26:27]")
    E("s_cbranch_scc0 .Lsig_add")
    E("global_load_dword v10, v8, s[26:27] glc")
    E("s_waitcnt vmcnt(0)")
    E("global_store_dword v8, v10, s[22:23] glc")
    E("s_branch .Lsig_done")
    ab.label(".Lsig_add")
    E("global_atomic_add v9, v8, v7, s[22:23] glc")
    ab.label(".Lsig_done")
    E("s_waitcnt vmcnt(0)")
    E("s_mov_b64 exec, s[62:63]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()
