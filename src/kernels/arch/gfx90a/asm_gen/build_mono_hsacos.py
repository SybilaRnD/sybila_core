#!/usr/bin/env python3
"""Level-3 AMDGCN (gfx90a / CDNA2) Offline `.s` / `.hsaco` Generator (124 Kernels).

100% self-contained offline Python 3 generator (ZERO external dependencies, ZERO Python
at CMake build or runtime) emitting ALL 124 checked-in `gfx90a` AMDGCN kernels
(44 v20 + 50 v21 + 24 v22 + 6 prefill MXFP4 MoE) with:
  - Strict IEEE-754 RNE (`float_denorm_mode_32 3`, `float_denorm_mode_16_64 3`)
  - Plain `-mcpu=gfx90a` (NO `:xnack-`, preserving ROCm 10 / LLVM 23 IPC stability)
  - AMDHSA COV6 dual-entry hardware kernarg preloading (`+0x000` s_load fallback +
    `.p2align 8` `+0x100` preloaded body) across all 118 decode kernels, plus the 6
    VGPR-direct prefill MXFP4 MoE kernels (`emit_moe_prefill.py`):
      1. Fused `wq_b + Q-RoPE` MXFP8 COV6 `_kp` (2):
         - `mxfp8v2_4096x1280_w4_g1_m8_qrope_kp`
         - `mxfp8v2_4096x1280_w4_g1_m16_qrope_kp`
      2. COV6 `_kp` BF16 Decode NT=1 MFMA 16x16x64 (14, with `m16` `vmcnt(4)` double-buffering):
         - `bf16_nt1_1024x4096_wk4_wn1_g1_m{8,16}_b_kp`
         - `bf16_nt1_384x5120_wk2_wn2_g8_m{8,16}_f_kp`
         - `bf16_nt1_128x5120_wk2_wn1_g8_m{8,16}_f_kp`
         - `bf16_nt1_128x512_wk4_wn1_g1_m{8,16}_b_kp`
         - `bf16_nt1_1024x5120_wk8_wn1_g1_m{8,16}_f_kp`
         - `bf16_nt1_640x15360_wk4_wn1_g2_m{8,16}_b_kp`
         - `bf16_32x5120_wk8_wn1_g1_m{8,16}_f_kp`
      3. Low-VGPR (<= 56 VGPR + 8 AGPR = 64 regs -> full 4 waves/SIMD) `m16_lv_kp` MXFP8 (7):
         - `mxfp8v2_1792x5120_w4_g10_m16_lv_kp`
         - `mxfp8v2_4096x1280_w4_g1_m16_lv_kp`
         - `mxfp8v2_5120x1024_w4_g1_m16_lv_kp`
         - `mxfp8v2_576x5120_w4_g10_m16_lv_kp`
         - `mxfp8v2_5120x288_w3_g1_m16_lv_kp`
         - `mxfp8v2_3200x6144_w8_g1_m16_lv_kp`
         - `mxfp8v2_1536x5120_w4_g10_m16_lv_kp`
      4. Native MXFP8 `wo_a` [1024, 4096] & `dspark_main_proj` [640, 15360] COV6 `_kp` (4):
         - `mxfp8v2_1024x4096_w8_g1_m8_kp`
         - `mxfp8v2_1024x4096_w8_g1_m16_lv_kp`
         - `mxfp8v2_640x15360_w4_g4_m8_kp`
         - `mxfp8v2_640x15360_w4_g4_m16_lv_kp`
      5. MoE Decode MXFP4 `perm`/`lut` + `pref2` + COV6 `_kp` + 1-Wave `K=8..9` (9):
         - `dec_g1_x9_w8_perm_s1_k6_v20`
         - `dec_g1_x9_w4_perm_s1_k6_v20`
         - `dec_g1_x9_w8_perm_s1_k3_v20`
         - `dec_g1_x9_w8_lut_s1_p2_k6_v20_kp`
         - `dec_g1_x9_w8_lut_s1_p2_k3_v20_kp`
         - `dec_g2_w2_perm_s1_p2_k6_v20`
         - `dec_g2_w2_perm_s1_p2_k3_v20`
         - `dec_g2_w2_lut_s1_p2_k6_v20_kp`
         - `dec_g2_w2_lut_s1_p2_k3_v20_kp`
      6. Native MXFP8 `wo_a` [1024, 4096] Single-Launch NT=1 COV6 `_kp` (2):
         - `mxfp8_nt1_1024x4096_w8_g1_m8_kp`
         - `mxfp8_nt1_1024x4096_w8_g1_m16_lv_kp`
      7. Single-Wave MXFP8 `shared_gu`, `ctx_wkv3`, & `dspark_main_proj` COV6 `_kp` (6):
         - `mxfp8v2_576x5120_w4_g5_m{8_kp,16_lv_kp}`
         - `mxfp8v2_1536x5120_w4_g8_m{8_kp,16_lv_kp}`
         - `mxfp8v2_640x15360_w4_g5_m{8_kp,16_lv_kp}`

Usage:
  python3 asm_gen/build_mono_hsacos.py <out_dir>
  python3 asm_gen/build_mono_hsacos.py --dry-run [out_dir]
  python3 asm_gen/build_mono_hsacos.py --emit-s <asm_dir>
  python3 asm_gen/build_mono_hsacos.py --verify-dir <asm_dir>
"""

from __future__ import annotations

import concurrent.futures
import difflib
import os
import re
import shutil
import subprocess
import sys
import tempfile


# ============================================================================
# 1. Self-Contained AMDGCN COV6 Assembly Builder & Toolchain Auto-Detection
# ============================================================================

LLVM_SEARCH_DIRS = (
    "/opt/rocm/llvm/bin",
    "/opt/rocm/lib/llvm/bin",
    "/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/lib/llvm/bin",
)


def find_llvm_tools() -> tuple[str, str]:
    """Auto-detect `clang++` and `ld.lld` across standard ROCm paths and PATH."""
    candidates: list[str] = []
    env_bin = os.environ.get("ROCM_LLVM_BIN")
    if env_bin:
        candidates.append(env_bin)
    candidates.extend(LLVM_SEARCH_DIRS)

    for d in candidates:
        clang = os.path.join(d, "clang++")
        lld = os.path.join(d, "ld.lld")
        if os.path.isfile(clang) and os.path.isfile(lld):
            return clang, lld

    clang_w = shutil.which("clang++")
    lld_w = shutil.which("ld.lld")
    if clang_w and lld_w:
        return clang_w, lld_w

    raise RuntimeError(
        "Unable to find AMDGCN toolchain (`clang++` and `ld.lld`). "
        f"Searched {candidates} and PATH; set ROCM_LLVM_BIN or pass --dry-run."
    )


class AsmBuilder:
    """Minimal, strict AMDGCN gfx90a assembly builder supporting COV6 kernarg preloading."""

    def __init__(
        self,
        name: str,
        vgpr_count: int,
        agpr_count: int,
        sgpr_count: int,
        lds_bytes: int,
        max_flat_wg: int,
        args: list[tuple[str, int, str]],
        wg_id_x: int = 1,
        wg_id_y: int = 0,
        wg_id_z: int = 0,
        kernarg_preload_dwords: int = 0,
    ):
        self.name = name
        # gfx90a accum_offset MUST be multiple of 4 and >= max(4, align4(vgpr_count))
        self.accum_offset = max(4, ((vgpr_count + 3) // 4) * 4)
        self.vgpr_count = (
            self.accum_offset + ((agpr_count + 3) // 4) * 4
            if agpr_count > 0
            else self.accum_offset
        )
        self.agpr_count = agpr_count
        self.sgpr_count = max(16, ((sgpr_count + 7) // 8) * 8)
        self.lds_bytes = lds_bytes
        self.max_flat_wg = max_flat_wg
        self.args = args  # list of (name, size_bytes, kind: 'global_buffer'|'by_value')
        self.wg_id_x = wg_id_x
        self.wg_id_y = wg_id_y
        self.wg_id_z = wg_id_z
        self.kernarg_preload_dwords = int(kernarg_preload_dwords)
        assert 0 <= self.kernarg_preload_dwords <= 10, (
            f"gfx90a COV6 preload supports at most 10 preloaded dwords (6 + N <= 16 user SGPRs), "
            f"got {kernarg_preload_dwords}"
        )
        self.lines: list[str] = []

        # Standard AMDHSA ABI: s[0:3]=private_seg, s[4:5]=kernarg_ptr.
        # With COV6 kernarg_preload_dwords=N > 0: s[6..6+N-1]=preloaded kernargs,
        # s[6+N]=wg_x, s[7+N]=wg_y, s[8+N]=wg_z. Kernel emits dual-entry (+0x000
        # s_load fallback + `.p2align 8` +0x100 preloaded body) matching LLVM 23!
        self.use_private_buf = 1
        self.kernarg_ptr_sgpr = 4
        if self.kernarg_preload_dwords > 0:
            self.user_sgpr_count = 6 + self.kernarg_preload_dwords
            self.preload_sgpr_base = 6
        else:
            self.user_sgpr_count = 6
            self.preload_sgpr_base = -1

        cur_sys = self.user_sgpr_count
        self.wg_x_sgpr = cur_sys if self.wg_id_x else -1
        if self.wg_id_x:
            cur_sys += 1
        self.wg_y_sgpr = cur_sys if self.wg_id_y else -1
        if self.wg_id_y:
            cur_sys += 1
        self.wg_z_sgpr = cur_sys if self.wg_id_z else -1

    def emit(self, inst: str) -> None:
        self.lines.append(f"    {inst}")

    def label(self, lbl: str) -> None:
        self.lines.append(f"{lbl}:")

    def comment(self, txt: str) -> None:
        self.lines.append(f"    ; {txt}")

    def build(self) -> str:
        off = 0
        arg_yaml: list[str] = []
        for _aname, sz, kind in self.args:
            align = 8 if sz >= 8 else 4
            off = ((off + align - 1) // align) * align
            entry = [
                f"      - .offset: {off}",
                f"        .size: {sz}",
                f"        .value_kind: {kind}",
            ]
            if kind == "global_buffer":
                entry.append("        .address_space: global")
            arg_yaml.append("\n".join(entry))
            off += sz
        kernarg_size = ((off + 7) // 8) * 8

        preload_directives = ""
        if self.kernarg_preload_dwords > 0:
            preload_directives = (
                f"    .amdhsa_user_sgpr_kernarg_preload_length {self.kernarg_preload_dwords}\n"
                f"    .amdhsa_user_sgpr_kernarg_preload_offset 0\n"
            )

        cov_line = ".amdhsa_code_object_version 6\n" if self.kernarg_preload_dwords > 0 else ""
        body = "\n".join(self.lines)
        return f""".text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
{cov_line}.globl {self.name}
.p2align 8
.type {self.name},@function
{self.name}:
{body}
.Lfunc_end_{self.name}:
    .size {self.name}, .Lfunc_end_{self.name}-{self.name}

.rodata
.p2align 6
.amdhsa_kernel {self.name}
    .amdhsa_group_segment_fixed_size {self.lds_bytes}
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size {kernarg_size}
    .amdhsa_user_sgpr_count {self.user_sgpr_count}
    .amdhsa_user_sgpr_private_segment_buffer {self.use_private_buf}
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
{preload_directives}    .amdhsa_system_sgpr_workgroup_id_x {self.wg_id_x}
    .amdhsa_system_sgpr_workgroup_id_y {self.wg_id_y}
    .amdhsa_system_sgpr_workgroup_id_z {self.wg_id_z}
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr {self.vgpr_count}
    .amdhsa_next_free_sgpr {self.sgpr_count}
    .amdhsa_accum_offset {self.accum_offset}
    .amdhsa_reserve_vcc 1
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
{chr(10).join(arg_yaml)}
    .group_segment_fixed_size: {self.lds_bytes}
    .kernarg_segment_align: 8
    .kernarg_segment_size: {kernarg_size}
    .max_flat_workgroup_size: {self.max_flat_wg}
    .name: {self.name}
    .private_segment_fixed_size: 0
    .sgpr_count: {self.sgpr_count}
    .symbol: {self.name}.kd
    .vgpr_count: {self.vgpr_count}
    .agpr_count: {self.agpr_count}
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
"""


def assemble_hsaco(
    asm_src: str,
    out_hsaco: str,
    save_s: str,
    clang: str,
    lld: str,
    mcpu: str = "gfx90a",
) -> str:
    o_path = out_hsaco + ".o"
    with open(save_s, "w", encoding="utf-8", newline="\n") as f:
        f.write(asm_src)
    subprocess.check_call(
        [
            clang,
            "-x",
            "assembler",
            "-target",
            "amdgcn-amd-amdhsa",
            f"-mcpu={mcpu}",
            "-c",
            save_s,
            "-o",
            o_path,
        ]
    )
    subprocess.check_call([lld, "-shared", o_path, "-o", out_hsaco])
    try:
        os.remove(o_path)
    except OSError:
        pass
    return out_hsaco


# ============================================================================
# 2. Static AMDGCN Register, Alignment, Offset, and Label Verifier
# ============================================================================

_RE_LABEL_DEF = re.compile(r"^\s*(\.[A-Za-z0-9_]+):\s*$")
_RE_BRANCH_TGT = re.compile(r"\bs_(?:c)?branch(?:_[a-z0-9]+)?\s+(\.[A-Za-z0-9_]+)\b")
_RE_V_RANGE = re.compile(r"\bv\[(\d+):(\d+)\]")
_RE_V_SINGLE = re.compile(r"\bv(\d+)\b")
_RE_A_RANGE = re.compile(r"\ba\[(\d+):(\d+)\]")
_RE_A_SINGLE = re.compile(r"\ba(\d+)\b")
_RE_S_RANGE = re.compile(r"\bs\[(\d+):(\d+)\]")
_RE_S_SINGLE = re.compile(r"\bs(\d+)\b")
_RE_OFFSET = re.compile(r"\boffset:(-?\d+)\b")


def verify_asm_source(
    asm_src: str,
    stem: str,
    expected_kernarg_size: int,
    max_vgpr_limit: int,
    max_agpr_limit: int,
    max_sgpr_limit: int,
    require_cov6_kp: bool = True,
) -> tuple[int, int, int]:
    """Static verification of generated AMDGCN assembly.

    Returns (max_vgpr_used, max_agpr_used, max_sgpr_used).
    Raises AssertionError on ANY register overflow, alignment violation, missing label,
    invalid offset, or malformed COV6/IEEE-754 directive.
    """
    assert '.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"' in asm_src, f"{stem}: bad target"
    assert ":xnack-" not in asm_src, f"{stem}: forbidden :xnack- qualifier"
    if require_cov6_kp:
        assert ".amdhsa_code_object_version 6" in asm_src, f"{stem}: missing COV6 directive"
    assert ".amdhsa_float_denorm_mode_32 3" in asm_src, f"{stem}: missing denorm_mode_32 3"
    assert ".amdhsa_float_denorm_mode_16_64 3" in asm_src, f"{stem}: missing denorm_mode_16_64 3"
    assert f".globl {stem}\n" in asm_src, f"{stem}: missing .globl"
    assert f".amdhsa_kernel {stem}\n" in asm_src, f"{stem}: missing .amdhsa_kernel"
    assert f".symbol: {stem}.kd\n" in asm_src, f"{stem}: missing .symbol"
    assert ".end_amdgpu_metadata" in asm_src, f"{stem}: missing metadata end"
    if require_cov6_kp:
        assert ".p2align 8" in asm_src and ".Lkp_entry:" in asm_src, f"{stem}: missing dual-entry .Lkp_entry"
    else:
        assert ".p2align 8" in asm_src, f"{stem}: missing .p2align 8"
    assert f".amdhsa_kernarg_size {expected_kernarg_size}\n" in asm_src, (
        f"{stem}: kernarg_size != {expected_kernarg_size}"
    )
    assert f".kernarg_segment_size: {expected_kernarg_size}\n" in asm_src, (
        f"{stem}: metadata kernarg_segment_size != {expected_kernarg_size}"
    )

    m_acc = re.search(r"\.amdhsa_accum_offset\s+(\d+)", asm_src)
    m_v = re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", asm_src)
    m_s = re.search(r"\.amdhsa_next_free_sgpr\s+(\d+)", asm_src)
    m_a = re.search(r"\.agpr_count:\s+(\d+)", asm_src)
    assert m_acc and m_v and m_s and m_a, f"{stem}: missing register metadata"
    decl_accum_off = int(m_acc.group(1))
    decl_vgpr_total = int(m_v.group(1))
    decl_sgpr = int(m_s.group(1))
    decl_agpr = int(m_a.group(1))

    assert decl_accum_off <= max_vgpr_limit, (
        f"{stem}: accum_offset={decl_accum_off} exceeds limit {max_vgpr_limit}"
    )
    assert decl_agpr <= max_agpr_limit, f"{stem}: agpr_count={decl_agpr} exceeds {max_agpr_limit}"
    assert decl_sgpr <= max_sgpr_limit, f"{stem}: sgpr_count={decl_sgpr} exceeds {max_sgpr_limit}"
    assert decl_vgpr_total == decl_accum_off + ((decl_agpr + 3) // 4) * 4, (
        f"{stem}: vgpr_total={decl_vgpr_total} mismatch"
    )

    # Extract function body between `{stem}:` and `.Lfunc_end_{stem}:`
    start_marker = f"{stem}:\n"
    end_marker = f".Lfunc_end_{stem}:"
    si = asm_src.index(start_marker) + len(start_marker)
    ei = asm_src.index(end_marker)
    body_lines = asm_src[si:ei].splitlines()

    defined_labels: set[str] = set()
    branch_targets: list[str] = []
    max_v = -1
    max_a = -1
    max_s = -1

    for raw in body_lines:
        code = raw.split(";", 1)[0].strip()
        if not code:
            continue
        ml = _RE_LABEL_DEF.match(code)
        if ml:
            defined_labels.add(ml.group(1))
            continue
        if code.startswith("."):
            continue

        # Branch targets
        mb = _RE_BRANCH_TGT.search(code)
        if mb:
            branch_targets.append(mb.group(1))

        # VGPR bounds
        for lo_s, hi_s in _RE_V_RANGE.findall(code):
            lo, hi = int(lo_s), int(hi_s)
            assert lo <= hi, f"{stem}: bad range v[{lo}:{hi}] in `{code}`"
            max_v = max(max_v, hi)
        for v_s in _RE_V_SINGLE.findall(code):
            max_v = max(max_v, int(v_s))

        # AGPR bounds
        for lo_s, hi_s in _RE_A_RANGE.findall(code):
            lo, hi = int(lo_s), int(hi_s)
            assert lo <= hi, f"{stem}: bad range a[{lo}:{hi}] in `{code}`"
            max_a = max(max_a, hi)
        for a_s in _RE_A_SINGLE.findall(code):
            max_a = max(max_a, int(a_s))

        # SGPR bounds & hardware alignment (pairs 2-aligned, quads 4-aligned on gfx90a!)
        for lo_s, hi_s in _RE_S_RANGE.findall(code):
            lo, hi = int(lo_s), int(hi_s)
            width = hi - lo + 1
            assert lo <= hi, f"{stem}: bad range s[{lo}:{hi}] in `{code}`"
            if width == 2:
                assert lo % 2 == 0, f"{stem}: unaligned SGPR pair s[{lo}:{hi}] in `{code}`"
            elif width == 4:
                assert lo % 4 == 0, f"{stem}: unaligned SGPR quad s[{lo}:{hi}] in `{code}`"
            max_s = max(max_s, hi)
        for s_s in _RE_S_SINGLE.findall(code):
            max_s = max(max_s, int(s_s))

        # Offset range checks
        if code.startswith(("global_load_", "global_store_", "global_atomic_")):
            mo = _RE_OFFSET.search(code)
            if mo:
                off = int(mo.group(1))
                assert -4096 <= off <= 4095, f"{stem}: global offset {off} out of range in `{code}`"
        elif code.startswith(("ds_read_", "ds_write_")):
            mo = _RE_OFFSET.search(code)
            if mo:
                off = int(mo.group(1))
                assert 0 <= off <= 65535, f"{stem}: ds offset {off} out of range in `{code}`"

        # VOP2/VOPC _e32 src1 MUST be VGPR
        if code.startswith("v_cndmask_b32_e32 "):
            parts = [p.strip() for p in code[len("v_cndmask_b32_e32 "):].split(",")]
            assert len(parts) == 4 and parts[2].startswith("v") and parts[3] == "vcc", (
                f"{stem}: invalid v_cndmask_b32_e32 `{code}`"
            )
        elif code.startswith("v_cmp_") and "_e32 " in code:
            ops = code.split(None, 1)[1]
            parts = [p.strip() for p in ops.split(",")]
            assert len(parts) == 3 and parts[0] == "vcc" and parts[2].startswith("v"), (
                f"{stem}: invalid VOPC _e32 `{code}`"
            )

    for tgt in branch_targets:
        assert tgt in defined_labels, f"{stem}: undefined branch target `{tgt}`"

    assert max_v < decl_accum_off, (
        f"{stem}: max VGPR v{max_v} >= accum_offset {decl_accum_off}"
    )
    assert max_v < max_vgpr_limit, (
        f"{stem}: max VGPR v{max_v} >= max_vgpr_limit {max_vgpr_limit}"
    )
    assert max_a < decl_agpr, f"{stem}: max AGPR a{max_a} >= agpr_count {decl_agpr}"
    assert max_s < decl_sgpr, f"{stem}: max SGPR s{max_s} >= sgpr_count {decl_sgpr}"
    return max_v, max_a, max_s


# ============================================================================
# 3. Shared FP8 E4M3FN -> BF16x4 Hardware Packed Decoder (254/254 Bit-Exact!)
# ============================================================================

def _emit_decode4_fp8_pkmul(
    E, w_reg: str, dst_lo: int, tmp_f: int, tmp_t: int, c_regs: dict[str, str]
) -> None:
    """Decode uint32 `w_reg` (4 FP8 E4M3FN bytes) -> Bf16x4 in v[dst_lo:dst_lo+1] (254/254 bit-exact).
    Uses 4 aligned FP32 temp VGPRs at tmp_f..tmp_f+3 (even tmp_f!) + 2 temp VGPRs at tmp_t..tmp_t+1.
    """
    f0, f1, f2, f3 = [f"v{tmp_f + i}" for i in range(4)]
    t0, t1 = f"v{tmp_t}", f"v{tmp_t + 1}"
    s_sgn = c_regs["sgn"]      # 0x80000000
    s_mag = c_regs["mag"]      # 0x07F00000
    s_2p = c_regs["2p120"]     # s[48:49] = (0x7B800000, 0x7B800000)
    s_pbf = c_regs["pbf"]      # 0x07060302

    # b0 -> f0 = ((w << 24) & 0x80000000) | ((w << 20) & 0x07F00000)
    E(f"v_lshlrev_b32_e32 {t0}, 24, {w_reg}")
    E(f"v_and_b32_e32 {t1}, {s_sgn}, {t0}")
    E(f"v_lshlrev_b32_e32 {t0}, 20, {w_reg}")
    E(f"v_and_or_b32 {f0}, {t0}, {s_mag}, {t1}")

    # b1 -> f1 = ((w << 16) & 0x80000000) | ((w << 12) & 0x07F00000)
    E(f"v_lshlrev_b32_e32 {t0}, 16, {w_reg}")
    E(f"v_and_b32_e32 {t1}, {s_sgn}, {t0}")
    E(f"v_lshlrev_b32_e32 {t0}, 12, {w_reg}")
    E(f"v_and_or_b32 {f1}, {t0}, {s_mag}, {t1}")

    # b2 -> f2 = ((w << 8) & 0x80000000) | ((w << 4) & 0x07F00000)
    E(f"v_lshlrev_b32_e32 {t0}, 8, {w_reg}")
    E(f"v_and_b32_e32 {t1}, {s_sgn}, {t0}")
    E(f"v_lshlrev_b32_e32 {t0}, 4, {w_reg}")
    E(f"v_and_or_b32 {f2}, {t0}, {s_mag}, {t1}")

    # b3 -> f3 = (w & 0x80000000) | ((w >> 4) & 0x07F00000)
    E(f"v_and_b32_e32 {t1}, {s_sgn}, {w_reg}")
    E(f"v_lshrrev_b32_e32 {t0}, 4, {w_reg}")
    E(f"v_and_or_b32 {f3}, {t0}, {s_mag}, {t1}")

    # Hardware packed FP32 denorm normalize: v_pk_mul_f32(* 2^120) + pack upper 16 bits via v_perm_b32!
    E(f"v_pk_mul_f32 v[{tmp_f}:{tmp_f+1}], v[{tmp_f}:{tmp_f+1}], {s_2p}")
    E(f"v_pk_mul_f32 v[{tmp_f+2}:{tmp_f+3}], v[{tmp_f+2}:{tmp_f+3}], {s_2p}")
    E(f"v_perm_b32 v{dst_lo},   {f1}, {f0}, {s_pbf}")
    E(f"v_perm_b32 v{dst_lo+1}, {f3}, {f2}, {s_pbf}")


# ============================================================================
# 4. Family 1 & Family 3: SADDR Low-VGPR (<= 56 VGPR, 4 waves/SIMD) MXFP8 NT=2
#    Supports BOTH:
#      - Fused `wq_b + Q-RoPE` (`fuse_qrope=True`, 56 B DecodeMxfp8QropeArgs,
#        10 preloaded dwords, bit-exact BF16 intermediate + GPT-J interleaved RoPE)
#      - Low-VGPR `m16_lv_kp` (`fuse_qrope=False`, 40 B DecodeMxfp8Args,
#        9 preloaded dwords, <= 56 VGPR + 8 AGPR = 64 regs -> full 4 waves/SIMD!)
# ============================================================================

def emit_mxfp8_dec_nt2_mono_asm(
    name: str,
    N: int,
    K: int,
    waves: int = 4,
    grid_sp: int = 1,
    m_max: int = 16,
    use_slc: bool = True,
    fuse_qrope: bool = False,
) -> str:
    """SADDR Low-VGPR Level-3 ASM Decode MXFP8 Dense NT=2 (COV6 `_kp` preloaded).

    Register Budget (<= 56 VGPR + 8 AGPR = 64 regs -> FULL 4 waves/SIMD for BOTH m8 & m16!):
      - SADDR scalar 64-bit bases replace 64-bit vector pointers (`w`, `s`, `x0`, `x1`),
        eliminating 5 VGPRs (`v38, v39, v41, v58, v59`) AND shifting K-step pointer adds
        from VALU to parallel SALU while retaining FULL double-buffered `x1`!
      - VGPR Map (`v0..v55`):
          v[0:3]   = w_even            | v[4:7]   = w_odd
          v[8:9]   = x0_even           | v[10:11] = x0_odd
          v[12:15] = MFMA A            | v[16:19] = bperm x1 / FP8 decode f0..f3 / acc read
          v[20:23] = acc_nt0           | v[24:27] = acc_nt1
          v[28:29] = FP8 decode t0, t1 | v30, v31 = sb_even, sb_odd
          v[32:35] = lane, wave, lcol, lgrp
          v36      = w_voff (lane*16)  | v37      = s_voff (lcol*2)
          v[38:39] = x1_even (m16)     | v40      = x_voff (r_ld*K*2 + k_ld*8)
          v[42:43] = dec B0            | v[44:45] = dec B1
          v46, v47 = E8M0 zero/NaN     | v[48:49] = scale broadcast for v_pk_fma_f32
          v50, v51 = bperm_addr_0/1    | v52, v53 = decoded FP32 scale nt0/nt1
          v[54:55] = x1_odd (m16)
      - SGPR Map (`s0..s71`, `num_sgpr = 80`):
          s[0:3]   = private_seg       | s[4:5]   = kernarg_ptr
          s[8:9]   = x                 | s[10:11] = w_p
          s[12:13] = s_p               | s[14:15] = out_ptr
          s18      = M                 | s19      = cs_stride (qrope only)
          s[20:21] = positions (qrope) | s[22:23] = cos_sin (qrope)
          s[24:25] = saved kernarg_ptr (qrope)
          s32, s33 = ng32 (wg_x), gsp (wg_y or 0)
          s34      = wave
          s[40:41] = x0_base (K-loop) / out_base (epilogue)
          s[42:43] = w_base (K-loop)
          s44..s46, s[48:49] = FP8 constants (s47 = 0xFFFF0000, s48 = 0x7fff in epilogue)
          s[50:51] = s_base (K-loop)
          s[56:57] = (lcol < M)        | s58      = K-loop counter
          s[60:61] = (r_ld < M)        | s[62:63] = saved exec
          s[64:65] = (r_ld+8 < M) (m16)| s[66:67] = (lcol < 8) (m16)
          s[68:69] = temp exec mask    | s[70:71] = x1_base (m16 K-loop)
    """
    assert N % 32 == 0 and K % 32 == 0
    assert waves in (1, 2, 3, 4, 5, 8, 10, 16)
    assert grid_sp in (1, 2, 4, 5, 8, 10, 16)
    assert m_max in (8, 16)
    if fuse_qrope:
        assert N == 4096 and K == 1280 and grid_sp == 1, (
            f"Fused wq_b+Q-RoPE expects N=4096, K=1280, grid_sp=1; got N={N}, K={K}, grid_sp={grid_sp}"
        )

    kb_total = K // 32
    total_w = waves * grid_sp
    assert kb_total % total_w == 0, f"kb_total={kb_total} not div by {total_w}"
    iters = kb_total // total_w
    slc_mod = " slc" if use_slc else ""

    LDS_RED = 0
    wave_lds_bytes = 512 if m_max == 8 else 1024
    row_lds_bytes = 128 if m_max == 8 else 256
    LDS_SIZE = (waves * wave_lds_bytes) if waves > 1 else 0

    num_vgpr = 56  # <= 56 VGPRs + 8 AGPRs = 64 total vector regs -> FULL 4 waves/SIMD!
    num_agpr = 8
    num_sgpr = 80

    if fuse_qrope:
        args = [
            ("x",         8, "global_buffer"),  # 0x00 (dwords 0..1)  -> preloaded s[6:7]
            ("w_p",       8, "global_buffer"),  # 0x08 (dwords 2..3)  -> preloaded s[8:9]
            ("s_p",       8, "global_buffer"),  # 0x10 (dwords 4..5)  -> preloaded s[10:11]
            ("out_ptr",   8, "global_buffer"),  # 0x18 (dwords 6..7)  -> preloaded s[12:13]
            ("M",         4, "by_value"),       # 0x20 (dword 8)      -> preloaded s14
            ("cs_stride", 4, "by_value"),       # 0x24 (dword 9)      -> preloaded s15
            ("positions", 8, "global_buffer"),  # 0x28 (dwords 10..11)-> loaded on RoPE CTAs
            ("cos_sin",   8, "global_buffer"),  # 0x30 (dwords 12..13)-> loaded on RoPE CTAs
        ]
        kp_dwords = 10
    else:
        args = [
            ("x",       8, "global_buffer"),    # 0x00 (dwords 0..1)  -> preloaded s[6:7]
            ("w_p",     8, "global_buffer"),    # 0x08 (dwords 2..3)  -> preloaded s[8:9]
            ("s_p",     8, "global_buffer"),    # 0x10 (dwords 4..5)  -> preloaded s[10:11]
            ("out_ptr", 8, "global_buffer"),    # 0x18 (dwords 6..7)  -> preloaded s[12:13]
            ("M",       4, "by_value"),         # 0x20 (dword 8)      -> preloaded s14
        ]
        kp_dwords = 9

    ab = AsmBuilder(
        name,
        num_vgpr,
        num_agpr,
        num_sgpr,
        LDS_SIZE,
        waves * 64,
        args,
        wg_id_x=1,
        wg_id_y=(1 if grid_sp > 1 else 0),
        kernarg_preload_dwords=kp_dwords,
    )
    E = ab.emit

    # --- AMDHSA COV6 Dual-Entry (+0x000 s_load fallback + `.p2align 8` +0x100 preloaded body) ---
    if fuse_qrope:
        # Preloaded: s[4:5]=kernarg_ptr, s[6:7]=x, s[8:9]=w_p, s[10:11]=s_p, s[12:13]=out_ptr,
        #            s14=M, s15=cs_stride, s16=wg_x (user_sgpr_count=16, wg_x_sgpr=16, wg_y_sgpr=-1)
        assert ab.user_sgpr_count == 16 and ab.wg_x_sgpr == 16 and ab.wg_y_sgpr == -1
        E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
        E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
        E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
        E("s_waitcnt lgkmcnt(0)")
        E("s_branch .Lkp_entry")
        E(".p2align 8")
        ab.label(".Lkp_entry")
        E("s_mov_b64 s[24:25], s[4:5]")    # save kernarg_ptr for RoPE CTAs
        E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")
        E("s_mov_b32 s33, 0")
        E("s_mov_b32 s19, s15")            # save cs_stride
        E("s_mov_b32 s18, s14")            # M
        E("s_mov_b64 s[14:15], s[12:13]")  # out_ptr
        E("s_mov_b64 s[12:13], s[10:11]")  # s_p
        E("s_mov_b64 s[10:11], s[8:9]")    # w_p
        E("s_mov_b64 s[8:9],   s[6:7]")    # x
    else:
        # Preloaded: s[4:5]=kernarg_ptr, s[6:7]=x, s[8:9]=w_p, s[10:11]=s_p, s[12:13]=out_ptr,
        #            s14=M, s15=wg_x, s16=wg_y (if grid_sp > 1)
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
        E("s_mov_b32 s18, s14")            # M
        E("s_mov_b64 s[14:15], s[12:13]")  # out_ptr
        E("s_mov_b64 s[12:13], s[10:11]")  # s_p
        E("s_mov_b64 s[10:11], s[8:9]")    # w_p
        E("s_mov_b64 s[8:9],   s[6:7]")    # x

    # Guard M == 0 early exit
    E("s_cmp_eq_u32 s18, 0")
    E("s_cbranch_scc1 .Lexit")

    # Lane / wave / lcol / lgrp coordinates
    E("v_and_b32_e32 v32, 63, v0")          # lane (0..63)
    E("v_lshrrev_b32_e32 v33, 6, v0")       # wave (0..waves-1)
    E("v_readfirstlane_b32 s34, v33")       # s34 = wave
    E("v_and_b32_e32 v34, 15, v32")         # lcol (0..15)
    E("v_lshrrev_b32_e32 v35, 4, v32")      # lgrp (0..3)

    E(f"s_mul_i32 s35, s33, {waves}")
    E("s_add_u32 s35, s35, s34")
    E(f"s_mul_i32 s36, s35, {iters}")       # kb_start

    # SADDR w_base: s[42:43] = w_p + (ng32 * kb_total + kb_start) * 1024; v36 = lane * 16
    E(f"s_mul_i32 s37, s32, {kb_total}")
    E("s_add_u32 s37, s37, s36")
    E("s_lshl_b32 s38, s37, 10")
    E("s_add_u32 s42, s10, s38")
    E("s_addc_u32 s43, s11, 0")
    E("v_lshlrev_b32_e32 v36, 4, v32")      # w_voff (0..1008)

    # SADDR s_base: s[50:51] = s_p + (ng32 * kb_total + kb_start) * 32; v37 = lcol * 2
    E("s_lshl_b32 s38, s37, 5")
    E("s_add_u32 s50, s12, s38")
    E("s_addc_u32 s51, s13, 0")
    E("v_lshlrev_b32_e32 v37, 1, v34")      # s_voff (0..30)

    # COALESCED SADDR x0_base (rows 0..7): s[40:41] = x + kb_start * 64; v40 = r_ld*K*2 + k_ld*8
    E("s_lshl_b32 s38, s36, 6")
    E("s_add_u32 s40, s8, s38")
    E("s_addc_u32 s41, s9, 0")
    E("v_lshrrev_b32_e32 v1, 3, v32")       # r_ld (0..7)
    E("v_and_b32_e32 v2, 7, v32")           # k_ld (0..7)
    E(f"v_mov_b32_e32 v3, {K * 2}")
    E("v_mad_u32_u24 v40, v1, v3, 0")
    E("v_lshl_add_u32 v40, v2, 3, v40")     # x_voff shared by x0 and x1!

    E("v_cmp_gt_u32_e64 s[60:61], s18, v1")
    E("v_cmp_gt_u32_e64 s[56:57], s18, v34")

    if m_max == 16:
        E("v_add_u32_e32 v5, 8, v1")
        E("v_cmp_gt_u32_e64 s[64:65], s18, v5")
        E("v_cmp_gt_u32_e64 s[66:67], 8, v34")
        # SADDR x1_base (rows 8..15): s[70:71] = s[40:41] + 8*K*2
        # If M <= 8, redirect x1_base -> x0_base and x1 mask -> x0 mask so x1 load is always
        # in-bounds and non-zero EXEC (preserving exact vmcnt(4)); x1 values are masked off anyway!
        E(f"s_add_u32 s70, s40, {8 * K * 2}")
        E("s_addc_u32 s71, s41, 0")
        E("s_cmp_gt_u32 s18, 8")
        E("s_cselect_b64 s[70:71], s[70:71], s[40:41]")
        E("s_cselect_b64 s[64:65], s[64:65], s[60:61]")

    # bpermute source lane addresses
    E("v_and_b32_e32 v1, 7, v34")
    E("v_lshl_add_u32 v50, v1, 3, v35")
    E("v_add_u32_e32 v51, 4, v50")
    E("v_lshlrev_b32_e32 v50, 2, v50")
    E("v_lshlrev_b32_e32 v51, 2, v51")

    c_regs = {"sgn": "s44", "mag": "s45", "pbf": "s46", "2p120": "s[48:49]"}
    E("s_mov_b32 s44, 0x80000000")
    E("s_mov_b32 s45, 0x07F00000")
    E("s_mov_b32 s46, 0x07060302")
    E("s_mov_b32 s48, 0x7B800000")
    E("s_mov_b32 s49, 0x7B800000")
    E("v_mov_b32_e32 v46, 0x00400000")
    E("v_mov_b32_e32 v47, 0x7FC00000")

    z_regs = [8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 26, 27, 52, 53]
    if m_max == 16:
        z_regs += [38, 39, 54, 55]  # x1_even (v[38:39]) and x1_odd (v[54:55])
    for r in z_regs:
        E(f"v_mov_b32_e32 v{r}, 0")

    # Prologue K-block 0 prefetch via SADDR
    E(f"global_load_dwordx4 v[0:3], v36, s[42:43]{slc_mod}")
    E(f"global_load_ushort v30, v37, s[50:51]{slc_mod}")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("global_load_dwordx2 v[8:9], v40, s[40:41] offset:0")
    E("s_mov_b64 exec, s[62:63]")
    if m_max == 16:
        E("s_and_saveexec_b64 s[62:63], s[64:65]")
        E("global_load_dwordx2 v[38:39], v40, s[70:71] offset:0")
        E("s_mov_b64 exec, s[62:63]")

    loads_per_kb = 3 if m_max == 8 else 4

    def emit_e8m0(sb_src_v: str, shift_bits: int, dst_v: str) -> None:
        if shift_bits == 0:
            E(f"v_and_b32_e32 v28, 255, {sb_src_v}")
        else:
            E(f"v_lshrrev_b32_e32 v28, {shift_bits}, {sb_src_v}")
        E(f"v_lshlrev_b32_e32 {dst_v}, 23, v28")
        E("v_cmp_eq_u32_e32 vcc, 0, v28")
        E(f"v_cndmask_b32_e32 {dst_v}, {dst_v}, v46, vcc")
        E("v_cmp_eq_u32_e32 vcc, 255, v28")
        E(f"v_cndmask_b32_e32 {dst_v}, {dst_v}, v47, vcc")

    def emit_kb_step(
        w_r: int,
        sb_r: int,
        x0_r: int,
        x1_r: int,
        w_n: int,
        sb_n: int,
        x0_n: int,
        x1_n: int,
        w_off_n: int,
        s_off_n: int,
        x_off_n: int,
        do_pref: bool,
        do_accum_prev: bool,
    ) -> None:
        if do_pref:
            E(f"global_load_dwordx4 v[{w_n}:{w_n+3}], v36, s[42:43] offset:{w_off_n}{slc_mod}")
            E(f"global_load_ushort v{sb_n}, v37, s[50:51] offset:{s_off_n}{slc_mod}")
            E("s_and_saveexec_b64 s[62:63], s[60:61]")
            E(f"global_load_dwordx2 v[{x0_n}:{x0_n+1}], v40, s[40:41] offset:{x_off_n}")
            E("s_mov_b64 exec, s[62:63]")
            if m_max == 16:
                E("s_and_saveexec_b64 s[62:63], s[64:65]")
                E(f"global_load_dwordx2 v[{x1_n}:{x1_n+1}], v40, s[70:71] offset:{x_off_n}")
                E("s_mov_b64 exec, s[62:63]")
            E(f"s_waitcnt vmcnt({loads_per_kb})")
        else:
            E("s_waitcnt vmcnt(0)")

        if m_max == 8:
            E(f"ds_bpermute_b32 v12, v50, v{x0_r}")
            E(f"ds_bpermute_b32 v13, v50, v{x0_r+1}")
            E(f"ds_bpermute_b32 v14, v51, v{x0_r}")
            E(f"ds_bpermute_b32 v15, v51, v{x0_r+1}")
        else:
            E(f"ds_bpermute_b32 v12, v50, v{x0_r}")
            E(f"ds_bpermute_b32 v13, v50, v{x0_r+1}")
            E(f"ds_bpermute_b32 v14, v51, v{x0_r}")
            E(f"ds_bpermute_b32 v15, v51, v{x0_r+1}")
            E(f"ds_bpermute_b32 v16, v50, v{x1_r}")
            E(f"ds_bpermute_b32 v17, v50, v{x1_r+1}")
            E(f"ds_bpermute_b32 v18, v51, v{x1_r}")
            E(f"ds_bpermute_b32 v19, v51, v{x1_r+1}")
            E("s_waitcnt lgkmcnt(0)")
            E("s_andn2_b64 s[68:69], s[56:57], s[66:67]")
            E("s_and_saveexec_b64 s[62:63], s[68:69]")
            E("v_mov_b32_e32 v12, v16")
            E("v_mov_b32_e32 v13, v17")
            E("v_mov_b32_e32 v14, v18")
            E("v_mov_b32_e32 v15, v19")
            E("s_mov_b64 exec, s[62:63]")
            E("s_andn2_b64 s[68:69], exec, s[56:57]")
            E("s_and_saveexec_b64 s[62:63], s[68:69]")
            E("v_mov_b32_e32 v12, 0")
            E("v_mov_b32_e32 v13, 0")
            E("v_mov_b32_e32 v14, 0")
            E("v_mov_b32_e32 v15, 0")
            E("s_mov_b64 exec, s[62:63]")

        _emit_decode4_fp8_pkmul(E, f"v{w_r + 0}", 42, 16, 28, c_regs)
        if do_accum_prev:
            E("v_mov_b32_e32 v48, v52")
            E("v_mov_b32_e32 v49, v52")
            for i in range(4):
                E(f"v_accvgpr_read_b32 v{16+i}, a{i}")
            E("v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]")
            E("v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]")
        else:
            E("s_nop 1")
        if m_max == 8:
            E("s_waitcnt lgkmcnt(0)")
            E("s_andn2_b64 s[68:69], exec, s[56:57]")
            E("s_and_saveexec_b64 s[62:63], s[68:69]")
            E("v_mov_b32_e32 v12, 0")
            E("v_mov_b32_e32 v13, 0")
            E("v_mov_b32_e32 v14, 0")
            E("v_mov_b32_e32 v15, 0")
            E("s_mov_b64 exec, s[62:63]")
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
        emit_e8m0(f"v{sb_r}", 0, "v52")
        E("v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[42:43], a[0:3]")

        _emit_decode4_fp8_pkmul(E, f"v{w_r + 3}", 44, 16, 28, c_regs)
        emit_e8m0(f"v{sb_r}", 8, "v53")
        E("v_mfma_f32_16x16x16bf16_1k a[4:7], v[14:15], v[44:45], a[4:7]")

    if iters <= 10:
        for k_i in range(iters):
            even = (k_i % 2 == 0)
            w_r, sb_r, x0_r, x1_r = (0, 30, 8, 38) if even else (4, 31, 10, 54)
            w_n, sb_n, x0_n, x1_n = (4, 31, 10, 54) if even else (0, 30, 8, 38)
            has_next = (k_i + 1 < iters)
            if has_next and k_i in (3, 7):
                # Advance SADDR scalar bases by 4 K-blocks (SALU -> 0 VALU cycles!)
                E("s_add_u32 s42, s42, 4096")
                E("s_addc_u32 s43, s43, 0")
                E("s_add_u32 s50, s50, 128")
                E("s_addc_u32 s51, s51, 0")
                E("s_add_u32 s40, s40, 256")
                E("s_addc_u32 s41, s41, 0")
                if m_max == 16:
                    E("s_add_u32 s70, s70, 256")
                    E("s_addc_u32 s71, s71, 0")
            base_k = 0 if k_i < 3 else (4 if k_i < 7 else 8)
            dk = (k_i + 1) - base_k
            emit_kb_step(
                w_r, sb_r, x0_r, x1_r,
                w_n, sb_n, x0_n, x1_n,
                dk * 1024, dk * 32, dk * 64,
                has_next, k_i > 0,
            )
    else:
        assert iters % 2 == 0
        E(f"s_mov_b32 s58, {iters // 2}")
        for ai in range(8):
            E(f"v_accvgpr_write_b32 a{ai}, v20")
        ab.label(".Lk_loop")
        emit_kb_step(0, 30, 8, 38, 4, 31, 10, 54, 1024, 32, 64, True, True)
        E("s_add_u32 s42, s42, 2048")
        E("s_addc_u32 s43, s43, 0")
        E("s_add_u32 s50, s50, 64")
        E("s_addc_u32 s51, s51, 0")
        E("s_add_u32 s40, s40, 128")
        E("s_addc_u32 s41, s41, 0")
        if m_max == 16:
            E("s_add_u32 s70, s70, 128")
            E("s_addc_u32 s71, s71, 0")
        E("s_sub_u32 s58, s58, 1")
        E("s_cmp_eq_u32 s58, 0")
        E("s_cbranch_scc1 .Lk_last")
        emit_kb_step(4, 31, 10, 54, 0, 30, 8, 38, 0, 0, 0, True, True)
        E("s_branch .Lk_loop")
        ab.label(".Lk_last")
        emit_kb_step(4, 31, 10, 54, 0, 30, 8, 38, 0, 0, 0, False, True)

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

    E("s_mov_b32 s48, 0x7fff")
    E("v_lshlrev_b32_e32 v2, 2, v35")       # lgrp * 4
    if waves > 1:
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
                E(f"ds_write_b32 v10, v{r_base+i} offset:{LDS_RED + i * row_lds_bytes}")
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
                        E(
                            f"ds_read_b32 v{12 + wi}, v11 "
                            f"offset:{LDS_RED + w * wave_lds_bytes + i * row_lds_bytes}"
                        )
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
                # Only 16 of 128 CTAs ((ng32 & 15) >= 14 -> head dims 448..511) execute Q-RoPE!
                E("s_and_b32 s39, s32, 15")
                E("s_cmp_ge_u32 s39, 14")
                E(f"s_cbranch_scc0 .Lno_rope_{nt}")

                # --- RoPE Path (100% bit-exact match to unfused wq_b + mega_qrope_and_swa_insert_v19) ---
                if nt == 0:
                    # Load positions (s[20:21]) and cos_sin (s[22:23]) once from saved kernarg_ptr s[24:25]
                    E("s_load_dwordx4 s[20:23], s[24:25], 0x28")
                    E("s_waitcnt lgkmcnt(0)")
                # pair = ((ng32 & 1) * 16) + (nt * 8) + (lcol >> 1)  in [0..31]
                E("s_and_b32 s39, s32, 1")
                E("s_lshl_b32 s39, s39, 4")
                if nt == 1:
                    E("s_add_u32 s39, s39, 8")
                E("v_lshrrev_b32_e32 v19, 1, v34")
                E("v_add_u32_e32 v19, s39, v19")     # v19 = pair (live across i=0..3)
                E("v_and_b32_e32 v18, 1, v34")       # v18 = lcol & 1 (live across i=0..3)
                E("s_mov_b32 s47, 0xFFFF0000")       # BF16 truncation mask for bit-exact x_bf32

                for i in range(4):
                    E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
                    E("v_cmp_gt_u32_e32 vcc, s18, v4")
                    E("s_and_saveexec_b64 s[62:63], vcc")
                    E(f"s_cbranch_execz .Lrope_skip_{nt}_{i}")
                    # 1. Load 64-bit pos = positions[row]
                    E("v_lshlrev_b32_e32 v6, 3, v4")
                    E("global_load_dwordx2 v[8:9], v6, s[20:21]")
                    # 2. Exact bit-for-bit BF16 RNE round of wq_b FP32 output -> x_bf32 in v5
                    E(f"v_bfe_u32 v5, v{r_base+i}, 16, 1")
                    E("v_add_u32_e32 v5, s48, v5")
                    E(f"v_add_u32_e32 v5, v{r_base+i}, v5")
                    E("v_and_b32_e32 v5, s47, v5")
                    # 3. Wait for pos, clamp (pos < 0) -> 0, load c and s from cos_sin
                    E("s_waitcnt vmcnt(0)")
                    E("v_cmp_le_i32_e32 vcc, 0, v9")
                    E("v_cndmask_b32_e32 v8, 0, v8, vcc")
                    E("v_mul_lo_u32 v6, v8, s19")
                    E("v_add_u32_e32 v6, v6, v19")
                    E("v_lshlrev_b32_e32 v6, 2, v6")
                    E("global_load_dword v12, v6, s[22:23] offset:0")
                    E("global_load_dword v13, v6, s[22:23] offset:128")
                    # 4. Partner exchange (lane ^ 1) via 1-cycle DPP quad_perm:[1,0,3,2]
                    #    All 16 lanes of each active lgrp share identical EXEC bit!
                    E("s_nop 1")
                    E("v_mov_b32_dpp v7, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf")
                    # 5. Wait for c (v12) and s (v13), compute GPT-J interleaved RoPE
                    E("s_waitcnt vmcnt(0)")
                    E("v_mul_f32_e32 v14, v5, v12")      # x * c
                    E("v_mul_f32_e32 v15, v7, v13")      # partner * s
                    E("v_sub_f32_e32 v16, v14, v15")     # y_even = x*c - partner*s
                    E("v_add_f32_e32 v17, v14, v15")     # y_odd  = x*c + partner*s
                    E("v_cmp_eq_u32_e32 vcc, 1, v18")    # (lcol & 1) == 1
                    E("v_cndmask_b32_e32 v14, v16, v17, vcc")
                    # 6. Round y to BF16 RNE and store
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


# ============================================================================
# 4b. Family 6: SADDR Single-Launch Native MXFP8 NT=1 (16 N-rows/CTA, 4 AGPR)
#     Exact `DecodeMxfp8Args` (40 B, COV6 preload all 10 dwords!)
#     Exact `prepack_mxfp8_nt1` layout:
#       - w_p: [N/16, K/32, 64] uint2 (512 B per (ng16, kb) block, dwordx2 slc)
#       - s_p: [N/16, K/32, 16] uint8 (16 B per (ng16, kb) block, ubyte slc)
# ============================================================================

def emit_mxfp8_dec_nt1_mono_asm(
    name: str,
    N: int,
    K: int,
    waves: int = 8,
    grid_sp: int = 1,
    m_max: int = 8,
    use_slc: bool = True,
) -> str:
    """SADDR Level-3 ASM Decode MXFP8 Dense NT=1 (COV6 `_kp` preloaded all 10 dwords).

    Grid:  (N // 16, grid_sp, 1)  [for wo_a 1024x4096: (64, 1, 1) -> 64 active CUs, 0 split-K!]
    Block: (waves * 64, 1, 1)     [for wo_a 1024x4096: (512, 1, 1)]
    Register Budget: <= 56 VGPR + 4 AGPR = 60 <= 64 regs -> FULL 8 waves/SIMD!
    """
    assert N % 16 == 0 and K % 32 == 0
    assert waves in (1, 2, 3, 4, 5, 8, 10, 16)
    assert grid_sp in (1, 2, 4, 5, 8, 10, 16)
    assert m_max in (8, 16)

    kb_total = K // 32
    total_w = waves * grid_sp
    assert kb_total % total_w == 0, f"kb_total={kb_total} not div by {total_w}"
    iters = kb_total // total_w
    assert (N // 16) * kb_total * 512 < (1 << 32), "w_p byte offset exceeds 32-bit"
    slc_mod = " slc" if use_slc else ""

    LDS_RED = 0
    wave_lds_bytes = 512 if m_max == 8 else 1024
    row_lds_bytes = 128 if m_max == 8 else 256
    LDS_SIZE = (waves * wave_lds_bytes) if waves > 1 else 0

    num_vgpr = 56  # <= 56 VGPR + 4 AGPR = 60 <= 64 total vector regs -> FULL 8 waves/SIMD!
    num_agpr = 4
    num_sgpr = 80

    args = [
        ("x",       8, "global_buffer"),  # 0x00 (dwords 0..1) -> preloaded s[6:7]
        ("w_p",     8, "global_buffer"),  # 0x08 (dwords 2..3) -> preloaded s[8:9]
        ("s_p",     8, "global_buffer"),  # 0x10 (dwords 4..5) -> preloaded s[10:11]
        ("out_ptr", 8, "global_buffer"),  # 0x18 (dwords 6..7) -> preloaded s[12:13]
        ("M",       4, "by_value"),       # 0x20 (dword 8, _pad at 0x24 = dword 9 -> 40 B)
    ]
    ab = AsmBuilder(
        name,
        num_vgpr,
        num_agpr,
        num_sgpr,
        LDS_SIZE,
        waves * 64,
        args,
        wg_id_x=1,
        wg_id_y=(1 if grid_sp > 1 else 0),
        kernarg_preload_dwords=10,
    )
    E = ab.emit

    # AMDHSA COV6 Dual-Entry (+0x000 s_load fallback + `.p2align 8` +0x100 preloaded body)
    # Preloaded all 10 dwords (40 B): s[6:7]=x, s[8:9]=w_p, s[10:11]=s_p, s[12:13]=out_ptr,
    # s14=M, s15=_pad; s16=wg_x (ng16), s17=wg_y (if grid_sp > 1)
    assert ab.user_sgpr_count == 16 and ab.wg_x_sgpr == 16
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")
    E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")
    E(f"s_mov_b32 s33, s{ab.wg_y_sgpr}" if grid_sp > 1 else "s_mov_b32 s33, 0")
    E("s_mov_b32 s18, s14")            # M
    E("s_mov_b64 s[14:15], s[12:13]")  # out_ptr
    E("s_mov_b64 s[12:13], s[10:11]")  # s_p
    E("s_mov_b64 s[10:11], s[8:9]")    # w_p
    E("s_mov_b64 s[8:9],   s[6:7]")    # x

    # Guard M == 0 early exit
    E("s_cmp_eq_u32 s18, 0")
    E("s_cbranch_scc1 .Lexit")

    # Lane / wave / lcol / lgrp coordinates
    E("v_and_b32_e32 v32, 63, v0")          # lane (0..63)
    E("v_lshrrev_b32_e32 v33, 6, v0")       # wave (0..waves-1)
    E("v_readfirstlane_b32 s34, v33")       # s34 = wave
    E("v_and_b32_e32 v34, 15, v32")         # lcol (0..15)
    E("v_lshrrev_b32_e32 v35, 4, v32")      # lgrp (0..3)

    E(f"s_mul_i32 s35, s33, {waves}")
    E("s_add_u32 s35, s35, s34")
    E(f"s_mul_i32 s36, s35, {iters}")       # kb_start

    # SADDR w_base (NT=1): s[42:43] = w_p + (ng16 * kb_total + kb_start) * 512; v36 = lane * 8
    E(f"s_mul_i32 s37, s32, {kb_total}")
    E("s_add_u32 s37, s37, s36")
    E("s_lshl_b32 s38, s37, 9")
    E("s_add_u32 s42, s10, s38")
    E("s_addc_u32 s43, s11, 0")
    E("v_lshlrev_b32_e32 v36, 3, v32")      # w_voff = lane * 8 (0..504)

    # SADDR s_base (NT=1): s[50:51] = s_p + (ng16 * kb_total + kb_start) * 16; offset = lcol (v34)
    E("s_lshl_b32 s38, s37, 4")
    E("s_add_u32 s50, s12, s38")
    E("s_addc_u32 s51, s13, 0")

    # COALESCED SADDR x0_base (rows 0..7): s[40:41] = x + kb_start * 64; v40 = r_ld*K*2 + k_ld*8
    E("s_lshl_b32 s38, s36, 6")
    E("s_add_u32 s40, s8, s38")
    E("s_addc_u32 s41, s9, 0")
    E("v_lshrrev_b32_e32 v1, 3, v32")       # r_ld (0..7)
    E("v_and_b32_e32 v2, 7, v32")           # k_ld (0..7)
    E(f"v_mov_b32_e32 v3, {K * 2}")
    E("v_mad_u32_u24 v40, v1, v3, 0")
    E("v_lshl_add_u32 v40, v2, 3, v40")

    E("v_cmp_gt_u32_e64 s[60:61], s18, v1")
    E("v_cmp_gt_u32_e64 s[56:57], s18, v34")

    if m_max == 16:
        E("v_add_u32_e32 v5, 8, v1")
        E("v_cmp_gt_u32_e64 s[64:65], s18, v5")
        E("v_cmp_gt_u32_e64 s[66:67], 8, v34")
        E(f"s_add_u32 s70, s40, {8 * K * 2}")
        E("s_addc_u32 s71, s41, 0")
        E("s_cmp_gt_u32 s18, 8")
        E("s_cselect_b64 s[70:71], s[70:71], s[40:41]")
        E("s_cselect_b64 s[64:65], s[64:65], s[60:61]")

    # bpermute source lane addresses
    E("v_and_b32_e32 v1, 7, v34")
    E("v_lshl_add_u32 v50, v1, 3, v35")
    E("v_add_u32_e32 v51, 4, v50")
    E("v_lshlrev_b32_e32 v50, 2, v50")
    E("v_lshlrev_b32_e32 v51, 2, v51")

    c_regs = {"sgn": "s44", "mag": "s45", "pbf": "s46", "2p120": "s[48:49]"}
    E("s_mov_b32 s44, 0x80000000")
    E("s_mov_b32 s45, 0x07F00000")
    E("s_mov_b32 s46, 0x07060302")
    E("s_mov_b32 s48, 0x7B800000")
    E("s_mov_b32 s49, 0x7B800000")
    E("v_mov_b32_e32 v46, 0x00400000")
    E("v_mov_b32_e32 v47, 0x7FC00000")

    z_regs = [8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 52]
    if m_max == 16:
        z_regs += [38, 39, 54, 55]
    for r in z_regs:
        E(f"v_mov_b32_e32 v{r}, 0")

    # Prologue K-block 0 prefetch via SADDR (NT=1: dwordx2 w + ubyte s)
    E(f"global_load_dwordx2 v[0:1], v36, s[42:43]{slc_mod}")
    E(f"global_load_ubyte v30, v34, s[50:51]{slc_mod}")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("global_load_dwordx2 v[8:9], v40, s[40:41] offset:0")
    E("s_mov_b64 exec, s[62:63]")
    if m_max == 16:
        E("s_and_saveexec_b64 s[62:63], s[64:65]")
        E("global_load_dwordx2 v[38:39], v40, s[70:71] offset:0")
        E("s_mov_b64 exec, s[62:63]")

    loads_per_kb = 3 if m_max == 8 else 4

    def emit_e8m0_u8(sb_src_v: str, dst_v: str) -> None:
        # sb_src_v comes from global_load_ubyte (already zero-extended in [7:0])
        E(f"v_lshlrev_b32_e32 {dst_v}, 23, {sb_src_v}")
        E(f"v_cmp_eq_u32_e32 vcc, 0, {sb_src_v}")
        E(f"v_cndmask_b32_e32 {dst_v}, {dst_v}, v46, vcc")
        E(f"v_cmp_eq_u32_e32 vcc, 255, {sb_src_v}")
        E(f"v_cndmask_b32_e32 {dst_v}, {dst_v}, v47, vcc")

    def emit_kb_step(
        w_r: int,
        sb_r: int,
        x0_r: int,
        x1_r: int,
        w_n: int,
        sb_n: int,
        x0_n: int,
        x1_n: int,
        w_off_n: int,
        s_off_n: int,
        x_off_n: int,
        do_pref: bool,
        do_accum_prev: bool,
    ) -> None:
        if do_pref:
            E(f"global_load_dwordx2 v[{w_n}:{w_n+1}], v36, s[42:43] offset:{w_off_n}{slc_mod}")
            E(f"global_load_ubyte v{sb_n}, v34, s[50:51] offset:{s_off_n}{slc_mod}")
            E("s_and_saveexec_b64 s[62:63], s[60:61]")
            E(f"global_load_dwordx2 v[{x0_n}:{x0_n+1}], v40, s[40:41] offset:{x_off_n}")
            E("s_mov_b64 exec, s[62:63]")
            if m_max == 16:
                E("s_and_saveexec_b64 s[62:63], s[64:65]")
                E(f"global_load_dwordx2 v[{x1_n}:{x1_n+1}], v40, s[70:71] offset:{x_off_n}")
                E("s_mov_b64 exec, s[62:63]")
            E(f"s_waitcnt vmcnt({loads_per_kb})")
        else:
            E("s_waitcnt vmcnt(0)")

        if m_max == 8:
            E(f"ds_bpermute_b32 v12, v50, v{x0_r}")
            E(f"ds_bpermute_b32 v13, v50, v{x0_r+1}")
            E(f"ds_bpermute_b32 v14, v51, v{x0_r}")
            E(f"ds_bpermute_b32 v15, v51, v{x0_r+1}")
        else:
            E(f"ds_bpermute_b32 v12, v50, v{x0_r}")
            E(f"ds_bpermute_b32 v13, v50, v{x0_r+1}")
            E(f"ds_bpermute_b32 v14, v51, v{x0_r}")
            E(f"ds_bpermute_b32 v15, v51, v{x0_r+1}")
            E(f"ds_bpermute_b32 v16, v50, v{x1_r}")
            E(f"ds_bpermute_b32 v17, v50, v{x1_r+1}")
            E(f"ds_bpermute_b32 v18, v51, v{x1_r}")
            E(f"ds_bpermute_b32 v19, v51, v{x1_r+1}")
            E("s_waitcnt lgkmcnt(0)")
            E("s_andn2_b64 s[68:69], s[56:57], s[66:67]")
            E("s_and_saveexec_b64 s[62:63], s[68:69]")
            E("v_mov_b32_e32 v12, v16")
            E("v_mov_b32_e32 v13, v17")
            E("v_mov_b32_e32 v14, v18")
            E("v_mov_b32_e32 v15, v19")
            E("s_mov_b64 exec, s[62:63]")
            E("s_andn2_b64 s[68:69], exec, s[56:57]")
            E("s_and_saveexec_b64 s[62:63], s[68:69]")
            E("v_mov_b32_e32 v12, 0")
            E("v_mov_b32_e32 v13, 0")
            E("v_mov_b32_e32 v14, 0")
            E("v_mov_b32_e32 v15, 0")
            E("s_mov_b64 exec, s[62:63]")

        # Decode k=0..15 weights (19 VALU cycles -> hides previous iter's MFMA latency!)
        _emit_decode4_fp8_pkmul(E, f"v{w_r + 0}", 42, 16, 28, c_regs)
        if do_accum_prev:
            E("v_mov_b32_e32 v48, v52")
            E("v_mov_b32_e32 v49, v52")
            for i in range(4):
                E(f"v_accvgpr_read_b32 v{16+i}, a{i}")
            E("v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]")
            E("v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]")
        else:
            E("s_nop 1")
        if m_max == 8:
            E("s_waitcnt lgkmcnt(0)")
            E("s_andn2_b64 s[68:69], exec, s[56:57]")
            E("s_and_saveexec_b64 s[62:63], s[68:69]")
            E("v_mov_b32_e32 v12, 0")
            E("v_mov_b32_e32 v13, 0")
            E("v_mov_b32_e32 v14, 0")
            E("v_mov_b32_e32 v15, 0")
            E("s_mov_b64 exec, s[62:63]")
            E("s_nop 1")
        E("v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0")

        # Decode k=16..31 weights into v[44:45] (zero WAR hazard with v[42:43]) + E8M0 scale -> v52
        _emit_decode4_fp8_pkmul(E, f"v{w_r + 1}", 44, 16, 28, c_regs)
        emit_e8m0_u8(f"v{sb_r}", "v52")
        E("v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]")

    if iters <= 10:
        for k_i in range(iters):
            even = (k_i % 2 == 0)
            w_r, sb_r, x0_r, x1_r = (0, 30, 8, 38) if even else (2, 31, 10, 54)
            w_n, sb_n, x0_n, x1_n = (2, 31, 10, 54) if even else (0, 30, 8, 38)
            has_next = (k_i + 1 < iters)
            if has_next and k_i in (3, 7):
                E("s_add_u32 s42, s42, 2048")
                E("s_addc_u32 s43, s43, 0")
                E("s_add_u32 s50, s50, 64")
                E("s_addc_u32 s51, s51, 0")
                E("s_add_u32 s40, s40, 256")
                E("s_addc_u32 s41, s41, 0")
                if m_max == 16:
                    E("s_add_u32 s70, s70, 256")
                    E("s_addc_u32 s71, s71, 0")
            base_k = 0 if k_i < 3 else (4 if k_i < 7 else 8)
            dk = (k_i + 1) - base_k
            emit_kb_step(
                w_r, sb_r, x0_r, x1_r,
                w_n, sb_n, x0_n, x1_n,
                dk * 512, dk * 16, dk * 64,
                has_next, k_i > 0,
            )
    else:
        assert iters % 2 == 0
        E(f"s_mov_b32 s58, {iters // 2}")
        for ai in range(4):
            E(f"v_accvgpr_write_b32 a{ai}, v20")
        ab.label(".Lk_loop")
        emit_kb_step(0, 30, 8, 38, 2, 31, 10, 54, 512, 16, 64, True, True)
        E("s_add_u32 s42, s42, 1024")
        E("s_addc_u32 s43, s43, 0")
        E("s_add_u32 s50, s50, 32")
        E("s_addc_u32 s51, s51, 0")
        E("s_add_u32 s40, s40, 128")
        E("s_addc_u32 s41, s41, 0")
        if m_max == 16:
            E("s_add_u32 s70, s70, 128")
            E("s_addc_u32 s71, s71, 0")
        E("s_sub_u32 s58, s58, 1")
        E("s_cmp_eq_u32 s58, 0")
        E("s_cbranch_scc1 .Lk_last")
        emit_kb_step(2, 31, 10, 54, 0, 30, 8, 38, 0, 0, 0, True, True)
        E("s_branch .Lk_loop")
        ab.label(".Lk_last")
        emit_kb_step(2, 31, 10, 54, 0, 30, 8, 38, 0, 0, 0, False, True)

    # Drain final MFMA accumulator a[0:3] -> v[20:23]
    E("s_nop 15")
    E("s_nop 3")
    E("v_mov_b32_e32 v48, v52")
    E("v_mov_b32_e32 v49, v52")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{16+i}, a{i}")
    E("v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]")
    E("v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]")

    # Wave reduction across `waves` in LDS (for waves=8: 4096 B for m8, 8192 B for m16)
    E("s_mov_b32 s48, 0x7fff")
    E("v_lshlrev_b32_e32 v2, 2, v35")       # lgrp * 4
    if waves > 1:
        w_shift = 9 if m_max == 8 else 10
        E(f"v_lshlrev_b32_e32 v10, {w_shift}, v33")
        E("v_lshl_add_u32 v10, v32, 2, v10")
        E("v_lshlrev_b32_e32 v11, 2, v32")
        if m_max == 8:
            E("v_cmp_gt_u32_e32 vcc, 32, v32")
            E("s_and_saveexec_b64 s[62:63], vcc")
        for i in range(4):
            E(f"ds_write_b32 v10, v{20+i} offset:{LDS_RED + i * row_lds_bytes}")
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
                    E(
                        f"ds_read_b32 v{12 + wi}, v11 "
                        f"offset:{LDS_RED + w * wave_lds_bytes + i * row_lds_bytes}"
                    )
                E("s_waitcnt lgkmcnt(0)")
                for wi in range(w_end - w0):
                    E(f"v_add_f32_e32 v{20+i}, v{20+i}, v{12 + wi}")
        if m_max == 8:
            E("s_mov_b64 exec, s[62:63]")

    if grid_sp == 1:
        # BF16 RNE output [M, N]: ng16 * 16 BF16s = ng16 * 32 bytes (<< 5)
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
    else:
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

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


# ============================================================================
# 4c. Family 5: Self-Contained MoE Decode MXFP4 `perm`/`lut` + `pref2` + COV6 `_kp`
#     `perm`: ZERO `fp4_lut` global loads, ZERO `s_barrier` for LUT, 0 B LDS in dec_g2!
#     `lut`:  256x u32 LDS LUT (`s_lut[256]`, 1024 B) matching Wave 19 to 0 ULPs!
#     Exact DecodeMxfp4G1Args (80 B) & DecodeMxfp4G2Args (80 B) ABI match!
# ============================================================================

def _emit_decode8_fp4_perm(
    E, w_reg: str, out_lo: int, out_hi: int, tmp_base: int, c_regs: dict[str, str]
) -> None:
    """Decode uint32 `w_reg` (8 FP4 E2M1 nibbles) -> 2x Bf16x4 in v[out_lo:out_lo+1] & v[out_hi:out_hi+1].

    100% bit-exact for ALL 16 IEEE-754 E2M1 BF16 values:
      {+0, +0.5, +1, +1.5, +2, +3, +4, +6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}
    """
    t0, t1, t2, t3, t4, t5 = [f"v{tmp_base + i}" for i in range(6)]
    s_07 = c_regs["07"]
    s_08 = c_regs["08"]
    s_hi1 = c_regs["hi1"]
    v_hi0 = c_regs["v_hi0"]
    s_lo1 = c_regs["lo1"]
    v_lo0 = c_regs["v_lo0"]
    s_p0 = c_regs["p0"]
    s_p1 = c_regs["p1"]

    E(f"v_and_b32_e32 {t2}, {s_07}, {w_reg}")
    E(f"v_and_b32_e32 {t3}, {s_08}, {w_reg}")
    E(f"v_perm_b32 {t0}, {s_hi1}, {v_hi0}, {t2}")
    E(f"v_lshl_or_b32 {t0}, {t3}, 4, {t0}")
    E(f"v_perm_b32 {t1}, {s_lo1}, {v_lo0}, {t2}")

    E(f"v_lshrrev_b32_e32 {t4}, 4, {w_reg}")
    E(f"v_and_b32_e32 {t5}, {s_07}, {t4}")
    E(f"v_and_b32_e32 {t4}, {s_08}, {t4}")
    E(f"v_perm_b32 {t2}, {s_hi1}, {v_hi0}, {t5}")
    E(f"v_lshl_or_b32 {t2}, {t4}, 4, {t2}")
    E(f"v_perm_b32 {t3}, {s_lo1}, {v_lo0}, {t5}")

    E(f"v_perm_b32 {t4}, {t2}, {t0}, {s_p0}")
    E(f"v_perm_b32 {t5}, {t3}, {t1}, {s_p0}")
    E(f"v_perm_b32 v{out_lo},   {t4}, {t5}, {s_p0}")
    E(f"v_perm_b32 v{out_lo+1}, {t4}, {t5}, {s_p1}")

    E(f"v_perm_b32 {t4}, {t2}, {t0}, {s_p1}")
    E(f"v_perm_b32 {t5}, {t3}, {t1}, {s_p1}")
    E(f"v_perm_b32 v{out_hi},   {t4}, {t5}, {s_p0}")
    E(f"v_perm_b32 v{out_hi+1}, {t4}, {t5}, {s_p1}")


def _emit_decode8_fp4_lut(
    E, w_reg: str, out_lo: int, out_hi: int, tmp_base: int, lds_lut: int, s_3fc: str
) -> None:
    """Decode uint32 `w_reg` via 4x ds_read_b32 from s_lut[256] (verbatim Wave 19)."""
    t0, t1, t2, t3 = [f"v{tmp_base + i}" for i in range(4)]
    E(f"v_lshlrev_b32_e32 {t0}, 2, {w_reg}")
    E(f"v_and_b32_e32 {t0}, {s_3fc}, {t0}")
    E(f"v_lshrrev_b32_e32 {t1}, 6, {w_reg}")
    E(f"v_and_b32_e32 {t1}, {s_3fc}, {t1}")
    E(f"v_lshrrev_b32_e32 {t2}, 14, {w_reg}")
    E(f"v_and_b32_e32 {t2}, {s_3fc}, {t2}")
    E(f"v_lshrrev_b32_e32 {t3}, 22, {w_reg}")
    E(f"v_and_b32_e32 {t3}, {s_3fc}, {t3}")
    E(f"ds_read_b32 v{out_lo},   {t0} offset:{lds_lut}")
    E(f"ds_read_b32 v{out_lo+1}, {t1} offset:{lds_lut}")
    E(f"ds_read_b32 v{out_hi},   {t2} offset:{lds_lut}")
    E(f"ds_read_b32 v{out_hi+1}, {t3} offset:{lds_lut}")


def emit_mxfp4_dec_gemm1_mono_asm(
    name: str,
    waves: int = 8,
    grid_sp: int = 1,
    topk: int = 6,
    decode: str = "perm",
    use_slc: bool = True,
    pref2: bool = True,
    k_dim: int = 5120,
    i_dim: int = 288,
) -> str:
    """Level-3 AMDGCN ASM Decode MXFP4 GEMM1 + SwiGLU (`perm`/`lut` + `pref2` + COV6 `_kp`).

    Grid:  (i_dim // 32, max_g, grid_sp)  [= (9, max_g, 1)]
    Block: (waves * 64, 1, 1)             [waves=8 -> 512 thr; waves=4 -> 256 thr -> 832 CTAs/wave!]
    KernArgs: exact DecodeMxfp4G1Args (80 B; COV6 preloads first 10 dwords `s[6:15]` = 40 B,
              loads tail 40 B `s[18:27]` at `.Lkp_entry`, early-exits inactive groups fast!).
    Register Budget: 56 VGPR + 8 AGPR = 64 regs -> FULL 8 waves/SIMD!
    LDS: waves*256 (`perm`) or waves*256 + 1024 (`lut`).
    """
    assert waves in (2, 4, 8)
    assert grid_sp in (1, 2)
    assert topk in (3, 6)
    assert decode in ("perm", "lut")
    slc_mod = " slc" if use_slc else ""
    kb_total = k_dim // 32       # 160
    i_groups = i_dim // 32       # 9
    n_groups32 = 2 * i_groups    # 18
    total_w = waves * grid_sp
    assert kb_total % total_w == 0
    iters_per_wave = kb_total // total_w
    assert iters_per_wave % 2 == 0

    LDS_RED = 0
    LDS_LUT = waves * 256
    LDS_SIZE = LDS_LUT + (1024 if decode == "lut" else 0)

    num_vgpr = 56
    num_agpr = 8
    num_sgpr = 96

    args = [
        ("x",        8, "global_buffer"),  # 0x00 (preloaded s[6:7])
        ("w_u",      8, "global_buffer"),  # 0x08 (preloaded s[8:9])
        ("s_u",      8, "global_buffer"),  # 0x10 (preloaded s[10:11])
        ("exp_ids",  8, "global_buffer"),  # 0x18 (preloaded s[12:13])
        ("grp_offs", 8, "global_buffer"),  # 0x20 (preloaded s[14:15])
        ("grp_cnts", 8, "global_buffer"),  # 0x28 (s_load -> s[18:19])
        ("order",    8, "global_buffer"),  # 0x30 (s_load -> s[20:21])
        ("out_ptr",  8, "global_buffer"),  # 0x38 (s_load -> s[22:23])
        ("lut_ptr",  8, "global_buffer"),  # 0x40 (ABI preserved; unused by perm)
        ("TL",       4, "by_value"),       # 0x48 (s_load -> s26)
        ("limit",    4, "by_value"),       # 0x4C (s_load -> s27)
    ]
    ab = AsmBuilder(
        name,
        num_vgpr,
        num_agpr,
        num_sgpr,
        LDS_SIZE,
        waves * 64,
        args,
        wg_id_x=1,
        wg_id_y=1,
        wg_id_z=(1 if grid_sp > 1 else 0),
        kernarg_preload_dwords=10,
    )
    E = ab.emit

    # AMDHSA COV6 Dual-Entry (+0x000 s_load fallback + `.p2align 8` +0x100 preloaded body)
    # user_sgpr_count = 16 -> wg_x = s16, wg_y = s17, (wg_z = s18 if grid_sp > 1)
    assert ab.user_sgpr_count == 16 and ab.wg_x_sgpr == 16 and ab.wg_y_sgpr == 17
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")
    E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")
    E(f"s_mov_b32 s33, s{ab.wg_y_sgpr}")
    E(f"s_mov_b32 s34, s{ab.wg_z_sgpr}" if grid_sp > 1 else "s_mov_b32 s34, 0")
    # Load remaining 40 B of DecodeMxfp4G1Args while shuffling preloaded s[6:15] -> s[8:17]
    E("s_load_dwordx2 s[18:19], s[4:5], 0x28")  # grp_cnts
    E("s_load_dwordx4 s[20:23], s[4:5], 0x30")  # order, out_ptr
    E("s_load_dwordx4 s[24:27], s[4:5], 0x40")  # lut_ptr, TL, limit
    E("s_mov_b64 s[16:17], s[14:15]")           # grp_offs
    E("s_mov_b64 s[14:15], s[12:13]")           # exp_ids
    E("s_mov_b64 s[12:13], s[10:11]")           # s_u
    E("s_mov_b64 s[10:11], s[8:9]")             # w_u
    E("s_mov_b64 s[8:9],   s[6:7]")             # x

    E("s_lshl_b32 s35, s33, 2")
    E("s_load_dword s36, s[14:15], s35")        # exp_id (issued immediately via preloaded exp_ids!)
    E("s_load_dword s37, s[16:17], s35")        # grp_off
    E("s_waitcnt lgkmcnt(0)")                   # MUST wait 0: GPU-L2 s36/s37 can return before kernarg s[18:19]!
    E("s_load_dword s38, s[18:19], s35")        # grp_cnt
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s36, 0")
    E("s_cbranch_scc1 .Lexit")
    E("s_cmp_le_i32 s38, 0")
    E("s_cbranch_scc1 .Lexit")

    E("v_and_b32_e32 v49, 63, v0")              # lane
    E("v_lshrrev_b32_e32 v51, 6, v0")           # wave
    E("v_readfirstlane_b32 s39, v51")           # s39 = wave
    E("v_lshrrev_b32_e32 v50, 5, v49")          # half (0=gate, 1=up)
    E("v_and_b32_e32 v48, 31, v49")             # col (0..31)
    E("v_lshlrev_b32_e32 v47, 3, v48")          # col * 8

    if decode == "lut":
        if waves == 8:
            E("v_cmp_gt_u32_e32 vcc, 256, v0")
            E("s_and_saveexec_b64 s[44:45], vcc")
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("global_load_dword v2, v1, s[24:25]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
            E("s_mov_b64 exec, s[44:45]")
        elif waves == 4:
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("global_load_dword v2, v1, s[24:25]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
        else:
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("v_add_u32_e32 v3, 512, v1")
            E("global_load_dword v2, v1, s[24:25]")
            E("global_load_dword v4, v3, s[24:25]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
            E(f"ds_write_b32 v3, v4 offset:{LDS_LUT}")
        E("s_waitcnt lgkmcnt(0)")
        E("s_barrier")

    E(f"s_mul_i32 s40, s34, {waves}")
    E("s_add_u32 s40, s40, s39")
    E(f"s_mul_i32 s41, s40, {iters_per_wave}")  # kb_start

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

    c_regs = {
        "07": "s47", "08": "s48",
        "hi1": "s49", "v_hi0": "v42", "lo1": "s51", "v_lo0": "v43",
        "p0": "s53", "p1": "s54", "3fc": "s55",
    }
    if decode == "perm":
        E("s_mov_b32 s47, 0x07070707")
        E("s_mov_b32 s48, 0x08080808")
        E("s_mov_b32 s49, 0x40404040")
        E("v_mov_b32_e32 v42, 0x3F3F3F00")
        E("s_mov_b32 s51, 0xC0804000")
        E("v_mov_b32_e32 v43, 0xC0800000")
        E("s_mov_b32 s53, 0x05010400")
        E("s_mov_b32 s54, 0x07030602")
    else:
        E("s_mov_b32 s55, 0x000003FC")

    E("v_mov_b32_e32 v20, 0")
    E("v_mov_b32_e32 v21, 0")
    E("v_mov_b32_e32 v22, 0")
    E("v_mov_b32_e32 v23, 0")

    magic = "0x2aaaaaab" if topk == 6 else "0x55555556"

    E("s_cmp_eq_u32 s38, 1")
    E("s_cbranch_scc0 .Lcnt_gt1")

    # ---- FAST PATH: cnt == 1 (100% Scalar Cache s_load_dwordx16 + perm/lut + pref2!) ----
    E("s_lshl_b32 s42, s37, 2")
    E("s_load_dword s43, s[20:21], s42")
    E("s_waitcnt lgkmcnt(0)")
    E(f"s_mov_b32 s44, {magic}")
    E("s_mul_hi_u32 s43, s43, s44")
    E(f"s_mul_i32 s44, s43, {k_dim * 2}")
    E("s_lshl_b32 s45, s41, 6")
    E("s_add_u32 s44, s44, s45")
    E("s_add_u32 s56, s8, s44")
    E("s_addc_u32 s57, s9, 0")

    def emit_c1_step(
        wlo_r: int, whi_r: int, sb_r: int, x_sbase: int,
        wlo_n: int, whi_n: int, sb_n: int, x_nsbase: int,
        w_off_n: int, s_off_n: int, x_off_n: int,
        do_wpref: bool, do_xpref: bool, rem_vm: int,
        acc_cur: str, acc_prev_a: str,
    ) -> None:
        if do_wpref:
            E(f"global_load_dwordx2 v[{wlo_n}:{wlo_n+1}], v[52:53], off offset:{w_off_n}{slc_mod}")
            E(f"global_load_dwordx2 v[{whi_n}:{whi_n+1}], v[52:53], off offset:{w_off_n + 256}{slc_mod}")
            E(f"global_load_ubyte v{sb_n}, v[54:55], off offset:{s_off_n}{slc_mod}")
        if do_xpref and decode == "perm":
            E(f"s_load_dwordx16 s[{x_nsbase}:{x_nsbase+15}], s[56:57], {x_off_n}")
            E(f"s_waitcnt vmcnt({rem_vm}) lgkmcnt(1)")
        else:
            E(f"s_waitcnt vmcnt({rem_vm}) lgkmcnt(0)")

        E(f"v_lshlrev_b32_e32 v46, 23, v{sb_r}")
        pairs = [
            (f"v{wlo_r}",     x_sbase + 0,  x_sbase + 4,  True),
            (f"v{whi_r}",     x_sbase + 2,  x_sbase + 6,  False),
            (f"v{wlo_r + 1}", x_sbase + 8,  x_sbase + 12, False),
            (f"v{whi_r + 1}", x_sbase + 10, x_sbase + 14, False),
        ]
        if decode == "perm":
            for idx, (w_reg, sx_lo, sx_hi, is_first) in enumerate(pairs):
                _emit_decode8_fp4_perm(E, w_reg, 8, 10, 14, c_regs)
                if idx == 0:
                    E(f"v_accvgpr_read_b32 v14, {acc_prev_a}")
                    E("v_fma_f32 v20, v14, v22, v20")
                E(f"v_mov_b32_e32 v12, s{sx_lo}"); E(f"v_mov_b32_e32 v13, s{sx_lo+1}")
                E(f"v_mov_b32_e32 v24, s{sx_hi}"); E(f"v_mov_b32_e32 v25, s{sx_hi+1}")
                src_c = "0" if is_first else acc_cur
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[12:13], v[8:9], {src_c}")
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[24:25], v[10:11], {acc_cur}")
        else:
            dsts = [(8, 10), (26, 28), (30, 32), (34, 36)]
            for (w_reg, _, _, _), (d_lo, d_hi) in zip(pairs, dsts):
                _emit_decode8_fp4_lut(E, w_reg, d_lo, d_hi, 14, LDS_LUT, c_regs["3fc"])
            E(f"v_accvgpr_read_b32 v14, {acc_prev_a}")
            E("v_fma_f32 v20, v14, v22, v20")
            for idx, ((_, sx_lo, sx_hi, is_first), (d_lo, d_hi)) in enumerate(zip(pairs, dsts)):
                E(f"s_waitcnt lgkmcnt({12 - idx * 4})")
                if idx == 3 and do_xpref:
                    E(f"s_load_dwordx16 s[{x_nsbase}:{x_nsbase+15}], s[56:57], {x_off_n}")
                E(f"v_mov_b32_e32 v12, s{sx_lo}"); E(f"v_mov_b32_e32 v13, s{sx_lo+1}")
                E(f"v_mov_b32_e32 v24, s{sx_hi}"); E(f"v_mov_b32_e32 v25, s{sx_hi+1}")
                src_c = "0" if is_first else acc_cur
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[12:13], v[{d_lo}:{d_lo+1}], {src_c}")
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[24:25], v[{d_hi}:{d_hi+1}], {acc_cur}")
        E("v_mov_b32_e32 v22, v46")

    if pref2 and iters_per_wave >= 8:
        # 2-ahead weight prefetch (3-buffer ring in v[0:3]/v44, v[4:7]/v45, v[38:41]/v21)
        # Period LCM(3, 2) = 6 -> 1 pointer add per 6 K-blocks, all offsets <= 3840 < 4096!
        w_bufs = [(0, 2, 44), (4, 6, 45), (38, 40, 21)]
        E(f"global_load_dwordx2 v[0:1], v[52:53], off offset:0{slc_mod}")
        E(f"global_load_dwordx2 v[2:3], v[52:53], off offset:256{slc_mod}")
        E(f"global_load_ubyte v44, v[54:55], off offset:0{slc_mod}")
        E(f"global_load_dwordx2 v[4:5], v[52:53], off offset:512{slc_mod}")
        E(f"global_load_dwordx2 v[6:7], v[52:53], off offset:768{slc_mod}")
        E(f"global_load_ubyte v45, v[54:55], off offset:32{slc_mod}")
        E("s_load_dwordx16 s[64:79], s[56:57], 0x00")
        E("v_accvgpr_write_b32 a4, v20")
        E("v_mov_b32_e32 v22, 0")

        tail = ((iters_per_wave - 2) % 6) + 2
        n_loops = (iters_per_wave - tail) // 6
        assert n_loops >= 1 and tail >= 2 and tail % 2 == 0
        E(f"s_mov_b32 s58, {n_loops}")
        ab.label(".Lc1_loop")
        for j in range(6):
            wlo_r, whi_r, sb_r = w_bufs[j % 3]
            wlo_n, whi_n, sb_n = w_bufs[(j + 2) % 3]
            even = (j % 2 == 0)
            xs, xs_n = (64, 80) if even else (80, 64)
            acc_cur, acc_prev_a = ("a[0:3]", "a4") if even else ("a[4:7]", "a0")
            emit_c1_step(
                wlo_r, whi_r, sb_r, xs,
                wlo_n, whi_n, sb_n, xs_n,
                (j + 2) * 512, (j + 2) * 32, (j + 1) * 64,
                True, True, 6, acc_cur, acc_prev_a,
            )
        E("v_add_co_u32_e32 v52, vcc, 3072, v52"); E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
        E("v_add_co_u32_e32 v54, vcc, 192, v54");  E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
        E("s_add_u32 s56, s56, 384");              E("s_addc_u32 s57, s57, 0")
        E("s_sub_u32 s58, s58, 1")
        E("s_cmp_gt_u32 s58, 0")
        E("s_cbranch_scc1 .Lc1_loop")

        for t in range(tail):
            wlo_r, whi_r, sb_r = w_bufs[t % 3]
            wlo_n, whi_n, sb_n = w_bufs[(t + 2) % 3]
            even = (t % 2 == 0)
            xs, xs_n = (64, 80) if even else (80, 64)
            acc_cur, acc_prev_a = ("a[0:3]", "a4") if even else ("a[4:7]", "a0")
            do_wpref = (t + 2 < tail)
            do_xpref = (t + 1 < tail)
            rem_vm = 3 * min(2, tail - 1 - t)
            emit_c1_step(
                wlo_r, whi_r, sb_r, xs,
                wlo_n, whi_n, sb_n, xs_n,
                (t + 2) * 512, (t + 2) * 32, (t + 1) * 64,
                do_wpref, do_xpref, rem_vm, acc_cur, acc_prev_a,
            )
    else:
        E(f"global_load_dwordx2 v[0:1], v[52:53], off{slc_mod}")
        E(f"global_load_dwordx2 v[2:3], v[52:53], off offset:256{slc_mod}")
        E(f"global_load_ubyte v44, v[54:55], off{slc_mod}")
        E("s_load_dwordx16 s[64:79], s[56:57], 0x00")
        E("v_accvgpr_write_b32 a4, v20")
        E("v_mov_b32_e32 v22, 0")
        E(f"s_mov_b32 s58, {iters_per_wave // 2}")
        ab.label(".Lc1_loop")
        emit_c1_step(0, 2, 44, 64, 4, 6, 45, 80, 512, 32, 64, True, True, 3, "a[0:3]", "a4")
        E("v_add_co_u32_e32 v52, vcc, 1024, v52"); E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
        E("v_add_co_u32_e32 v54, vcc, 64, v54");   E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
        E("s_add_u32 s56, s56, 128");              E("s_addc_u32 s57, s57, 0")
        E("s_sub_u32 s58, s58, 1")
        E("s_cmp_eq_u32 s58, 0")
        E("s_cbranch_scc1 .Lc1_last")
        emit_c1_step(4, 6, 45, 80, 0, 2, 44, 64, 0, 0, 0, True, True, 3, "a[4:7]", "a0")
        E("s_branch .Lc1_loop")
        ab.label(".Lc1_last")
        emit_c1_step(4, 6, 45, 80, 0, 2, 44, 64, 0, 0, 0, False, False, 0, "a[4:7]", "a0")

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
    for w in range(1, waves):
        E(f"ds_read_b32 v{11 + w}, v1 offset:{LDS_RED + w * 256}")
    E("s_waitcnt lgkmcnt(0)")
    for w in range(1, waves):
        E(f"v_add_f32_e32 v20, v20, v{11 + w}")

    if grid_sp == 1:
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
    else:
        E(f"s_mul_i32 s49, s26, {2 * i_dim}")
        E("s_mul_i32 s49, s49, s34")
        E(f"s_mul_i32 s50, s37, {2 * i_dim}")
        E("s_add_u32 s49, s49, s50")
        E("s_lshl_b32 s50, s32, 5")
        E("s_add_u32 s49, s49, s50")
        E("s_lshl_b32 s49, s49, 2")
        E("s_add_u32 s50, s22, s49")
        E("s_addc_u32 s51, s23, 0")
        E(f"v_mov_b32_e32 v3, {i_dim}")
        E("v_mad_u32_u24 v2, v50, v3, v48")
        E("v_lshlrev_b32_e32 v2, 2, v2")
        E("global_store_dword v2, v20, s[50:51]")
    E("s_branch .Lexit")

    # ---- GENERAL PATH: cnt = 2..8 (2-stage ping-pong + slc + perm!) ----
    ab.label(".Lcnt_gt1")
    E("v_mov_b32_e32 v24, 0")
    E("v_mov_b32_e32 v25, 0")
    E("v_mov_b32_e32 v26, 0")
    E("v_mov_b32_e32 v27, 0")

    E("v_mov_b32_e32 v28, 0"); E("v_mov_b32_e32 v29, 0")
    E("v_mov_b32_e32 v30, 0"); E("v_mov_b32_e32 v31, 0")
    E("s_min_u32 s59, s38, 4")
    E("v_cmp_gt_u32_e64 s[60:61], s59, v49")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("v_add_u32_e32 v1, s37, v49")
    E("v_lshlrev_b32_e32 v1, 2, v1")
    E("global_load_dword v2, v1, s[20:21]")
    E("s_waitcnt vmcnt(0)")
    E(f"s_mov_b32 s44, {magic}")
    E("v_mul_hi_u32 v2, v2, s44")
    E(f"v_mov_b32_e32 v3, {k_dim * 2}")
    E("v_mad_u64_u32 v[28:29], s[44:45], v2, v3, s[8:9]")
    E("s_lshl_b32 s45, s41, 6")
    E("v_add_co_u32_e32 v28, vcc, s45, v28")
    E("v_addc_co_u32_e32 v29, vcc, 0, v29, vcc")
    E("s_mov_b64 exec, s[62:63]")

    E("s_mov_b64 s[64:65], 0")
    E("s_cmp_gt_u32 s38, 4")
    E("s_cbranch_scc0 .Lg_no_tok1")
    E("s_sub_u32 s59, s38, 4")
    E("s_min_u32 s59, s59, 4")
    E("v_cmp_gt_u32_e64 s[64:65], s59, v49")
    E("s_and_saveexec_b64 s[62:63], s[64:65]")
    E("v_add_u32_e32 v1, 4, v49")
    E("v_add_u32_e32 v1, s37, v1")
    E("v_lshlrev_b32_e32 v1, 2, v1")
    E("global_load_dword v2, v1, s[20:21]")
    E("s_waitcnt vmcnt(0)")
    E(f"s_mov_b32 s44, {magic}")
    E("v_mul_hi_u32 v2, v2, s44")
    E(f"v_mov_b32_e32 v3, {k_dim * 2}")
    E("v_mad_u64_u32 v[30:31], s[44:45], v2, v3, s[8:9]")
    E("s_lshl_b32 s45, s41, 6")
    E("v_add_co_u32_e32 v30, vcc, s45, v30")
    E("v_addc_co_u32_e32 v31, vcc, 0, v31, vcc")
    E("s_mov_b64 exec, s[62:63]")
    ab.label(".Lg_no_tok1")

    E(f"global_load_dwordx2 v[0:1], v[52:53], off{slc_mod}")
    E(f"global_load_dwordx2 v[2:3], v[52:53], off offset:256{slc_mod}")
    E(f"global_load_ubyte v44, v[54:55], off{slc_mod}")
    E(f"s_mov_b32 s58, {iters_per_wave // 2}")

    def emit_g1_gt1_step(
        wlo_c: int, whi_c: int, sb_c: int,
        wlo_n: int, whi_n: int, sb_n: int,
        w_off_n: int, s_off_n: int, x_off_base: int,
        do_prefetch: bool, tag: str,
    ) -> None:
        for r in range(32, 40):
            E(f"v_mov_b32_e32 v{r}, 0")
        E("s_and_saveexec_b64 s[62:63], s[60:61]")
        E(f"global_load_dwordx4 v[32:35], v[28:29], off offset:{x_off_base}")
        E(f"global_load_dwordx4 v[36:39], v[28:29], off offset:{x_off_base + 16}")
        E("s_mov_b64 exec, s[62:63]")
        E("s_waitcnt vmcnt(0)")

        E(f"v_lshlrev_b32_e32 v46, 23, v{sb_c}")
        if decode == "perm":
            _emit_decode8_fp4_perm(E, f"v{wlo_c}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
            _emit_decode8_fp4_perm(E, f"v{whi_c}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4")
        else:
            _emit_decode8_fp4_lut(E, f"v{wlo_c}", 8, 10, 14, LDS_LUT, c_regs["3fc"])
            _emit_decode8_fp4_lut(E, f"v{whi_c}", 40, 42, 14, LDS_LUT, c_regs["3fc"])
            E("s_waitcnt lgkmcnt(4)")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
            E("s_waitcnt lgkmcnt(0)")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[40:41], a[0:3] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[42:43], a[0:3] cbsz:4")

        E("s_and_saveexec_b64 s[62:63], s[60:61]")
        E(f"global_load_dwordx4 v[32:35], v[28:29], off offset:{x_off_base + 32}")
        E(f"global_load_dwordx4 v[36:39], v[28:29], off offset:{x_off_base + 48}")
        E("s_mov_b64 exec, s[62:63]")
        if do_prefetch:
            E("s_cmp_le_u32 s38, 4")
            E(f"s_cbranch_scc0 .Lg_{tag}_no_p0")
            E(f"global_load_dwordx2 v[{wlo_n}:{wlo_n+1}], v[52:53], off offset:{w_off_n}{slc_mod}")
            E(f"global_load_dwordx2 v[{whi_n}:{whi_n+1}], v[52:53], off offset:{w_off_n + 256}{slc_mod}")
            E(f"global_load_ubyte v{sb_n}, v[54:55], off offset:{s_off_n}{slc_mod}")
            E("s_waitcnt vmcnt(3)")
            E(f"s_branch .Lg_{tag}_hi0")
            ab.label(f".Lg_{tag}_no_p0")
            E("s_waitcnt vmcnt(0)")
            ab.label(f".Lg_{tag}_hi0")
        else:
            E("s_waitcnt vmcnt(0)")

        if decode == "perm":
            _emit_decode8_fp4_perm(E, f"v{wlo_c + 1}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
            _emit_decode8_fp4_perm(E, f"v{whi_c + 1}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4")
        else:
            _emit_decode8_fp4_lut(E, f"v{wlo_c + 1}", 8, 10, 14, LDS_LUT, c_regs["3fc"])
            _emit_decode8_fp4_lut(E, f"v{whi_c + 1}", 40, 42, 14, LDS_LUT, c_regs["3fc"])
            E("s_waitcnt lgkmcnt(4)")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
            E("s_waitcnt lgkmcnt(0)")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[40:41], a[0:3] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[42:43], a[0:3] cbsz:4")
        E("s_nop 5")
        for i in range(4):
            E(f"v_accvgpr_read_b32 v{14+i}, a{i}")
            E(f"v_fma_f32 v{20+i}, v{14+i}, v46, v{20+i}")

        E("s_cmp_gt_u32 s38, 4")
        E(f"s_cbranch_scc0 .Lg_{tag}_skip_x1")
        for r in range(32, 40):
            E(f"v_mov_b32_e32 v{r}, 0")
        E("s_and_saveexec_b64 s[62:63], s[64:65]")
        E(f"global_load_dwordx4 v[32:35], v[30:31], off offset:{x_off_base}")
        E(f"global_load_dwordx4 v[36:39], v[30:31], off offset:{x_off_base + 16}")
        E("s_mov_b64 exec, s[62:63]")
        E("s_waitcnt vmcnt(0)")
        if decode == "perm":
            _emit_decode8_fp4_perm(E, f"v{wlo_c}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4")
            _emit_decode8_fp4_perm(E, f"v{whi_c}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4")
        else:
            _emit_decode8_fp4_lut(E, f"v{wlo_c}", 8, 10, 14, LDS_LUT, c_regs["3fc"])
            _emit_decode8_fp4_lut(E, f"v{whi_c}", 40, 42, 14, LDS_LUT, c_regs["3fc"])
            E("s_waitcnt lgkmcnt(4)")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4")
            E("s_waitcnt lgkmcnt(0)")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[40:41], a[4:7] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[42:43], a[4:7] cbsz:4")

        E("s_and_saveexec_b64 s[62:63], s[64:65]")
        E(f"global_load_dwordx4 v[32:35], v[30:31], off offset:{x_off_base + 32}")
        E(f"global_load_dwordx4 v[36:39], v[30:31], off offset:{x_off_base + 48}")
        E("s_mov_b64 exec, s[62:63]")
        if do_prefetch:
            E(f"global_load_dwordx2 v[{wlo_n}:{wlo_n+1}], v[52:53], off offset:{w_off_n}{slc_mod}")
            E(f"global_load_dwordx2 v[{whi_n}:{whi_n+1}], v[52:53], off offset:{w_off_n + 256}{slc_mod}")
            E(f"global_load_ubyte v{sb_n}, v[54:55], off offset:{s_off_n}{slc_mod}")
            E("s_waitcnt vmcnt(3)")
        else:
            E("s_waitcnt vmcnt(0)")

        if decode == "perm":
            _emit_decode8_fp4_perm(E, f"v{wlo_c + 1}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4")
            _emit_decode8_fp4_perm(E, f"v{whi_c + 1}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4")
        else:
            _emit_decode8_fp4_lut(E, f"v{wlo_c + 1}", 8, 10, 14, LDS_LUT, c_regs["3fc"])
            _emit_decode8_fp4_lut(E, f"v{whi_c + 1}", 40, 42, 14, LDS_LUT, c_regs["3fc"])
            E("s_waitcnt lgkmcnt(4)")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4")
            E("s_waitcnt lgkmcnt(0)")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[40:41], a[4:7] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[42:43], a[4:7] cbsz:4")
        E("s_nop 5")
        for i in range(4):
            E(f"v_accvgpr_read_b32 v{14+i}, a{4+i}")
            E(f"v_fma_f32 v{24+i}, v{14+i}, v46, v{24+i}")
        ab.label(f".Lg_{tag}_skip_x1")

    ab.label(".Lg_loop")
    emit_g1_gt1_step(0, 2, 44, 4, 6, 45, 512, 32, 0, True, "ev")
    E("v_add_co_u32_e32 v52, vcc, 1024, v52"); E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
    E("v_add_co_u32_e32 v54, vcc, 64, v54");   E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
    E("s_sub_u32 s58, s58, 1")
    E("s_cmp_eq_u32 s58, 0")
    E("s_cbranch_scc1 .Lg_last")
    emit_g1_gt1_step(4, 6, 45, 0, 2, 44, 0, 0, 64, True, "od")
    E("v_add_co_u32_e32 v28, vcc, 128, v28"); E("v_addc_co_u32_e32 v29, vcc, 0, v29, vcc")
    E("v_add_co_u32_e32 v30, vcc, 128, v30"); E("v_addc_co_u32_e32 v31, vcc, 0, v31, vcc")
    E("s_branch .Lg_loop")

    ab.label(".Lg_last")
    emit_g1_gt1_step(4, 6, 45, 0, 2, 44, 0, 0, 64, False, "la")

    # Wave reduction + SwiGLU epilogue for cnt = 2..8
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
        for w in range(1, waves):
            E(f"ds_read_b32 v{11 + w}, v29 offset:{LDS_RED + w * 256}")
        E("s_waitcnt lgkmcnt(0)")
        for w in range(1, waves):
            E(f"v_add_f32_e32 v32, v32, v{11 + w}")
        if i == 0:
            E("s_mov_b32 s59, s37")
        else:
            E(f"s_add_u32 s59, s37, {i}")
        if grid_sp == 1:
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
        else:
            E(f"s_mul_i32 s49, s26, {2 * i_dim}")
            E("s_mul_i32 s49, s49, s34")
            E(f"s_mul_i32 s50, s59, {2 * i_dim}")
            E("s_add_u32 s49, s49, s50")
            E("s_lshl_b32 s50, s32, 5")
            E("s_add_u32 s49, s49, s50")
            E("s_lshl_b32 s49, s49, 2")
            E("s_add_u32 s50, s22, s49")
            E("s_addc_u32 s51, s23, 0")
            E(f"v_mov_b32_e32 v3, {i_dim}")
            E("v_mad_u32_u24 v2, v50, v3, v48")
            E("v_lshlrev_b32_e32 v2, 2, v2")
            E("global_store_dword v2, v32, s[50:51]")
        ab.label(f".Lg_next_{i}")
        if i < 7:
            E("s_barrier")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


def emit_mxfp4_dec_gemm2_mono_asm(
    name: str,
    waves: int = 2,
    npw: int = 1,
    topk: int = 6,
    decode: str = "perm",
    use_slc: bool = True,
    pref2: bool = True,
    k_dim: int = 288,
    n_dim: int = 5120,
) -> str:
    """Level-3 AMDGCN ASM Decode MXFP4 GEMM2 + Fused slot_w * global_atomic_add_f32 (`perm`/`lut` + `pref2` + COV6 `_kp`).

    Grid:  (40, max_g, 1), Block: (waves * 64, 1, 1) with npw=1.
    LDS:   0 B (`perm`) or 1024 B (`lut`).
    KernArgs: exact DecodeMxfp4G2Args (80 B; COV6 preloads first 10 dwords `s[6:15]` = 40 B,
              loads tail `s[18:25]` (`perm`) or `s[18:27]` (`lut`) at `.Lkp_entry`).
    Register Budget: 56 VGPR + 8 AGPR = 64 regs -> FULL 8 waves/SIMD!
    """
    assert waves in (1, 2, 4)
    assert npw == 1
    assert topk in (3, 6)
    assert decode in ("perm", "lut")
    slc_mod = " slc" if use_slc else ""
    kb_total = k_dim // 32       # 9
    n_groups32 = n_dim // 32     # 160
    assert n_dim % (waves * 64 * npw) == 0

    LDS_LUT = 0
    LDS_SIZE = 1024 if decode == "lut" else 0
    num_vgpr = 56
    num_agpr = 8
    num_sgpr = 96

    args = [
        ("inter",    8, "global_buffer"),  # 0x00 (preloaded s[6:7])
        ("w2_u",     8, "global_buffer"),  # 0x08 (preloaded s[8:9])
        ("s2_u",     8, "global_buffer"),  # 0x10 (preloaded s[10:11])
        ("exp_ids",  8, "global_buffer"),  # 0x18 (preloaded s[12:13])
        ("grp_offs", 8, "global_buffer"),  # 0x20 (preloaded s[14:15])
        ("grp_cnts", 8, "global_buffer"),  # 0x28 (s_load -> s[18:19])
        ("order",    8, "global_buffer"),  # 0x30 (s_load -> s[20:21])
        ("slot_w",   8, "global_buffer"),  # 0x38 (s_load -> s[22:23])
        ("out_f32",  8, "global_buffer"),  # 0x40 (s_load -> s[24:25])
        ("lut_ptr",  8, "global_buffer"),  # 0x48 (ABI preserved; unused by perm)
    ]
    ab = AsmBuilder(
        name,
        num_vgpr,
        num_agpr,
        num_sgpr,
        LDS_SIZE,
        waves * 64,
        args,
        wg_id_x=1,
        wg_id_y=1,
        kernarg_preload_dwords=10,
    )
    E = ab.emit

    # AMDHSA COV6 Dual-Entry (+0x000 s_load fallback + `.p2align 8` +0x100 preloaded body)
    assert ab.user_sgpr_count == 16 and ab.wg_x_sgpr == 16 and ab.wg_y_sgpr == 17
    E("s_load_dwordx2 s[6:7],   s[4:5], 0x00")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x08")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x18")
    E("s_waitcnt lgkmcnt(0)")
    E("s_branch .Lkp_entry")
    E(".p2align 8")
    ab.label(".Lkp_entry")
    E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")
    E(f"s_mov_b32 s33, s{ab.wg_y_sgpr}")
    # Load remaining active kernargs (`grp_cnts`, `order`, `slot_w`, `out_f32`[, `lut_ptr`])
    E("s_load_dwordx2 s[18:19], s[4:5], 0x28")  # grp_cnts
    E("s_load_dwordx4 s[20:23], s[4:5], 0x30")  # order, slot_w
    if decode == "lut":
        E("s_load_dwordx4 s[24:27], s[4:5], 0x40")  # out_f32 (s[24:25]), lut_ptr (s[26:27])
    else:
        E("s_load_dwordx2 s[24:25], s[4:5], 0x40")  # out_f32
    E("s_mov_b64 s[16:17], s[14:15]")           # grp_offs
    E("s_mov_b64 s[14:15], s[12:13]")           # exp_ids
    E("s_mov_b64 s[12:13], s[10:11]")           # s2_u
    E("s_mov_b64 s[10:11], s[8:9]")             # w2_u
    E("s_mov_b64 s[8:9],   s[6:7]")             # inter

    E("s_lshl_b32 s35, s33, 2")
    E("s_load_dword s36, s[14:15], s35")        # exp_id (issued immediately!)
    E("s_load_dword s37, s[16:17], s35")        # grp_off
    E("s_waitcnt lgkmcnt(0)")                   # MUST wait 0: GPU-L2 s36/s37 can return before kernarg s[18:19]/s[26:27]!
    E("s_load_dword s38, s[18:19], s35")        # grp_cnt
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s36, 0")
    E("s_cbranch_scc1 .Lexit")
    E("s_cmp_le_i32 s38, 0")
    E("s_cbranch_scc1 .Lexit")

    E("v_and_b32_e32 v49, 63, v0")
    E("v_lshrrev_b32_e32 v51, 6, v0")
    E("v_readfirstlane_b32 s39, v51")
    E("v_lshrrev_b32_e32 v50, 5, v49")
    E("v_and_b32_e32 v48, 31, v49")
    E("v_lshlrev_b32_e32 v47, 3, v48")

    if decode == "lut":
        if waves == 4:
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("global_load_dword v2, v1, s[26:27]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
        elif waves == 2:
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("v_add_u32_e32 v3, 512, v1")
            E("global_load_dword v2, v1, s[26:27]")
            E("global_load_dword v4, v3, s[26:27]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
            E(f"ds_write_b32 v3, v4 offset:{LDS_LUT}")
        else:
            for j in range(4):
                E(f"v_add_u32_e32 v1, {j*64}, v0")
                E("v_lshlrev_b32_e32 v1, 2, v1")
                E("global_load_dword v2, v1, s[26:27]")
                E("s_waitcnt vmcnt(0)")
                E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
        E("s_waitcnt lgkmcnt(0)")
        if waves > 1:
            E("s_barrier")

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

    c_regs = {
        "07": "s47", "08": "s48",
        "hi1": "s49", "v_hi0": "v42", "lo1": "s51", "v_lo0": "v43",
        "p0": "s53", "p1": "s54", "3fc": "s55",
    }
    if decode == "perm":
        E("s_mov_b32 s47, 0x07070707")
        E("s_mov_b32 s48, 0x08080808")
        E("s_mov_b32 s49, 0x40404040")
        E("v_mov_b32_e32 v42, 0x3F3F3F00")
        E("s_mov_b32 s51, 0xC0804000")
        E("v_mov_b32_e32 v43, 0xC0800000")
        E("s_mov_b32 s53, 0x05010400")
        E("s_mov_b32 s54, 0x07030602")
    else:
        E("s_mov_b32 s55, 0x000003FC")

    magic = "0x2aaaaaab" if topk == 6 else "0x55555556"

    for r in range(20, 28):
        E(f"v_mov_b32_e32 v{r}, 0")

    E("s_cmp_eq_u32 s38, 1")
    E("s_cbranch_scc0 .Lg2_cnt_gt1")

    # ---- FAST PATH: cnt == 1 (FULLY UNROLLED KB=0..8, pref2 3-buffer ring, 0 B LDS!) ----
    E(f"s_mul_i32 s44, s37, {k_dim * 2}")
    E("s_add_u32 s56, s8, s44")
    E("s_addc_u32 s57, s9, 0")
    E("s_lshl_b32 s42, s37, 2")
    E("s_load_dword s58, s[20:21], s42")

    E("s_load_dwordx16 s[64:79], s[56:57], 0x00")
    E(f"global_load_dwordx2 v[0:1], v[52:53], off offset:0{slc_mod}")
    E(f"global_load_dwordx2 v[2:3], v[52:53], off offset:256{slc_mod}")
    E(f"global_load_ubyte v44, v[54:55], off offset:0{slc_mod}")
    if pref2:
        E(f"global_load_dwordx2 v[4:5], v[52:53], off offset:512{slc_mod}")
        E(f"global_load_dwordx2 v[6:7], v[52:53], off offset:768{slc_mod}")
        E(f"global_load_ubyte v45, v[54:55], off offset:32{slc_mod}")

    w_bufs = [(0, 2, 44), (4, 6, 45), (38, 40, 21)] if pref2 else [(0, 2, 44), (4, 6, 45)]
    ring_n = len(w_bufs)
    E("v_accvgpr_write_b32 a4, v20")
    E("v_mov_b32_e32 v22, 0")
    ptr_shifted = False

    for kb in range(kb_total):
        w0_lo, w0_hi, sb0 = w_bufs[kb % ring_n]
        even = (kb % 2 == 0)
        xs = 64 if even else 80
        xs_n = 80 if even else 64
        acc_cur = "a[0:3]" if even else "a[4:7]"
        acc_prev_a = "a4" if even else "a0"
        pref_kb = kb + (2 if pref2 else 1)
        has_wpref = (pref_kb < kb_total)
        has_xpref = (kb + 1 < kb_total)

        if has_wpref:
            w0_lo_n, w0_hi_n, sb0_n = w_bufs[pref_kb % ring_n]
            if pref_kb >= 5 and not ptr_shifted:
                E("v_add_co_u32_e32 v52, vcc, 2048, v52"); E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
                E("v_add_co_u32_e32 v54, vcc, 128, v54");  E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
                ptr_shifted = True
            w_off_adj = pref_kb * 512 - (2048 if ptr_shifted else 0)
            s_off_adj = pref_kb * 32 - (128 if ptr_shifted else 0)
            E(f"global_load_dwordx2 v[{w0_lo_n}:{w0_lo_n+1}], v[52:53], off offset:{w_off_adj}{slc_mod}")
            E(f"global_load_dwordx2 v[{w0_hi_n}:{w0_hi_n+1}], v[52:53], off offset:{w_off_adj + 256}{slc_mod}")
            E(f"global_load_ubyte v{sb0_n}, v[54:55], off offset:{s_off_adj}{slc_mod}")

        rem_vm = 3 * min((2 if pref2 else 1), kb_total - 1 - kb)
        if has_xpref and decode == "perm":
            E(f"s_load_dwordx16 s[{xs_n}:{xs_n+15}], s[56:57], {(kb + 1) * 64}")
            E(f"s_waitcnt vmcnt({rem_vm}) lgkmcnt(1)")
        else:
            E(f"s_waitcnt vmcnt({rem_vm}) lgkmcnt(0)")

        E(f"v_lshlrev_b32_e32 v46, 23, v{sb0}")
        pairs = [
            (f"v{w0_lo}",     xs + 0,  xs + 4,  True),
            (f"v{w0_hi}",     xs + 2,  xs + 6,  False),
            (f"v{w0_lo + 1}", xs + 8,  xs + 12, False),
            (f"v{w0_hi + 1}", xs + 10, xs + 14, False),
        ]
        if decode == "perm":
            for idx, (w_reg, sx_lo, sx_hi, is_first) in enumerate(pairs):
                _emit_decode8_fp4_perm(E, w_reg, 8, 10, 14, c_regs)
                if idx == 0 and kb > 0:
                    E(f"v_accvgpr_read_b32 v14, {acc_prev_a}")
                    E("v_fma_f32 v20, v14, v22, v20")
                E(f"v_mov_b32_e32 v12, s{sx_lo}"); E(f"v_mov_b32_e32 v13, s{sx_lo+1}")
                E(f"v_mov_b32_e32 v24, s{sx_hi}"); E(f"v_mov_b32_e32 v25, s{sx_hi+1}")
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[12:13], v[8:9], {'0' if is_first else acc_cur}")
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[24:25], v[10:11], {acc_cur}")
        else:
            dsts = [(8, 10), (26, 28), (30, 32), (34, 36)]
            for (w_reg, _, _, _), (d_lo, d_hi) in zip(pairs, dsts):
                _emit_decode8_fp4_lut(E, w_reg, d_lo, d_hi, 14, LDS_LUT, c_regs["3fc"])
            if kb > 0:
                E(f"v_accvgpr_read_b32 v14, {acc_prev_a}")
                E("v_fma_f32 v20, v14, v22, v20")
            for idx, ((_, sx_lo, sx_hi, is_first), (d_lo, d_hi)) in enumerate(zip(pairs, dsts)):
                E(f"s_waitcnt lgkmcnt({12 - idx * 4})")
                if idx == 3 and has_xpref:
                    E(f"s_load_dwordx16 s[{xs_n}:{xs_n+15}], s[56:57], {(kb + 1) * 64}")
                E(f"v_mov_b32_e32 v12, s{sx_lo}"); E(f"v_mov_b32_e32 v13, s{sx_lo+1}")
                E(f"v_mov_b32_e32 v24, s{sx_hi}"); E(f"v_mov_b32_e32 v25, s{sx_hi+1}")
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[12:13], v[{d_lo}:{d_lo+1}], {'0' if is_first else acc_cur}")
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[24:25], v[{d_hi}:{d_hi+1}], {acc_cur}")
        E("v_mov_b32_e32 v22, v46")

    E("s_nop 5")
    E(f"v_accvgpr_read_b32 v14, {'a0' if ((kb_total - 1) % 2 == 0) else 'a4'}")
    E("v_fma_f32 v20, v14, v22, v20")

    E("s_lshl_b32 s42, s58, 2")
    E("s_load_dword s59, s[22:23], s42")
    E(f"s_mov_b32 s44, {magic}")
    E("s_mul_hi_u32 s58, s58, s44")
    E(f"s_mul_i32 s44, s58, {n_dim * 4}")
    E("s_lshl_b32 s45, s40, 8")
    E("s_add_u32 s44, s44, s45")
    E("s_add_u32 s60, s24, s44")
    E("s_addc_u32 s61, s25, 0")
    E("v_lshlrev_b32_e32 v2, 2, v49")
    E("s_waitcnt lgkmcnt(0)")
    E("v_mul_f32_e32 v20, s59, v20")
    E("global_atomic_add_f32 v2, v20, s[60:61]")
    E("s_branch .Lexit")

    # ---- GENERAL PATH: cnt = 2..8 (single-pass over weights + slc + perm + vmcnt(3)!) ----
    ab.label(".Lg2_cnt_gt1")
    E("v_mov_b32_e32 v28, 0"); E("v_mov_b32_e32 v29, 0")
    E("v_mov_b32_e32 v30, 0"); E("v_mov_b32_e32 v31, 0")
    E("s_min_u32 s59, s38, 4")
    E("v_cmp_gt_u32_e64 s[60:61], s59, v49")
    E("s_and_saveexec_b64 s[64:65], s[60:61]")
    E("v_add_u32_e32 v1, s37, v49")
    E(f"v_mov_b32_e32 v2, {k_dim * 2}")
    E("v_mad_u64_u32 v[28:29], s[44:45], v1, v2, s[8:9]")
    E("s_mov_b64 exec, s[64:65]")

    E("s_mov_b64 s[62:63], 0")
    E("s_cmp_gt_u32 s38, 4")
    E("s_cbranch_scc0 .Lg2_no_hi4")
    E("s_sub_u32 s59, s38, 4")
    E("s_min_u32 s59, s59, 4")
    E("v_cmp_gt_u32_e64 s[62:63], s59, v49")
    E("s_and_saveexec_b64 s[64:65], s[62:63]")
    E("v_add_u32_e32 v1, 4, v49")
    E("v_add_u32_e32 v1, s37, v1")
    E(f"v_mov_b32_e32 v2, {k_dim * 2}")
    E("v_mad_u64_u32 v[30:31], s[44:45], v1, v2, s[8:9]")
    E("s_mov_b64 exec, s[64:65]")
    ab.label(".Lg2_no_hi4")

    E(f"global_load_dwordx2 v[0:1], v[52:53], off offset:0{slc_mod}")
    E(f"global_load_dwordx2 v[2:3], v[52:53], off offset:256{slc_mod}")
    E(f"global_load_ubyte v44, v[54:55], off offset:0{slc_mod}")

    g2_shifted = False
    for kb in range(kb_total):
        even = (kb % 2 == 0)
        wlo_c, whi_c, sb_c = (0, 2, 44) if even else (4, 6, 45)
        wlo_n, whi_n, sb_n = (4, 6, 45) if even else (0, 2, 44)
        has_nxt = (kb + 1 < kb_total)
        inter_off = kb * 64

        if has_nxt and (kb + 1) >= 5 and not g2_shifted:
            E("v_add_co_u32_e32 v52, vcc, 2048, v52"); E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
            E("v_add_co_u32_e32 v54, vcc, 128, v54");  E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
            g2_shifted = True
        w_off_n = (kb + 1) * 512 - (2048 if g2_shifted else 0)
        s_off_n = (kb + 1) * 32 - (128 if g2_shifted else 0)

        for r in range(32, 40):
            E(f"v_mov_b32_e32 v{r}, 0")
        E("s_and_saveexec_b64 s[64:65], s[60:61]")
        E(f"global_load_dwordx4 v[32:35], v[28:29], off offset:{inter_off}")
        E(f"global_load_dwordx4 v[36:39], v[28:29], off offset:{inter_off + 16}")
        E("s_mov_b64 exec, s[64:65]")
        E("s_waitcnt vmcnt(0)")

        E(f"v_lshlrev_b32_e32 v46, 23, v{sb_c}")
        if decode == "perm":
            _emit_decode8_fp4_perm(E, f"v{wlo_c}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
            _emit_decode8_fp4_perm(E, f"v{whi_c}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4")
        else:
            _emit_decode8_fp4_lut(E, f"v{wlo_c}", 8, 10, 14, LDS_LUT, c_regs["3fc"])
            _emit_decode8_fp4_lut(E, f"v{whi_c}", 40, 42, 14, LDS_LUT, c_regs["3fc"])
            E("s_waitcnt lgkmcnt(4)")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
            E("s_waitcnt lgkmcnt(0)")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[40:41], a[0:3] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[42:43], a[0:3] cbsz:4")

        E("s_and_saveexec_b64 s[64:65], s[60:61]")
        E(f"global_load_dwordx4 v[32:35], v[28:29], off offset:{inter_off + 32}")
        E(f"global_load_dwordx4 v[36:39], v[28:29], off offset:{inter_off + 48}")
        E("s_mov_b64 exec, s[64:65]")
        if has_nxt:
            E("s_cmp_le_u32 s38, 4")
            E(f"s_cbranch_scc0 .Lg2_k{kb}_no_p0")
            E(f"global_load_dwordx2 v[{wlo_n}:{wlo_n+1}], v[52:53], off offset:{w_off_n}{slc_mod}")
            E(f"global_load_dwordx2 v[{whi_n}:{whi_n+1}], v[52:53], off offset:{w_off_n + 256}{slc_mod}")
            E(f"global_load_ubyte v{sb_n}, v[54:55], off offset:{s_off_n}{slc_mod}")
            E("s_waitcnt vmcnt(3)")
            E(f"s_branch .Lg2_k{kb}_hi0")
            ab.label(f".Lg2_k{kb}_no_p0")
            E("s_waitcnt vmcnt(0)")
            ab.label(f".Lg2_k{kb}_hi0")
        else:
            E("s_waitcnt vmcnt(0)")

        if decode == "perm":
            _emit_decode8_fp4_perm(E, f"v{wlo_c + 1}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
            _emit_decode8_fp4_perm(E, f"v{whi_c + 1}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4")
        else:
            _emit_decode8_fp4_lut(E, f"v{wlo_c + 1}", 8, 10, 14, LDS_LUT, c_regs["3fc"])
            _emit_decode8_fp4_lut(E, f"v{whi_c + 1}", 40, 42, 14, LDS_LUT, c_regs["3fc"])
            E("s_waitcnt lgkmcnt(4)")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
            E("s_waitcnt lgkmcnt(0)")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[40:41], a[0:3] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[42:43], a[0:3] cbsz:4")

        E("s_nop 5")
        for i in range(4):
            E(f"v_accvgpr_read_b32 v{14+i}, a{i}")
            E(f"v_fma_f32 v{20+i}, v{14+i}, v46, v{20+i}")

        E("s_cmp_gt_u32 s38, 4")
        E(f"s_cbranch_scc0 .Lg2_k{kb}_skip_hi4")
        for r in range(32, 40):
            E(f"v_mov_b32_e32 v{r}, 0")
        E("s_and_saveexec_b64 s[64:65], s[62:63]")
        E(f"global_load_dwordx4 v[32:35], v[30:31], off offset:{inter_off}")
        E(f"global_load_dwordx4 v[36:39], v[30:31], off offset:{inter_off + 16}")
        E("s_mov_b64 exec, s[64:65]")
        E("s_waitcnt vmcnt(0)")
        if decode == "perm":
            _emit_decode8_fp4_perm(E, f"v{wlo_c}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4")
            _emit_decode8_fp4_perm(E, f"v{whi_c}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4")
        else:
            _emit_decode8_fp4_lut(E, f"v{wlo_c}", 8, 10, 14, LDS_LUT, c_regs["3fc"])
            _emit_decode8_fp4_lut(E, f"v{whi_c}", 40, 42, 14, LDS_LUT, c_regs["3fc"])
            E("s_waitcnt lgkmcnt(4)")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4")
            E("s_waitcnt lgkmcnt(0)")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[40:41], a[4:7] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[42:43], a[4:7] cbsz:4")

        E("s_and_saveexec_b64 s[64:65], s[62:63]")
        E(f"global_load_dwordx4 v[32:35], v[30:31], off offset:{inter_off + 32}")
        E(f"global_load_dwordx4 v[36:39], v[30:31], off offset:{inter_off + 48}")
        E("s_mov_b64 exec, s[64:65]")
        if has_nxt:
            E(f"global_load_dwordx2 v[{wlo_n}:{wlo_n+1}], v[52:53], off offset:{w_off_n}{slc_mod}")
            E(f"global_load_dwordx2 v[{whi_n}:{whi_n+1}], v[52:53], off offset:{w_off_n + 256}{slc_mod}")
            E(f"global_load_ubyte v{sb_n}, v[54:55], off offset:{s_off_n}{slc_mod}")
            E("s_waitcnt vmcnt(3)")
        else:
            E("s_waitcnt vmcnt(0)")

        if decode == "perm":
            _emit_decode8_fp4_perm(E, f"v{wlo_c + 1}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4")
            _emit_decode8_fp4_perm(E, f"v{whi_c + 1}", 8, 10, 14, c_regs)
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4")
        else:
            _emit_decode8_fp4_lut(E, f"v{wlo_c + 1}", 8, 10, 14, LDS_LUT, c_regs["3fc"])
            _emit_decode8_fp4_lut(E, f"v{whi_c + 1}", 40, 42, 14, LDS_LUT, c_regs["3fc"])
            E("s_waitcnt lgkmcnt(4)")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4")
            E("s_waitcnt lgkmcnt(0)")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[40:41], a[4:7] cbsz:4")
            E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[42:43], a[4:7] cbsz:4")
        E("s_nop 5")
        for i in range(4):
            E(f"v_accvgpr_read_b32 v{14+i}, a{4+i}")
            E(f"v_fma_f32 v{24+i}, v{14+i}, v46, v{24+i}")
        ab.label(f".Lg2_k{kb}_skip_hi4")

    E("v_lshlrev_b32_e32 v2, 2, v49")
    for i in range(8):
        E(f"s_cmp_gt_u32 s38, {i}")
        E("s_cbranch_scc0 .Lexit")
        if i == 0:
            E("s_mov_b32 s42, s37")
        else:
            E(f"s_add_u32 s42, s37, {i}")
        E("s_lshl_b32 s42, s42, 2")
        E("s_load_dword s66, s[20:21], s42")
        E("s_waitcnt lgkmcnt(0)")
        E("s_lshl_b32 s42, s66, 2")
        E("s_load_dword s67, s[22:23], s42")
        E(f"s_mov_b32 s44, {magic}")
        E("s_mul_hi_u32 s66, s66, s44")
        E(f"s_mul_i32 s44, s66, {n_dim * 4}")
        E("s_lshl_b32 s45, s40, 8")
        E("s_add_u32 s44, s44, s45")
        E("s_add_u32 s68, s24, s44")
        E("s_addc_u32 s69, s25, 0")
        E("s_waitcnt lgkmcnt(0)")
        E(f"v_mul_f32_e32 v14, s67, v{20 + i}")
        E("global_atomic_add_f32 v2, v14, s[68:69]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


# ============================================================================
# 5. Family 2: COV6 `_kp` BF16 Decode NT=1 MFMA 16x16x64 (14 HSACOs)
# ============================================================================

def emit_bf16_mfma_16x16x64_kp_asm(
    name: str,
    N: int,
    K: int,
    waves_k: int = 1,
    waves_n: int = 4,
    grid_sp: int = 1,
    m_max: int = 8,
    out_fp32: bool = False,
    use_slc: bool = True,
    preload_kernargs: bool = True,
) -> str:
    """Level-3 ASM BF16 16x16x64 MFMA GEMM with COV6 hardware kernarg preloading (`_kp`).

    Grid:  (N // (waves_n * 16), grid_sp, 1)
    Block: (waves_n * waves_k * 64, 1, 1)
    KernArgs (DecodeBf16Args, 32 B): A (0x00), B (0x08), C (0x10), M (0x18), _pad (0x1C)
    COV6 Preload (`kernarg_preload_dwords = 7`):
      s[6:7]=A, s[8:9]=B, s[10:11]=C, s12=M, s13=wg_x, s14=wg_y (if grid_sp > 1)
      Dual-entry `+0x000` uses properly aligned `s_load_dwordx2 s[6:7]` + `s_load_dwordx4 s[8:11]`
      + `s_load_dword s12`, then `.p2align 8` `.Lkp_entry:` + non-overlapping reverse-order shuffle
      into canonical `s[8:13], s14, s32, s33`.
    """
    assert N % (waves_n * 16) == 0, f"N={N} not div by {waves_n * 16}"
    assert K % (64 * waves_k * grid_sp) == 0, f"K={K} not div by {64 * waves_k * grid_sp}"
    total_waves = waves_n * waves_k
    assert total_waves in (1, 2, 4, 8)
    assert m_max in (8, 16)
    slc_mod = " slc" if use_slc else ""
    k_blocks_total = K // 64
    iters = k_blocks_total // (waves_k * grid_sp)

    ROW_STR = 144
    W_BYTES = 16 * ROW_STR                                # 2,304 B
    X_BYTES = (8 if m_max == 8 else 16) * ROW_STR         # 1,152 B or 2,304 B
    WAVE_LDS = W_BYTES + X_BYTES                          # 3,456 B or 4,608 B
    LDS_SIZE = total_waves * WAVE_LDS

    num_vgpr = 48 if m_max == 8 else 56
    num_agpr = 4
    num_sgpr = 72

    args = [
        ("A", 8, "global_buffer"),  # 0x00 (dwords 0..1)
        ("B", 8, "global_buffer"),  # 0x08 (dwords 2..3)
        ("C", 8, "global_buffer"),  # 0x10 (dwords 4..5)
        ("M", 4, "by_value"),       # 0x18 (dword 6)
    ]
    kp_dwords = 7 if preload_kernargs else 0
    ab = AsmBuilder(
        name,
        num_vgpr,
        num_agpr,
        num_sgpr,
        LDS_SIZE,
        total_waves * 64,
        args,
        wg_id_x=1,
        wg_id_y=(1 if grid_sp > 1 else 0),
        kernarg_preload_dwords=kp_dwords,
    )
    E = ab.emit

    if preload_kernargs:
        # AMDHSA COV6 dual-entry: s[6:7]=A, s[8:9]=B, s[10:11]=C, s12=M, s13=wg_x, s14=wg_y
        # NOTE: s[6:7] is 2-aligned (NOT 4-aligned), so split into dwordx2 + dwordx4 + dword!
        assert ab.user_sgpr_count == 13 and ab.wg_x_sgpr == 13
        E("s_load_dwordx2 s[6:7],  s[4:5], 0x00")
        E("s_load_dwordx4 s[8:11], s[4:5], 0x08")
        E("s_load_dword   s12,     s[4:5], 0x18")
        E("s_waitcnt lgkmcnt(0)")
        E("s_branch .Lkp_entry")
        E(".p2align 8")
        ab.label(".Lkp_entry")
        # Non-overlapping reverse-order shuffle into canonical s[8:13], s14, s32, s33!
        E(f"s_mov_b32 s32, s{ab.wg_x_sgpr}")
        E(f"s_mov_b32 s33, s{ab.wg_y_sgpr}" if grid_sp > 1 else "s_mov_b32 s33, 0")
        E("s_mov_b32 s14, s12")            # M
        E("s_mov_b64 s[12:13], s[10:11]")  # C
        E("s_mov_b64 s[10:11], s[8:9]")    # B
        E("s_mov_b64 s[8:9],   s[6:7]")    # A
    else:
        E("s_mov_b32 s32, s6")
        E("s_mov_b32 s33, s7" if grid_sp > 1 else "s_mov_b32 s33, 0")
        E("s_load_dwordx4 s[8:11],  s[4:5], 0x00")
        E("s_load_dwordx4 s[12:15], s[4:5], 0x10")
        E("s_waitcnt lgkmcnt(0)")

    # Guard M == 0 early exit (ensures M >= 1 so x0_mask is always non-zero EXEC!)
    E("s_cmp_eq_u32 s14, 0")
    E("s_cbranch_scc1 .Lexit")

    E("v_and_b32_e32 v32, 63, v0")                        # lane
    E("v_lshrrev_b32_e32 v33, 6, v0")                     # wave (0..total_waves-1)
    E("v_readfirstlane_b32 s34, v33")                     # s34 = wave
    E("v_and_b32_e32 v34, 15, v32")                       # lcol (0..15)
    E("v_lshrrev_b32_e32 v35, 4, v32")                    # lgrp (0..3)

    if waves_k == 1:
        E("s_mov_b32 s35, s34")                           # wn
        E("s_mov_b32 s36, 0")                             # wk
    else:
        assert waves_k in (2, 4, 8)
        wk_shift = {2: 1, 4: 2, 8: 3}[waves_k]
        E(f"s_lshr_b32 s35, s34, {wk_shift}")             # wn
        E(f"s_and_b32 s36, s34, {waves_k - 1}")           # wk

    # n_tile = cta_n * waves_n + wn -> n0 = n_tile * 16
    E(f"s_mul_i32 s37, s32, {waves_n}")
    E("s_add_u32 s37, s37, s35")                          # n_tile
    E("s_lshl_b32 s38, s37, 4")                           # n0 = n_tile * 16

    # my_wk = gsp * waves_k + wk -> k0_bytes = my_wk * iters * 128
    E(f"s_mul_i32 s39, s33, {waves_k}")
    E("s_add_u32 s39, s39, s36")
    E(f"s_mul_i32 s40, s39, {iters * 128}")               # k0_bytes

    # Coalesced loader coordinates: r_ld = lane >> 3 (0..7), k_ld = lane & 7 (0..7)
    E("v_lshrrev_b32_e32 v1, 3, v32")                     # r_ld (0..7)
    E("v_and_b32_e32 v2, 7, v32")                         # k_ld (0..7)

    # w0_ptr = B + (n0 + r_ld) * (K * 2) + k0_bytes + k_ld * 16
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

    # x0_ptr = A + r_ld * (K * 2) + k0_bytes + k_ld * 16
    E("s_add_u32 s44, s8, s40")
    E("s_addc_u32 s45, s9, 0")
    E("v_mov_b32_e32 v41, s45")
    E("v_add_co_u32_e32 v40, vcc, s44, v4")
    E("v_addc_co_u32_e32 v41, vcc, 0, v41, vcc")

    # Valid masks for X loads
    E("v_cmp_gt_u32_e64 s[60:61], s14, v1")
    if m_max == 16:
        E("v_add_u32_e32 v5, 8, v1")
        E("v_cmp_gt_u32_e64 s[64:65], s14, v5")
        E(f"v_add_co_u32_e32 v50, vcc, {8 * K * 2}, v40")
        E("v_addc_co_u32_e32 v51, vcc, 0, v41, vcc")
        # If M <= 8, redirect x1_ptr -> x0_ptr and x1_mask -> x0_mask so x1 load is always
        # in-bounds with non-zero EXEC (preserving exact vmcnt(4) for ALL M >= 1!).
        E("s_cmp_gt_u32 s14, 8")
        E("s_cselect_b64 s[64:65], s[64:65], s[60:61]")
        E("s_cbranch_scc1 .Lx1_ptr_ok")
        E("v_mov_b32_e32 v50, v40")
        E("v_mov_b32_e32 v51, v41")
        ab.label(".Lx1_ptr_ok")

    # Wave-private LDS offsets
    E(f"s_mul_i32 s46, s34, {WAVE_LDS}")
    E(f"v_mov_b32_e32 v3, {ROW_STR}")
    E("v_mad_u32_u24 v42, v1, v3, s46")
    E("v_lshl_add_u32 v42, v2, 4, v42")                   # lds_wr_w0
    E(f"v_add_u32_e32 v43, {W_BYTES}, v42")               # lds_wr_x0
    E("v_mad_u32_u24 v44, v34, v3, s46")
    E("v_lshl_add_u32 v44, v35, 3, v44")                  # lds_rd_w
    if m_max == 8:
        E("v_and_b32_e32 v5, 7, v34")
        E("v_mad_u32_u24 v45, v5, v3, s46")
        E(f"v_add_u32_e32 v45, {W_BYTES}, v45")
        E("v_lshl_add_u32 v45, v35, 3, v45")              # lds_rd_x
        E("v_cmp_gt_u32_e64 s[56:57], s14, v34")
    else:
        E(f"v_add_u32_e32 v45, {W_BYTES}, v44")           # lds_rd_x
        E("v_cmp_gt_u32_e64 s[56:57], s14, v34")

    # Zero x buffers & MFMA accumulator a[0:3]
    z_regs = [16, 17, 18, 19, 20, 21, 22, 23] + ([46, 47, 48, 49, 52, 53, 54, 55] if m_max == 16 else [])
    for r in z_regs:
        E(f"v_mov_b32_e32 v{r}, 0")
    for ai in range(4):
        E(f"v_accvgpr_write_b32 a{ai}, v16")

    # Prefetch iter 0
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
            if m_max == 8:
                E("s_andn2_b64 s[68:69], exec, s[56:57]")
                E("s_and_saveexec_b64 s[62:63], s[68:69]")
                E(f"v_mov_b32_e32 v{a_r}, 0")
                E(f"v_mov_b32_e32 v{a_r+1}, 0")
                E("s_mov_b64 exec, s[62:63]")
                E("s_nop 1")
            E(f"v_mfma_f32_16x16x16bf16_1k a[0:3], v[{a_r}:{a_r+1}], v[{b_r}:{b_r+1}], a[0:3]")
            if kk < 3 and m_max == 16:
                E("s_nop 3")

    if iters <= 10:
        for k_i in range(iters):
            even = (k_i % 2 == 0)
            w0_r, w1_r, x0_r, x1_r = (0, 4, 16, 46) if even else (8, 12, 20, 52)
            w0_n, w1_n, x0_n, x1_n = (8, 12, 20, 52) if even else (0, 4, 16, 46)
            emit_k64_step(
                w0_r, w1_r, x0_r, x1_r, w0_n, w1_n, x0_n, x1_n,
                (k_i + 1) * 128, (k_i + 1 < iters),
            )
    else:
        assert iters % 2 == 0
        E(f"s_mov_b32 s58, {iters // 2}")
        ab.label(".Lk64_loop")
        emit_k64_step(0, 4, 16, 46, 8, 12, 20, 52, 128, True)
        E("v_add_co_u32_e32 v36, vcc, 256, v36")
        E("v_addc_co_u32_e32 v37, vcc, 0, v37, vcc")
        E("v_add_co_u32_e32 v38, vcc, 256, v38")
        E("v_addc_co_u32_e32 v39, vcc, 0, v39, vcc")
        E("v_add_co_u32_e32 v40, vcc, 256, v40")
        E("v_addc_co_u32_e32 v41, vcc, 0, v41, vcc")
        if m_max == 16:
            E("v_add_co_u32_e32 v50, vcc, 256, v50")
            E("v_addc_co_u32_e32 v51, vcc, 0, v51, vcc")
        E("s_sub_u32 s58, s58, 1")
        E("s_cmp_eq_u32 s58, 0")
        E("s_cbranch_scc1 .Lk64_last")
        emit_k64_step(8, 12, 20, 52, 0, 4, 16, 46, 0, True)
        E("s_branch .Lk64_loop")
        ab.label(".Lk64_last")
        emit_k64_step(8, 12, 20, 52, 0, 4, 16, 46, 0, False)

    # Drain final a[0:3] -> v[20:23]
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

    E("v_lshlrev_b32_e32 v2, 2, v35")                     # lgrp * 4
    if grid_sp == 1 and not out_fp32:
        E("s_mov_b32 s48, 0x7fff")
        E("s_lshl_b32 s40, s38, 1")                       # n0 * 2 bytes
        E("s_add_u32 s40, s12, s40")
        E("s_addc_u32 s41, s13, 0")
        E("v_lshlrev_b32_e32 v3, 1, v34")                 # lcol * 2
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


# ============================================================================
# 6. Complete 124 gfx90a AMDGCN Kernel Specifications & Parallel Builder
# ============================================================================

def collect_all_mono_kernels() -> list[tuple]:
    """Generate and return all 124 gfx90a AMDGCN kernels as:
    `(stem, asm_src, expected_kernarg_size, max_vgpr_limit, max_agpr_limit, max_sgpr_limit[, require_cov6_kp])`.
    """
    specs: list[tuple[str, str, int, int, int, int]] = []

    # 1. Fused wq_b + Q-RoPE COV6 _kp HSACOs (2)
    for m_max in (8, 16):
        stem = f"mxfp8v2_4096x1280_w4_g1_m{m_max}_qrope_kp"
        src = emit_mxfp8_dec_nt2_mono_asm(
            stem, N=4096, K=1280, waves=4, grid_sp=1, m_max=m_max, use_slc=True, fuse_qrope=True
        )
        specs.append((stem, src, 56, 56, 8, 80))

    # 2. COV6 _kp BF16 Decode NT=1 HSACOs (14; m16 double-buffered vmcnt(4), <= 56 VGPR + 4 AGPR = 60)
    bf16_specs = [
        ("bf16_nt1_1024x4096_wk4_wn1_g1", 1024,  4096, 4, 1, 1, False, "b"),
        ("bf16_nt1_384x5120_wk2_wn2_g8",   384,  5120, 2, 2, 8, True,  "f"),
        ("bf16_nt1_128x5120_wk2_wn1_g8",   128,  5120, 2, 1, 8, True,  "f"),
        ("bf16_nt1_128x512_wk4_wn1_g1",    128,   512, 4, 1, 1, False, "b"),
        ("bf16_nt1_1024x5120_wk8_wn1_g1", 1024,  5120, 8, 1, 1, True,  "f"),
        ("bf16_nt1_640x15360_wk4_wn1_g2",  640, 15360, 4, 1, 2, False, "b"),
        ("bf16_32x5120_wk8_wn1_g1",         32,  5120, 8, 1, 1, True,  "f"),
    ]
    for prefix, N, K, wk, wn, gsp, out_fp32, suf in bf16_specs:
        for m_max in (8, 16):
            stem = f"{prefix}_m{m_max}_{suf}_kp"
            src = emit_bf16_mfma_16x16x64_kp_asm(
                stem, N=N, K=K, waves_k=wk, waves_n=wn, grid_sp=gsp,
                m_max=m_max, out_fp32=out_fp32, use_slc=True, preload_kernargs=True,
            )
            max_v = 48 if m_max == 8 else 56
            specs.append((stem, src, 32, max_v, 4, 72))

    # 3. Low-VGPR (<= 56 VGPR, full 4 waves/SIMD) m16_lv_kp MXFP8 HSACOs (7)
    mxfp8_lv_specs = [
        (1792, 5120, 4, 10),
        (4096, 1280, 4,  1),
        (5120, 1024, 4,  1),
        (576,  5120, 4, 10),
        (5120,  288, 3,  1),
        (3200, 6144, 8,  1),
        (1536, 5120, 4, 10),
    ]
    for N, K, w_cta, gsp in mxfp8_lv_specs:
        stem = f"mxfp8v2_{N}x{K}_w{w_cta}_g{gsp}_m16_lv_kp"
        src = emit_mxfp8_dec_nt2_mono_asm(
            stem, N=N, K=K, waves=w_cta, grid_sp=gsp, m_max=16, use_slc=True, fuse_qrope=False
        )
        specs.append((stem, src, 40, 56, 8, 80))

    # 4. Native MXFP8 wo_a [1024, 4096] & dspark_main_proj [640, 15360] COV6 _kp HSACOs (4)
    #    Uses SADDR low-VGPR emitter (<= 56 VGPR + 8 AGPR = 64 regs -> full 4 waves/SIMD!)
    native_mxfp8_extra_specs = [
        (1024,  4096, 8, 1),  # wo_a: Grid=(32,1,1), Block=(512,1,1), 1 launch (zero split-K!)
        (640,  15360, 4, 4),  # dspark_main_proj: Grid=(20,4,1), Block=(256,1,1) + reduce_splitk(4)
    ]
    for N, K, w_cta, gsp in native_mxfp8_extra_specs:
        stem_m8 = f"mxfp8v2_{N}x{K}_w{w_cta}_g{gsp}_m8_kp"
        src_m8 = emit_mxfp8_dec_nt2_mono_asm(
            stem_m8, N=N, K=K, waves=w_cta, grid_sp=gsp, m_max=8, use_slc=True, fuse_qrope=False
        )
        specs.append((stem_m8, src_m8, 40, 56, 8, 80))

        stem_m16 = f"mxfp8v2_{N}x{K}_w{w_cta}_g{gsp}_m16_lv_kp"
        src_m16 = emit_mxfp8_dec_nt2_mono_asm(
            stem_m16, N=N, K=K, waves=w_cta, grid_sp=gsp, m_max=16, use_slc=True, fuse_qrope=False
        )
        specs.append((stem_m16, src_m16, 40, 56, 8, 80))

    # 5. MoE Decode MXFP4 `perm`/`lut` + `pref2` + COV6 `_kp` + 1-Wave `K=8..9` HSACOs (9)
    moe_g1_specs = [
        ("dec_g1_x9_w8_perm_s1_k6_v20",       8, 6, "perm"),  # Block=512 (416 CTAs/wave)
        ("dec_g1_x9_w4_perm_s1_k6_v20",       4, 6, "perm"),  # Block=256 (832 CTAs/wave -> kills 416-CTA cliff!)
        ("dec_g1_x9_w8_perm_s1_k3_v20",       8, 3, "perm"),  # Block=512, topk=3
        ("dec_g1_x9_w8_lut_s1_p2_k6_v20_kp",  8, 6, "lut"),   # Block=512, LUT+pref2+COV6, LDS=3072 B, topk=6
        ("dec_g1_x9_w8_lut_s1_p2_k3_v20_kp",  8, 3, "lut"),   # Block=512, LUT+pref2+COV6, LDS=3072 B, topk=3
    ]
    for stem, w_cta, topk, dec_mode in moe_g1_specs:
        src = emit_mxfp4_dec_gemm1_mono_asm(
            stem, waves=w_cta, grid_sp=1, topk=topk, decode=dec_mode, use_slc=True, pref2=True
        )
        specs.append((stem, src, 80, 56, 8, 96))

    moe_g2_specs = [
        ("dec_g2_w2_perm_s1_p2_k6_v20",       2, 6, "perm"),  # Block=128, 0 B LDS, topk=6
        ("dec_g2_w2_perm_s1_p2_k3_v20",       2, 3, "perm"),  # Block=128, 0 B LDS, topk=3
        ("dec_g2_w2_lut_s1_p2_k6_v20_kp",     2, 6, "lut"),   # Block=128, LUT+pref2+COV6, LDS=1024 B, topk=6
        ("dec_g2_w2_lut_s1_p2_k3_v20_kp",     2, 3, "lut"),   # Block=128, LUT+pref2+COV6, LDS=1024 B, topk=3
    ]
    for stem, w_cta, topk, dec_mode in moe_g2_specs:
        src = emit_mxfp4_dec_gemm2_mono_asm(
            stem, waves=w_cta, npw=1, topk=topk, decode=dec_mode, use_slc=True, pref2=True
        )
        specs.append((stem, src, 80, 56, 8, 96))

    # 6. Native MXFP8 `wo_a` [1024, 4096] Single-Launch NT=1 COV6 `_kp` HSACOs (2)
    #    Grid=(64,1,1), Block=(512,1,1), 4 AGPRs, ZERO split-K, 64 active CUs!
    for m_max, suf in ((8, "m8_kp"), (16, "m16_lv_kp")):
        stem = f"mxfp8_nt1_1024x4096_w8_g1_{suf}"
        src = emit_mxfp8_dec_nt1_mono_asm(
            stem, N=1024, K=4096, waves=8, grid_sp=1, m_max=m_max, use_slc=True
        )
        specs.append((stem, src, 40, 56, 4, 80))

    # 7. Single-Wave MXFP8 `shared_gu`, `ctx_wkv3`, & `dspark_main_proj` COV6 `_kp` HSACOs (6)
    single_wave_mxfp8_specs = [
        (576,   5120, 4, 5),  # shared_gu:        Grid=(18,5,1)=90  <= 104 CUs (1.00 GPU wave!)
        (1536,  5120, 4, 8),  # ctx_wkv3:         Grid=(48,8,1)=384 <= 416 CTAs (1.00 wave!)
        (640,  15360, 4, 5),  # dspark_main_proj: Grid=(20,5,1)=100 <= 104 CUs (1.00 GPU wave!)
    ]
    for N, K, w_cta, gsp in single_wave_mxfp8_specs:
        stem_m8 = f"mxfp8v2_{N}x{K}_w{w_cta}_g{gsp}_m8_kp"
        src_m8 = emit_mxfp8_dec_nt2_mono_asm(
            stem_m8, N=N, K=K, waves=w_cta, grid_sp=gsp, m_max=8, use_slc=True, fuse_qrope=False
        )
        specs.append((stem_m8, src_m8, 40, 56, 8, 80))

        stem_m16 = f"mxfp8v2_{N}x{K}_w{w_cta}_g{gsp}_m16_lv_kp"
        src_m16 = emit_mxfp8_dec_nt2_mono_asm(
            stem_m16, N=N, K=K, waves=w_cta, grid_sp=gsp, m_max=16, use_slc=True, fuse_qrope=False
        )
        specs.append((stem_m16, src_m16, 40, 56, 8, 80))

    # ========================================================================
    # 8. Wave 2B (v21) 0-ULP Bit-Exact AMDGCN HSACOs (46 new kernels)
    # ========================================================================
    _this_dir = os.path.dirname(os.path.abspath(__file__))
    if _this_dir not in sys.path:
        sys.path.insert(0, _this_dir)
    from emit_moe_v21 import emit_mxfp4_dec_gemm1_v21_asm, emit_mxfp4_dec_gemm2_v21_asm
    from emit_mxfp8_v21 import emit_mxfp8_v21_nt2_asm, emit_mxfp8_v21_nt1_asm, emit_mxfp8_nt1_sig_v21_asm
    from emit_bf16_lm_v21 import emit_bf16_v21_asm

    # 8a. MoE v21: Early exp_id<0 exit + cnt==1 LUT ping-pong + cnt=2..8 Pair-Burst SMEM + pref2 + 1x LUT (6)
    for topk in (6, 3):
        stem = f"dec_g1_x9_w8_lut_s1_p2_k{topk}_v21_kp"
        specs.append((stem, emit_mxfp4_dec_gemm1_v21_asm(stem, waves=8, grid_sp=1, topk=topk), 80, 56, 8, 96))
        stem = f"dec_g2_w2_lut_s1_p2_k{topk}_v21_kp"
        specs.append((stem, emit_mxfp4_dec_gemm2_v21_asm(stem, waves=2, npw=1, topk=topk), 80, 56, 8, 96))
        stem = f"dec_g2_w4_lut_s1_p2_k{topk}_v21_kp"
        specs.append((stem, emit_mxfp4_dec_gemm2_v21_asm(stem, waves=4, npw=1, topk=topk), 80, 56, 8, 96))

    # 8b. MXFP8 v21 wq_b + idx_wq_b [4096, 1280]: NT=1 pref2 (256 CTAs) + NT=2 fallback (6)
    for m_max in (8, 16):
        stem = f"mxfp8_nt1_4096x1280_w4_g1_m{m_max}_qrope_v21_kp"
        specs.append((stem, emit_mxfp8_v21_nt1_asm(
            stem, N=4096, K=1280, waves=4, grid_sp=1, m_max=m_max, fuse_qrope=True, decode="pkmul", pref2=True
        ), 56, 56, 4, 80))
        stem = f"mxfp8_nt1_4096x1280_w4_g1_m{m_max}_v21_kp"
        specs.append((stem, emit_mxfp8_v21_nt1_asm(
            stem, N=4096, K=1280, waves=4, grid_sp=1, m_max=m_max, fuse_qrope=False, decode="pkmul", pref2=True
        ), 40, 56, 4, 80))
        stem = f"mxfp8v2_4096x1280_w4_g1_m{m_max}_qrope_v21_kp"
        specs.append((stem, emit_mxfp8_v21_nt2_asm(
            stem, N=4096, K=1280, waves=4, grid_sp=1, m_max=m_max, fuse_qrope=True, decode="pkmul", unroll_max=5
        ), 56, 56, 8, 80))

    # 8c. MXFP8 v21 wo_a [1024, 4096]: NT=1 w8_g1 compact 1-ahead (0-ULP, ~5.3KB I-cache!) + opt-in w4_g4 fused_sk (4)
    for m_max in (8, 16):
        stem = f"mxfp8_nt1_1024x4096_w8_g1_m{m_max}_v21_kp"
        specs.append((stem, emit_mxfp8_v21_nt1_asm(
            stem, N=1024, K=4096, waves=8, grid_sp=1, m_max=m_max, decode="pkmul", pref2=False, unroll_max=5
        ), 40, 56, 4, 80))
        stem = f"mxfp8_nt1_1024x4096_w4_g4_m{m_max}_fsk_v21_kp"
        specs.append((stem, emit_mxfp8_v21_nt1_asm(
            stem, N=1024, K=4096, waves=4, grid_sp=4, m_max=m_max, decode="pkmul", pref2=False, unroll_max=5, fused_sk=True
        ), 56, 56, 4, 80))

    # 8d. MXFP8 v21 NT=2 SADDR + Compact Loop + Zero-Stall m8/m16 (8)
    nt2_v21_specs = [
        (5120, 1024, 4,  1),  # wo_b
        (1792, 5120, 4, 10),  # wqa_wkv
        (3200, 6144, 8,  1),  # engram_wkv
        (1536, 5120, 4,  8),  # ctx_wkv3
    ]
    for N, K, w_cta, gsp in nt2_v21_specs:
        for m_max in (8, 16):
            stem = f"mxfp8v2_{N}x{K}_w{w_cta}_g{gsp}_m{m_max}_v21_kp"
            specs.append((stem, emit_mxfp8_v21_nt2_asm(
                stem, N=N, K=K, waves=w_cta, grid_sp=gsp, m_max=m_max, decode="pkmul", unroll_max=5
            ), 40, 56, 8, 80))

    # 8e. MXFP8 v21 shared_gu (fused SwiGLU + NT=2 fallback), shared_dn (NT=1 + NT=2), dspark_main_proj (fused SK) (10)
    for m_max in (8, 16):
        stem = f"mxfp8_nt1_576x5120_w4_g5_m{m_max}_fswiglu_v21_kp"
        specs.append((stem, emit_mxfp8_v21_nt1_asm(
            stem, N=576, K=5120, waves=4, grid_sp=5, m_max=m_max, decode="pkmul", pref2=True,
            fused_sk=True, fuse_swiglu=True
        ), 56, 56, 4, 80))
        stem = f"mxfp8v2_576x5120_w4_g5_m{m_max}_v21_kp"
        specs.append((stem, emit_mxfp8_v21_nt2_asm(
            stem, N=576, K=5120, waves=4, grid_sp=5, m_max=m_max, decode="pkmul", unroll_max=5
        ), 40, 56, 8, 80))
        stem = f"mxfp8_nt1_5120x288_w3_g1_m{m_max}_v21_kp"
        specs.append((stem, emit_mxfp8_v21_nt1_asm(
            stem, N=5120, K=288, waves=3, grid_sp=1, m_max=m_max, decode="pkmul", pref2=True
        ), 40, 56, 4, 80))
        stem = f"mxfp8v2_5120x288_w3_g1_m{m_max}_v21_kp"
        specs.append((stem, emit_mxfp8_v21_nt2_asm(
            stem, N=5120, K=288, waves=3, grid_sp=1, m_max=m_max, decode="pkmul", unroll_max=5
        ), 40, 56, 8, 80))
        stem = f"mxfp8_nt1_640x15360_w4_g5_m{m_max}_fsk_v21_kp"
        specs.append((stem, emit_mxfp8_v21_nt1_asm(
            stem, N=640, K=15360, waves=4, grid_sp=5, m_max=m_max, decode="pkmul", pref2=True, fused_sk=True
        ), 56, 56, 4, 80))

    # 8f. BF16 v21: ZERO m8 mask waste + Router 192-CTA wk2_wn1_g8 + Missing L20 512x5120 Compressor (12)
    bf16_v21_specs = [
        ("bf16_nt1_384x5120_wk2_wn1_g8",   384, 5120, 2, 1, 8, True,  "f"),
        ("bf16_nt1_128x5120_wk2_wn1_g8",   128, 5120, 2, 1, 8, True,  "f"),
        ("bf16_nt1_512x5120_wk8_wn1_g1",   512, 5120, 8, 1, 1, False, "b"),
        ("bf16_nt1_1024x5120_wk8_wn1_g1", 1024, 5120, 8, 1, 1, True,  "f"),
        ("bf16_nt1_128x512_wk4_wn1_g1",    128,  512, 4, 1, 1, False, "b"),
        ("bf16_32x5120_wk8_wn1_g1",         32, 5120, 8, 1, 1, True,  "f"),
    ]
    for prefix, N, K, wk, wn, gsp, out_fp32, suf in bf16_v21_specs:
        for m_max in (8, 16):
            stem = f"{prefix}_m{m_max}_{suf}_v21_kp"
            max_v = 48 if m_max == 8 else 56
            specs.append((stem, emit_bf16_v21_asm(
                stem, N=N, K=K, waves_k=wk, waves_n=wn, grid_sp=gsp, m_max=m_max, out_fp32=out_fp32
            ), 32, max_v, 4, 72))

    # 8g. Phase 3B (v21) shared_dn + last-CTA epoch signal (-43 bg nodes!) & compact wq_b p1 (4)
    for m_max in (8, 16):
        stem = f"mxfp8_nt1_5120x288_w3_g1_m{m_max}_sig_v21_kp"
        specs.append((stem, emit_mxfp8_nt1_sig_v21_asm(
            stem, N=5120, K=288, waves=3, m_max=m_max
        ), 64, 56, 4, 80))
        stem = f"mxfp8_nt1_4096x1280_w4_g1_m{m_max}_qrope_p1_v21_kp"
        specs.append((stem, emit_mxfp8_v21_nt1_asm(
            stem, N=4096, K=1280, waves=4, grid_sp=1, m_max=m_max,
            fuse_qrope=True, decode="pkmul", pref2=False, unroll_max=5
        ), 56, 56, 4, 80))

    # 9. Wave 22 (Phase 4) AMDGCN MoE v22b + MXFP8 slc_s=0 + Zero-LDS Router p16 (24)
    from emit_moe_v22 import emit_dec_g1_v22_asm, emit_dec_g2_v22_asm
    from emit_router_p16_v22 import emit_router_prepack_v22_asm

    def _drop_scale_slc(asm_src: str) -> str:
        lines = []
        for ln in asm_src.splitlines():
            if ("global_load_ushort" in ln or "global_load_ubyte" in ln) and ln.endswith(" slc"):
                lines.append(ln[:-4])
            else:
                lines.append(ln)
        return "\n".join(lines) + "\n"

    # 9a. MoE v22b (10): dec_g1 (zero-lat prologue + slc_s=0 + fast_c24) & dec_g2 (zero-barrier w1 & w2, at + det)
    for topk in (6, 3):
        stem = f"dec_g1_x9_w8_lut_v22_k{topk}_kp"
        specs.append((stem, emit_dec_g1_v22_asm(stem, topk=topk, use_slc_s=False, fast_c24=True), 80, 56, 8, 96))
        for w in (1, 2):
            stem_at = f"dec_g2_w{w}_lut_v22_at_k{topk}_kp"
            specs.append((stem_at, emit_dec_g2_v22_asm(
                stem_at, waves=w, topk=topk, use_slc_s=False, fast_c24=True, det_slot_store=False
            ), 80, 56, 8, 96))
            stem_det = f"dec_g2_w{w}_lut_v22_det_k{topk}_kp"
            specs.append((stem_det, emit_dec_g2_v22_asm(
                stem_det, waves=w, topk=topk, use_slc_s=True, fast_c24=True, det_slot_store=True
            ), 80, 56, 8, 96))

    # 9b. Global MXFP8 v22 (10): decoupled scale cache hint (slc_w=1, slc_s=0, 0-ULP exact!)
    for m_max in (8, 16):
        stem = f"mxfp8_nt1_4096x1280_w4_g1_m{m_max}_qrope_v22_kp"
        specs.append((stem, _drop_scale_slc(emit_mxfp8_v21_nt1_asm(
            stem, N=4096, K=1280, waves=4, grid_sp=1, m_max=m_max, fuse_qrope=True, decode="pkmul", pref2=True
        )), 56, 56, 4, 80))
        stem = f"mxfp8_nt1_1024x4096_w8_g1_m{m_max}_v22_kp"
        specs.append((stem, _drop_scale_slc(emit_mxfp8_v21_nt1_asm(
            stem, N=1024, K=4096, waves=8, grid_sp=1, m_max=m_max, decode="pkmul", pref2=True
        )), 40, 56, 4, 80))
        stem = f"mxfp8v2_5120x1024_w4_g1_m{m_max}_v22_kp"
        specs.append((stem, _drop_scale_slc(emit_mxfp8_v21_nt2_asm(
            stem, N=5120, K=1024, waves=4, grid_sp=1, m_max=m_max, decode="pkmul", unroll_max=5
        )), 40, 56, 8, 80))
        stem = f"mxfp8_nt1_576x5120_w4_g5_m{m_max}_fswiglu_v22_kp"
        specs.append((stem, _drop_scale_slc(emit_mxfp8_v21_nt1_asm(
            stem, N=576, K=5120, waves=4, grid_sp=5, m_max=m_max, decode="pkmul", pref2=True,
            fused_sk=True, fuse_swiglu=True
        )), 56, 56, 4, 80))
        stem = f"mxfp8_nt1_5120x288_w3_g1_m{m_max}_sig_v22_kp"
        specs.append((stem, _drop_scale_slc(emit_mxfp8_nt1_sig_v21_asm(
            stem, N=5120, K=288, waves=3, m_max=m_max
        )), 64, 56, 4, 80))

    # 9c. Zero-LDS Prepacked BF16 Router GEMM v22 (4): 0-ULP match to wk2_wn1_g8 v21!
    for E in (384, 128):
        for m_max in (8, 16):
            stem = f"bf16_p16_{E}x5120_wk2_g8_m{m_max}_f_v22_kp"
            specs.append((stem, emit_router_prepack_v22_asm(
                stem, N=E, K=5120, waves_k=2, grid_sp=8, m_max=m_max, use_slc=True
            ), 32, 48, 4, 72))

    # 10. Prefill MXFP4 MoE GEMM1 + GEMM2 AMDGCN kernels (6; 128 VGPR + 0 AGPR)
    from emit_moe_prefill import emit_mxfp4_prefill_g1_asm, emit_mxfp4_prefill_g2_asm

    for topk in (6, 3):
        stem = f"mxfp4_g1_l2swiz_k{topk}"
        specs.append((
            stem,
            emit_mxfp4_prefill_g1_asm(stem, topk=topk, swap_xy=True, wide_w9=False, decode="lut"),
            80, 128, 0, 64, False,
        ))
        stem = f"mxfp4_g2_w8_l2swiz_k{topk}"
        specs.append((
            stem,
            emit_mxfp4_prefill_g2_asm(
                stem, n_waves=8, use_atomic=False, topk=topk, swap_xy=True, slc_store=False, decode="perm"
            ),
            80, 128, 0, 80, False,
        ))
        stem = f"mxfp4_g2_w8_atomic_k{topk}_w19"
        specs.append((
            stem,
            emit_mxfp4_prefill_g2_asm(
                stem, n_waves=8, use_atomic=True, topk=topk, swap_xy=True, slc_store=False, decode="perm"
            ),
            80, 128, 0, 80, False,
        ))

    # 11. Wave C2 Universal Runtime-(M,N,K,stride) BF16 Decode MFMA (12) + Qwen4 FP8 / NemoChonk MXFP4 MoE (4)
    from emit_bf16_dyn_c2 import collect_bf16_dyn_c2_specs
    from emit_qwen4_moe_fp8_c2 import emit_all_qwen4_moe_fp8_c2
    from emit_nc_moe_mxfp4_c2 import emit_all_nc_moe_mxfp4_c2

    specs.extend(collect_bf16_dyn_c2_specs())

    q4_limits = {
        "q4_moe_fp8_g1_swiglu_h2048_kp": (56, 56, 0, 64),
        "q4_moe_fp8_g2_reduce_h2048_kp": (64, 56, 0, 72),
    }
    for stem, asm_src in emit_all_qwen4_moe_fp8_c2():
        ksz, mv, ma, ms = q4_limits[stem]
        specs.append((stem, asm_src, ksz, mv, ma, ms))

    nc_limits = {
        "nc_moe_mxfp4_w1_relu2_k768_kp":  (64, 56, 0, 64),
        "nc_moe_mxfp4_w2_reduce_n768_kp": (64, 56, 0, 72),
    }
    for stem, asm_src in emit_all_nc_moe_mxfp4_c2():
        ksz, mv, ma, ms = nc_limits[stem]
        specs.append((stem, asm_src, ksz, mv, ma, ms))

    # 12. Wave C3 Fused DSV4.1 Router+TopK / mHC+Sinkhorn (3) + Qwen4/NemoChonk LM-Head & HC Decode (6)
    from emit_dsv41_fused_c3 import collect_dsv41_fused_c3_specs
    from emit_q4_nc_decode_c3 import collect_q4_nc_decode_c3_specs

    specs.extend(collect_dsv41_fused_c3_specs())
    specs.extend(collect_q4_nc_decode_c3_specs())

    # 13. Wave C4 Long-Context MLA Indexer Logits T=1 & Multi-CTA Candidate Masking (2)
    from emit_dsv41_mla_c4 import collect_dsv41_mla_c4_specs

    specs.extend(collect_dsv41_mla_c4_specs())

    assert len(specs) == 151, (
        f"Expected 151 gfx90a AMDGCN kernels (44 v20 + 50 v21 + 24 v22 + 6 prefill MoE + 16 Wave C2 + 9 Wave C3 + 2 Wave C4), got {len(specs)}"
    )
    return specs


def _unpack_spec(item: tuple) -> tuple[str, str, int, int, int, int, bool]:
    if len(item) == 6:
        stem, asm_src, ksz, max_v_lim, max_a_lim, max_s_lim = item
        return stem, asm_src, ksz, max_v_lim, max_a_lim, max_s_lim, True
    stem, asm_src, ksz, max_v_lim, max_a_lim, max_s_lim, require_cov6_kp = item
    return stem, asm_src, ksz, max_v_lim, max_a_lim, max_s_lim, require_cov6_kp


def verify_asm_dir(asm_dir: str) -> int:
    """Verify 100% byte-for-byte parity between generated `.s` and checked-in `asm_dir/*.s`."""
    if not os.path.isdir(asm_dir):
        print(f"[build_mono_hsacos] FAIL: directory not found: {asm_dir}", file=sys.stderr)
        return 1

    specs = collect_all_mono_kernels()
    expected_files: set[str] = set()
    exact = 0
    missing: list[str] = []
    diffs: list[tuple[str, list[str]]] = []

    for item in specs:
        stem, asm_src, ksz, max_v_lim, max_a_lim, max_s_lim, require_cov6_kp = _unpack_spec(item)
        verify_asm_source(
            asm_src, stem, ksz, max_v_lim, max_a_lim, max_s_lim, require_cov6_kp=require_cov6_kp
        )
        fname = f"{stem}.s"
        expected_files.add(fname)
        repo_path = os.path.join(asm_dir, fname)
        if not os.path.isfile(repo_path):
            missing.append(fname)
            continue
        with open(repo_path, "rb") as f:
            repo_bytes = f.read()
        gen_bytes = asm_src.encode("utf-8")
        if repo_bytes == gen_bytes:
            exact += 1
        else:
            repo_text = repo_bytes.decode("utf-8", errors="replace")
            diff_lines = list(
                difflib.unified_diff(
                    gen_bytes.decode("utf-8").splitlines(keepends=True),
                    repo_text.splitlines(keepends=True),
                    fromfile=f"generated/{fname}",
                    tofile=f"checked_in/{fname}",
                    n=2,
                )
            )
            diffs.append((fname, diff_lines))

    disk_files = {fn for fn in os.listdir(asm_dir) if fn.endswith(".s")}
    extra = sorted(disk_files - expected_files)

    if not missing and not extra and not diffs:
        print(
            f"[build_mono_hsacos] VERIFY PASS: {exact}/{len(specs)} `.s` files match 100% byte-for-byte "
            f"(0 diff, 0 missing, 0 extra) in {asm_dir}",
            flush=True,
        )
        return 0

    print(
        f"[build_mono_hsacos] VERIFY FAIL in {asm_dir}: "
        f"exact={exact}/{len(specs)}, diff={len(diffs)}, missing={len(missing)}, extra={len(extra)}",
        file=sys.stderr,
    )
    for fn in missing:
        print(f"  MISSING in checked-in asm/: {fn}", file=sys.stderr)
    for fn in extra:
        print(f"  EXTRA (no generator in asm_gen/): {fn}", file=sys.stderr)
    for fn, dlines in diffs:
        print(f"  DIFF: {fn} ({len(dlines)} unified diff lines)", file=sys.stderr)
        for dl in dlines[:20]:
            sys.stderr.write("    " + dl)
        if len(dlines) > 20:
            print(f"    ... ({len(dlines) - 20} more diff lines)", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    verify_mode = "--verify-dir" in args
    dry_run = ("--dry-run" in args) or ("--emit-s" in args)
    pos_args = [a for a in args if not a.startswith("--")]

    if verify_mode:
        if not pos_args:
            print("Usage: python3 asm_gen/build_mono_hsacos.py --verify-dir <asm_dir>", file=sys.stderr)
            return 2
        return verify_asm_dir(pos_args[0])

    if pos_args:
        out_dir = pos_args[0]
    elif dry_run:
        out_dir = os.path.join(tempfile.gettempdir(), "dsv41_mono_hsaco_dry")
    else:
        print(
            "Usage: python3 asm_gen/build_mono_hsacos.py [--dry-run|--emit-s|--verify-dir] <out_dir>",
            file=sys.stderr,
        )
        return 2

    os.makedirs(out_dir, exist_ok=True)
    clang = lld = ""
    if not dry_run:
        clang, lld = find_llvm_tools()
        print(f"[build_mono_hsacos] Toolchain: clang++={clang}, ld.lld={lld}", flush=True)
    else:
        print(f"[build_mono_hsacos] --dry-run mode: emitting & verifying .s files in {out_dir}", flush=True)

    specs = collect_all_mono_kernels()

    def _build_one(item: tuple) -> str:
        stem, asm_src, ksz, max_v_lim, max_a_lim, max_s_lim, require_cov6_kp = _unpack_spec(item)
        max_v, max_a, max_s = verify_asm_source(
            asm_src, stem, ksz, max_v_lim, max_a_lim, max_s_lim, require_cov6_kp=require_cov6_kp
        )
        m_lds = re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", asm_src)
        lds_b = int(m_lds.group(1)) if m_lds else 0
        a_str = f"a{max_a}" if max_a >= 0 else "--"
        s_path = os.path.join(out_dir, f"{stem}.s")
        hsaco_path = os.path.join(out_dir, f"{stem}.hsaco")
        if dry_run:
            with open(s_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(asm_src)
            return (
                f"  [DRY-OK] {stem:46s} | {len(asm_src):6d} B | "
                f"max_v=v{max_v:3d} (<{max_v_lim:3d}), max_a={a_str:2s}, max_s=s{max_s:2d} (<{max_s_lim}), lds={lds_b:5d} B"
            )
        assemble_hsaco(asm_src, hsaco_path, s_path, clang=clang, lld=lld, mcpu="gfx90a")
        sz = os.path.getsize(hsaco_path)
        return (
            f"  [OK]     {stem:46s} | {sz:6d} B | "
            f"max_v=v{max_v:3d} (<{max_v_lim:3d}), max_a={a_str:2s}, max_s=s{max_s:2d} (<{max_s_lim}), lds={lds_b:5d} B"
        )

    max_workers = min(len(specs), max(4, (os.cpu_count() or 4) * 2))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_build_one, specs))

    for line in results:
        print(line, flush=True)

    mode = "verified .s (dry-run)" if dry_run else "assembled .hsaco"
    print(f"\n[build_mono_hsacos] SUCCESS: {len(results)}/{len(specs)} gfx90a AMDGCN kernels {mode} -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
