.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl dsv41_c4_mla_mask_cand_kp
.p2align 8
.type dsv41_c4_mla_mask_cand_kp,@function
dsv41_c4_mla_mask_cand_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    v_mov_b32_e32     v4, v0
    v_and_b32_e32     v5, 63, v4
    v_lshrrev_b32_e32 v6, 6, v4
    s_lshl_b32 s34, s16, 2
    s_load_dword s18, s[8:9], s34
    v_readfirstlane_b32 s21, v6
    s_waitcnt lgkmcnt(0)
    s_cmp_le_i32 s18, 0
    s_cbranch_scc1 .Lexit
    s_cmp_eq_u32 s13, 0
    s_cbranch_scc0 .Llive_ok
    s_min_u32 s18, s18, s12
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lexit
.Llive_ok:
    s_sub_u32  s19, s18, 1
    s_lshr_b32 s19, s19, 3
    s_add_u32  s19, s19, 1
    s_min_u32  s19, s19, 131072
    s_add_u32  s20, s19, 31
    s_lshr_b32 s20, s20, 5
    s_lshl_b32 s34, s17, 2
    s_cmp_lt_u32 s34, s20
    s_cbranch_scc0 .Lexit
    v_mov_b32_e32 v0, 0
    v_mov_b32_e32 v1, 0
    v_mov_b32_e32 v2, 0
    v_mov_b32_e32 v3, 0
    s_add_u32  s35, s20, 3
    s_and_b32  s35, s35, -4
    s_lshl_b32 s35, s35, 2
    v_lshlrev_b32_e32 v10, 4, v4
    s_mov_b32 s31, 0
.Lzero_loop:
    v_add_u32_e32 v11, s31, v10
    v_cmp_gt_u32_e32 vcc, s35, v11
    s_and_saveexec_b64 s[32:33], vcc
    ds_write_b128 v11, v[0:3] offset:0
    s_mov_b64 exec, s[32:33]
    s_add_u32 s31, s31, 4096
    s_cmp_lt_u32 s31, s35
    s_cbranch_scc1 .Lzero_loop
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_mul_i32    s34, s16, s14
    s_mul_hi_u32 s35, s16, s14
    s_lshr_b32   s36, s34, 30
    s_lshl_b32   s35, s35, 2
    s_or_b32     s35, s35, s36
    s_lshl_b32   s34, s34, 2
    s_add_u32    s24, s10, s34
    s_addc_u32   s25, s11, s35
    v_mov_b32_e32 v12, 1
    s_mov_b32 s31, 0
.Lcand_loop:
    v_add_u32_e32 v10, s31, v4
    v_cmp_gt_u32_e32 vcc, s14, v10
    s_and_saveexec_b64 s[32:33], vcc
    v_lshlrev_b32_e32 v11, 2, v10
    global_load_dword v13, v11, s[24:25]
    s_waitcnt vmcnt(0)
    v_cmp_gt_u32_e32 vcc, s19, v13
    s_and_b64 exec, exec, vcc
    v_lshrrev_b32_e32 v14, 5, v13
    v_lshlrev_b32_e32 v14, 2, v14
    v_and_b32_e32     v15, 31, v13
    v_lshlrev_b32_e32 v15, v15, v12
    ds_or_b32 v14, v15
    s_mov_b64 exec, s[32:33]
    s_add_u32 s31, s31, 256
    s_cmp_lt_u32 s31, s14
    s_cbranch_scc1 .Lcand_loop
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_mul_i32    s34, s16, s12
    s_mul_hi_u32 s35, s16, s12
    s_mul_i32    s36, s16, s13
    s_add_u32    s35, s35, s36
    s_lshr_b32   s36, s34, 30
    s_lshl_b32   s35, s35, 2
    s_or_b32     s35, s35, s36
    s_lshl_b32   s34, s34, 2
    s_add_u32    s26, s6, s34
    s_addc_u32   s27, s7, s35
    s_mov_b32 s34, 0xFF800000
    v_mov_b32_e32 v0, s34
    v_mov_b32_e32 v1, s34
    v_mov_b32_e32 v2, s34
    v_mov_b32_e32 v3, s34
    v_lshrrev_b32_e32 v10, 1, v5
    v_lshlrev_b32_e32 v7, v10, v12
    v_lshlrev_b32_e32 v8, 4, v5
    v_lshlrev_b32_e32 v9, 2, v5
    s_lshl_b32 s22, s17, 2
    s_add_u32  s22, s22, s21
    s_lshl_b32 s23, s15, 2
.Lmask_loop:
    s_cmp_lt_u32 s22, s20
    s_cbranch_scc0 .Lmask_done
    s_lshl_b32 s34, s22, 2
    v_mov_b32_e32 v10, s34
    ds_read_b32 v11, v10 offset:0
    s_waitcnt lgkmcnt(0)
    v_readfirstlane_b32 s30, v11
    s_cmp_eq_u32 s30, -1
    s_cbranch_scc1 .Lmask_next
    v_and_b32_e32    v10, s30, v7
    v_cmp_eq_u32_e32 vcc, 0, v10
    s_lshl_b32 s34, s22, 10
    s_add_u32  s28, s26, s34
    s_addc_u32 s29, s27, 0
    s_lshl_b32 s35, s22, 8
    s_sub_u32  s36, s18, s35
    s_cmp_lt_u32 s36, 256
    s_cbranch_scc1 .Lmask_tail
    s_and_saveexec_b64 s[32:33], vcc
    global_store_dwordx4 v8, v[0:3], s[28:29]
    s_mov_b64 exec, s[32:33]
    s_branch .Lmask_next
.Lmask_tail:
    s_and_saveexec_b64 s[32:33], vcc
    v_mov_b32_e32 v10, v9
    v_cmp_gt_u32_e32 vcc, s36, v10
    s_and_saveexec_b64 s[38:39], vcc
    global_store_dword v8, v0, s[28:29] offset:0
    s_mov_b64 exec, s[38:39]
    v_add_u32_e32 v10, 1, v9
    v_cmp_gt_u32_e32 vcc, s36, v10
    s_and_saveexec_b64 s[38:39], vcc
    global_store_dword v8, v0, s[28:29] offset:4
    s_mov_b64 exec, s[38:39]
    v_add_u32_e32 v10, 2, v9
    v_cmp_gt_u32_e32 vcc, s36, v10
    s_and_saveexec_b64 s[38:39], vcc
    global_store_dword v8, v0, s[28:29] offset:8
    s_mov_b64 exec, s[38:39]
    v_add_u32_e32 v10, 3, v9
    v_cmp_gt_u32_e32 vcc, s36, v10
    s_and_saveexec_b64 s[38:39], vcc
    global_store_dword v8, v0, s[28:29] offset:12
    s_mov_b64 exec, s[38:39]
    s_mov_b64 exec, s[32:33]
.Lmask_next:
    s_add_u32 s22, s22, s23
    s_branch .Lmask_loop
.Lmask_done:
    s_waitcnt vmcnt(0)
.Lexit:
    s_endpgm
.Lfunc_end_dsv41_c4_mla_mask_cand_kp:
    .size dsv41_c4_mla_mask_cand_kp, .Lfunc_end_dsv41_c4_mla_mask_cand_kp-dsv41_c4_mla_mask_cand_kp

.rodata
.p2align 6
.amdhsa_kernel dsv41_c4_mla_mask_cand_kp
    .amdhsa_group_segment_fixed_size 16384
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 40
    .amdhsa_user_sgpr_count 16
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_kernarg_preload_length 10
    .amdhsa_user_sgpr_kernarg_preload_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 1
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 16
    .amdhsa_next_free_sgpr 48
    .amdhsa_accum_offset 16
    .amdhsa_reserve_vcc 1
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .offset: 0
        .size: 8
        .value_kind: global_buffer
        .address_space: global
      - .offset: 8
        .size: 8
        .value_kind: global_buffer
        .address_space: global
      - .offset: 16
        .size: 8
        .value_kind: global_buffer
        .address_space: global
      - .offset: 24
        .size: 8
        .value_kind: by_value
      - .offset: 32
        .size: 4
        .value_kind: by_value
      - .offset: 36
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 16384
    .kernarg_segment_align: 8
    .kernarg_segment_size: 40
    .max_flat_workgroup_size: 256
    .name: dsv41_c4_mla_mask_cand_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 48
    .symbol: dsv41_c4_mla_mask_cand_kp.kd
    .vgpr_count: 16
    .agpr_count: 0
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
