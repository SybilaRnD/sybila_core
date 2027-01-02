.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl bf16_dyn_m16_wk4_b_kp
.p2align 8
.type bf16_dyn_m16_wk4_b_kp,@function
bf16_dyn_m16_wk4_b_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_load_dword s20, s[4:5], 0x28
    s_mov_b32 s32, s16
    s_mov_b32 s18, s12
    s_mov_b32 s19, s13
    s_mov_b32 s22, s14
    s_mov_b32 s23, s15
    s_mov_b64 s[12:13], s[10:11]
    s_mov_b64 s[10:11], s[8:9]
    s_mov_b64 s[8:9],   s[6:7]
    s_waitcnt lgkmcnt(0)
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lexit
    s_lshl_b32 s38, s32, 4
    s_cmp_ge_u32 s38, s19
    s_cbranch_scc1 .Lexit
    s_lshr_b32 s26, s22, 6
    s_lshr_b32 s58, s26, 2
    s_cmp_eq_u32 s58, 0
    s_cbranch_scc1 .Lexit
    v_and_b32_e32 v32, 63, v0
    v_lshrrev_b32_e32 v33, 6, v0
    v_readfirstlane_b32 s34, v33
    v_and_b32_e32 v34, 15, v32
    v_lshrrev_b32_e32 v35, 4, v32
    v_lshrrev_b32_e32 v1, 3, v32
    v_and_b32_e32 v2, 7, v32
    s_lshl_b32 s27, s58, 7
    s_mul_i32 s28, s34, s27
    s_mul_hi_u32 s29, s34, s27
    s_lshl_b32 s24, s22, 1
    s_mul_i32 s30, s38, s24
    s_mul_hi_u32 s31, s38, s24
    s_add_u32 s40, s10, s30
    s_addc_u32 s41, s11, s31
    s_add_u32 s40, s40, s28
    s_addc_u32 s41, s41, s29
    s_lshl_b32 s30, s22, 4
    s_lshr_b32 s31, s22, 28
    s_add_u32 s42, s40, s30
    s_addc_u32 s43, s41, s31
    v_mul_lo_u32 v36, v1, s24
    v_lshl_add_u32 v36, v2, 4, v36
    s_lshl_b32 s25, s23, 1
    s_lshl_b32 s30, s20, 1
    s_lshr_b32 s31, s20, 31
    s_add_u32 s44, s8, s30
    s_addc_u32 s45, s9, s31
    s_add_u32 s44, s44, s28
    s_addc_u32 s45, s45, s29
    v_mul_lo_u32 v37, v1, s25
    v_lshl_add_u32 v37, v2, 4, v37
    v_cmp_gt_u32_e64 s[60:61], s18, v1
    v_add_u32_e32 v5, 8, v1
    v_cmp_gt_u32_e64 s[64:65], s18, v5
    s_lshl_b32 s30, s23, 4
    s_lshr_b32 s31, s23, 28
    s_add_u32 s46, s44, s30
    s_addc_u32 s47, s45, s31
    s_cmp_gt_u32 s18, 8
    s_cselect_b64 s[46:47], s[46:47], s[44:45]
    s_cselect_b64 s[64:65], s[64:65], s[60:61]
    v_mov_b32_e32 v3, 144
    s_mul_i32 s48, s34, 4608
    v_mad_u32_u24 v38, v1, v3, s48
    v_lshl_add_u32 v38, v2, 4, v38
    v_add_u32_e32 v39, 2304, v38
    v_mad_u32_u24 v40, v34, v3, s48
    v_lshl_add_u32 v40, v35, 3, v40
    v_add_u32_e32 v41, 2304, v40
    v_mov_b32_e32 v16, 0
    v_mov_b32_e32 v17, 0
    v_mov_b32_e32 v18, 0
    v_mov_b32_e32 v19, 0
    v_mov_b32_e32 v20, 0
    v_mov_b32_e32 v21, 0
    v_mov_b32_e32 v22, 0
    v_mov_b32_e32 v23, 0
    v_mov_b32_e32 v44, 0
    v_mov_b32_e32 v45, 0
    v_mov_b32_e32 v46, 0
    v_mov_b32_e32 v47, 0
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_mov_b32_e32 v50, 0
    v_mov_b32_e32 v51, 0
    v_accvgpr_write_b32 a0, v16
    v_accvgpr_write_b32 a1, v16
    v_accvgpr_write_b32 a2, v16
    v_accvgpr_write_b32 a3, v16
    global_load_dwordx4 v[0:3], v36, s[40:41] offset:0 slc
    global_load_dwordx4 v[4:7], v36, s[42:43] offset:0 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[16:19], v37, s[44:45] offset:0
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx4 v[44:47], v37, s[46:47] offset:0
    s_mov_b64 exec, s[62:63]
    s_cmp_eq_u32 s58, 1
    s_cbranch_scc1 .Lk64_last_even
.Lk64_loop:
    global_load_dwordx4 v[8:11], v36, s[40:41] offset:128 slc
    global_load_dwordx4 v[12:15], v36, s[42:43] offset:128 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[20:23], v37, s[44:45] offset:128
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx4 v[48:51], v37, s[46:47] offset:128
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_write_b128 v38, v[0:3] offset:0
    ds_write_b128 v38, v[4:7] offset:1152
    ds_write_b128 v39, v[16:19] offset:0
    ds_write_b128 v39, v[44:47] offset:1152
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v41 offset:0
    ds_read_b64 v[26:27], v40 offset:0
    ds_read_b64 v[28:29], v41 offset:32
    ds_read_b64 v[30:31], v40 offset:32
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    ds_read_b64 v[24:25], v41 offset:64
    ds_read_b64 v[26:27], v40 offset:64
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_nop 3
    ds_read_b64 v[28:29], v41 offset:96
    ds_read_b64 v[30:31], v40 offset:96
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_add_u32 s40, s40, 256
    s_addc_u32 s41, s41, 0
    s_add_u32 s42, s42, 256
    s_addc_u32 s43, s43, 0
    s_add_u32 s44, s44, 256
    s_addc_u32 s45, s45, 0
    s_add_u32 s46, s46, 256
    s_addc_u32 s47, s47, 0
    s_sub_u32 s58, s58, 2
    s_cmp_eq_u32 s58, 0
    s_cbranch_scc1 .Lk64_last_odd
    global_load_dwordx4 v[0:3], v36, s[40:41] offset:0 slc
    global_load_dwordx4 v[4:7], v36, s[42:43] offset:0 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[16:19], v37, s[44:45] offset:0
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx4 v[44:47], v37, s[46:47] offset:0
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_write_b128 v38, v[8:11] offset:0
    ds_write_b128 v38, v[12:15] offset:1152
    ds_write_b128 v39, v[20:23] offset:0
    ds_write_b128 v39, v[48:51] offset:1152
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v41 offset:0
    ds_read_b64 v[26:27], v40 offset:0
    ds_read_b64 v[28:29], v41 offset:32
    ds_read_b64 v[30:31], v40 offset:32
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    ds_read_b64 v[24:25], v41 offset:64
    ds_read_b64 v[26:27], v40 offset:64
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_nop 3
    ds_read_b64 v[28:29], v41 offset:96
    ds_read_b64 v[30:31], v40 offset:96
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_cmp_gt_u32 s58, 1
    s_cbranch_scc1 .Lk64_loop
.Lk64_last_even:
    s_waitcnt vmcnt(0)
    ds_write_b128 v38, v[0:3] offset:0
    ds_write_b128 v38, v[4:7] offset:1152
    ds_write_b128 v39, v[16:19] offset:0
    ds_write_b128 v39, v[44:47] offset:1152
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v41 offset:0
    ds_read_b64 v[26:27], v40 offset:0
    ds_read_b64 v[28:29], v41 offset:32
    ds_read_b64 v[30:31], v40 offset:32
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    ds_read_b64 v[24:25], v41 offset:64
    ds_read_b64 v[26:27], v40 offset:64
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_nop 3
    ds_read_b64 v[28:29], v41 offset:96
    ds_read_b64 v[30:31], v40 offset:96
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_branch .Lk64_done
.Lk64_last_odd:
    s_waitcnt vmcnt(0)
    ds_write_b128 v38, v[8:11] offset:0
    ds_write_b128 v38, v[12:15] offset:1152
    ds_write_b128 v39, v[20:23] offset:0
    ds_write_b128 v39, v[48:51] offset:1152
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v41 offset:0
    ds_read_b64 v[26:27], v40 offset:0
    ds_read_b64 v[28:29], v41 offset:32
    ds_read_b64 v[30:31], v40 offset:32
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    ds_read_b64 v[24:25], v41 offset:64
    ds_read_b64 v[26:27], v40 offset:64
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_nop 3
    ds_read_b64 v[28:29], v41 offset:96
    ds_read_b64 v[30:31], v40 offset:96
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
.Lk64_done:
    s_nop 15
    s_nop 3
    v_accvgpr_read_b32 v20, a0
    v_accvgpr_read_b32 v21, a1
    v_accvgpr_read_b32 v22, a2
    v_accvgpr_read_b32 v23, a3
    s_barrier
    v_lshlrev_b32_e32 v1, 10, v33
    v_lshl_add_u32 v1, v32, 2, v1
    ds_write_b32 v1, v20 offset:0
    ds_write_b32 v1, v21 offset:256
    ds_write_b32 v1, v22 offset:512
    ds_write_b32 v1, v23 offset:768
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s34, 0
    s_cbranch_scc0 .Lexit
    v_lshlrev_b32_e32 v1, 2, v32
    ds_read_b32 v12, v1 offset:1024
    ds_read_b32 v13, v1 offset:2048
    ds_read_b32 v14, v1 offset:3072
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v20, v20, v12
    v_add_f32_e32 v20, v20, v13
    v_add_f32_e32 v20, v20, v14
    ds_read_b32 v12, v1 offset:1280
    ds_read_b32 v13, v1 offset:2304
    ds_read_b32 v14, v1 offset:3328
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v21, v21, v12
    v_add_f32_e32 v21, v21, v13
    v_add_f32_e32 v21, v21, v14
    ds_read_b32 v12, v1 offset:1536
    ds_read_b32 v13, v1 offset:2560
    ds_read_b32 v14, v1 offset:3584
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v22, v22, v12
    v_add_f32_e32 v22, v22, v13
    v_add_f32_e32 v22, v22, v14
    ds_read_b32 v12, v1 offset:1792
    ds_read_b32 v13, v1 offset:2816
    ds_read_b32 v14, v1 offset:3840
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v23, v23, v12
    v_add_f32_e32 v23, v23, v13
    v_add_f32_e32 v23, v23, v14
    v_lshlrev_b32_e32 v2, 2, v35
    s_mov_b32 s48, 0x7fff
    s_mov_b32 s50, 0x7fffffff
    s_mov_b32 s51, 0x7f800000
    s_lshl_b32 s40, s38, 1
    s_lshr_b32 s41, s38, 31
    s_add_u32 s40, s12, s40
    s_addc_u32 s41, s13, s41
    s_lshl_b32 s42, s19, 1
    v_lshlrev_b32_e32 v3, 1, v34
    v_mov_b32_e32 v4, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_bfe_u32 v5, v20, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v20, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_and_b32_e32 v7, s50, v20
    v_cmp_gt_u32_e64 s[52:53], v7, s51
    v_lshrrev_b32_e32 v8, 16, v20
    v_or_b32_e32 v8, 64, v8
    v_cndmask_b32_e64 v5, v5, v8, s[52:53]
    v_mul_lo_u32 v6, v4, s42
    v_add_u32_e32 v6, v3, v6
    global_store_short v6, v5, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 1, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_bfe_u32 v5, v21, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v21, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_and_b32_e32 v7, s50, v21
    v_cmp_gt_u32_e64 s[52:53], v7, s51
    v_lshrrev_b32_e32 v8, 16, v21
    v_or_b32_e32 v8, 64, v8
    v_cndmask_b32_e64 v5, v5, v8, s[52:53]
    v_mul_lo_u32 v6, v4, s42
    v_add_u32_e32 v6, v3, v6
    global_store_short v6, v5, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 2, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_bfe_u32 v5, v22, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v22, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_and_b32_e32 v7, s50, v22
    v_cmp_gt_u32_e64 s[52:53], v7, s51
    v_lshrrev_b32_e32 v8, 16, v22
    v_or_b32_e32 v8, 64, v8
    v_cndmask_b32_e64 v5, v5, v8, s[52:53]
    v_mul_lo_u32 v6, v4, s42
    v_add_u32_e32 v6, v3, v6
    global_store_short v6, v5, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 3, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_bfe_u32 v5, v23, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v23, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_and_b32_e32 v7, s50, v23
    v_cmp_gt_u32_e64 s[52:53], v7, s51
    v_lshrrev_b32_e32 v8, 16, v23
    v_or_b32_e32 v8, 64, v8
    v_cndmask_b32_e64 v5, v5, v8, s[52:53]
    v_mul_lo_u32 v6, v4, s42
    v_add_u32_e32 v6, v3, v6
    global_store_short v6, v5, s[40:41]
    s_mov_b64 exec, s[62:63]
.Lexit:
    s_endpgm
.Lfunc_end_bf16_dyn_m16_wk4_b_kp:
    .size bf16_dyn_m16_wk4_b_kp, .Lfunc_end_bf16_dyn_m16_wk4_b_kp-bf16_dyn_m16_wk4_b_kp

.rodata
.p2align 6
.amdhsa_kernel bf16_dyn_m16_wk4_b_kp
    .amdhsa_group_segment_fixed_size 18432
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 48
    .amdhsa_user_sgpr_count 16
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_kernarg_preload_length 10
    .amdhsa_user_sgpr_kernarg_preload_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 0
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 56
    .amdhsa_next_free_sgpr 72
    .amdhsa_accum_offset 52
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
        .size: 4
        .value_kind: by_value
      - .offset: 28
        .size: 4
        .value_kind: by_value
      - .offset: 32
        .size: 4
        .value_kind: by_value
      - .offset: 36
        .size: 4
        .value_kind: by_value
      - .offset: 40
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 18432
    .kernarg_segment_align: 8
    .kernarg_segment_size: 48
    .max_flat_workgroup_size: 256
    .name: bf16_dyn_m16_wk4_b_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 72
    .symbol: bf16_dyn_m16_wk4_b_kp.kd
    .vgpr_count: 56
    .agpr_count: 4
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
