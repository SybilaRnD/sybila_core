.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl bf16_p16_384x5120_wk2_g8_m16_f_v22_kp
.p2align 8
.type bf16_p16_384x5120_wk2_g8_m16_f_v22_kp,@function
bf16_p16_384x5120_wk2_g8_m16_f_v22_kp:
    s_load_dwordx2 s[6:7],  s[4:5], 0x00
    s_load_dwordx4 s[8:11], s[4:5], 0x08
    s_load_dword   s12,     s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_mov_b32 s32, s13
    s_mov_b32 s33, s14
    s_mov_b32 s18, s12
    s_mov_b64 s[12:13], s[10:11]
    s_mov_b64 s[10:11], s[8:9]
    s_mov_b64 s[8:9],   s[6:7]
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lexit
    v_and_b32_e32 v40, 63, v0
    v_lshrrev_b32_e32 v45, 6, v0
    v_readfirstlane_b32 s34, v45
    v_and_b32_e32 v1, 15, v40
    v_lshrrev_b32_e32 v2, 4, v40
    v_lshlrev_b32_e32 v41, 4, v40
    v_and_b32_e32 v3, 7, v1
    v_lshl_add_u32 v43, v3, 3, v2
    v_add_u32_e32 v44, 4, v43
    v_lshlrev_b32_e32 v43, 2, v43
    v_lshlrev_b32_e32 v44, 2, v44
    s_mul_i32 s35, s33, 2
    s_add_u32 s35, s35, s34
    s_mul_i32 s36, s35, 10
    s_mul_i32 s37, s32, 160
    s_add_u32 s37, s37, s36
    s_lshl_b32 s37, s37, 10
    s_add_u32 s42, s10, s37
    s_addc_u32 s43, s11, 0
    s_lshl_b32 s38, s36, 6
    s_add_u32 s40, s8, s38
    s_addc_u32 s41, s9, 0
    v_lshrrev_b32_e32 v3, 3, v40
    v_and_b32_e32 v4, 7, v40
    v_mov_b32_e32 v5, 10240
    v_mad_u32_u24 v42, v3, v5, 0
    v_lshl_add_u32 v42, v4, 3, v42
    v_cmp_gt_u32_e64 s[60:61], s18, v3
    v_add_u32_e32 v5, 8, v3
    v_cmp_gt_u32_e64 s[64:65], s18, v5
    v_cmp_gt_u32_e64 s[66:67], 8, v1
    s_add_u32 s50, s40, 81920
    s_addc_u32 s51, s41, 0
    s_cmp_gt_u32 s18, 8
    s_cselect_b64 s[50:51], s[50:51], s[40:41]
    s_cselect_b64 s[64:65], s[64:65], s[60:61]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_mov_b32_e32 v27, 0
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    v_mov_b32_e32 v30, 0
    v_mov_b32_e32 v31, 0
    v_accvgpr_write_b32 a0, v24
    v_accvgpr_write_b32 a1, v24
    v_accvgpr_write_b32 a2, v24
    v_accvgpr_write_b32 a3, v24
    global_load_dwordx4 v[0:3], v41, s[42:43] offset:0 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[24:25], v42, s[40:41] offset:0
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[28:29], v42, s[50:51] offset:0
    s_mov_b64 exec, s[62:63]
    global_load_dwordx4 v[4:7], v41, s[42:43] offset:1024 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[26:27], v42, s[40:41] offset:64
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[30:31], v42, s[50:51] offset:64
    s_mov_b64 exec, s[62:63]
    global_load_dwordx4 v[8:11], v41, s[42:43] offset:2048 slc
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v43, v24
    ds_bpermute_b32 v13, v43, v25
    ds_bpermute_b32 v14, v44, v24
    ds_bpermute_b32 v15, v44, v25
    ds_bpermute_b32 v16, v43, v28
    ds_bpermute_b32 v17, v43, v29
    ds_bpermute_b32 v18, v44, v28
    ds_bpermute_b32 v19, v44, v29
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v16, v12, s[66:67]
    v_cndmask_b32_e64 v13, v17, v13, s[66:67]
    v_cndmask_b32_e64 v14, v18, v14, s[66:67]
    v_cndmask_b32_e64 v15, v19, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[0:1], a[0:3]
    s_nop 3
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[2:3], a[0:3]
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[24:25], v42, s[40:41] offset:128
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[28:29], v42, s[50:51] offset:128
    s_mov_b64 exec, s[62:63]
    global_load_dwordx4 v[0:3], v41, s[42:43] offset:3072 slc
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v43, v26
    ds_bpermute_b32 v13, v43, v27
    ds_bpermute_b32 v14, v44, v26
    ds_bpermute_b32 v15, v44, v27
    ds_bpermute_b32 v16, v43, v30
    ds_bpermute_b32 v17, v43, v31
    ds_bpermute_b32 v18, v44, v30
    ds_bpermute_b32 v19, v44, v31
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v16, v12, s[66:67]
    v_cndmask_b32_e64 v13, v17, v13, s[66:67]
    v_cndmask_b32_e64 v14, v18, v14, s[66:67]
    v_cndmask_b32_e64 v15, v19, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[4:5], a[0:3]
    s_nop 3
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[6:7], a[0:3]
    s_add_u32 s42, s42, 4096
    s_addc_u32 s43, s43, 0
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[26:27], v42, s[40:41] offset:192
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[30:31], v42, s[50:51] offset:192
    s_mov_b64 exec, s[62:63]
    global_load_dwordx4 v[4:7], v41, s[42:43] offset:0 slc
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v43, v24
    ds_bpermute_b32 v13, v43, v25
    ds_bpermute_b32 v14, v44, v24
    ds_bpermute_b32 v15, v44, v25
    ds_bpermute_b32 v16, v43, v28
    ds_bpermute_b32 v17, v43, v29
    ds_bpermute_b32 v18, v44, v28
    ds_bpermute_b32 v19, v44, v29
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v16, v12, s[66:67]
    v_cndmask_b32_e64 v13, v17, v13, s[66:67]
    v_cndmask_b32_e64 v14, v18, v14, s[66:67]
    v_cndmask_b32_e64 v15, v19, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    s_nop 3
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[10:11], a[0:3]
    s_add_u32 s40, s40, 256
    s_addc_u32 s41, s41, 0
    s_add_u32 s50, s50, 256
    s_addc_u32 s51, s51, 0
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[24:25], v42, s[40:41] offset:0
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[28:29], v42, s[50:51] offset:0
    s_mov_b64 exec, s[62:63]
    global_load_dwordx4 v[8:11], v41, s[42:43] offset:1024 slc
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v43, v26
    ds_bpermute_b32 v13, v43, v27
    ds_bpermute_b32 v14, v44, v26
    ds_bpermute_b32 v15, v44, v27
    ds_bpermute_b32 v16, v43, v30
    ds_bpermute_b32 v17, v43, v31
    ds_bpermute_b32 v18, v44, v30
    ds_bpermute_b32 v19, v44, v31
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v16, v12, s[66:67]
    v_cndmask_b32_e64 v13, v17, v13, s[66:67]
    v_cndmask_b32_e64 v14, v18, v14, s[66:67]
    v_cndmask_b32_e64 v15, v19, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[0:1], a[0:3]
    s_nop 3
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[2:3], a[0:3]
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[26:27], v42, s[40:41] offset:64
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[30:31], v42, s[50:51] offset:64
    s_mov_b64 exec, s[62:63]
    global_load_dwordx4 v[0:3], v41, s[42:43] offset:2048 slc
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v43, v24
    ds_bpermute_b32 v13, v43, v25
    ds_bpermute_b32 v14, v44, v24
    ds_bpermute_b32 v15, v44, v25
    ds_bpermute_b32 v16, v43, v28
    ds_bpermute_b32 v17, v43, v29
    ds_bpermute_b32 v18, v44, v28
    ds_bpermute_b32 v19, v44, v29
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v16, v12, s[66:67]
    v_cndmask_b32_e64 v13, v17, v13, s[66:67]
    v_cndmask_b32_e64 v14, v18, v14, s[66:67]
    v_cndmask_b32_e64 v15, v19, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[4:5], a[0:3]
    s_nop 3
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[6:7], a[0:3]
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[24:25], v42, s[40:41] offset:128
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[28:29], v42, s[50:51] offset:128
    s_mov_b64 exec, s[62:63]
    global_load_dwordx4 v[4:7], v41, s[42:43] offset:3072 slc
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v43, v26
    ds_bpermute_b32 v13, v43, v27
    ds_bpermute_b32 v14, v44, v26
    ds_bpermute_b32 v15, v44, v27
    ds_bpermute_b32 v16, v43, v30
    ds_bpermute_b32 v17, v43, v31
    ds_bpermute_b32 v18, v44, v30
    ds_bpermute_b32 v19, v44, v31
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v16, v12, s[66:67]
    v_cndmask_b32_e64 v13, v17, v13, s[66:67]
    v_cndmask_b32_e64 v14, v18, v14, s[66:67]
    v_cndmask_b32_e64 v15, v19, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    s_nop 3
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[10:11], a[0:3]
    s_add_u32 s42, s42, 4096
    s_addc_u32 s43, s43, 0
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[26:27], v42, s[40:41] offset:192
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[30:31], v42, s[50:51] offset:192
    s_mov_b64 exec, s[62:63]
    global_load_dwordx4 v[8:11], v41, s[42:43] offset:0 slc
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v43, v24
    ds_bpermute_b32 v13, v43, v25
    ds_bpermute_b32 v14, v44, v24
    ds_bpermute_b32 v15, v44, v25
    ds_bpermute_b32 v16, v43, v28
    ds_bpermute_b32 v17, v43, v29
    ds_bpermute_b32 v18, v44, v28
    ds_bpermute_b32 v19, v44, v29
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v16, v12, s[66:67]
    v_cndmask_b32_e64 v13, v17, v13, s[66:67]
    v_cndmask_b32_e64 v14, v18, v14, s[66:67]
    v_cndmask_b32_e64 v15, v19, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[0:1], a[0:3]
    s_nop 3
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[2:3], a[0:3]
    s_add_u32 s40, s40, 256
    s_addc_u32 s41, s41, 0
    s_add_u32 s50, s50, 256
    s_addc_u32 s51, s51, 0
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[24:25], v42, s[40:41] offset:0
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[28:29], v42, s[50:51] offset:0
    s_mov_b64 exec, s[62:63]
    global_load_dwordx4 v[0:3], v41, s[42:43] offset:1024 slc
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v43, v26
    ds_bpermute_b32 v13, v43, v27
    ds_bpermute_b32 v14, v44, v26
    ds_bpermute_b32 v15, v44, v27
    ds_bpermute_b32 v16, v43, v30
    ds_bpermute_b32 v17, v43, v31
    ds_bpermute_b32 v18, v44, v30
    ds_bpermute_b32 v19, v44, v31
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v16, v12, s[66:67]
    v_cndmask_b32_e64 v13, v17, v13, s[66:67]
    v_cndmask_b32_e64 v14, v18, v14, s[66:67]
    v_cndmask_b32_e64 v15, v19, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[4:5], a[0:3]
    s_nop 3
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[6:7], a[0:3]
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[26:27], v42, s[40:41] offset:64
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[30:31], v42, s[50:51] offset:64
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(3)
    ds_bpermute_b32 v12, v43, v24
    ds_bpermute_b32 v13, v43, v25
    ds_bpermute_b32 v14, v44, v24
    ds_bpermute_b32 v15, v44, v25
    ds_bpermute_b32 v16, v43, v28
    ds_bpermute_b32 v17, v43, v29
    ds_bpermute_b32 v18, v44, v28
    ds_bpermute_b32 v19, v44, v29
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v16, v12, s[66:67]
    v_cndmask_b32_e64 v13, v17, v13, s[66:67]
    v_cndmask_b32_e64 v14, v18, v14, s[66:67]
    v_cndmask_b32_e64 v15, v19, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    s_nop 3
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[10:11], a[0:3]
    s_waitcnt vmcnt(0)
    ds_bpermute_b32 v12, v43, v26
    ds_bpermute_b32 v13, v43, v27
    ds_bpermute_b32 v14, v44, v26
    ds_bpermute_b32 v15, v44, v27
    ds_bpermute_b32 v16, v43, v30
    ds_bpermute_b32 v17, v43, v31
    ds_bpermute_b32 v18, v44, v30
    ds_bpermute_b32 v19, v44, v31
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v16, v12, s[66:67]
    v_cndmask_b32_e64 v13, v17, v13, s[66:67]
    v_cndmask_b32_e64 v14, v18, v14, s[66:67]
    v_cndmask_b32_e64 v15, v19, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[0:1], a[0:3]
    s_nop 3
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[2:3], a[0:3]
    s_nop 15
    s_nop 3
    v_accvgpr_read_b32 v20, a0
    v_accvgpr_read_b32 v21, a1
    v_accvgpr_read_b32 v22, a2
    v_accvgpr_read_b32 v23, a3
    v_lshlrev_b32_e32 v10, 10, v45
    v_lshl_add_u32 v10, v40, 2, v10
    v_lshlrev_b32_e32 v11, 2, v40
    ds_write_b32 v10, v20 offset:0
    ds_write_b32 v10, v21 offset:256
    ds_write_b32 v10, v22 offset:512
    ds_write_b32 v10, v23 offset:768
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s34, 0
    s_cbranch_scc0 .Lexit
    ds_read_b32 v12, v11 offset:1024
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v20, v20, v12
    ds_read_b32 v12, v11 offset:1280
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v21, v21, v12
    ds_read_b32 v12, v11 offset:1536
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v22, v22, v12
    ds_read_b32 v12, v11 offset:1792
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v23, v23, v12
    v_and_b32_e32 v1, 15, v40
    v_lshrrev_b32_e32 v2, 4, v40
    s_mul_i32 s39, s18, 384
    s_mul_i32 s39, s39, s33
    s_lshl_b32 s38, s32, 4
    s_add_u32 s39, s39, s38
    s_lshl_b32 s39, s39, 2
    s_add_u32 s40, s12, s39
    s_addc_u32 s41, s13, 0
    v_lshlrev_b32_e32 v3, 2, v1
    v_lshlrev_b32_e32 v2, 2, v2
    v_mov_b32_e32 v4, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 1536
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_dword v6, v20, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 1, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 1536
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_dword v6, v21, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 2, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 1536
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_dword v6, v22, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 3, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 1536
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_dword v6, v23, s[40:41]
    s_mov_b64 exec, s[62:63]
.Lexit:
    s_endpgm
.Lfunc_end_bf16_p16_384x5120_wk2_g8_m16_f_v22_kp:
    .size bf16_p16_384x5120_wk2_g8_m16_f_v22_kp, .Lfunc_end_bf16_p16_384x5120_wk2_g8_m16_f_v22_kp-bf16_p16_384x5120_wk2_g8_m16_f_v22_kp

.rodata
.p2align 6
.amdhsa_kernel bf16_p16_384x5120_wk2_g8_m16_f_v22_kp
    .amdhsa_group_segment_fixed_size 2048
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 32
    .amdhsa_user_sgpr_count 13
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_kernarg_preload_length 7
    .amdhsa_user_sgpr_kernarg_preload_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 1
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 52
    .amdhsa_next_free_sgpr 72
    .amdhsa_accum_offset 48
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
    .group_segment_fixed_size: 2048
    .kernarg_segment_align: 8
    .kernarg_segment_size: 32
    .max_flat_workgroup_size: 128
    .name: bf16_p16_384x5120_wk2_g8_m16_f_v22_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 72
    .symbol: bf16_p16_384x5120_wk2_g8_m16_f_v22_kp.kd
    .vgpr_count: 52
    .agpr_count: 4
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
