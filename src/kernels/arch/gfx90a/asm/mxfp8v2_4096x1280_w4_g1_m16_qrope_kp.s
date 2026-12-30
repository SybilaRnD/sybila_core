.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl mxfp8v2_4096x1280_w4_g1_m16_qrope_kp
.p2align 8
.type mxfp8v2_4096x1280_w4_g1_m16_qrope_kp,@function
mxfp8v2_4096x1280_w4_g1_m16_qrope_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_mov_b64 s[24:25], s[4:5]
    s_mov_b32 s32, s16
    s_mov_b32 s33, 0
    s_mov_b32 s19, s15
    s_mov_b32 s18, s14
    s_mov_b64 s[14:15], s[12:13]
    s_mov_b64 s[12:13], s[10:11]
    s_mov_b64 s[10:11], s[8:9]
    s_mov_b64 s[8:9],   s[6:7]
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lexit
    v_and_b32_e32 v32, 63, v0
    v_lshrrev_b32_e32 v33, 6, v0
    v_readfirstlane_b32 s34, v33
    v_and_b32_e32 v34, 15, v32
    v_lshrrev_b32_e32 v35, 4, v32
    s_mul_i32 s35, s33, 4
    s_add_u32 s35, s35, s34
    s_mul_i32 s36, s35, 10
    s_mul_i32 s37, s32, 40
    s_add_u32 s37, s37, s36
    s_lshl_b32 s38, s37, 10
    s_add_u32 s42, s10, s38
    s_addc_u32 s43, s11, 0
    v_lshlrev_b32_e32 v36, 4, v32
    s_lshl_b32 s38, s37, 5
    s_add_u32 s50, s12, s38
    s_addc_u32 s51, s13, 0
    v_lshlrev_b32_e32 v37, 1, v34
    s_lshl_b32 s38, s36, 6
    s_add_u32 s40, s8, s38
    s_addc_u32 s41, s9, 0
    v_lshrrev_b32_e32 v1, 3, v32
    v_and_b32_e32 v2, 7, v32
    v_mov_b32_e32 v3, 2560
    v_mad_u32_u24 v40, v1, v3, 0
    v_lshl_add_u32 v40, v2, 3, v40
    v_cmp_gt_u32_e64 s[60:61], s18, v1
    v_cmp_gt_u32_e64 s[56:57], s18, v34
    v_add_u32_e32 v5, 8, v1
    v_cmp_gt_u32_e64 s[64:65], s18, v5
    v_cmp_gt_u32_e64 s[66:67], 8, v34
    s_add_u32 s70, s40, 20480
    s_addc_u32 s71, s41, 0
    s_cmp_gt_u32 s18, 8
    s_cselect_b64 s[70:71], s[70:71], s[40:41]
    s_cselect_b64 s[64:65], s[64:65], s[60:61]
    v_and_b32_e32 v1, 7, v34
    v_lshl_add_u32 v50, v1, 3, v35
    v_add_u32_e32 v51, 4, v50
    v_lshlrev_b32_e32 v50, 2, v50
    v_lshlrev_b32_e32 v51, 2, v51
    s_mov_b32 s44, 0x80000000
    s_mov_b32 s45, 0x07F00000
    s_mov_b32 s46, 0x07060302
    s_mov_b32 s48, 0x7B800000
    s_mov_b32 s49, 0x7B800000
    v_mov_b32_e32 v46, 0x00400000
    v_mov_b32_e32 v47, 0x7FC00000
    v_mov_b32_e32 v8, 0
    v_mov_b32_e32 v9, 0
    v_mov_b32_e32 v10, 0
    v_mov_b32_e32 v11, 0
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    v_mov_b32_e32 v20, 0
    v_mov_b32_e32 v21, 0
    v_mov_b32_e32 v22, 0
    v_mov_b32_e32 v23, 0
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_mov_b32_e32 v27, 0
    v_mov_b32_e32 v52, 0
    v_mov_b32_e32 v53, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    v_mov_b32_e32 v54, 0
    v_mov_b32_e32 v55, 0
    global_load_dwordx4 v[0:3], v36, s[42:43] slc
    global_load_ushort v30, v37, s[50:51] slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[8:9], v40, s[40:41] offset:0
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[38:39], v40, s[70:71] offset:0
    s_mov_b64 exec, s[62:63]
    global_load_dwordx4 v[4:7], v36, s[42:43] offset:1024 slc
    global_load_ushort v31, v37, s[50:51] offset:32 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[10:11], v40, s[40:41] offset:64
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[54:55], v40, s[70:71] offset:64
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v50, v8
    ds_bpermute_b32 v13, v50, v9
    ds_bpermute_b32 v14, v51, v8
    ds_bpermute_b32 v15, v51, v9
    ds_bpermute_b32 v16, v50, v38
    ds_bpermute_b32 v17, v50, v39
    ds_bpermute_b32 v18, v51, v38
    ds_bpermute_b32 v19, v51, v39
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], s[56:57], s[66:67]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, v16
    v_mov_b32_e32 v13, v17
    v_mov_b32_e32 v14, v18
    v_mov_b32_e32 v15, v19
    s_mov_b64 exec, s[62:63]
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_mov_b64 exec, s[62:63]
    v_lshlrev_b32_e32 v28, 24, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v0
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v0
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v0
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v0
    v_lshrrev_b32_e32 v28, 4, v0
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
    v_lshlrev_b32_e32 v28, 24, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v2
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v2
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v2
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v2
    v_lshrrev_b32_e32 v28, 4, v2
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[12:13], v[44:45], 0
    v_lshlrev_b32_e32 v28, 24, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v1
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v1
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v1
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v1
    v_lshrrev_b32_e32 v28, 4, v1
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_and_b32_e32 v28, 255, v30
    v_lshlrev_b32_e32 v52, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[42:43], a[0:3]
    v_lshlrev_b32_e32 v28, 24, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v3
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v3
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v3
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v3
    v_lshrrev_b32_e32 v28, 4, v3
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshrrev_b32_e32 v28, 8, v30
    v_lshlrev_b32_e32 v53, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v53, v53, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v53, v53, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[14:15], v[44:45], a[4:7]
    global_load_dwordx4 v[0:3], v36, s[42:43] offset:2048 slc
    global_load_ushort v30, v37, s[50:51] offset:64 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[8:9], v40, s[40:41] offset:128
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[38:39], v40, s[70:71] offset:128
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v50, v10
    ds_bpermute_b32 v13, v50, v11
    ds_bpermute_b32 v14, v51, v10
    ds_bpermute_b32 v15, v51, v11
    ds_bpermute_b32 v16, v50, v54
    ds_bpermute_b32 v17, v50, v55
    ds_bpermute_b32 v18, v51, v54
    ds_bpermute_b32 v19, v51, v55
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], s[56:57], s[66:67]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, v16
    v_mov_b32_e32 v13, v17
    v_mov_b32_e32 v14, v18
    v_mov_b32_e32 v15, v19
    s_mov_b64 exec, s[62:63]
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_mov_b64 exec, s[62:63]
    v_lshlrev_b32_e32 v28, 24, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v4
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v4
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v4
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v4
    v_lshrrev_b32_e32 v28, 4, v4
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_mov_b32_e32 v48, v52
    v_mov_b32_e32 v49, v52
    v_accvgpr_read_b32 v16, a0
    v_accvgpr_read_b32 v17, a1
    v_accvgpr_read_b32 v18, a2
    v_accvgpr_read_b32 v19, a3
    v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]
    v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
    v_lshlrev_b32_e32 v28, 24, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v6
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v6
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v6
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v6
    v_lshrrev_b32_e32 v28, 4, v6
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_mov_b32_e32 v48, v53
    v_mov_b32_e32 v49, v53
    v_accvgpr_read_b32 v16, a4
    v_accvgpr_read_b32 v17, a5
    v_accvgpr_read_b32 v18, a6
    v_accvgpr_read_b32 v19, a7
    v_pk_fma_f32 v[24:25], v[16:17], v[48:49], v[24:25]
    v_pk_fma_f32 v[26:27], v[18:19], v[48:49], v[26:27]
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[12:13], v[44:45], 0
    v_lshlrev_b32_e32 v28, 24, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v5
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v5
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v5
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v5
    v_lshrrev_b32_e32 v28, 4, v5
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_and_b32_e32 v28, 255, v31
    v_lshlrev_b32_e32 v52, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[42:43], a[0:3]
    v_lshlrev_b32_e32 v28, 24, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v7
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v7
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v7
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v7
    v_lshrrev_b32_e32 v28, 4, v7
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshrrev_b32_e32 v28, 8, v31
    v_lshlrev_b32_e32 v53, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v53, v53, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v53, v53, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[14:15], v[44:45], a[4:7]
    global_load_dwordx4 v[4:7], v36, s[42:43] offset:3072 slc
    global_load_ushort v31, v37, s[50:51] offset:96 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[10:11], v40, s[40:41] offset:192
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[54:55], v40, s[70:71] offset:192
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v50, v8
    ds_bpermute_b32 v13, v50, v9
    ds_bpermute_b32 v14, v51, v8
    ds_bpermute_b32 v15, v51, v9
    ds_bpermute_b32 v16, v50, v38
    ds_bpermute_b32 v17, v50, v39
    ds_bpermute_b32 v18, v51, v38
    ds_bpermute_b32 v19, v51, v39
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], s[56:57], s[66:67]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, v16
    v_mov_b32_e32 v13, v17
    v_mov_b32_e32 v14, v18
    v_mov_b32_e32 v15, v19
    s_mov_b64 exec, s[62:63]
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_mov_b64 exec, s[62:63]
    v_lshlrev_b32_e32 v28, 24, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v0
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v0
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v0
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v0
    v_lshrrev_b32_e32 v28, 4, v0
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_mov_b32_e32 v48, v52
    v_mov_b32_e32 v49, v52
    v_accvgpr_read_b32 v16, a0
    v_accvgpr_read_b32 v17, a1
    v_accvgpr_read_b32 v18, a2
    v_accvgpr_read_b32 v19, a3
    v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]
    v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
    v_lshlrev_b32_e32 v28, 24, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v2
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v2
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v2
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v2
    v_lshrrev_b32_e32 v28, 4, v2
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_mov_b32_e32 v48, v53
    v_mov_b32_e32 v49, v53
    v_accvgpr_read_b32 v16, a4
    v_accvgpr_read_b32 v17, a5
    v_accvgpr_read_b32 v18, a6
    v_accvgpr_read_b32 v19, a7
    v_pk_fma_f32 v[24:25], v[16:17], v[48:49], v[24:25]
    v_pk_fma_f32 v[26:27], v[18:19], v[48:49], v[26:27]
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[12:13], v[44:45], 0
    v_lshlrev_b32_e32 v28, 24, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v1
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v1
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v1
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v1
    v_lshrrev_b32_e32 v28, 4, v1
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_and_b32_e32 v28, 255, v30
    v_lshlrev_b32_e32 v52, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[42:43], a[0:3]
    v_lshlrev_b32_e32 v28, 24, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v3
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v3
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v3
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v3
    v_lshrrev_b32_e32 v28, 4, v3
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshrrev_b32_e32 v28, 8, v30
    v_lshlrev_b32_e32 v53, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v53, v53, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v53, v53, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[14:15], v[44:45], a[4:7]
    s_add_u32 s42, s42, 4096
    s_addc_u32 s43, s43, 0
    s_add_u32 s50, s50, 128
    s_addc_u32 s51, s51, 0
    s_add_u32 s40, s40, 256
    s_addc_u32 s41, s41, 0
    s_add_u32 s70, s70, 256
    s_addc_u32 s71, s71, 0
    global_load_dwordx4 v[0:3], v36, s[42:43] offset:0 slc
    global_load_ushort v30, v37, s[50:51] offset:0 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[8:9], v40, s[40:41] offset:0
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[38:39], v40, s[70:71] offset:0
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v50, v10
    ds_bpermute_b32 v13, v50, v11
    ds_bpermute_b32 v14, v51, v10
    ds_bpermute_b32 v15, v51, v11
    ds_bpermute_b32 v16, v50, v54
    ds_bpermute_b32 v17, v50, v55
    ds_bpermute_b32 v18, v51, v54
    ds_bpermute_b32 v19, v51, v55
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], s[56:57], s[66:67]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, v16
    v_mov_b32_e32 v13, v17
    v_mov_b32_e32 v14, v18
    v_mov_b32_e32 v15, v19
    s_mov_b64 exec, s[62:63]
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_mov_b64 exec, s[62:63]
    v_lshlrev_b32_e32 v28, 24, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v4
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v4
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v4
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v4
    v_lshrrev_b32_e32 v28, 4, v4
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_mov_b32_e32 v48, v52
    v_mov_b32_e32 v49, v52
    v_accvgpr_read_b32 v16, a0
    v_accvgpr_read_b32 v17, a1
    v_accvgpr_read_b32 v18, a2
    v_accvgpr_read_b32 v19, a3
    v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]
    v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
    v_lshlrev_b32_e32 v28, 24, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v6
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v6
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v6
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v6
    v_lshrrev_b32_e32 v28, 4, v6
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_mov_b32_e32 v48, v53
    v_mov_b32_e32 v49, v53
    v_accvgpr_read_b32 v16, a4
    v_accvgpr_read_b32 v17, a5
    v_accvgpr_read_b32 v18, a6
    v_accvgpr_read_b32 v19, a7
    v_pk_fma_f32 v[24:25], v[16:17], v[48:49], v[24:25]
    v_pk_fma_f32 v[26:27], v[18:19], v[48:49], v[26:27]
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[12:13], v[44:45], 0
    v_lshlrev_b32_e32 v28, 24, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v5
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v5
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v5
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v5
    v_lshrrev_b32_e32 v28, 4, v5
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_and_b32_e32 v28, 255, v31
    v_lshlrev_b32_e32 v52, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[42:43], a[0:3]
    v_lshlrev_b32_e32 v28, 24, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v7
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v7
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v7
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v7
    v_lshrrev_b32_e32 v28, 4, v7
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshrrev_b32_e32 v28, 8, v31
    v_lshlrev_b32_e32 v53, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v53, v53, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v53, v53, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[14:15], v[44:45], a[4:7]
    global_load_dwordx4 v[4:7], v36, s[42:43] offset:1024 slc
    global_load_ushort v31, v37, s[50:51] offset:32 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[10:11], v40, s[40:41] offset:64
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[54:55], v40, s[70:71] offset:64
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v50, v8
    ds_bpermute_b32 v13, v50, v9
    ds_bpermute_b32 v14, v51, v8
    ds_bpermute_b32 v15, v51, v9
    ds_bpermute_b32 v16, v50, v38
    ds_bpermute_b32 v17, v50, v39
    ds_bpermute_b32 v18, v51, v38
    ds_bpermute_b32 v19, v51, v39
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], s[56:57], s[66:67]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, v16
    v_mov_b32_e32 v13, v17
    v_mov_b32_e32 v14, v18
    v_mov_b32_e32 v15, v19
    s_mov_b64 exec, s[62:63]
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_mov_b64 exec, s[62:63]
    v_lshlrev_b32_e32 v28, 24, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v0
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v0
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v0
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v0
    v_lshrrev_b32_e32 v28, 4, v0
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_mov_b32_e32 v48, v52
    v_mov_b32_e32 v49, v52
    v_accvgpr_read_b32 v16, a0
    v_accvgpr_read_b32 v17, a1
    v_accvgpr_read_b32 v18, a2
    v_accvgpr_read_b32 v19, a3
    v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]
    v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
    v_lshlrev_b32_e32 v28, 24, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v2
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v2
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v2
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v2
    v_lshrrev_b32_e32 v28, 4, v2
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_mov_b32_e32 v48, v53
    v_mov_b32_e32 v49, v53
    v_accvgpr_read_b32 v16, a4
    v_accvgpr_read_b32 v17, a5
    v_accvgpr_read_b32 v18, a6
    v_accvgpr_read_b32 v19, a7
    v_pk_fma_f32 v[24:25], v[16:17], v[48:49], v[24:25]
    v_pk_fma_f32 v[26:27], v[18:19], v[48:49], v[26:27]
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[12:13], v[44:45], 0
    v_lshlrev_b32_e32 v28, 24, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v1
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v1
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v1
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v1
    v_lshrrev_b32_e32 v28, 4, v1
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_and_b32_e32 v28, 255, v30
    v_lshlrev_b32_e32 v52, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[42:43], a[0:3]
    v_lshlrev_b32_e32 v28, 24, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v3
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v3
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v3
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v3
    v_lshrrev_b32_e32 v28, 4, v3
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshrrev_b32_e32 v28, 8, v30
    v_lshlrev_b32_e32 v53, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v53, v53, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v53, v53, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[14:15], v[44:45], a[4:7]
    global_load_dwordx4 v[0:3], v36, s[42:43] offset:2048 slc
    global_load_ushort v30, v37, s[50:51] offset:64 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[8:9], v40, s[40:41] offset:128
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[38:39], v40, s[70:71] offset:128
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v50, v10
    ds_bpermute_b32 v13, v50, v11
    ds_bpermute_b32 v14, v51, v10
    ds_bpermute_b32 v15, v51, v11
    ds_bpermute_b32 v16, v50, v54
    ds_bpermute_b32 v17, v50, v55
    ds_bpermute_b32 v18, v51, v54
    ds_bpermute_b32 v19, v51, v55
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], s[56:57], s[66:67]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, v16
    v_mov_b32_e32 v13, v17
    v_mov_b32_e32 v14, v18
    v_mov_b32_e32 v15, v19
    s_mov_b64 exec, s[62:63]
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_mov_b64 exec, s[62:63]
    v_lshlrev_b32_e32 v28, 24, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v4
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v4
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v4
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v4
    v_lshrrev_b32_e32 v28, 4, v4
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_mov_b32_e32 v48, v52
    v_mov_b32_e32 v49, v52
    v_accvgpr_read_b32 v16, a0
    v_accvgpr_read_b32 v17, a1
    v_accvgpr_read_b32 v18, a2
    v_accvgpr_read_b32 v19, a3
    v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]
    v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
    v_lshlrev_b32_e32 v28, 24, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v6
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v6
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v6
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v6
    v_lshrrev_b32_e32 v28, 4, v6
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_mov_b32_e32 v48, v53
    v_mov_b32_e32 v49, v53
    v_accvgpr_read_b32 v16, a4
    v_accvgpr_read_b32 v17, a5
    v_accvgpr_read_b32 v18, a6
    v_accvgpr_read_b32 v19, a7
    v_pk_fma_f32 v[24:25], v[16:17], v[48:49], v[24:25]
    v_pk_fma_f32 v[26:27], v[18:19], v[48:49], v[26:27]
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[12:13], v[44:45], 0
    v_lshlrev_b32_e32 v28, 24, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v5
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v5
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v5
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v5
    v_lshrrev_b32_e32 v28, 4, v5
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_and_b32_e32 v28, 255, v31
    v_lshlrev_b32_e32 v52, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[42:43], a[0:3]
    v_lshlrev_b32_e32 v28, 24, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v7
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v7
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v7
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v7
    v_lshrrev_b32_e32 v28, 4, v7
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshrrev_b32_e32 v28, 8, v31
    v_lshlrev_b32_e32 v53, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v53, v53, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v53, v53, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[14:15], v[44:45], a[4:7]
    global_load_dwordx4 v[4:7], v36, s[42:43] offset:3072 slc
    global_load_ushort v31, v37, s[50:51] offset:96 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[10:11], v40, s[40:41] offset:192
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[54:55], v40, s[70:71] offset:192
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v50, v8
    ds_bpermute_b32 v13, v50, v9
    ds_bpermute_b32 v14, v51, v8
    ds_bpermute_b32 v15, v51, v9
    ds_bpermute_b32 v16, v50, v38
    ds_bpermute_b32 v17, v50, v39
    ds_bpermute_b32 v18, v51, v38
    ds_bpermute_b32 v19, v51, v39
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], s[56:57], s[66:67]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, v16
    v_mov_b32_e32 v13, v17
    v_mov_b32_e32 v14, v18
    v_mov_b32_e32 v15, v19
    s_mov_b64 exec, s[62:63]
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_mov_b64 exec, s[62:63]
    v_lshlrev_b32_e32 v28, 24, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v0
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v0
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v0
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v0
    v_lshrrev_b32_e32 v28, 4, v0
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_mov_b32_e32 v48, v52
    v_mov_b32_e32 v49, v52
    v_accvgpr_read_b32 v16, a0
    v_accvgpr_read_b32 v17, a1
    v_accvgpr_read_b32 v18, a2
    v_accvgpr_read_b32 v19, a3
    v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]
    v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
    v_lshlrev_b32_e32 v28, 24, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v2
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v2
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v2
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v2
    v_lshrrev_b32_e32 v28, 4, v2
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_mov_b32_e32 v48, v53
    v_mov_b32_e32 v49, v53
    v_accvgpr_read_b32 v16, a4
    v_accvgpr_read_b32 v17, a5
    v_accvgpr_read_b32 v18, a6
    v_accvgpr_read_b32 v19, a7
    v_pk_fma_f32 v[24:25], v[16:17], v[48:49], v[24:25]
    v_pk_fma_f32 v[26:27], v[18:19], v[48:49], v[26:27]
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[12:13], v[44:45], 0
    v_lshlrev_b32_e32 v28, 24, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v1
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v1
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v1
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v1
    v_lshrrev_b32_e32 v28, 4, v1
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_and_b32_e32 v28, 255, v30
    v_lshlrev_b32_e32 v52, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[42:43], a[0:3]
    v_lshlrev_b32_e32 v28, 24, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v3
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v3
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v3
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v3
    v_lshrrev_b32_e32 v28, 4, v3
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshrrev_b32_e32 v28, 8, v30
    v_lshlrev_b32_e32 v53, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v53, v53, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v53, v53, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[14:15], v[44:45], a[4:7]
    s_add_u32 s42, s42, 4096
    s_addc_u32 s43, s43, 0
    s_add_u32 s50, s50, 128
    s_addc_u32 s51, s51, 0
    s_add_u32 s40, s40, 256
    s_addc_u32 s41, s41, 0
    s_add_u32 s70, s70, 256
    s_addc_u32 s71, s71, 0
    global_load_dwordx4 v[0:3], v36, s[42:43] offset:0 slc
    global_load_ushort v30, v37, s[50:51] offset:0 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[8:9], v40, s[40:41] offset:0
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[38:39], v40, s[70:71] offset:0
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v50, v10
    ds_bpermute_b32 v13, v50, v11
    ds_bpermute_b32 v14, v51, v10
    ds_bpermute_b32 v15, v51, v11
    ds_bpermute_b32 v16, v50, v54
    ds_bpermute_b32 v17, v50, v55
    ds_bpermute_b32 v18, v51, v54
    ds_bpermute_b32 v19, v51, v55
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], s[56:57], s[66:67]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, v16
    v_mov_b32_e32 v13, v17
    v_mov_b32_e32 v14, v18
    v_mov_b32_e32 v15, v19
    s_mov_b64 exec, s[62:63]
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_mov_b64 exec, s[62:63]
    v_lshlrev_b32_e32 v28, 24, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v4
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v4
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v4
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v4
    v_lshrrev_b32_e32 v28, 4, v4
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_mov_b32_e32 v48, v52
    v_mov_b32_e32 v49, v52
    v_accvgpr_read_b32 v16, a0
    v_accvgpr_read_b32 v17, a1
    v_accvgpr_read_b32 v18, a2
    v_accvgpr_read_b32 v19, a3
    v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]
    v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
    v_lshlrev_b32_e32 v28, 24, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v6
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v6
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v6
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v6
    v_lshrrev_b32_e32 v28, 4, v6
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_mov_b32_e32 v48, v53
    v_mov_b32_e32 v49, v53
    v_accvgpr_read_b32 v16, a4
    v_accvgpr_read_b32 v17, a5
    v_accvgpr_read_b32 v18, a6
    v_accvgpr_read_b32 v19, a7
    v_pk_fma_f32 v[24:25], v[16:17], v[48:49], v[24:25]
    v_pk_fma_f32 v[26:27], v[18:19], v[48:49], v[26:27]
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[12:13], v[44:45], 0
    v_lshlrev_b32_e32 v28, 24, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v5
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v5
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v5
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v5
    v_lshrrev_b32_e32 v28, 4, v5
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_and_b32_e32 v28, 255, v31
    v_lshlrev_b32_e32 v52, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[42:43], a[0:3]
    v_lshlrev_b32_e32 v28, 24, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v7
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v7
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v7
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v7
    v_lshrrev_b32_e32 v28, 4, v7
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshrrev_b32_e32 v28, 8, v31
    v_lshlrev_b32_e32 v53, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v53, v53, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v53, v53, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[14:15], v[44:45], a[4:7]
    global_load_dwordx4 v[4:7], v36, s[42:43] offset:1024 slc
    global_load_ushort v31, v37, s[50:51] offset:32 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[10:11], v40, s[40:41] offset:64
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[54:55], v40, s[70:71] offset:64
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v50, v8
    ds_bpermute_b32 v13, v50, v9
    ds_bpermute_b32 v14, v51, v8
    ds_bpermute_b32 v15, v51, v9
    ds_bpermute_b32 v16, v50, v38
    ds_bpermute_b32 v17, v50, v39
    ds_bpermute_b32 v18, v51, v38
    ds_bpermute_b32 v19, v51, v39
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], s[56:57], s[66:67]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, v16
    v_mov_b32_e32 v13, v17
    v_mov_b32_e32 v14, v18
    v_mov_b32_e32 v15, v19
    s_mov_b64 exec, s[62:63]
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_mov_b64 exec, s[62:63]
    v_lshlrev_b32_e32 v28, 24, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v0
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v0
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v0
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v0
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v0
    v_lshrrev_b32_e32 v28, 4, v0
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_mov_b32_e32 v48, v52
    v_mov_b32_e32 v49, v52
    v_accvgpr_read_b32 v16, a0
    v_accvgpr_read_b32 v17, a1
    v_accvgpr_read_b32 v18, a2
    v_accvgpr_read_b32 v19, a3
    v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]
    v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
    v_lshlrev_b32_e32 v28, 24, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v2
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v2
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v2
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v2
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v2
    v_lshrrev_b32_e32 v28, 4, v2
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_mov_b32_e32 v48, v53
    v_mov_b32_e32 v49, v53
    v_accvgpr_read_b32 v16, a4
    v_accvgpr_read_b32 v17, a5
    v_accvgpr_read_b32 v18, a6
    v_accvgpr_read_b32 v19, a7
    v_pk_fma_f32 v[24:25], v[16:17], v[48:49], v[24:25]
    v_pk_fma_f32 v[26:27], v[18:19], v[48:49], v[26:27]
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[12:13], v[44:45], 0
    v_lshlrev_b32_e32 v28, 24, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v1
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v1
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v1
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v1
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v1
    v_lshrrev_b32_e32 v28, 4, v1
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_and_b32_e32 v28, 255, v30
    v_lshlrev_b32_e32 v52, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[42:43], a[0:3]
    v_lshlrev_b32_e32 v28, 24, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v3
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v3
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v3
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v3
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v3
    v_lshrrev_b32_e32 v28, 4, v3
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshrrev_b32_e32 v28, 8, v30
    v_lshlrev_b32_e32 v53, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v53, v53, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v53, v53, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[14:15], v[44:45], a[4:7]
    s_waitcnt vmcnt(0)
    ds_bpermute_b32 v12, v50, v10
    ds_bpermute_b32 v13, v50, v11
    ds_bpermute_b32 v14, v51, v10
    ds_bpermute_b32 v15, v51, v11
    ds_bpermute_b32 v16, v50, v54
    ds_bpermute_b32 v17, v50, v55
    ds_bpermute_b32 v18, v51, v54
    ds_bpermute_b32 v19, v51, v55
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], s[56:57], s[66:67]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, v16
    v_mov_b32_e32 v13, v17
    v_mov_b32_e32 v14, v18
    v_mov_b32_e32 v15, v19
    s_mov_b64 exec, s[62:63]
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_mov_b64 exec, s[62:63]
    v_lshlrev_b32_e32 v28, 24, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v4
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v4
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v4
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v4
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v4
    v_lshrrev_b32_e32 v28, 4, v4
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_mov_b32_e32 v48, v52
    v_mov_b32_e32 v49, v52
    v_accvgpr_read_b32 v16, a0
    v_accvgpr_read_b32 v17, a1
    v_accvgpr_read_b32 v18, a2
    v_accvgpr_read_b32 v19, a3
    v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]
    v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
    v_lshlrev_b32_e32 v28, 24, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v6
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v6
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v6
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v6
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v6
    v_lshrrev_b32_e32 v28, 4, v6
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_mov_b32_e32 v48, v53
    v_mov_b32_e32 v49, v53
    v_accvgpr_read_b32 v16, a4
    v_accvgpr_read_b32 v17, a5
    v_accvgpr_read_b32 v18, a6
    v_accvgpr_read_b32 v19, a7
    v_pk_fma_f32 v[24:25], v[16:17], v[48:49], v[24:25]
    v_pk_fma_f32 v[26:27], v[18:19], v[48:49], v[26:27]
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[12:13], v[44:45], 0
    v_lshlrev_b32_e32 v28, 24, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v5
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v5
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v5
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v5
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v5
    v_lshrrev_b32_e32 v28, 4, v5
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v42,   v17, v16, s46
    v_perm_b32 v43, v19, v18, s46
    v_and_b32_e32 v28, 255, v31
    v_lshlrev_b32_e32 v52, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[42:43], a[0:3]
    v_lshlrev_b32_e32 v28, 24, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 20, v7
    v_and_or_b32 v16, v28, s45, v29
    v_lshlrev_b32_e32 v28, 16, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 12, v7
    v_and_or_b32 v17, v28, s45, v29
    v_lshlrev_b32_e32 v28, 8, v7
    v_and_b32_e32 v29, s44, v28
    v_lshlrev_b32_e32 v28, 4, v7
    v_and_or_b32 v18, v28, s45, v29
    v_and_b32_e32 v29, s44, v7
    v_lshrrev_b32_e32 v28, 4, v7
    v_and_or_b32 v19, v28, s45, v29
    v_pk_mul_f32 v[16:17], v[16:17], s[48:49]
    v_pk_mul_f32 v[18:19], v[18:19], s[48:49]
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshrrev_b32_e32 v28, 8, v31
    v_lshlrev_b32_e32 v53, 23, v28
    v_cmp_eq_u32_e32 vcc, 0, v28
    v_cndmask_b32_e32 v53, v53, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v28
    v_cndmask_b32_e32 v53, v53, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[4:7], v[14:15], v[44:45], a[4:7]
    s_nop 15
    s_nop 3
    v_mov_b32_e32 v48, v52
    v_mov_b32_e32 v49, v52
    v_accvgpr_read_b32 v16, a0
    v_accvgpr_read_b32 v17, a1
    v_accvgpr_read_b32 v18, a2
    v_accvgpr_read_b32 v19, a3
    v_pk_fma_f32 v[20:21], v[16:17], v[48:49], v[20:21]
    v_pk_fma_f32 v[22:23], v[18:19], v[48:49], v[22:23]
    v_mov_b32_e32 v48, v53
    v_mov_b32_e32 v49, v53
    v_accvgpr_read_b32 v16, a4
    v_accvgpr_read_b32 v17, a5
    v_accvgpr_read_b32 v18, a6
    v_accvgpr_read_b32 v19, a7
    v_pk_fma_f32 v[24:25], v[16:17], v[48:49], v[24:25]
    v_pk_fma_f32 v[26:27], v[18:19], v[48:49], v[26:27]
    s_mov_b32 s48, 0x7fff
    v_lshlrev_b32_e32 v2, 2, v35
    v_lshlrev_b32_e32 v10, 10, v33
    v_lshl_add_u32 v10, v32, 2, v10
    v_lshlrev_b32_e32 v11, 2, v32
    ds_write_b32 v10, v20 offset:0
    ds_write_b32 v10, v21 offset:256
    ds_write_b32 v10, v22 offset:512
    ds_write_b32 v10, v23 offset:768
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s34, 0
    s_cbranch_scc0 .Lnt_skip_0
    ds_read_b32 v12, v11 offset:1024
    ds_read_b32 v13, v11 offset:2048
    ds_read_b32 v14, v11 offset:3072
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v20, v20, v12
    v_add_f32_e32 v20, v20, v13
    v_add_f32_e32 v20, v20, v14
    ds_read_b32 v12, v11 offset:1280
    ds_read_b32 v13, v11 offset:2304
    ds_read_b32 v14, v11 offset:3328
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v21, v21, v12
    v_add_f32_e32 v21, v21, v13
    v_add_f32_e32 v21, v21, v14
    ds_read_b32 v12, v11 offset:1536
    ds_read_b32 v13, v11 offset:2560
    ds_read_b32 v14, v11 offset:3584
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v22, v22, v12
    v_add_f32_e32 v22, v22, v13
    v_add_f32_e32 v22, v22, v14
    ds_read_b32 v12, v11 offset:1792
    ds_read_b32 v13, v11 offset:2816
    ds_read_b32 v14, v11 offset:3840
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v23, v23, v12
    v_add_f32_e32 v23, v23, v13
    v_add_f32_e32 v23, v23, v14
    s_lshl_b32 s40, s32, 6
    s_add_u32 s40, s14, s40
    s_addc_u32 s41, s15, 0
    v_lshlrev_b32_e32 v3, 1, v34
    s_and_b32 s39, s32, 15
    s_cmp_ge_u32 s39, 14
    s_cbranch_scc0 .Lno_rope_0
    s_load_dwordx4 s[20:23], s[24:25], 0x28
    s_waitcnt lgkmcnt(0)
    s_and_b32 s39, s32, 1
    s_lshl_b32 s39, s39, 4
    v_lshrrev_b32_e32 v19, 1, v34
    v_add_u32_e32 v19, s39, v19
    v_and_b32_e32 v18, 1, v34
    s_mov_b32 s47, 0xFFFF0000
    v_mov_b32_e32 v4, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    s_cbranch_execz .Lrope_skip_0_0
    v_lshlrev_b32_e32 v6, 3, v4
    global_load_dwordx2 v[8:9], v6, s[20:21]
    v_bfe_u32 v5, v20, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v20, v5
    v_and_b32_e32 v5, s47, v5
    s_waitcnt vmcnt(0)
    v_cmp_le_i32_e32 vcc, 0, v9
    v_cndmask_b32_e32 v8, 0, v8, vcc
    v_mul_lo_u32 v6, v8, s19
    v_add_u32_e32 v6, v6, v19
    v_lshlrev_b32_e32 v6, 2, v6
    global_load_dword v12, v6, s[22:23] offset:0
    global_load_dword v13, v6, s[22:23] offset:128
    s_nop 1
    v_mov_b32_dpp v7, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    s_waitcnt vmcnt(0)
    v_mul_f32_e32 v14, v5, v12
    v_mul_f32_e32 v15, v7, v13
    v_sub_f32_e32 v16, v14, v15
    v_add_f32_e32 v17, v14, v15
    v_cmp_eq_u32_e32 vcc, 1, v18
    v_cndmask_b32_e32 v14, v16, v17, vcc
    v_bfe_u32 v5, v14, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v14, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
.Lrope_skip_0_0:
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 1, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    s_cbranch_execz .Lrope_skip_0_1
    v_lshlrev_b32_e32 v6, 3, v4
    global_load_dwordx2 v[8:9], v6, s[20:21]
    v_bfe_u32 v5, v21, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v21, v5
    v_and_b32_e32 v5, s47, v5
    s_waitcnt vmcnt(0)
    v_cmp_le_i32_e32 vcc, 0, v9
    v_cndmask_b32_e32 v8, 0, v8, vcc
    v_mul_lo_u32 v6, v8, s19
    v_add_u32_e32 v6, v6, v19
    v_lshlrev_b32_e32 v6, 2, v6
    global_load_dword v12, v6, s[22:23] offset:0
    global_load_dword v13, v6, s[22:23] offset:128
    s_nop 1
    v_mov_b32_dpp v7, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    s_waitcnt vmcnt(0)
    v_mul_f32_e32 v14, v5, v12
    v_mul_f32_e32 v15, v7, v13
    v_sub_f32_e32 v16, v14, v15
    v_add_f32_e32 v17, v14, v15
    v_cmp_eq_u32_e32 vcc, 1, v18
    v_cndmask_b32_e32 v14, v16, v17, vcc
    v_bfe_u32 v5, v14, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v14, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
.Lrope_skip_0_1:
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 2, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    s_cbranch_execz .Lrope_skip_0_2
    v_lshlrev_b32_e32 v6, 3, v4
    global_load_dwordx2 v[8:9], v6, s[20:21]
    v_bfe_u32 v5, v22, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v22, v5
    v_and_b32_e32 v5, s47, v5
    s_waitcnt vmcnt(0)
    v_cmp_le_i32_e32 vcc, 0, v9
    v_cndmask_b32_e32 v8, 0, v8, vcc
    v_mul_lo_u32 v6, v8, s19
    v_add_u32_e32 v6, v6, v19
    v_lshlrev_b32_e32 v6, 2, v6
    global_load_dword v12, v6, s[22:23] offset:0
    global_load_dword v13, v6, s[22:23] offset:128
    s_nop 1
    v_mov_b32_dpp v7, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    s_waitcnt vmcnt(0)
    v_mul_f32_e32 v14, v5, v12
    v_mul_f32_e32 v15, v7, v13
    v_sub_f32_e32 v16, v14, v15
    v_add_f32_e32 v17, v14, v15
    v_cmp_eq_u32_e32 vcc, 1, v18
    v_cndmask_b32_e32 v14, v16, v17, vcc
    v_bfe_u32 v5, v14, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v14, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
.Lrope_skip_0_2:
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 3, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    s_cbranch_execz .Lrope_skip_0_3
    v_lshlrev_b32_e32 v6, 3, v4
    global_load_dwordx2 v[8:9], v6, s[20:21]
    v_bfe_u32 v5, v23, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v23, v5
    v_and_b32_e32 v5, s47, v5
    s_waitcnt vmcnt(0)
    v_cmp_le_i32_e32 vcc, 0, v9
    v_cndmask_b32_e32 v8, 0, v8, vcc
    v_mul_lo_u32 v6, v8, s19
    v_add_u32_e32 v6, v6, v19
    v_lshlrev_b32_e32 v6, 2, v6
    global_load_dword v12, v6, s[22:23] offset:0
    global_load_dword v13, v6, s[22:23] offset:128
    s_nop 1
    v_mov_b32_dpp v7, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    s_waitcnt vmcnt(0)
    v_mul_f32_e32 v14, v5, v12
    v_mul_f32_e32 v15, v7, v13
    v_sub_f32_e32 v16, v14, v15
    v_add_f32_e32 v17, v14, v15
    v_cmp_eq_u32_e32 vcc, 1, v18
    v_cndmask_b32_e32 v14, v16, v17, vcc
    v_bfe_u32 v5, v14, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v14, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
.Lrope_skip_0_3:
    s_mov_b64 exec, s[62:63]
    s_branch .Lrope_done_0
.Lno_rope_0:
    v_mov_b32_e32 v4, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_bfe_u32 v5, v20, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v20, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 1, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_bfe_u32 v5, v21, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v21, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 2, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_bfe_u32 v5, v22, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v22, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 3, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_bfe_u32 v5, v23, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v23, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
    s_mov_b64 exec, s[62:63]
.Lrope_done_0:
.Lnt_skip_0:
    s_barrier
    ds_write_b32 v10, v24 offset:0
    ds_write_b32 v10, v25 offset:256
    ds_write_b32 v10, v26 offset:512
    ds_write_b32 v10, v27 offset:768
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s34, 0
    s_cbranch_scc0 .Lnt_skip_1
    ds_read_b32 v12, v11 offset:1024
    ds_read_b32 v13, v11 offset:2048
    ds_read_b32 v14, v11 offset:3072
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v24, v24, v12
    v_add_f32_e32 v24, v24, v13
    v_add_f32_e32 v24, v24, v14
    ds_read_b32 v12, v11 offset:1280
    ds_read_b32 v13, v11 offset:2304
    ds_read_b32 v14, v11 offset:3328
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v25, v25, v12
    v_add_f32_e32 v25, v25, v13
    v_add_f32_e32 v25, v25, v14
    ds_read_b32 v12, v11 offset:1536
    ds_read_b32 v13, v11 offset:2560
    ds_read_b32 v14, v11 offset:3584
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v26, v26, v12
    v_add_f32_e32 v26, v26, v13
    v_add_f32_e32 v26, v26, v14
    ds_read_b32 v12, v11 offset:1792
    ds_read_b32 v13, v11 offset:2816
    ds_read_b32 v14, v11 offset:3840
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v27, v27, v12
    v_add_f32_e32 v27, v27, v13
    v_add_f32_e32 v27, v27, v14
    s_lshl_b32 s40, s32, 6
    s_add_u32 s40, s40, 32
    s_add_u32 s40, s14, s40
    s_addc_u32 s41, s15, 0
    v_lshlrev_b32_e32 v3, 1, v34
    s_and_b32 s39, s32, 15
    s_cmp_ge_u32 s39, 14
    s_cbranch_scc0 .Lno_rope_1
    s_and_b32 s39, s32, 1
    s_lshl_b32 s39, s39, 4
    s_add_u32 s39, s39, 8
    v_lshrrev_b32_e32 v19, 1, v34
    v_add_u32_e32 v19, s39, v19
    v_and_b32_e32 v18, 1, v34
    s_mov_b32 s47, 0xFFFF0000
    v_mov_b32_e32 v4, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    s_cbranch_execz .Lrope_skip_1_0
    v_lshlrev_b32_e32 v6, 3, v4
    global_load_dwordx2 v[8:9], v6, s[20:21]
    v_bfe_u32 v5, v24, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v24, v5
    v_and_b32_e32 v5, s47, v5
    s_waitcnt vmcnt(0)
    v_cmp_le_i32_e32 vcc, 0, v9
    v_cndmask_b32_e32 v8, 0, v8, vcc
    v_mul_lo_u32 v6, v8, s19
    v_add_u32_e32 v6, v6, v19
    v_lshlrev_b32_e32 v6, 2, v6
    global_load_dword v12, v6, s[22:23] offset:0
    global_load_dword v13, v6, s[22:23] offset:128
    s_nop 1
    v_mov_b32_dpp v7, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    s_waitcnt vmcnt(0)
    v_mul_f32_e32 v14, v5, v12
    v_mul_f32_e32 v15, v7, v13
    v_sub_f32_e32 v16, v14, v15
    v_add_f32_e32 v17, v14, v15
    v_cmp_eq_u32_e32 vcc, 1, v18
    v_cndmask_b32_e32 v14, v16, v17, vcc
    v_bfe_u32 v5, v14, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v14, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
.Lrope_skip_1_0:
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 1, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    s_cbranch_execz .Lrope_skip_1_1
    v_lshlrev_b32_e32 v6, 3, v4
    global_load_dwordx2 v[8:9], v6, s[20:21]
    v_bfe_u32 v5, v25, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v25, v5
    v_and_b32_e32 v5, s47, v5
    s_waitcnt vmcnt(0)
    v_cmp_le_i32_e32 vcc, 0, v9
    v_cndmask_b32_e32 v8, 0, v8, vcc
    v_mul_lo_u32 v6, v8, s19
    v_add_u32_e32 v6, v6, v19
    v_lshlrev_b32_e32 v6, 2, v6
    global_load_dword v12, v6, s[22:23] offset:0
    global_load_dword v13, v6, s[22:23] offset:128
    s_nop 1
    v_mov_b32_dpp v7, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    s_waitcnt vmcnt(0)
    v_mul_f32_e32 v14, v5, v12
    v_mul_f32_e32 v15, v7, v13
    v_sub_f32_e32 v16, v14, v15
    v_add_f32_e32 v17, v14, v15
    v_cmp_eq_u32_e32 vcc, 1, v18
    v_cndmask_b32_e32 v14, v16, v17, vcc
    v_bfe_u32 v5, v14, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v14, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
.Lrope_skip_1_1:
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 2, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    s_cbranch_execz .Lrope_skip_1_2
    v_lshlrev_b32_e32 v6, 3, v4
    global_load_dwordx2 v[8:9], v6, s[20:21]
    v_bfe_u32 v5, v26, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v26, v5
    v_and_b32_e32 v5, s47, v5
    s_waitcnt vmcnt(0)
    v_cmp_le_i32_e32 vcc, 0, v9
    v_cndmask_b32_e32 v8, 0, v8, vcc
    v_mul_lo_u32 v6, v8, s19
    v_add_u32_e32 v6, v6, v19
    v_lshlrev_b32_e32 v6, 2, v6
    global_load_dword v12, v6, s[22:23] offset:0
    global_load_dword v13, v6, s[22:23] offset:128
    s_nop 1
    v_mov_b32_dpp v7, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    s_waitcnt vmcnt(0)
    v_mul_f32_e32 v14, v5, v12
    v_mul_f32_e32 v15, v7, v13
    v_sub_f32_e32 v16, v14, v15
    v_add_f32_e32 v17, v14, v15
    v_cmp_eq_u32_e32 vcc, 1, v18
    v_cndmask_b32_e32 v14, v16, v17, vcc
    v_bfe_u32 v5, v14, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v14, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
.Lrope_skip_1_2:
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 3, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    s_cbranch_execz .Lrope_skip_1_3
    v_lshlrev_b32_e32 v6, 3, v4
    global_load_dwordx2 v[8:9], v6, s[20:21]
    v_bfe_u32 v5, v27, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v27, v5
    v_and_b32_e32 v5, s47, v5
    s_waitcnt vmcnt(0)
    v_cmp_le_i32_e32 vcc, 0, v9
    v_cndmask_b32_e32 v8, 0, v8, vcc
    v_mul_lo_u32 v6, v8, s19
    v_add_u32_e32 v6, v6, v19
    v_lshlrev_b32_e32 v6, 2, v6
    global_load_dword v12, v6, s[22:23] offset:0
    global_load_dword v13, v6, s[22:23] offset:128
    s_nop 1
    v_mov_b32_dpp v7, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    s_waitcnt vmcnt(0)
    v_mul_f32_e32 v14, v5, v12
    v_mul_f32_e32 v15, v7, v13
    v_sub_f32_e32 v16, v14, v15
    v_add_f32_e32 v17, v14, v15
    v_cmp_eq_u32_e32 vcc, 1, v18
    v_cndmask_b32_e32 v14, v16, v17, vcc
    v_bfe_u32 v5, v14, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v14, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
.Lrope_skip_1_3:
    s_mov_b64 exec, s[62:63]
    s_branch .Lrope_done_1
.Lno_rope_1:
    v_mov_b32_e32 v4, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_bfe_u32 v5, v24, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v24, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 1, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_bfe_u32 v5, v25, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v25, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 2, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_bfe_u32 v5, v26, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v26, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 3, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_bfe_u32 v5, v27, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v27, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 8192
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_short v6, v5, s[40:41]
    s_mov_b64 exec, s[62:63]
.Lrope_done_1:
.Lnt_skip_1:
.Lexit:
    s_endpgm
.Lfunc_end_mxfp8v2_4096x1280_w4_g1_m16_qrope_kp:
    .size mxfp8v2_4096x1280_w4_g1_m16_qrope_kp, .Lfunc_end_mxfp8v2_4096x1280_w4_g1_m16_qrope_kp-mxfp8v2_4096x1280_w4_g1_m16_qrope_kp

.rodata
.p2align 6
.amdhsa_kernel mxfp8v2_4096x1280_w4_g1_m16_qrope_kp
    .amdhsa_group_segment_fixed_size 4096
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 56
    .amdhsa_user_sgpr_count 16
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_kernarg_preload_length 10
    .amdhsa_user_sgpr_kernarg_preload_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 0
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 64
    .amdhsa_next_free_sgpr 80
    .amdhsa_accum_offset 56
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
        .value_kind: global_buffer
        .address_space: global
      - .offset: 32
        .size: 4
        .value_kind: by_value
      - .offset: 36
        .size: 4
        .value_kind: by_value
      - .offset: 40
        .size: 8
        .value_kind: global_buffer
        .address_space: global
      - .offset: 48
        .size: 8
        .value_kind: global_buffer
        .address_space: global
    .group_segment_fixed_size: 4096
    .kernarg_segment_align: 8
    .kernarg_segment_size: 56
    .max_flat_workgroup_size: 256
    .name: mxfp8v2_4096x1280_w4_g1_m16_qrope_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 80
    .symbol: mxfp8v2_4096x1280_w4_g1_m16_qrope_kp.kd
    .vgpr_count: 64
    .agpr_count: 8
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
