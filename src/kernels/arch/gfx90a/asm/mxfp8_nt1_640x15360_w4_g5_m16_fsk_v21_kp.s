.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl mxfp8_nt1_640x15360_w4_g5_m16_fsk_v21_kp
.p2align 8
.type mxfp8_nt1_640x15360_w4_g5_m16_fsk_v21_kp,@function
mxfp8_nt1_640x15360_w4_g5_m16_fsk_v21_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_mov_b64 s[24:25], s[4:5]
    s_mov_b32 s32, s16
    s_mov_b32 s33, s17
    s_mov_b32 s18, s14
    s_mov_b64 s[14:15], s[12:13]
    s_mov_b64 s[12:13], s[10:11]
    s_mov_b64 s[10:11], s[8:9]
    s_mov_b64 s[8:9],   s[6:7]
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lexit
    s_mov_b32 s44, 0x80000000
    s_mov_b32 s45, 0x07F00000
    s_mov_b32 s46, 0x07060302
    s_mov_b32 s48, 0x7B800000
    s_mov_b32 s49, 0x7B800000
    v_and_b32_e32 v32, 63, v0
    v_lshrrev_b32_e32 v33, 6, v0
    v_readfirstlane_b32 s34, v33
    v_and_b32_e32 v34, 15, v32
    v_lshrrev_b32_e32 v35, 4, v32
    s_mul_i32 s35, s33, 4
    s_add_u32 s35, s35, s34
    s_mul_i32 s36, s35, 24
    s_mul_i32 s37, s32, 480
    s_add_u32 s37, s37, s36
    s_lshl_b32 s38, s37, 9
    s_add_u32 s42, s10, s38
    s_addc_u32 s43, s11, 0
    v_lshlrev_b32_e32 v36, 3, v32
    s_lshl_b32 s38, s37, 4
    s_add_u32 s50, s12, s38
    s_addc_u32 s51, s13, 0
    s_lshl_b32 s38, s36, 6
    s_add_u32 s40, s8, s38
    s_addc_u32 s41, s9, 0
    v_lshrrev_b32_e32 v1, 3, v32
    v_and_b32_e32 v2, 7, v32
    v_mov_b32_e32 v3, 30720
    v_mad_u32_u24 v40, v1, v3, 0
    v_lshl_add_u32 v40, v2, 3, v40
    v_cmp_gt_u32_e64 s[60:61], s18, v1
    v_add_u32_e32 v5, 8, v1
    v_cmp_gt_u32_e64 s[64:65], s18, v5
    v_cmp_gt_u32_e64 s[66:67], 8, v34
    s_add_u32 s70, s40, 245760
    s_addc_u32 s71, s41, 0
    s_cmp_gt_u32 s18, 8
    s_cselect_b64 s[70:71], s[70:71], s[40:41]
    s_cselect_b64 s[64:65], s[64:65], s[60:61]
    v_and_b32_e32 v1, 7, v34
    v_lshl_add_u32 v50, v1, 3, v35
    v_add_u32_e32 v51, 4, v50
    v_lshlrev_b32_e32 v50, 2, v50
    v_lshlrev_b32_e32 v51, 2, v51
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
    v_mov_b32_e32 v52, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    v_mov_b32_e32 v54, 0
    v_mov_b32_e32 v55, 0
    global_load_dwordx2 v[0:1], v36, s[42:43] offset:0 slc
    global_load_ubyte v30, v34, s[50:51] offset:0 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[8:9], v40, s[40:41] offset:0
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[38:39], v40, s[70:71] offset:0
    s_mov_b64 exec, s[62:63]
    global_load_dwordx2 v[2:3], v36, s[42:43] offset:512 slc
    global_load_ubyte v31, v34, s[50:51] offset:16 slc
    v_accvgpr_write_b32 a0, v20
    v_accvgpr_write_b32 a1, v20
    v_accvgpr_write_b32 a2, v20
    v_accvgpr_write_b32 a3, v20
    s_mov_b32 s58, 3
.Lk_loop:
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[10:11], v40, s[40:41] offset:64
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[54:55], v40, s[70:71] offset:64
    s_mov_b64 exec, s[62:63]
    global_load_dwordx2 v[4:5], v36, s[42:43] offset:1024 slc
    global_load_ubyte v35, v34, s[50:51] offset:32 slc
    s_waitcnt vmcnt(6)
    ds_bpermute_b32 v12, v50, v8
    ds_bpermute_b32 v13, v50, v9
    ds_bpermute_b32 v14, v51, v8
    ds_bpermute_b32 v15, v51, v9
    ds_bpermute_b32 v24, v50, v38
    ds_bpermute_b32 v25, v50, v39
    ds_bpermute_b32 v26, v51, v38
    ds_bpermute_b32 v27, v51, v39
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
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v24, v12, s[66:67]
    v_cndmask_b32_e64 v13, v25, v13, s[66:67]
    v_cndmask_b32_e64 v14, v26, v14, s[66:67]
    v_cndmask_b32_e64 v15, v27, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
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
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshlrev_b32_e32 v52, 23, v30
    v_cmp_eq_u32_e32 vcc, 0, v30
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v30
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[8:9], v40, s[40:41] offset:128
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[38:39], v40, s[70:71] offset:128
    s_mov_b64 exec, s[62:63]
    global_load_dwordx2 v[0:1], v36, s[42:43] offset:1536 slc
    global_load_ubyte v30, v34, s[50:51] offset:48 slc
    s_waitcnt vmcnt(6)
    ds_bpermute_b32 v12, v50, v10
    ds_bpermute_b32 v13, v50, v11
    ds_bpermute_b32 v14, v51, v10
    ds_bpermute_b32 v15, v51, v11
    ds_bpermute_b32 v24, v50, v54
    ds_bpermute_b32 v25, v50, v55
    ds_bpermute_b32 v26, v51, v54
    ds_bpermute_b32 v27, v51, v55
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
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v24, v12, s[66:67]
    v_cndmask_b32_e64 v13, v25, v13, s[66:67]
    v_cndmask_b32_e64 v14, v26, v14, s[66:67]
    v_cndmask_b32_e64 v15, v27, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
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
    v_lshlrev_b32_e32 v52, 23, v31
    v_cmp_eq_u32_e32 vcc, 0, v31
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v31
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[10:11], v40, s[40:41] offset:192
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[54:55], v40, s[70:71] offset:192
    s_mov_b64 exec, s[62:63]
    global_load_dwordx2 v[2:3], v36, s[42:43] offset:2048 slc
    global_load_ubyte v31, v34, s[50:51] offset:64 slc
    s_waitcnt vmcnt(6)
    ds_bpermute_b32 v12, v50, v8
    ds_bpermute_b32 v13, v50, v9
    ds_bpermute_b32 v14, v51, v8
    ds_bpermute_b32 v15, v51, v9
    ds_bpermute_b32 v24, v50, v38
    ds_bpermute_b32 v25, v50, v39
    ds_bpermute_b32 v26, v51, v38
    ds_bpermute_b32 v27, v51, v39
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
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v24, v12, s[66:67]
    v_cndmask_b32_e64 v13, v25, v13, s[66:67]
    v_cndmask_b32_e64 v14, v26, v14, s[66:67]
    v_cndmask_b32_e64 v15, v27, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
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
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshlrev_b32_e32 v52, 23, v35
    v_cmp_eq_u32_e32 vcc, 0, v35
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v35
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[8:9], v40, s[40:41] offset:256
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[38:39], v40, s[70:71] offset:256
    s_mov_b64 exec, s[62:63]
    global_load_dwordx2 v[4:5], v36, s[42:43] offset:2560 slc
    global_load_ubyte v35, v34, s[50:51] offset:80 slc
    s_waitcnt vmcnt(6)
    ds_bpermute_b32 v12, v50, v10
    ds_bpermute_b32 v13, v50, v11
    ds_bpermute_b32 v14, v51, v10
    ds_bpermute_b32 v15, v51, v11
    ds_bpermute_b32 v24, v50, v54
    ds_bpermute_b32 v25, v50, v55
    ds_bpermute_b32 v26, v51, v54
    ds_bpermute_b32 v27, v51, v55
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
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v24, v12, s[66:67]
    v_cndmask_b32_e64 v13, v25, v13, s[66:67]
    v_cndmask_b32_e64 v14, v26, v14, s[66:67]
    v_cndmask_b32_e64 v15, v27, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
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
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshlrev_b32_e32 v52, 23, v30
    v_cmp_eq_u32_e32 vcc, 0, v30
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v30
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[10:11], v40, s[40:41] offset:320
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[54:55], v40, s[70:71] offset:320
    s_mov_b64 exec, s[62:63]
    global_load_dwordx2 v[0:1], v36, s[42:43] offset:3072 slc
    global_load_ubyte v30, v34, s[50:51] offset:96 slc
    s_waitcnt vmcnt(6)
    ds_bpermute_b32 v12, v50, v8
    ds_bpermute_b32 v13, v50, v9
    ds_bpermute_b32 v14, v51, v8
    ds_bpermute_b32 v15, v51, v9
    ds_bpermute_b32 v24, v50, v38
    ds_bpermute_b32 v25, v50, v39
    ds_bpermute_b32 v26, v51, v38
    ds_bpermute_b32 v27, v51, v39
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
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v24, v12, s[66:67]
    v_cndmask_b32_e64 v13, v25, v13, s[66:67]
    v_cndmask_b32_e64 v14, v26, v14, s[66:67]
    v_cndmask_b32_e64 v15, v27, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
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
    v_lshlrev_b32_e32 v52, 23, v31
    v_cmp_eq_u32_e32 vcc, 0, v31
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v31
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[8:9], v40, s[40:41] offset:384
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[38:39], v40, s[70:71] offset:384
    s_mov_b64 exec, s[62:63]
    global_load_dwordx2 v[2:3], v36, s[42:43] offset:3584 slc
    global_load_ubyte v31, v34, s[50:51] offset:112 slc
    s_waitcnt vmcnt(6)
    ds_bpermute_b32 v12, v50, v10
    ds_bpermute_b32 v13, v50, v11
    ds_bpermute_b32 v14, v51, v10
    ds_bpermute_b32 v15, v51, v11
    ds_bpermute_b32 v24, v50, v54
    ds_bpermute_b32 v25, v50, v55
    ds_bpermute_b32 v26, v51, v54
    ds_bpermute_b32 v27, v51, v55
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
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v24, v12, s[66:67]
    v_cndmask_b32_e64 v13, v25, v13, s[66:67]
    v_cndmask_b32_e64 v14, v26, v14, s[66:67]
    v_cndmask_b32_e64 v15, v27, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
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
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshlrev_b32_e32 v52, 23, v35
    v_cmp_eq_u32_e32 vcc, 0, v35
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v35
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]
    s_add_u32 s42, s42, 3072
    s_addc_u32 s43, s43, 0
    s_add_u32 s50, s50, 96
    s_addc_u32 s51, s51, 0
    s_add_u32 s40, s40, 384
    s_addc_u32 s41, s41, 0
    s_add_u32 s70, s70, 384
    s_addc_u32 s71, s71, 0
    s_sub_u32 s58, s58, 1
    s_cmp_gt_u32 s58, 0
    s_cbranch_scc1 .Lk_loop
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[10:11], v40, s[40:41] offset:64
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[54:55], v40, s[70:71] offset:64
    s_mov_b64 exec, s[62:63]
    global_load_dwordx2 v[4:5], v36, s[42:43] offset:1024 slc
    global_load_ubyte v35, v34, s[50:51] offset:32 slc
    s_waitcnt vmcnt(6)
    ds_bpermute_b32 v12, v50, v8
    ds_bpermute_b32 v13, v50, v9
    ds_bpermute_b32 v14, v51, v8
    ds_bpermute_b32 v15, v51, v9
    ds_bpermute_b32 v24, v50, v38
    ds_bpermute_b32 v25, v50, v39
    ds_bpermute_b32 v26, v51, v38
    ds_bpermute_b32 v27, v51, v39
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
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v24, v12, s[66:67]
    v_cndmask_b32_e64 v13, v25, v13, s[66:67]
    v_cndmask_b32_e64 v14, v26, v14, s[66:67]
    v_cndmask_b32_e64 v15, v27, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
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
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshlrev_b32_e32 v52, 23, v30
    v_cmp_eq_u32_e32 vcc, 0, v30
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v30
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[8:9], v40, s[40:41] offset:128
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[38:39], v40, s[70:71] offset:128
    s_mov_b64 exec, s[62:63]
    global_load_dwordx2 v[0:1], v36, s[42:43] offset:1536 slc
    global_load_ubyte v30, v34, s[50:51] offset:48 slc
    s_waitcnt vmcnt(6)
    ds_bpermute_b32 v12, v50, v10
    ds_bpermute_b32 v13, v50, v11
    ds_bpermute_b32 v14, v51, v10
    ds_bpermute_b32 v15, v51, v11
    ds_bpermute_b32 v24, v50, v54
    ds_bpermute_b32 v25, v50, v55
    ds_bpermute_b32 v26, v51, v54
    ds_bpermute_b32 v27, v51, v55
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
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v24, v12, s[66:67]
    v_cndmask_b32_e64 v13, v25, v13, s[66:67]
    v_cndmask_b32_e64 v14, v26, v14, s[66:67]
    v_cndmask_b32_e64 v15, v27, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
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
    v_lshlrev_b32_e32 v52, 23, v31
    v_cmp_eq_u32_e32 vcc, 0, v31
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v31
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[10:11], v40, s[40:41] offset:192
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[54:55], v40, s[70:71] offset:192
    s_mov_b64 exec, s[62:63]
    global_load_dwordx2 v[2:3], v36, s[42:43] offset:2048 slc
    global_load_ubyte v31, v34, s[50:51] offset:64 slc
    s_waitcnt vmcnt(6)
    ds_bpermute_b32 v12, v50, v8
    ds_bpermute_b32 v13, v50, v9
    ds_bpermute_b32 v14, v51, v8
    ds_bpermute_b32 v15, v51, v9
    ds_bpermute_b32 v24, v50, v38
    ds_bpermute_b32 v25, v50, v39
    ds_bpermute_b32 v26, v51, v38
    ds_bpermute_b32 v27, v51, v39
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
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v24, v12, s[66:67]
    v_cndmask_b32_e64 v13, v25, v13, s[66:67]
    v_cndmask_b32_e64 v14, v26, v14, s[66:67]
    v_cndmask_b32_e64 v15, v27, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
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
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshlrev_b32_e32 v52, 23, v35
    v_cmp_eq_u32_e32 vcc, 0, v35
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v35
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[8:9], v40, s[40:41] offset:256
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[38:39], v40, s[70:71] offset:256
    s_mov_b64 exec, s[62:63]
    global_load_dwordx2 v[4:5], v36, s[42:43] offset:2560 slc
    global_load_ubyte v35, v34, s[50:51] offset:80 slc
    s_waitcnt vmcnt(6)
    ds_bpermute_b32 v12, v50, v10
    ds_bpermute_b32 v13, v50, v11
    ds_bpermute_b32 v14, v51, v10
    ds_bpermute_b32 v15, v51, v11
    ds_bpermute_b32 v24, v50, v54
    ds_bpermute_b32 v25, v50, v55
    ds_bpermute_b32 v26, v51, v54
    ds_bpermute_b32 v27, v51, v55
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
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v24, v12, s[66:67]
    v_cndmask_b32_e64 v13, v25, v13, s[66:67]
    v_cndmask_b32_e64 v14, v26, v14, s[66:67]
    v_cndmask_b32_e64 v15, v27, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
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
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshlrev_b32_e32 v52, 23, v30
    v_cmp_eq_u32_e32 vcc, 0, v30
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v30
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx2 v[10:11], v40, s[40:41] offset:320
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx2 v[54:55], v40, s[70:71] offset:320
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_bpermute_b32 v12, v50, v8
    ds_bpermute_b32 v13, v50, v9
    ds_bpermute_b32 v14, v51, v8
    ds_bpermute_b32 v15, v51, v9
    ds_bpermute_b32 v24, v50, v38
    ds_bpermute_b32 v25, v50, v39
    ds_bpermute_b32 v26, v51, v38
    ds_bpermute_b32 v27, v51, v39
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
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v24, v12, s[66:67]
    v_cndmask_b32_e64 v13, v25, v13, s[66:67]
    v_cndmask_b32_e64 v14, v26, v14, s[66:67]
    v_cndmask_b32_e64 v15, v27, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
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
    v_lshlrev_b32_e32 v52, 23, v31
    v_cmp_eq_u32_e32 vcc, 0, v31
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v31
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]
    s_waitcnt vmcnt(0)
    ds_bpermute_b32 v12, v50, v10
    ds_bpermute_b32 v13, v50, v11
    ds_bpermute_b32 v14, v51, v10
    ds_bpermute_b32 v15, v51, v11
    ds_bpermute_b32 v24, v50, v54
    ds_bpermute_b32 v25, v50, v55
    ds_bpermute_b32 v26, v51, v54
    ds_bpermute_b32 v27, v51, v55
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
    s_waitcnt lgkmcnt(0)
    v_cndmask_b32_e64 v12, v24, v12, s[66:67]
    v_cndmask_b32_e64 v13, v25, v13, s[66:67]
    v_cndmask_b32_e64 v14, v26, v14, s[66:67]
    v_cndmask_b32_e64 v15, v27, v15, s[66:67]
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[12:13], v[42:43], 0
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
    v_perm_b32 v44,   v17, v16, s46
    v_perm_b32 v45, v19, v18, s46
    v_lshlrev_b32_e32 v52, 23, v35
    v_cmp_eq_u32_e32 vcc, 0, v35
    v_cndmask_b32_e32 v52, v52, v46, vcc
    v_cmp_eq_u32_e32 vcc, 255, v35
    v_cndmask_b32_e32 v52, v52, v47, vcc
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[14:15], v[44:45], a[0:3]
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
    v_mov_b32_e32 v33, s34
    v_lshrrev_b32_e32 v35, 4, v32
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
    s_cbranch_scc0 .Lexit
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
    s_load_dwordx4 s[20:23], s[24:25], 0x28
    s_waitcnt lgkmcnt(0)
    s_mul_i32 s45, s18, 2560
    s_mul_i32 s39, s45, s33
    s_lshl_b32 s40, s32, 6
    s_add_u32 s39, s39, s40
    s_add_u32 s40, s20, s39
    s_addc_u32 s41, s21, 0
    v_lshlrev_b32_e32 v3, 2, v34
    v_mov_b32_e32 v4, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 2560
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_dword v6, v20, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 1, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 2560
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_dword v6, v21, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 2, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 2560
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_dword v6, v22, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 3, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 2560
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_dword v6, v23, s[40:41]
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(0)
    s_mov_b32 s44, s32
    s_lshl_b32 s46, s44, 2
    v_cmp_eq_u32_e32 vcc, 0, v32
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v7, 1
    v_mov_b32_e32 v8, s46
    global_atomic_add v9, v8, v7, s[22:23] glc
    s_waitcnt vmcnt(0)
    s_mov_b64 exec, s[62:63]
    v_readfirstlane_b32 s39, v9
    s_cmp_eq_u32 s39, 4
    s_cbranch_scc0 .Lexit
    v_cmp_eq_u32_e32 vcc, 0, v32
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v7, 0
    global_store_dword v8, v7, s[22:23] glc
    s_mov_b64 exec, s[62:63]
    buffer_wbinvl1_vol
    s_lshl_b32 s39, s44, 6
    s_add_u32 s40, s20, s39
    s_addc_u32 s41, s21, 0
    s_lshl_b32 s39, s44, 5
    s_add_u32 s42, s14, s39
    s_addc_u32 s43, s15, 0
    v_lshlrev_b32_e32 v29, 1, v34
    v_mov_b32_e32 v4, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 2560
    v_mad_u32_u24 v6, v4, v6, v3
    global_load_dword v8, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v9, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v10, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v11, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v12, v6, s[40:41] glc
    s_waitcnt vmcnt(0)
    v_add_f32_e32 v8, v8, v9
    v_add_f32_e32 v8, v8, v10
    v_add_f32_e32 v8, v8, v11
    v_add_f32_e32 v8, v8, v12
    v_bfe_u32 v5, v8, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v8, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 1280
    v_mad_u32_u24 v6, v4, v6, v29
    global_store_short v6, v5, s[42:43]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 1, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 2560
    v_mad_u32_u24 v6, v4, v6, v3
    global_load_dword v8, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v9, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v10, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v11, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v12, v6, s[40:41] glc
    s_waitcnt vmcnt(0)
    v_add_f32_e32 v8, v8, v9
    v_add_f32_e32 v8, v8, v10
    v_add_f32_e32 v8, v8, v11
    v_add_f32_e32 v8, v8, v12
    v_bfe_u32 v5, v8, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v8, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 1280
    v_mad_u32_u24 v6, v4, v6, v29
    global_store_short v6, v5, s[42:43]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 2, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 2560
    v_mad_u32_u24 v6, v4, v6, v3
    global_load_dword v8, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v9, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v10, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v11, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v12, v6, s[40:41] glc
    s_waitcnt vmcnt(0)
    v_add_f32_e32 v8, v8, v9
    v_add_f32_e32 v8, v8, v10
    v_add_f32_e32 v8, v8, v11
    v_add_f32_e32 v8, v8, v12
    v_bfe_u32 v5, v8, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v8, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 1280
    v_mad_u32_u24 v6, v4, v6, v29
    global_store_short v6, v5, s[42:43]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 3, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 2560
    v_mad_u32_u24 v6, v4, v6, v3
    global_load_dword v8, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v9, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v10, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v11, v6, s[40:41] glc
    v_add_u32_e32 v6, s45, v6
    global_load_dword v12, v6, s[40:41] glc
    s_waitcnt vmcnt(0)
    v_add_f32_e32 v8, v8, v9
    v_add_f32_e32 v8, v8, v10
    v_add_f32_e32 v8, v8, v11
    v_add_f32_e32 v8, v8, v12
    v_bfe_u32 v5, v8, 16, 1
    v_add_u32_e32 v5, s48, v5
    v_add_u32_e32 v5, v8, v5
    v_lshrrev_b32_e32 v5, 16, v5
    v_mov_b32_e32 v6, 1280
    v_mad_u32_u24 v6, v4, v6, v29
    global_store_short v6, v5, s[42:43]
    s_mov_b64 exec, s[62:63]
.Lexit:
    s_endpgm
.Lfunc_end_mxfp8_nt1_640x15360_w4_g5_m16_fsk_v21_kp:
    .size mxfp8_nt1_640x15360_w4_g5_m16_fsk_v21_kp, .Lfunc_end_mxfp8_nt1_640x15360_w4_g5_m16_fsk_v21_kp-mxfp8_nt1_640x15360_w4_g5_m16_fsk_v21_kp

.rodata
.p2align 6
.amdhsa_kernel mxfp8_nt1_640x15360_w4_g5_m16_fsk_v21_kp
    .amdhsa_group_segment_fixed_size 4096
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 56
    .amdhsa_user_sgpr_count 16
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_kernarg_preload_length 10
    .amdhsa_user_sgpr_kernarg_preload_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 1
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 60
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
    .name: mxfp8_nt1_640x15360_w4_g5_m16_fsk_v21_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 80
    .symbol: mxfp8_nt1_640x15360_w4_g5_m16_fsk_v21_kp.kd
    .vgpr_count: 60
    .agpr_count: 4
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
