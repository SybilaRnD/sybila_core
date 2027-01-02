.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl nc_moe_mxfp4_w2_reduce_n768_kp
.p2align 8
.type nc_moe_mxfp4_w2_reduce_n768_kp,@function
nc_moe_mxfp4_w2_reduce_n768_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_mov_b32 s26, s16
    s_mov_b32 s27, s17
    s_load_dwordx4 s[20:23], s[4:5], 0x28
    s_load_dwordx2 s[24:25], s[4:5], 0x38
    v_mov_b32_e32 v32, v0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    s_mov_b32 s46, 0xFFFF0000
    s_mov_b32 s47, 0x000007F8
    s_mov_b32 s48, 255
    v_mov_b32_e32 v42, 0x00400000
    v_mov_b32_e32 v43, 0x7FC00000
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v28, 4, v32
    global_load_dwordx4 v[8:11], v28, s[22:23]
    s_lshl_b32 s28, s26, 1
    s_mul_i32 s29, s27, s25
    s_lshr_b32 s30, s24, 1
    s_lshr_b32 s31, s24, 5
    s_lshl_b32 s32, s24, 1
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v16, 16, v8
    v_and_b32_e32 v17, s46, v8
    v_lshlrev_b32_e32 v18, 16, v9
    v_and_b32_e32 v19, s46, v9
    v_lshlrev_b32_e32 v20, 16, v10
    v_and_b32_e32 v21, s46, v10
    v_lshlrev_b32_e32 v22, 16, v11
    v_and_b32_e32 v23, s46, v11
    v_lshlrev_b32_e32 v28, 5, v32
    ds_write_b128 v28, v[16:19] offset:0
    ds_write_b128 v28, v[20:23] offset:16
    s_waitcnt lgkmcnt(0)
    s_and_b32 s49, s24, 1023
    s_cmp_eq_u32 s49, 0
    s_cbranch_scc0 .Lpath_k512
    v_lshlrev_b32_e32 v44, 3, v32
    v_lshrrev_b32_e32 v45, 1, v32
    v_lshlrev_b32_e32 v46, 5, v32
    s_lshr_b32 s33, s24, 10
    s_mov_b32 s49, 0
.Lp1_exp_loop:
    s_cmp_lt_u32 s49, s25
    s_cbranch_scc0 .Lreduce_out
    s_add_u32 s50, s29, s49
    s_lshl_b32 s51, s50, 2
    s_load_dword s52, s[12:13], s51
    s_load_dword s53, s[14:15], s51
    s_waitcnt lgkmcnt(0)
    s_cmp_lt_i32 s52, 0
    s_cbranch_scc1 .Lp1_next_exp
    s_mul_i32 s51, s52, 768
    s_add_u32 s51, s51, s28
    s_mul_i32 s54, s51, s30
    s_mul_hi_u32 s55, s51, s30
    s_add_u32 s36, s8, s54
    s_addc_u32 s37, s9, s55
    s_add_u32 s38, s36, s30
    s_addc_u32 s39, s37, 0
    s_mul_i32 s54, s51, s31
    s_mul_hi_u32 s55, s51, s31
    s_add_u32 s40, s10, s54
    s_addc_u32 s41, s11, s55
    s_add_u32 s42, s40, s31
    s_addc_u32 s43, s41, 0
    s_mul_i32 s54, s50, s32
    s_mul_hi_u32 s55, s50, s32
    s_add_u32 s44, s6, s54
    s_addc_u32 s45, s7, s55
    global_load_dwordx2 v[0:1],   v44, s[36:37] offset:0 slc
    global_load_dwordx2 v[2:3],   v44, s[38:39] offset:0 slc
    global_load_ubyte   v33,      v45, s[40:41] offset:0 slc
    global_load_ubyte   v34,      v45, s[42:43] offset:0 slc
    global_load_dwordx4 v[8:11],  v46, s[44:45] offset:0
    global_load_dwordx4 v[12:15], v46, s[44:45] offset:16
    s_mov_b32 s55, 0
.Lp1_k_loop:
    s_add_u32 s56, s55, 1
    s_cmp_lt_u32 s56, s33
    s_cbranch_scc0 .Lp1_A_nopref
    s_add_u32 s36, s36, 512
    s_addc_u32 s37, s37, 0
    s_add_u32 s38, s38, 512
    s_addc_u32 s39, s39, 0
    s_add_u32 s40, s40, 32
    s_addc_u32 s41, s41, 0
    s_add_u32 s42, s42, 32
    s_addc_u32 s43, s43, 0
    s_add_u32 s44, s44, 2048
    s_addc_u32 s45, s45, 0
    global_load_dwordx2 v[4:5], v44, s[36:37] offset:0 slc
    global_load_dwordx2 v[6:7], v44, s[38:39] offset:0 slc
    global_load_ubyte   v35,            v45, s[40:41] offset:0 slc
    global_load_ubyte   v39,            v45, s[42:43] offset:0 slc
    s_waitcnt vmcnt(4)
    s_branch .Lp1_A_comp
.Lp1_A_nopref:
    s_waitcnt vmcnt(0)
.Lp1_A_comp:
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_mov_b32_e32 v50, 0
    v_mov_b32_e32 v51, 0
    v_lshlrev_b32_e32 v16, 16, v8
    v_and_b32_e32 v17, s46, v8
    v_lshlrev_b32_e32 v18, 16, v9
    v_and_b32_e32 v19, s46, v9
    v_lshlrev_b32_e32 v20, 16, v10
    v_and_b32_e32 v21, s46, v10
    v_lshlrev_b32_e32 v22, 16, v11
    v_and_b32_e32 v23, s46, v11
    v_lshlrev_b32_e32 v28, 3, v0
    v_and_b32_e32 v28, s47, v28
    v_lshrrev_b32_e32 v29, 5, v0
    v_and_b32_e32 v29, s47, v29
    v_lshrrev_b32_e32 v30, 13, v0
    v_and_b32_e32 v30, s47, v30
    v_lshrrev_b32_e32 v31, 21, v0
    v_and_b32_e32 v31, s47, v31
    ds_read_b64 v[24:25], v28 offset:0
    ds_read_b64 v[26:27], v29 offset:0
    ds_read_b64 v[48:49], v30 offset:0
    ds_read_b64 v[52:53], v31 offset:0
    s_waitcnt lgkmcnt(2)
    v_pk_fma_f32 v[40:41], v[16:17], v[24:25], v[40:41]
    v_pk_fma_f32 v[40:41], v[18:19], v[26:27], v[40:41]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[40:41], v[20:21], v[48:49], v[40:41]
    v_pk_fma_f32 v[40:41], v[22:23], v[52:53], v[40:41]
    v_lshlrev_b32_e32 v28, 3, v2
    v_and_b32_e32 v28, s47, v28
    v_lshrrev_b32_e32 v29, 5, v2
    v_and_b32_e32 v29, s47, v29
    v_lshrrev_b32_e32 v30, 13, v2
    v_and_b32_e32 v30, s47, v30
    v_lshrrev_b32_e32 v31, 21, v2
    v_and_b32_e32 v31, s47, v31
    ds_read_b64 v[24:25], v28 offset:0
    ds_read_b64 v[26:27], v29 offset:0
    ds_read_b64 v[48:49], v30 offset:0
    ds_read_b64 v[52:53], v31 offset:0
    s_waitcnt lgkmcnt(2)
    v_pk_fma_f32 v[50:51], v[16:17], v[24:25], v[50:51]
    v_pk_fma_f32 v[50:51], v[18:19], v[26:27], v[50:51]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[50:51], v[20:21], v[48:49], v[50:51]
    v_pk_fma_f32 v[50:51], v[22:23], v[52:53], v[50:51]
    v_lshlrev_b32_e32 v16, 16, v12
    v_and_b32_e32 v17, s46, v12
    v_lshlrev_b32_e32 v18, 16, v13
    v_and_b32_e32 v19, s46, v13
    v_lshlrev_b32_e32 v20, 16, v14
    v_and_b32_e32 v21, s46, v14
    v_lshlrev_b32_e32 v22, 16, v15
    v_and_b32_e32 v23, s46, v15
    v_lshlrev_b32_e32 v28, 3, v1
    v_and_b32_e32 v28, s47, v28
    v_lshrrev_b32_e32 v29, 5, v1
    v_and_b32_e32 v29, s47, v29
    v_lshrrev_b32_e32 v30, 13, v1
    v_and_b32_e32 v30, s47, v30
    v_lshrrev_b32_e32 v31, 21, v1
    v_and_b32_e32 v31, s47, v31
    ds_read_b64 v[24:25], v28 offset:0
    ds_read_b64 v[26:27], v29 offset:0
    ds_read_b64 v[48:49], v30 offset:0
    ds_read_b64 v[52:53], v31 offset:0
    s_waitcnt lgkmcnt(2)
    v_pk_fma_f32 v[40:41], v[16:17], v[24:25], v[40:41]
    v_pk_fma_f32 v[40:41], v[18:19], v[26:27], v[40:41]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[40:41], v[20:21], v[48:49], v[40:41]
    v_pk_fma_f32 v[40:41], v[22:23], v[52:53], v[40:41]
    v_lshlrev_b32_e32 v28, 3, v3
    v_and_b32_e32 v28, s47, v28
    v_lshrrev_b32_e32 v29, 5, v3
    v_and_b32_e32 v29, s47, v29
    v_lshrrev_b32_e32 v30, 13, v3
    v_and_b32_e32 v30, s47, v30
    v_lshrrev_b32_e32 v31, 21, v3
    v_and_b32_e32 v31, s47, v31
    ds_read_b64 v[24:25], v28 offset:0
    ds_read_b64 v[26:27], v29 offset:0
    ds_read_b64 v[48:49], v30 offset:0
    ds_read_b64 v[52:53], v31 offset:0
    s_waitcnt lgkmcnt(2)
    v_pk_fma_f32 v[50:51], v[16:17], v[24:25], v[50:51]
    v_pk_fma_f32 v[50:51], v[18:19], v[26:27], v[50:51]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[50:51], v[20:21], v[48:49], v[50:51]
    v_pk_fma_f32 v[50:51], v[22:23], v[52:53], v[50:51]
    v_add_f32_e32 v40, v40, v41
    v_lshlrev_b32_e32 v38, 23, v33
    v_cmp_eq_u32_e32 vcc, 0, v33
    v_cndmask_b32_e32 v38, v38, v42, vcc
    v_cmp_eq_u32_e32 vcc, s48, v33
    v_cndmask_b32_e32 v38, v38, v43, vcc
    v_mul_f32_e32 v38, s53, v38
    v_fma_f32 v36, v40, v38, v36
    v_add_f32_e32 v50, v50, v51
    v_lshlrev_b32_e32 v38, 23, v34
    v_cmp_eq_u32_e32 vcc, 0, v34
    v_cndmask_b32_e32 v38, v38, v42, vcc
    v_cmp_eq_u32_e32 vcc, s48, v34
    v_cndmask_b32_e32 v38, v38, v43, vcc
    v_mul_f32_e32 v38, s53, v38
    v_fma_f32 v37, v50, v38, v37
    s_mov_b32 s55, s56
    s_cmp_lt_u32 s55, s33
    s_cbranch_scc0 .Lp1_next_exp
    global_load_dwordx4 v[8:11],  v46, s[44:45] offset:0
    global_load_dwordx4 v[12:15], v46, s[44:45] offset:16
    s_add_u32 s56, s55, 1
    s_cmp_lt_u32 s56, s33
    s_cbranch_scc0 .Lp1_B_nopref
    s_add_u32 s36, s36, 512
    s_addc_u32 s37, s37, 0
    s_add_u32 s38, s38, 512
    s_addc_u32 s39, s39, 0
    s_add_u32 s40, s40, 32
    s_addc_u32 s41, s41, 0
    s_add_u32 s42, s42, 32
    s_addc_u32 s43, s43, 0
    s_add_u32 s44, s44, 2048
    s_addc_u32 s45, s45, 0
    global_load_dwordx2 v[0:1], v44, s[36:37] offset:0 slc
    global_load_dwordx2 v[2:3], v44, s[38:39] offset:0 slc
    global_load_ubyte   v33,            v45, s[40:41] offset:0 slc
    global_load_ubyte   v34,            v45, s[42:43] offset:0 slc
    s_waitcnt vmcnt(4)
    s_branch .Lp1_B_comp
.Lp1_B_nopref:
    s_waitcnt vmcnt(0)
.Lp1_B_comp:
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_mov_b32_e32 v50, 0
    v_mov_b32_e32 v51, 0
    v_lshlrev_b32_e32 v16, 16, v8
    v_and_b32_e32 v17, s46, v8
    v_lshlrev_b32_e32 v18, 16, v9
    v_and_b32_e32 v19, s46, v9
    v_lshlrev_b32_e32 v20, 16, v10
    v_and_b32_e32 v21, s46, v10
    v_lshlrev_b32_e32 v22, 16, v11
    v_and_b32_e32 v23, s46, v11
    v_lshlrev_b32_e32 v28, 3, v4
    v_and_b32_e32 v28, s47, v28
    v_lshrrev_b32_e32 v29, 5, v4
    v_and_b32_e32 v29, s47, v29
    v_lshrrev_b32_e32 v30, 13, v4
    v_and_b32_e32 v30, s47, v30
    v_lshrrev_b32_e32 v31, 21, v4
    v_and_b32_e32 v31, s47, v31
    ds_read_b64 v[24:25], v28 offset:0
    ds_read_b64 v[26:27], v29 offset:0
    ds_read_b64 v[48:49], v30 offset:0
    ds_read_b64 v[52:53], v31 offset:0
    s_waitcnt lgkmcnt(2)
    v_pk_fma_f32 v[40:41], v[16:17], v[24:25], v[40:41]
    v_pk_fma_f32 v[40:41], v[18:19], v[26:27], v[40:41]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[40:41], v[20:21], v[48:49], v[40:41]
    v_pk_fma_f32 v[40:41], v[22:23], v[52:53], v[40:41]
    v_lshlrev_b32_e32 v28, 3, v6
    v_and_b32_e32 v28, s47, v28
    v_lshrrev_b32_e32 v29, 5, v6
    v_and_b32_e32 v29, s47, v29
    v_lshrrev_b32_e32 v30, 13, v6
    v_and_b32_e32 v30, s47, v30
    v_lshrrev_b32_e32 v31, 21, v6
    v_and_b32_e32 v31, s47, v31
    ds_read_b64 v[24:25], v28 offset:0
    ds_read_b64 v[26:27], v29 offset:0
    ds_read_b64 v[48:49], v30 offset:0
    ds_read_b64 v[52:53], v31 offset:0
    s_waitcnt lgkmcnt(2)
    v_pk_fma_f32 v[50:51], v[16:17], v[24:25], v[50:51]
    v_pk_fma_f32 v[50:51], v[18:19], v[26:27], v[50:51]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[50:51], v[20:21], v[48:49], v[50:51]
    v_pk_fma_f32 v[50:51], v[22:23], v[52:53], v[50:51]
    v_lshlrev_b32_e32 v16, 16, v12
    v_and_b32_e32 v17, s46, v12
    v_lshlrev_b32_e32 v18, 16, v13
    v_and_b32_e32 v19, s46, v13
    v_lshlrev_b32_e32 v20, 16, v14
    v_and_b32_e32 v21, s46, v14
    v_lshlrev_b32_e32 v22, 16, v15
    v_and_b32_e32 v23, s46, v15
    v_lshlrev_b32_e32 v28, 3, v5
    v_and_b32_e32 v28, s47, v28
    v_lshrrev_b32_e32 v29, 5, v5
    v_and_b32_e32 v29, s47, v29
    v_lshrrev_b32_e32 v30, 13, v5
    v_and_b32_e32 v30, s47, v30
    v_lshrrev_b32_e32 v31, 21, v5
    v_and_b32_e32 v31, s47, v31
    ds_read_b64 v[24:25], v28 offset:0
    ds_read_b64 v[26:27], v29 offset:0
    ds_read_b64 v[48:49], v30 offset:0
    ds_read_b64 v[52:53], v31 offset:0
    s_waitcnt lgkmcnt(2)
    v_pk_fma_f32 v[40:41], v[16:17], v[24:25], v[40:41]
    v_pk_fma_f32 v[40:41], v[18:19], v[26:27], v[40:41]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[40:41], v[20:21], v[48:49], v[40:41]
    v_pk_fma_f32 v[40:41], v[22:23], v[52:53], v[40:41]
    v_lshlrev_b32_e32 v28, 3, v7
    v_and_b32_e32 v28, s47, v28
    v_lshrrev_b32_e32 v29, 5, v7
    v_and_b32_e32 v29, s47, v29
    v_lshrrev_b32_e32 v30, 13, v7
    v_and_b32_e32 v30, s47, v30
    v_lshrrev_b32_e32 v31, 21, v7
    v_and_b32_e32 v31, s47, v31
    ds_read_b64 v[24:25], v28 offset:0
    ds_read_b64 v[26:27], v29 offset:0
    ds_read_b64 v[48:49], v30 offset:0
    ds_read_b64 v[52:53], v31 offset:0
    s_waitcnt lgkmcnt(2)
    v_pk_fma_f32 v[50:51], v[16:17], v[24:25], v[50:51]
    v_pk_fma_f32 v[50:51], v[18:19], v[26:27], v[50:51]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[50:51], v[20:21], v[48:49], v[50:51]
    v_pk_fma_f32 v[50:51], v[22:23], v[52:53], v[50:51]
    v_add_f32_e32 v40, v40, v41
    v_lshlrev_b32_e32 v38, 23, v35
    v_cmp_eq_u32_e32 vcc, 0, v35
    v_cndmask_b32_e32 v38, v38, v42, vcc
    v_cmp_eq_u32_e32 vcc, s48, v35
    v_cndmask_b32_e32 v38, v38, v43, vcc
    v_mul_f32_e32 v38, s53, v38
    v_fma_f32 v36, v40, v38, v36
    v_add_f32_e32 v50, v50, v51
    v_lshlrev_b32_e32 v38, 23, v39
    v_cmp_eq_u32_e32 vcc, 0, v39
    v_cndmask_b32_e32 v38, v38, v42, vcc
    v_cmp_eq_u32_e32 vcc, s48, v39
    v_cndmask_b32_e32 v38, v38, v43, vcc
    v_mul_f32_e32 v38, s53, v38
    v_fma_f32 v37, v50, v38, v37
    s_mov_b32 s55, s56
    s_cmp_lt_u32 s55, s33
    s_cbranch_scc0 .Lp1_next_exp
    global_load_dwordx4 v[8:11],  v46, s[44:45] offset:0
    global_load_dwordx4 v[12:15], v46, s[44:45] offset:16
    s_branch .Lp1_k_loop
.Lp1_next_exp:
    s_add_u32 s49, s49, 1
    s_branch .Lp1_exp_loop
.Lpath_k512:
    v_lshlrev_b32_e32 v44, 2, v32
    v_lshrrev_b32_e32 v45, 2, v32
    v_lshlrev_b32_e32 v46, 4, v32
    v_lshlrev_b32_e32 v47, 3, v32
    s_mov_b32 s49, 0
.Lp2_exp_loop:
    s_cmp_lt_u32 s49, s25
    s_cbranch_scc0 .Lreduce_out
    s_add_u32 s50, s29, s49
    s_lshl_b32 s51, s50, 2
    s_load_dword s52, s[12:13], s51
    s_load_dword s53, s[14:15], s51
    s_waitcnt lgkmcnt(0)
    s_cmp_lt_i32 s52, 0
    s_cbranch_scc1 .Lp2_next_exp
    s_mul_i32 s51, s52, 768
    s_add_u32 s51, s51, s28
    s_mul_i32 s54, s51, s30
    s_mul_hi_u32 s55, s51, s30
    s_add_u32 s36, s8, s54
    s_addc_u32 s37, s9, s55
    s_add_u32 s38, s36, s30
    s_addc_u32 s39, s37, 0
    s_mul_i32 s54, s51, s31
    s_mul_hi_u32 s55, s51, s31
    s_add_u32 s40, s10, s54
    s_addc_u32 s41, s11, s55
    s_add_u32 s42, s40, s31
    s_addc_u32 s43, s41, 0
    s_mul_i32 s54, s50, s32
    s_mul_hi_u32 s55, s50, s32
    s_add_u32 s44, s6, s54
    s_addc_u32 s45, s7, s55
    s_mov_b32 s55, 0
.Lp2_k_loop:
    s_sub_u32 s56, s24, s55
    v_cmp_gt_u32_e64 s[58:59], s56, v47
    s_and_saveexec_b64 s[60:61], s[58:59]
    global_load_dword   v0,      v44, s[36:37] offset:0 slc
    global_load_dword   v2,      v44, s[38:39] offset:0 slc
    global_load_ubyte   v33,     v45, s[40:41] offset:0 slc
    global_load_ubyte   v34,     v45, s[42:43] offset:0 slc
    global_load_dwordx4 v[8:11], v46, s[44:45] offset:0
    s_waitcnt vmcnt(0)
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_mov_b32_e32 v50, 0
    v_mov_b32_e32 v51, 0
    v_lshlrev_b32_e32 v16, 16, v8
    v_and_b32_e32 v17, s46, v8
    v_lshlrev_b32_e32 v18, 16, v9
    v_and_b32_e32 v19, s46, v9
    v_lshlrev_b32_e32 v20, 16, v10
    v_and_b32_e32 v21, s46, v10
    v_lshlrev_b32_e32 v22, 16, v11
    v_and_b32_e32 v23, s46, v11
    v_lshlrev_b32_e32 v28, 3, v0
    v_and_b32_e32 v28, s47, v28
    v_lshrrev_b32_e32 v29, 5, v0
    v_and_b32_e32 v29, s47, v29
    v_lshrrev_b32_e32 v30, 13, v0
    v_and_b32_e32 v30, s47, v30
    v_lshrrev_b32_e32 v31, 21, v0
    v_and_b32_e32 v31, s47, v31
    ds_read_b64 v[24:25], v28 offset:0
    ds_read_b64 v[26:27], v29 offset:0
    ds_read_b64 v[48:49], v30 offset:0
    ds_read_b64 v[52:53], v31 offset:0
    s_waitcnt lgkmcnt(2)
    v_pk_fma_f32 v[40:41], v[16:17], v[24:25], v[40:41]
    v_pk_fma_f32 v[40:41], v[18:19], v[26:27], v[40:41]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[40:41], v[20:21], v[48:49], v[40:41]
    v_pk_fma_f32 v[40:41], v[22:23], v[52:53], v[40:41]
    v_lshlrev_b32_e32 v28, 3, v2
    v_and_b32_e32 v28, s47, v28
    v_lshrrev_b32_e32 v29, 5, v2
    v_and_b32_e32 v29, s47, v29
    v_lshrrev_b32_e32 v30, 13, v2
    v_and_b32_e32 v30, s47, v30
    v_lshrrev_b32_e32 v31, 21, v2
    v_and_b32_e32 v31, s47, v31
    ds_read_b64 v[24:25], v28 offset:0
    ds_read_b64 v[26:27], v29 offset:0
    ds_read_b64 v[48:49], v30 offset:0
    ds_read_b64 v[52:53], v31 offset:0
    s_waitcnt lgkmcnt(2)
    v_pk_fma_f32 v[50:51], v[16:17], v[24:25], v[50:51]
    v_pk_fma_f32 v[50:51], v[18:19], v[26:27], v[50:51]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[50:51], v[20:21], v[48:49], v[50:51]
    v_pk_fma_f32 v[50:51], v[22:23], v[52:53], v[50:51]
    v_add_f32_e32 v40, v40, v41
    v_lshlrev_b32_e32 v38, 23, v33
    v_cmp_eq_u32_e32 vcc, 0, v33
    v_cndmask_b32_e32 v38, v38, v42, vcc
    v_cmp_eq_u32_e32 vcc, s48, v33
    v_cndmask_b32_e32 v38, v38, v43, vcc
    v_mul_f32_e32 v38, s53, v38
    v_fma_f32 v36, v40, v38, v36
    v_add_f32_e32 v50, v50, v51
    v_lshlrev_b32_e32 v38, 23, v34
    v_cmp_eq_u32_e32 vcc, 0, v34
    v_cndmask_b32_e32 v38, v38, v42, vcc
    v_cmp_eq_u32_e32 vcc, s48, v34
    v_cndmask_b32_e32 v38, v38, v43, vcc
    v_mul_f32_e32 v38, s53, v38
    v_fma_f32 v37, v50, v38, v37
    s_mov_b64 exec, s[60:61]
    s_add_u32 s55, s55, 512
    s_cmp_lt_u32 s55, s24
    s_cbranch_scc0 .Lp2_next_exp
    s_add_u32 s36, s36, 256
    s_addc_u32 s37, s37, 0
    s_add_u32 s38, s38, 256
    s_addc_u32 s39, s39, 0
    s_add_u32 s40, s40, 16
    s_addc_u32 s41, s41, 0
    s_add_u32 s42, s42, 16
    s_addc_u32 s43, s43, 0
    s_add_u32 s44, s44, 1024
    s_addc_u32 s45, s45, 0
    s_branch .Lp2_k_loop
.Lp2_next_exp:
    s_add_u32 s49, s49, 1
    s_branch .Lp2_exp_loop
.Lreduce_out:
    s_nop 1
    v_mov_b32_dpp v54, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v55, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v36, v36, v54
    v_add_f32_e32 v37, v37, v55
    s_nop 1
    v_mov_b32_dpp v54, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v55, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v36, v36, v54
    v_add_f32_e32 v37, v37, v55
    s_nop 1
    v_mov_b32_dpp v54, v36 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v55, v37 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v36, v36, v54
    v_add_f32_e32 v37, v37, v55
    s_nop 1
    v_mov_b32_dpp v54, v36 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v55, v37 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v36, v36, v54
    v_add_f32_e32 v37, v37, v55
    s_nop 0
    v_readlane_b32 s50, v36, 0
    v_readlane_b32 s51, v36, 16
    v_readlane_b32 s52, v36, 32
    v_readlane_b32 s53, v36, 48
    v_mov_b32_e32 v54, s50
    v_add_f32_e32 v54, s51, v54
    v_mov_b32_e32 v55, s52
    v_add_f32_e32 v55, s53, v55
    v_add_f32_e32 v36, v54, v55
    v_readlane_b32 s50, v37, 0
    v_readlane_b32 s51, v37, 16
    v_readlane_b32 s52, v37, 32
    v_readlane_b32 s53, v37, 48
    v_mov_b32_e32 v54, s50
    v_add_f32_e32 v54, s51, v54
    v_mov_b32_e32 v55, s52
    v_add_f32_e32 v55, s53, v55
    v_add_f32_e32 v37, v54, v55
    v_cmp_eq_u32_e32 vcc, 0, v32
    s_and_saveexec_b64 s[60:61], vcc
    s_mul_i32 s50, s27, 768
    s_add_u32 s50, s50, s28
    s_lshl_b32 s52, s50, 2
    s_lshr_b32 s53, s50, 30
    s_add_u32 s54, s20, s52
    s_addc_u32 s55, s21, s53
    v_mov_b32_e32 v54, 0
    global_store_dwordx2 v54, v[36:37], s[54:55]
    s_mov_b64 exec, s[60:61]
.Lexit:
    s_endpgm
.Lfunc_end_nc_moe_mxfp4_w2_reduce_n768_kp:
    .size nc_moe_mxfp4_w2_reduce_n768_kp, .Lfunc_end_nc_moe_mxfp4_w2_reduce_n768_kp-nc_moe_mxfp4_w2_reduce_n768_kp

.rodata
.p2align 6
.amdhsa_kernel nc_moe_mxfp4_w2_reduce_n768_kp
    .amdhsa_group_segment_fixed_size 2048
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 64
    .amdhsa_user_sgpr_count 16
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_kernarg_preload_length 10
    .amdhsa_user_sgpr_kernarg_preload_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 1
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 56
    .amdhsa_next_free_sgpr 72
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
        .size: 8
        .value_kind: global_buffer
        .address_space: global
      - .offset: 40
        .size: 8
        .value_kind: global_buffer
        .address_space: global
      - .offset: 48
        .size: 8
        .value_kind: global_buffer
        .address_space: global
      - .offset: 56
        .size: 4
        .value_kind: by_value
      - .offset: 60
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 2048
    .kernarg_segment_align: 8
    .kernarg_segment_size: 64
    .max_flat_workgroup_size: 64
    .name: nc_moe_mxfp4_w2_reduce_n768_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 72
    .symbol: nc_moe_mxfp4_w2_reduce_n768_kp.kd
    .vgpr_count: 56
    .agpr_count: 0
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
