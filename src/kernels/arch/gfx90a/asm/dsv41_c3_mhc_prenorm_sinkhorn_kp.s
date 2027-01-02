.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl dsv41_c3_mhc_prenorm_sinkhorn_kp
.p2align 8
.type dsv41_c3_mhc_prenorm_sinkhorn_kp,@function
dsv41_c3_mhc_prenorm_sinkhorn_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_mov_b64 s[24:25], s[4:5]
    s_load_dwordx4 s[20:23], s[24:25], 0x28
    s_mov_b32 s28, s16
    s_mov_b32 s29, s17
    s_mov_b32 s18, s14
    s_mov_b32 s19, s15
    s_mov_b64 s[16:17], s[12:13]
    s_mov_b64 s[12:13], s[10:11]
    s_mov_b64 s[10:11], s[8:9]
    s_mov_b64 s[8:9],   s[6:7]
    v_mov_b32_e32 v54, v0
    v_and_b32_e32 v55, 63, v54
    v_lshrrev_b32_e32 v50, 6, v54
    v_lshlrev_b32_e32 v48, 3, v55
    v_lshlrev_b32_e32 v49, 4, v55
    v_readfirstlane_b32 s14, v50
    s_waitcnt lgkmcnt(0)
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lexit
    v_mov_b32_e32 v0, 0
    v_mov_b32_e32 v1, 0
    v_mov_b32_e32 v2, 0
    v_mov_b32_e32 v3, 0
    v_mov_b32_e32 v4, 0
    v_mov_b32_e32 v5, 0
    v_mov_b32_e32 v6, 0
    v_mov_b32_e32 v7, 0
    v_mov_b32_e32 v8, 0
    v_mov_b32_e32 v9, 0
    v_mov_b32_e32 v10, 0
    v_mov_b32_e32 v11, 0
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    v_mov_b32_e32 v16, 0
    v_mov_b32_e32 v17, 0
    v_mov_b32_e32 v18, 0
    v_mov_b32_e32 v19, 0
    v_mov_b32_e32 v20, 0
    v_mov_b32_e32 v21, 0
    v_mov_b32_e32 v22, 0
    v_mov_b32_e32 v23, 0
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_mov_b32_e32 v27, 0
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    v_mov_b32_e32 v30, 0
    v_mov_b32_e32 v31, 0
    s_mul_i32 s32, s28, s21
    s_min_u32 s50, s28, s22
    s_add_u32 s32, s32, s50
    s_cmp_lt_u32 s28, s22
    s_cselect_b32 s50, 1, 0
    s_add_u32 s33, s21, s50
    s_add_u32 s34, s32, s33
    s_lshl_b32 s26, s19, 1
    s_lshl_b32 s27, s19, 2
    s_mov_b32 s44, 0xFFFF0000
    s_mul_i32 s45, s18, 25
    s_cmp_eq_u32 s29, 6
    s_cbranch_scc1 .Lsq_path
    s_lshl_b32 s31, s29, 2
    s_add_u32 s31, s31, s14
    s_mul_i32 s50, s31, s27
    s_mul_hi_u32 s51, s31, s27
    s_lshl_b32 s52, s32, 10
    s_lshr_b32 s53, s32, 22
    s_add_u32 s50, s50, s52
    s_addc_u32 s51, s51, s53
    s_add_u32 s36, s10, s50
    s_addc_u32 s37, s11, s51
    s_lshl_b32 s52, s32, 9
    s_lshr_b32 s53, s32, 23
    s_add_u32 s38, s8, s52
    s_addc_u32 s39, s9, s53
    s_mov_b32 s35, s32
    s_cmp_lt_u32 s35, s34
    s_cbranch_scc0 .Lfn_done
    global_load_dwordx4 v[32:35], v49, s[36:37] offset:0 slc
.Lfn_loop:
    s_add_u32 s50, s35, 1
    s_cmp_lt_u32 s50, s34
    s_cselect_b32 s51, 1, 0
    s_mov_b64 s[42:43], s[38:39]
    global_load_dwordx2 v[40:41], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 1
    s_cbranch_scc0 .LfnA_g0_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[42:43], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 2
    s_cbranch_scc0 .LfnA_g0_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[44:45], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 3
    s_cbranch_scc0 .LfnA_g0_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[46:47], v48, s[42:43] offset:0
.LfnA_g0_ld_done:
    s_cmp_le_u32 s18, 4
    s_cbranch_scc0 .LfnA_g0_wait0
    s_cmp_eq_u32 s51, 0
    s_cbranch_scc1 .LfnA_g0_wait0
    s_add_u32 s36, s36, 1024
    s_addc_u32 s37, s37, 0
    global_load_dwordx4 v[36:39], v49, s[36:37] offset:0 slc
    s_waitcnt vmcnt(1)
    s_branch .LfnA_g0_comp
.LfnA_g0_wait0:
    s_waitcnt vmcnt(0)
.LfnA_g0_comp:
    v_lshlrev_b32_e32 v50, 16, v40
    v_and_b32_e32 v51, s44, v40
    v_lshlrev_b32_e32 v52, 16, v41
    v_and_b32_e32 v53, s44, v41
    v_pk_fma_f32 v[0:1], v[50:51], v[32:33], v[0:1]
    v_pk_fma_f32 v[0:1], v[52:53], v[34:35], v[0:1]
    s_cmp_le_u32 s18, 1
    s_cbranch_scc1 .LfnA_end
    v_lshlrev_b32_e32 v50, 16, v42
    v_and_b32_e32 v51, s44, v42
    v_lshlrev_b32_e32 v52, 16, v43
    v_and_b32_e32 v53, s44, v43
    v_pk_fma_f32 v[2:3], v[50:51], v[32:33], v[2:3]
    v_pk_fma_f32 v[2:3], v[52:53], v[34:35], v[2:3]
    s_cmp_le_u32 s18, 2
    s_cbranch_scc1 .LfnA_end
    v_lshlrev_b32_e32 v50, 16, v44
    v_and_b32_e32 v51, s44, v44
    v_lshlrev_b32_e32 v52, 16, v45
    v_and_b32_e32 v53, s44, v45
    v_pk_fma_f32 v[4:5], v[50:51], v[32:33], v[4:5]
    v_pk_fma_f32 v[4:5], v[52:53], v[34:35], v[4:5]
    s_cmp_le_u32 s18, 3
    s_cbranch_scc1 .LfnA_end
    v_lshlrev_b32_e32 v50, 16, v46
    v_and_b32_e32 v51, s44, v46
    v_lshlrev_b32_e32 v52, 16, v47
    v_and_b32_e32 v53, s44, v47
    v_pk_fma_f32 v[6:7], v[50:51], v[32:33], v[6:7]
    v_pk_fma_f32 v[6:7], v[52:53], v[34:35], v[6:7]
    s_cmp_le_u32 s18, 4
    s_cbranch_scc1 .LfnA_end
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[40:41], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 5
    s_cbranch_scc0 .LfnA_g1_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[42:43], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 6
    s_cbranch_scc0 .LfnA_g1_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[44:45], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 7
    s_cbranch_scc0 .LfnA_g1_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[46:47], v48, s[42:43] offset:0
.LfnA_g1_ld_done:
    s_cmp_le_u32 s18, 8
    s_cbranch_scc0 .LfnA_g1_wait0
    s_cmp_eq_u32 s51, 0
    s_cbranch_scc1 .LfnA_g1_wait0
    s_add_u32 s36, s36, 1024
    s_addc_u32 s37, s37, 0
    global_load_dwordx4 v[36:39], v49, s[36:37] offset:0 slc
    s_waitcnt vmcnt(1)
    s_branch .LfnA_g1_comp
.LfnA_g1_wait0:
    s_waitcnt vmcnt(0)
.LfnA_g1_comp:
    v_lshlrev_b32_e32 v50, 16, v40
    v_and_b32_e32 v51, s44, v40
    v_lshlrev_b32_e32 v52, 16, v41
    v_and_b32_e32 v53, s44, v41
    v_pk_fma_f32 v[8:9], v[50:51], v[32:33], v[8:9]
    v_pk_fma_f32 v[8:9], v[52:53], v[34:35], v[8:9]
    s_cmp_le_u32 s18, 5
    s_cbranch_scc1 .LfnA_end
    v_lshlrev_b32_e32 v50, 16, v42
    v_and_b32_e32 v51, s44, v42
    v_lshlrev_b32_e32 v52, 16, v43
    v_and_b32_e32 v53, s44, v43
    v_pk_fma_f32 v[10:11], v[50:51], v[32:33], v[10:11]
    v_pk_fma_f32 v[10:11], v[52:53], v[34:35], v[10:11]
    s_cmp_le_u32 s18, 6
    s_cbranch_scc1 .LfnA_end
    v_lshlrev_b32_e32 v50, 16, v44
    v_and_b32_e32 v51, s44, v44
    v_lshlrev_b32_e32 v52, 16, v45
    v_and_b32_e32 v53, s44, v45
    v_pk_fma_f32 v[12:13], v[50:51], v[32:33], v[12:13]
    v_pk_fma_f32 v[12:13], v[52:53], v[34:35], v[12:13]
    s_cmp_le_u32 s18, 7
    s_cbranch_scc1 .LfnA_end
    v_lshlrev_b32_e32 v50, 16, v46
    v_and_b32_e32 v51, s44, v46
    v_lshlrev_b32_e32 v52, 16, v47
    v_and_b32_e32 v53, s44, v47
    v_pk_fma_f32 v[14:15], v[50:51], v[32:33], v[14:15]
    v_pk_fma_f32 v[14:15], v[52:53], v[34:35], v[14:15]
    s_cmp_le_u32 s18, 8
    s_cbranch_scc1 .LfnA_end
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[40:41], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 9
    s_cbranch_scc0 .LfnA_g2_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[42:43], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 10
    s_cbranch_scc0 .LfnA_g2_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[44:45], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 11
    s_cbranch_scc0 .LfnA_g2_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[46:47], v48, s[42:43] offset:0
.LfnA_g2_ld_done:
    s_cmp_le_u32 s18, 12
    s_cbranch_scc0 .LfnA_g2_wait0
    s_cmp_eq_u32 s51, 0
    s_cbranch_scc1 .LfnA_g2_wait0
    s_add_u32 s36, s36, 1024
    s_addc_u32 s37, s37, 0
    global_load_dwordx4 v[36:39], v49, s[36:37] offset:0 slc
    s_waitcnt vmcnt(1)
    s_branch .LfnA_g2_comp
.LfnA_g2_wait0:
    s_waitcnt vmcnt(0)
.LfnA_g2_comp:
    v_lshlrev_b32_e32 v50, 16, v40
    v_and_b32_e32 v51, s44, v40
    v_lshlrev_b32_e32 v52, 16, v41
    v_and_b32_e32 v53, s44, v41
    v_pk_fma_f32 v[16:17], v[50:51], v[32:33], v[16:17]
    v_pk_fma_f32 v[16:17], v[52:53], v[34:35], v[16:17]
    s_cmp_le_u32 s18, 9
    s_cbranch_scc1 .LfnA_end
    v_lshlrev_b32_e32 v50, 16, v42
    v_and_b32_e32 v51, s44, v42
    v_lshlrev_b32_e32 v52, 16, v43
    v_and_b32_e32 v53, s44, v43
    v_pk_fma_f32 v[18:19], v[50:51], v[32:33], v[18:19]
    v_pk_fma_f32 v[18:19], v[52:53], v[34:35], v[18:19]
    s_cmp_le_u32 s18, 10
    s_cbranch_scc1 .LfnA_end
    v_lshlrev_b32_e32 v50, 16, v44
    v_and_b32_e32 v51, s44, v44
    v_lshlrev_b32_e32 v52, 16, v45
    v_and_b32_e32 v53, s44, v45
    v_pk_fma_f32 v[20:21], v[50:51], v[32:33], v[20:21]
    v_pk_fma_f32 v[20:21], v[52:53], v[34:35], v[20:21]
    s_cmp_le_u32 s18, 11
    s_cbranch_scc1 .LfnA_end
    v_lshlrev_b32_e32 v50, 16, v46
    v_and_b32_e32 v51, s44, v46
    v_lshlrev_b32_e32 v52, 16, v47
    v_and_b32_e32 v53, s44, v47
    v_pk_fma_f32 v[22:23], v[50:51], v[32:33], v[22:23]
    v_pk_fma_f32 v[22:23], v[52:53], v[34:35], v[22:23]
    s_cmp_le_u32 s18, 12
    s_cbranch_scc1 .LfnA_end
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[40:41], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 13
    s_cbranch_scc0 .LfnA_g3_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[42:43], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 14
    s_cbranch_scc0 .LfnA_g3_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[44:45], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 15
    s_cbranch_scc0 .LfnA_g3_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[46:47], v48, s[42:43] offset:0
.LfnA_g3_ld_done:
    s_cmp_le_u32 s18, 16
    s_cbranch_scc0 .LfnA_g3_wait0
    s_cmp_eq_u32 s51, 0
    s_cbranch_scc1 .LfnA_g3_wait0
    s_add_u32 s36, s36, 1024
    s_addc_u32 s37, s37, 0
    global_load_dwordx4 v[36:39], v49, s[36:37] offset:0 slc
    s_waitcnt vmcnt(1)
    s_branch .LfnA_g3_comp
.LfnA_g3_wait0:
    s_waitcnt vmcnt(0)
.LfnA_g3_comp:
    v_lshlrev_b32_e32 v50, 16, v40
    v_and_b32_e32 v51, s44, v40
    v_lshlrev_b32_e32 v52, 16, v41
    v_and_b32_e32 v53, s44, v41
    v_pk_fma_f32 v[24:25], v[50:51], v[32:33], v[24:25]
    v_pk_fma_f32 v[24:25], v[52:53], v[34:35], v[24:25]
    s_cmp_le_u32 s18, 13
    s_cbranch_scc1 .LfnA_end
    v_lshlrev_b32_e32 v50, 16, v42
    v_and_b32_e32 v51, s44, v42
    v_lshlrev_b32_e32 v52, 16, v43
    v_and_b32_e32 v53, s44, v43
    v_pk_fma_f32 v[26:27], v[50:51], v[32:33], v[26:27]
    v_pk_fma_f32 v[26:27], v[52:53], v[34:35], v[26:27]
    s_cmp_le_u32 s18, 14
    s_cbranch_scc1 .LfnA_end
    v_lshlrev_b32_e32 v50, 16, v44
    v_and_b32_e32 v51, s44, v44
    v_lshlrev_b32_e32 v52, 16, v45
    v_and_b32_e32 v53, s44, v45
    v_pk_fma_f32 v[28:29], v[50:51], v[32:33], v[28:29]
    v_pk_fma_f32 v[28:29], v[52:53], v[34:35], v[28:29]
    s_cmp_le_u32 s18, 15
    s_cbranch_scc1 .LfnA_end
    v_lshlrev_b32_e32 v50, 16, v46
    v_and_b32_e32 v51, s44, v46
    v_lshlrev_b32_e32 v52, 16, v47
    v_and_b32_e32 v53, s44, v47
    v_pk_fma_f32 v[30:31], v[50:51], v[32:33], v[30:31]
    v_pk_fma_f32 v[30:31], v[52:53], v[34:35], v[30:31]
    s_cmp_le_u32 s18, 16
    s_cbranch_scc1 .LfnA_end
.LfnA_end:
    s_add_u32 s35, s35, 1
    s_cmp_lt_u32 s35, s34
    s_cbranch_scc0 .Lfn_done
    s_add_u32 s38, s38, 512
    s_addc_u32 s39, s39, 0
    s_add_u32 s50, s35, 1
    s_cmp_lt_u32 s50, s34
    s_cselect_b32 s51, 1, 0
    s_mov_b64 s[42:43], s[38:39]
    global_load_dwordx2 v[40:41], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 1
    s_cbranch_scc0 .LfnB_g0_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[42:43], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 2
    s_cbranch_scc0 .LfnB_g0_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[44:45], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 3
    s_cbranch_scc0 .LfnB_g0_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[46:47], v48, s[42:43] offset:0
.LfnB_g0_ld_done:
    s_cmp_le_u32 s18, 4
    s_cbranch_scc0 .LfnB_g0_wait0
    s_cmp_eq_u32 s51, 0
    s_cbranch_scc1 .LfnB_g0_wait0
    s_add_u32 s36, s36, 1024
    s_addc_u32 s37, s37, 0
    global_load_dwordx4 v[32:35], v49, s[36:37] offset:0 slc
    s_waitcnt vmcnt(1)
    s_branch .LfnB_g0_comp
.LfnB_g0_wait0:
    s_waitcnt vmcnt(0)
.LfnB_g0_comp:
    v_lshlrev_b32_e32 v50, 16, v40
    v_and_b32_e32 v51, s44, v40
    v_lshlrev_b32_e32 v52, 16, v41
    v_and_b32_e32 v53, s44, v41
    v_pk_fma_f32 v[0:1], v[50:51], v[36:37], v[0:1]
    v_pk_fma_f32 v[0:1], v[52:53], v[38:39], v[0:1]
    s_cmp_le_u32 s18, 1
    s_cbranch_scc1 .LfnB_end
    v_lshlrev_b32_e32 v50, 16, v42
    v_and_b32_e32 v51, s44, v42
    v_lshlrev_b32_e32 v52, 16, v43
    v_and_b32_e32 v53, s44, v43
    v_pk_fma_f32 v[2:3], v[50:51], v[36:37], v[2:3]
    v_pk_fma_f32 v[2:3], v[52:53], v[38:39], v[2:3]
    s_cmp_le_u32 s18, 2
    s_cbranch_scc1 .LfnB_end
    v_lshlrev_b32_e32 v50, 16, v44
    v_and_b32_e32 v51, s44, v44
    v_lshlrev_b32_e32 v52, 16, v45
    v_and_b32_e32 v53, s44, v45
    v_pk_fma_f32 v[4:5], v[50:51], v[36:37], v[4:5]
    v_pk_fma_f32 v[4:5], v[52:53], v[38:39], v[4:5]
    s_cmp_le_u32 s18, 3
    s_cbranch_scc1 .LfnB_end
    v_lshlrev_b32_e32 v50, 16, v46
    v_and_b32_e32 v51, s44, v46
    v_lshlrev_b32_e32 v52, 16, v47
    v_and_b32_e32 v53, s44, v47
    v_pk_fma_f32 v[6:7], v[50:51], v[36:37], v[6:7]
    v_pk_fma_f32 v[6:7], v[52:53], v[38:39], v[6:7]
    s_cmp_le_u32 s18, 4
    s_cbranch_scc1 .LfnB_end
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[40:41], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 5
    s_cbranch_scc0 .LfnB_g1_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[42:43], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 6
    s_cbranch_scc0 .LfnB_g1_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[44:45], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 7
    s_cbranch_scc0 .LfnB_g1_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[46:47], v48, s[42:43] offset:0
.LfnB_g1_ld_done:
    s_cmp_le_u32 s18, 8
    s_cbranch_scc0 .LfnB_g1_wait0
    s_cmp_eq_u32 s51, 0
    s_cbranch_scc1 .LfnB_g1_wait0
    s_add_u32 s36, s36, 1024
    s_addc_u32 s37, s37, 0
    global_load_dwordx4 v[32:35], v49, s[36:37] offset:0 slc
    s_waitcnt vmcnt(1)
    s_branch .LfnB_g1_comp
.LfnB_g1_wait0:
    s_waitcnt vmcnt(0)
.LfnB_g1_comp:
    v_lshlrev_b32_e32 v50, 16, v40
    v_and_b32_e32 v51, s44, v40
    v_lshlrev_b32_e32 v52, 16, v41
    v_and_b32_e32 v53, s44, v41
    v_pk_fma_f32 v[8:9], v[50:51], v[36:37], v[8:9]
    v_pk_fma_f32 v[8:9], v[52:53], v[38:39], v[8:9]
    s_cmp_le_u32 s18, 5
    s_cbranch_scc1 .LfnB_end
    v_lshlrev_b32_e32 v50, 16, v42
    v_and_b32_e32 v51, s44, v42
    v_lshlrev_b32_e32 v52, 16, v43
    v_and_b32_e32 v53, s44, v43
    v_pk_fma_f32 v[10:11], v[50:51], v[36:37], v[10:11]
    v_pk_fma_f32 v[10:11], v[52:53], v[38:39], v[10:11]
    s_cmp_le_u32 s18, 6
    s_cbranch_scc1 .LfnB_end
    v_lshlrev_b32_e32 v50, 16, v44
    v_and_b32_e32 v51, s44, v44
    v_lshlrev_b32_e32 v52, 16, v45
    v_and_b32_e32 v53, s44, v45
    v_pk_fma_f32 v[12:13], v[50:51], v[36:37], v[12:13]
    v_pk_fma_f32 v[12:13], v[52:53], v[38:39], v[12:13]
    s_cmp_le_u32 s18, 7
    s_cbranch_scc1 .LfnB_end
    v_lshlrev_b32_e32 v50, 16, v46
    v_and_b32_e32 v51, s44, v46
    v_lshlrev_b32_e32 v52, 16, v47
    v_and_b32_e32 v53, s44, v47
    v_pk_fma_f32 v[14:15], v[50:51], v[36:37], v[14:15]
    v_pk_fma_f32 v[14:15], v[52:53], v[38:39], v[14:15]
    s_cmp_le_u32 s18, 8
    s_cbranch_scc1 .LfnB_end
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[40:41], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 9
    s_cbranch_scc0 .LfnB_g2_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[42:43], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 10
    s_cbranch_scc0 .LfnB_g2_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[44:45], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 11
    s_cbranch_scc0 .LfnB_g2_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[46:47], v48, s[42:43] offset:0
.LfnB_g2_ld_done:
    s_cmp_le_u32 s18, 12
    s_cbranch_scc0 .LfnB_g2_wait0
    s_cmp_eq_u32 s51, 0
    s_cbranch_scc1 .LfnB_g2_wait0
    s_add_u32 s36, s36, 1024
    s_addc_u32 s37, s37, 0
    global_load_dwordx4 v[32:35], v49, s[36:37] offset:0 slc
    s_waitcnt vmcnt(1)
    s_branch .LfnB_g2_comp
.LfnB_g2_wait0:
    s_waitcnt vmcnt(0)
.LfnB_g2_comp:
    v_lshlrev_b32_e32 v50, 16, v40
    v_and_b32_e32 v51, s44, v40
    v_lshlrev_b32_e32 v52, 16, v41
    v_and_b32_e32 v53, s44, v41
    v_pk_fma_f32 v[16:17], v[50:51], v[36:37], v[16:17]
    v_pk_fma_f32 v[16:17], v[52:53], v[38:39], v[16:17]
    s_cmp_le_u32 s18, 9
    s_cbranch_scc1 .LfnB_end
    v_lshlrev_b32_e32 v50, 16, v42
    v_and_b32_e32 v51, s44, v42
    v_lshlrev_b32_e32 v52, 16, v43
    v_and_b32_e32 v53, s44, v43
    v_pk_fma_f32 v[18:19], v[50:51], v[36:37], v[18:19]
    v_pk_fma_f32 v[18:19], v[52:53], v[38:39], v[18:19]
    s_cmp_le_u32 s18, 10
    s_cbranch_scc1 .LfnB_end
    v_lshlrev_b32_e32 v50, 16, v44
    v_and_b32_e32 v51, s44, v44
    v_lshlrev_b32_e32 v52, 16, v45
    v_and_b32_e32 v53, s44, v45
    v_pk_fma_f32 v[20:21], v[50:51], v[36:37], v[20:21]
    v_pk_fma_f32 v[20:21], v[52:53], v[38:39], v[20:21]
    s_cmp_le_u32 s18, 11
    s_cbranch_scc1 .LfnB_end
    v_lshlrev_b32_e32 v50, 16, v46
    v_and_b32_e32 v51, s44, v46
    v_lshlrev_b32_e32 v52, 16, v47
    v_and_b32_e32 v53, s44, v47
    v_pk_fma_f32 v[22:23], v[50:51], v[36:37], v[22:23]
    v_pk_fma_f32 v[22:23], v[52:53], v[38:39], v[22:23]
    s_cmp_le_u32 s18, 12
    s_cbranch_scc1 .LfnB_end
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[40:41], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 13
    s_cbranch_scc0 .LfnB_g3_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[42:43], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 14
    s_cbranch_scc0 .LfnB_g3_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[44:45], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 15
    s_cbranch_scc0 .LfnB_g3_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[46:47], v48, s[42:43] offset:0
.LfnB_g3_ld_done:
    s_cmp_le_u32 s18, 16
    s_cbranch_scc0 .LfnB_g3_wait0
    s_cmp_eq_u32 s51, 0
    s_cbranch_scc1 .LfnB_g3_wait0
    s_add_u32 s36, s36, 1024
    s_addc_u32 s37, s37, 0
    global_load_dwordx4 v[32:35], v49, s[36:37] offset:0 slc
    s_waitcnt vmcnt(1)
    s_branch .LfnB_g3_comp
.LfnB_g3_wait0:
    s_waitcnt vmcnt(0)
.LfnB_g3_comp:
    v_lshlrev_b32_e32 v50, 16, v40
    v_and_b32_e32 v51, s44, v40
    v_lshlrev_b32_e32 v52, 16, v41
    v_and_b32_e32 v53, s44, v41
    v_pk_fma_f32 v[24:25], v[50:51], v[36:37], v[24:25]
    v_pk_fma_f32 v[24:25], v[52:53], v[38:39], v[24:25]
    s_cmp_le_u32 s18, 13
    s_cbranch_scc1 .LfnB_end
    v_lshlrev_b32_e32 v50, 16, v42
    v_and_b32_e32 v51, s44, v42
    v_lshlrev_b32_e32 v52, 16, v43
    v_and_b32_e32 v53, s44, v43
    v_pk_fma_f32 v[26:27], v[50:51], v[36:37], v[26:27]
    v_pk_fma_f32 v[26:27], v[52:53], v[38:39], v[26:27]
    s_cmp_le_u32 s18, 14
    s_cbranch_scc1 .LfnB_end
    v_lshlrev_b32_e32 v50, 16, v44
    v_and_b32_e32 v51, s44, v44
    v_lshlrev_b32_e32 v52, 16, v45
    v_and_b32_e32 v53, s44, v45
    v_pk_fma_f32 v[28:29], v[50:51], v[36:37], v[28:29]
    v_pk_fma_f32 v[28:29], v[52:53], v[38:39], v[28:29]
    s_cmp_le_u32 s18, 15
    s_cbranch_scc1 .LfnB_end
    v_lshlrev_b32_e32 v50, 16, v46
    v_and_b32_e32 v51, s44, v46
    v_lshlrev_b32_e32 v52, 16, v47
    v_and_b32_e32 v53, s44, v47
    v_pk_fma_f32 v[30:31], v[50:51], v[36:37], v[30:31]
    v_pk_fma_f32 v[30:31], v[52:53], v[38:39], v[30:31]
    s_cmp_le_u32 s18, 16
    s_cbranch_scc1 .LfnB_end
.LfnB_end:
    s_add_u32 s35, s35, 1
    s_cmp_lt_u32 s35, s34
    s_cbranch_scc0 .Lfn_done
    s_add_u32 s38, s38, 512
    s_addc_u32 s39, s39, 0
    s_branch .Lfn_loop
.Lfn_done:
    v_add_f32_e32 v0, v0, v1
    v_add_f32_e32 v1, v2, v3
    v_add_f32_e32 v2, v4, v5
    v_add_f32_e32 v3, v6, v7
    s_nop 1
    v_mov_b32_dpp v40, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v0, v0, v40
    v_add_f32_e32 v1, v1, v41
    v_add_f32_e32 v2, v2, v42
    v_add_f32_e32 v3, v3, v43
    s_nop 1
    v_mov_b32_dpp v40, v0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v0, v0, v40
    v_add_f32_e32 v1, v1, v41
    v_add_f32_e32 v2, v2, v42
    v_add_f32_e32 v3, v3, v43
    s_nop 1
    v_mov_b32_dpp v40, v0 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v1 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v2 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v3 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v0, v0, v40
    v_add_f32_e32 v1, v1, v41
    v_add_f32_e32 v2, v2, v42
    v_add_f32_e32 v3, v3, v43
    s_nop 1
    v_mov_b32_dpp v40, v0 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v1 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v2 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v3 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v0, v0, v40
    v_add_f32_e32 v1, v1, v41
    v_add_f32_e32 v2, v2, v42
    v_add_f32_e32 v3, v3, v43
    s_nop 0
    v_readlane_b32 s46, v0, 0
    v_readlane_b32 s47, v0, 16
    v_readlane_b32 s48, v0, 32
    v_readlane_b32 s49, v0, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v0, v40, v41
    v_readlane_b32 s46, v1, 0
    v_readlane_b32 s47, v1, 16
    v_readlane_b32 s48, v1, 32
    v_readlane_b32 s49, v1, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v1, v40, v41
    v_readlane_b32 s46, v2, 0
    v_readlane_b32 s47, v2, 16
    v_readlane_b32 s48, v2, 32
    v_readlane_b32 s49, v2, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v2, v40, v41
    v_readlane_b32 s46, v3, 0
    v_readlane_b32 s47, v3, 16
    v_readlane_b32 s48, v3, 32
    v_readlane_b32 s49, v3, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v3, v40, v41
    s_cmp_gt_u32 s18, 4
    s_cbranch_scc0 .Lfn_red_done
    v_add_f32_e32 v4, v8, v9
    v_add_f32_e32 v5, v10, v11
    v_add_f32_e32 v6, v12, v13
    v_add_f32_e32 v7, v14, v15
    s_nop 1
    v_mov_b32_dpp v40, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v4, v4, v40
    v_add_f32_e32 v5, v5, v41
    v_add_f32_e32 v6, v6, v42
    v_add_f32_e32 v7, v7, v43
    s_nop 1
    v_mov_b32_dpp v40, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v4, v4, v40
    v_add_f32_e32 v5, v5, v41
    v_add_f32_e32 v6, v6, v42
    v_add_f32_e32 v7, v7, v43
    s_nop 1
    v_mov_b32_dpp v40, v4 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v5 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v6 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v7 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v4, v4, v40
    v_add_f32_e32 v5, v5, v41
    v_add_f32_e32 v6, v6, v42
    v_add_f32_e32 v7, v7, v43
    s_nop 1
    v_mov_b32_dpp v40, v4 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v5 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v6 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v7 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v4, v4, v40
    v_add_f32_e32 v5, v5, v41
    v_add_f32_e32 v6, v6, v42
    v_add_f32_e32 v7, v7, v43
    s_nop 0
    v_readlane_b32 s46, v4, 0
    v_readlane_b32 s47, v4, 16
    v_readlane_b32 s48, v4, 32
    v_readlane_b32 s49, v4, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v4, v40, v41
    v_readlane_b32 s46, v5, 0
    v_readlane_b32 s47, v5, 16
    v_readlane_b32 s48, v5, 32
    v_readlane_b32 s49, v5, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v5, v40, v41
    v_readlane_b32 s46, v6, 0
    v_readlane_b32 s47, v6, 16
    v_readlane_b32 s48, v6, 32
    v_readlane_b32 s49, v6, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v6, v40, v41
    v_readlane_b32 s46, v7, 0
    v_readlane_b32 s47, v7, 16
    v_readlane_b32 s48, v7, 32
    v_readlane_b32 s49, v7, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v7, v40, v41
    s_cmp_gt_u32 s18, 8
    s_cbranch_scc0 .Lfn_red_done
    v_add_f32_e32 v8, v16, v17
    v_add_f32_e32 v9, v18, v19
    v_add_f32_e32 v10, v20, v21
    v_add_f32_e32 v11, v22, v23
    s_nop 1
    v_mov_b32_dpp v40, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v9 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v11 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v8, v8, v40
    v_add_f32_e32 v9, v9, v41
    v_add_f32_e32 v10, v10, v42
    v_add_f32_e32 v11, v11, v43
    s_nop 1
    v_mov_b32_dpp v40, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v9 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v10 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v11 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v8, v8, v40
    v_add_f32_e32 v9, v9, v41
    v_add_f32_e32 v10, v10, v42
    v_add_f32_e32 v11, v11, v43
    s_nop 1
    v_mov_b32_dpp v40, v8 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v9 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v10 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v11 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v8, v8, v40
    v_add_f32_e32 v9, v9, v41
    v_add_f32_e32 v10, v10, v42
    v_add_f32_e32 v11, v11, v43
    s_nop 1
    v_mov_b32_dpp v40, v8 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v9 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v10 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v11 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v8, v8, v40
    v_add_f32_e32 v9, v9, v41
    v_add_f32_e32 v10, v10, v42
    v_add_f32_e32 v11, v11, v43
    s_nop 0
    v_readlane_b32 s46, v8, 0
    v_readlane_b32 s47, v8, 16
    v_readlane_b32 s48, v8, 32
    v_readlane_b32 s49, v8, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v8, v40, v41
    v_readlane_b32 s46, v9, 0
    v_readlane_b32 s47, v9, 16
    v_readlane_b32 s48, v9, 32
    v_readlane_b32 s49, v9, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v9, v40, v41
    v_readlane_b32 s46, v10, 0
    v_readlane_b32 s47, v10, 16
    v_readlane_b32 s48, v10, 32
    v_readlane_b32 s49, v10, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v10, v40, v41
    v_readlane_b32 s46, v11, 0
    v_readlane_b32 s47, v11, 16
    v_readlane_b32 s48, v11, 32
    v_readlane_b32 s49, v11, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v11, v40, v41
    s_cmp_gt_u32 s18, 12
    s_cbranch_scc0 .Lfn_red_done
    v_add_f32_e32 v12, v24, v25
    v_add_f32_e32 v13, v26, v27
    v_add_f32_e32 v14, v28, v29
    v_add_f32_e32 v15, v30, v31
    s_nop 1
    v_mov_b32_dpp v40, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v13 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v40
    v_add_f32_e32 v13, v13, v41
    v_add_f32_e32 v14, v14, v42
    v_add_f32_e32 v15, v15, v43
    s_nop 1
    v_mov_b32_dpp v40, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v13 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v15 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v40
    v_add_f32_e32 v13, v13, v41
    v_add_f32_e32 v14, v14, v42
    v_add_f32_e32 v15, v15, v43
    s_nop 1
    v_mov_b32_dpp v40, v12 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v13 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v14 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v15 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v40
    v_add_f32_e32 v13, v13, v41
    v_add_f32_e32 v14, v14, v42
    v_add_f32_e32 v15, v15, v43
    s_nop 1
    v_mov_b32_dpp v40, v12 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v13 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v14 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v15 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v40
    v_add_f32_e32 v13, v13, v41
    v_add_f32_e32 v14, v14, v42
    v_add_f32_e32 v15, v15, v43
    s_nop 0
    v_readlane_b32 s46, v12, 0
    v_readlane_b32 s47, v12, 16
    v_readlane_b32 s48, v12, 32
    v_readlane_b32 s49, v12, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v12, v40, v41
    v_readlane_b32 s46, v13, 0
    v_readlane_b32 s47, v13, 16
    v_readlane_b32 s48, v13, 32
    v_readlane_b32 s49, v13, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v13, v40, v41
    v_readlane_b32 s46, v14, 0
    v_readlane_b32 s47, v14, 16
    v_readlane_b32 s48, v14, 32
    v_readlane_b32 s49, v14, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v14, v40, v41
    v_readlane_b32 s46, v15, 0
    v_readlane_b32 s47, v15, 16
    v_readlane_b32 s48, v15, 32
    v_readlane_b32 s49, v15, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v15, v40, v41
.Lfn_red_done:
    v_cmp_eq_u32_e32 vcc, 0, v55
    s_and_saveexec_b64 s[62:63], vcc
    s_mul_i32 s50, s28, s45
    s_add_u32 s50, s50, s31
    s_lshl_b32 s50, s50, 2
    s_add_u32 s52, s12, s50
    s_addc_u32 s53, s13, 0
    v_mov_b32_e32 v40, 0
    global_store_dword v40, v0, s[52:53] offset:0
    s_cmp_gt_u32 s18, 1
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v1, s[52:53] offset:100
    s_cmp_gt_u32 s18, 2
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v2, s[52:53] offset:200
    s_cmp_gt_u32 s18, 3
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v3, s[52:53] offset:300
    s_cmp_gt_u32 s18, 4
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v4, s[52:53] offset:400
    s_cmp_gt_u32 s18, 5
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v5, s[52:53] offset:500
    s_cmp_gt_u32 s18, 6
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v6, s[52:53] offset:600
    s_cmp_gt_u32 s18, 7
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v7, s[52:53] offset:700
    s_cmp_gt_u32 s18, 8
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v8, s[52:53] offset:800
    s_cmp_gt_u32 s18, 9
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v9, s[52:53] offset:900
    s_cmp_gt_u32 s18, 10
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v10, s[52:53] offset:1000
    s_cmp_gt_u32 s18, 11
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v11, s[52:53] offset:1100
    s_cmp_gt_u32 s18, 12
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v12, s[52:53] offset:1200
    s_cmp_gt_u32 s18, 13
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v13, s[52:53] offset:1300
    s_cmp_gt_u32 s18, 14
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v14, s[52:53] offset:1400
    s_cmp_gt_u32 s18, 15
    s_cbranch_scc0 .Lfn_st_done
    global_store_dword v40, v15, s[52:53] offset:1500
.Lfn_st_done:
    s_mov_b64 exec, s[62:63]
    s_branch .Lafter_partial_store
.Lsq_path:
    s_add_u32 s35, s32, s14
    s_lshl_b32 s52, s35, 9
    s_lshr_b32 s53, s35, 23
    s_add_u32 s38, s8, s52
    s_addc_u32 s39, s9, s53
.Lsq_loop:
    s_cmp_lt_u32 s35, s34
    s_cbranch_scc0 .Lsq_done
    s_mov_b64 s[42:43], s[38:39]
    global_load_dwordx2 v[40:41], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 1
    s_cbranch_scc0 .Lsq_g0_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[42:43], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 2
    s_cbranch_scc0 .Lsq_g0_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[44:45], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 3
    s_cbranch_scc0 .Lsq_g0_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[46:47], v48, s[42:43] offset:0
.Lsq_g0_ld_done:
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v50, 16, v40
    v_and_b32_e32 v51, s44, v40
    v_lshlrev_b32_e32 v52, 16, v41
    v_and_b32_e32 v53, s44, v41
    v_pk_fma_f32 v[0:1], v[50:51], v[50:51], v[0:1]
    v_pk_fma_f32 v[0:1], v[52:53], v[52:53], v[0:1]
    s_cmp_le_u32 s18, 1
    s_cbranch_scc1 .Lsq_chunk_next
    v_lshlrev_b32_e32 v50, 16, v42
    v_and_b32_e32 v51, s44, v42
    v_lshlrev_b32_e32 v52, 16, v43
    v_and_b32_e32 v53, s44, v43
    v_pk_fma_f32 v[2:3], v[50:51], v[50:51], v[2:3]
    v_pk_fma_f32 v[2:3], v[52:53], v[52:53], v[2:3]
    s_cmp_le_u32 s18, 2
    s_cbranch_scc1 .Lsq_chunk_next
    v_lshlrev_b32_e32 v50, 16, v44
    v_and_b32_e32 v51, s44, v44
    v_lshlrev_b32_e32 v52, 16, v45
    v_and_b32_e32 v53, s44, v45
    v_pk_fma_f32 v[4:5], v[50:51], v[50:51], v[4:5]
    v_pk_fma_f32 v[4:5], v[52:53], v[52:53], v[4:5]
    s_cmp_le_u32 s18, 3
    s_cbranch_scc1 .Lsq_chunk_next
    v_lshlrev_b32_e32 v50, 16, v46
    v_and_b32_e32 v51, s44, v46
    v_lshlrev_b32_e32 v52, 16, v47
    v_and_b32_e32 v53, s44, v47
    v_pk_fma_f32 v[6:7], v[50:51], v[50:51], v[6:7]
    v_pk_fma_f32 v[6:7], v[52:53], v[52:53], v[6:7]
    s_cmp_le_u32 s18, 4
    s_cbranch_scc1 .Lsq_chunk_next
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[40:41], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 5
    s_cbranch_scc0 .Lsq_g1_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[42:43], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 6
    s_cbranch_scc0 .Lsq_g1_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[44:45], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 7
    s_cbranch_scc0 .Lsq_g1_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[46:47], v48, s[42:43] offset:0
.Lsq_g1_ld_done:
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v50, 16, v40
    v_and_b32_e32 v51, s44, v40
    v_lshlrev_b32_e32 v52, 16, v41
    v_and_b32_e32 v53, s44, v41
    v_pk_fma_f32 v[8:9], v[50:51], v[50:51], v[8:9]
    v_pk_fma_f32 v[8:9], v[52:53], v[52:53], v[8:9]
    s_cmp_le_u32 s18, 5
    s_cbranch_scc1 .Lsq_chunk_next
    v_lshlrev_b32_e32 v50, 16, v42
    v_and_b32_e32 v51, s44, v42
    v_lshlrev_b32_e32 v52, 16, v43
    v_and_b32_e32 v53, s44, v43
    v_pk_fma_f32 v[10:11], v[50:51], v[50:51], v[10:11]
    v_pk_fma_f32 v[10:11], v[52:53], v[52:53], v[10:11]
    s_cmp_le_u32 s18, 6
    s_cbranch_scc1 .Lsq_chunk_next
    v_lshlrev_b32_e32 v50, 16, v44
    v_and_b32_e32 v51, s44, v44
    v_lshlrev_b32_e32 v52, 16, v45
    v_and_b32_e32 v53, s44, v45
    v_pk_fma_f32 v[12:13], v[50:51], v[50:51], v[12:13]
    v_pk_fma_f32 v[12:13], v[52:53], v[52:53], v[12:13]
    s_cmp_le_u32 s18, 7
    s_cbranch_scc1 .Lsq_chunk_next
    v_lshlrev_b32_e32 v50, 16, v46
    v_and_b32_e32 v51, s44, v46
    v_lshlrev_b32_e32 v52, 16, v47
    v_and_b32_e32 v53, s44, v47
    v_pk_fma_f32 v[14:15], v[50:51], v[50:51], v[14:15]
    v_pk_fma_f32 v[14:15], v[52:53], v[52:53], v[14:15]
    s_cmp_le_u32 s18, 8
    s_cbranch_scc1 .Lsq_chunk_next
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[40:41], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 9
    s_cbranch_scc0 .Lsq_g2_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[42:43], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 10
    s_cbranch_scc0 .Lsq_g2_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[44:45], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 11
    s_cbranch_scc0 .Lsq_g2_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[46:47], v48, s[42:43] offset:0
.Lsq_g2_ld_done:
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v50, 16, v40
    v_and_b32_e32 v51, s44, v40
    v_lshlrev_b32_e32 v52, 16, v41
    v_and_b32_e32 v53, s44, v41
    v_pk_fma_f32 v[16:17], v[50:51], v[50:51], v[16:17]
    v_pk_fma_f32 v[16:17], v[52:53], v[52:53], v[16:17]
    s_cmp_le_u32 s18, 9
    s_cbranch_scc1 .Lsq_chunk_next
    v_lshlrev_b32_e32 v50, 16, v42
    v_and_b32_e32 v51, s44, v42
    v_lshlrev_b32_e32 v52, 16, v43
    v_and_b32_e32 v53, s44, v43
    v_pk_fma_f32 v[18:19], v[50:51], v[50:51], v[18:19]
    v_pk_fma_f32 v[18:19], v[52:53], v[52:53], v[18:19]
    s_cmp_le_u32 s18, 10
    s_cbranch_scc1 .Lsq_chunk_next
    v_lshlrev_b32_e32 v50, 16, v44
    v_and_b32_e32 v51, s44, v44
    v_lshlrev_b32_e32 v52, 16, v45
    v_and_b32_e32 v53, s44, v45
    v_pk_fma_f32 v[20:21], v[50:51], v[50:51], v[20:21]
    v_pk_fma_f32 v[20:21], v[52:53], v[52:53], v[20:21]
    s_cmp_le_u32 s18, 11
    s_cbranch_scc1 .Lsq_chunk_next
    v_lshlrev_b32_e32 v50, 16, v46
    v_and_b32_e32 v51, s44, v46
    v_lshlrev_b32_e32 v52, 16, v47
    v_and_b32_e32 v53, s44, v47
    v_pk_fma_f32 v[22:23], v[50:51], v[50:51], v[22:23]
    v_pk_fma_f32 v[22:23], v[52:53], v[52:53], v[22:23]
    s_cmp_le_u32 s18, 12
    s_cbranch_scc1 .Lsq_chunk_next
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[40:41], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 13
    s_cbranch_scc0 .Lsq_g3_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[42:43], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 14
    s_cbranch_scc0 .Lsq_g3_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[44:45], v48, s[42:43] offset:0
    s_cmp_gt_u32 s18, 15
    s_cbranch_scc0 .Lsq_g3_ld_done
    s_add_u32 s42, s42, s26
    s_addc_u32 s43, s43, 0
    global_load_dwordx2 v[46:47], v48, s[42:43] offset:0
.Lsq_g3_ld_done:
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v50, 16, v40
    v_and_b32_e32 v51, s44, v40
    v_lshlrev_b32_e32 v52, 16, v41
    v_and_b32_e32 v53, s44, v41
    v_pk_fma_f32 v[24:25], v[50:51], v[50:51], v[24:25]
    v_pk_fma_f32 v[24:25], v[52:53], v[52:53], v[24:25]
    s_cmp_le_u32 s18, 13
    s_cbranch_scc1 .Lsq_chunk_next
    v_lshlrev_b32_e32 v50, 16, v42
    v_and_b32_e32 v51, s44, v42
    v_lshlrev_b32_e32 v52, 16, v43
    v_and_b32_e32 v53, s44, v43
    v_pk_fma_f32 v[26:27], v[50:51], v[50:51], v[26:27]
    v_pk_fma_f32 v[26:27], v[52:53], v[52:53], v[26:27]
    s_cmp_le_u32 s18, 14
    s_cbranch_scc1 .Lsq_chunk_next
    v_lshlrev_b32_e32 v50, 16, v44
    v_and_b32_e32 v51, s44, v44
    v_lshlrev_b32_e32 v52, 16, v45
    v_and_b32_e32 v53, s44, v45
    v_pk_fma_f32 v[28:29], v[50:51], v[50:51], v[28:29]
    v_pk_fma_f32 v[28:29], v[52:53], v[52:53], v[28:29]
    s_cmp_le_u32 s18, 15
    s_cbranch_scc1 .Lsq_chunk_next
    v_lshlrev_b32_e32 v50, 16, v46
    v_and_b32_e32 v51, s44, v46
    v_lshlrev_b32_e32 v52, 16, v47
    v_and_b32_e32 v53, s44, v47
    v_pk_fma_f32 v[30:31], v[50:51], v[50:51], v[30:31]
    v_pk_fma_f32 v[30:31], v[52:53], v[52:53], v[30:31]
    s_cmp_le_u32 s18, 16
    s_cbranch_scc1 .Lsq_chunk_next
.Lsq_chunk_next:
    s_add_u32 s35, s35, 4
    s_add_u32 s38, s38, 2048
    s_addc_u32 s39, s39, 0
    s_branch .Lsq_loop
.Lsq_done:
    v_add_f32_e32 v0, v0, v1
    v_add_f32_e32 v1, v2, v3
    v_add_f32_e32 v2, v4, v5
    v_add_f32_e32 v3, v6, v7
    s_nop 1
    v_mov_b32_dpp v40, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v0, v0, v40
    v_add_f32_e32 v1, v1, v41
    v_add_f32_e32 v2, v2, v42
    v_add_f32_e32 v3, v3, v43
    s_nop 1
    v_mov_b32_dpp v40, v0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v0, v0, v40
    v_add_f32_e32 v1, v1, v41
    v_add_f32_e32 v2, v2, v42
    v_add_f32_e32 v3, v3, v43
    s_nop 1
    v_mov_b32_dpp v40, v0 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v1 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v2 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v3 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v0, v0, v40
    v_add_f32_e32 v1, v1, v41
    v_add_f32_e32 v2, v2, v42
    v_add_f32_e32 v3, v3, v43
    s_nop 1
    v_mov_b32_dpp v40, v0 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v1 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v2 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v3 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v0, v0, v40
    v_add_f32_e32 v1, v1, v41
    v_add_f32_e32 v2, v2, v42
    v_add_f32_e32 v3, v3, v43
    s_nop 0
    v_readlane_b32 s46, v0, 0
    v_readlane_b32 s47, v0, 16
    v_readlane_b32 s48, v0, 32
    v_readlane_b32 s49, v0, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v0, v40, v41
    v_readlane_b32 s46, v1, 0
    v_readlane_b32 s47, v1, 16
    v_readlane_b32 s48, v1, 32
    v_readlane_b32 s49, v1, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v1, v40, v41
    v_readlane_b32 s46, v2, 0
    v_readlane_b32 s47, v2, 16
    v_readlane_b32 s48, v2, 32
    v_readlane_b32 s49, v2, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v2, v40, v41
    v_readlane_b32 s46, v3, 0
    v_readlane_b32 s47, v3, 16
    v_readlane_b32 s48, v3, 32
    v_readlane_b32 s49, v3, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v3, v40, v41
    s_cmp_gt_u32 s18, 4
    s_cbranch_scc0 .Lsq_red_done
    v_add_f32_e32 v4, v8, v9
    v_add_f32_e32 v5, v10, v11
    v_add_f32_e32 v6, v12, v13
    v_add_f32_e32 v7, v14, v15
    s_nop 1
    v_mov_b32_dpp v40, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v7 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v4, v4, v40
    v_add_f32_e32 v5, v5, v41
    v_add_f32_e32 v6, v6, v42
    v_add_f32_e32 v7, v7, v43
    s_nop 1
    v_mov_b32_dpp v40, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v4, v4, v40
    v_add_f32_e32 v5, v5, v41
    v_add_f32_e32 v6, v6, v42
    v_add_f32_e32 v7, v7, v43
    s_nop 1
    v_mov_b32_dpp v40, v4 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v5 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v6 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v7 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v4, v4, v40
    v_add_f32_e32 v5, v5, v41
    v_add_f32_e32 v6, v6, v42
    v_add_f32_e32 v7, v7, v43
    s_nop 1
    v_mov_b32_dpp v40, v4 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v5 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v6 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v7 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v4, v4, v40
    v_add_f32_e32 v5, v5, v41
    v_add_f32_e32 v6, v6, v42
    v_add_f32_e32 v7, v7, v43
    s_nop 0
    v_readlane_b32 s46, v4, 0
    v_readlane_b32 s47, v4, 16
    v_readlane_b32 s48, v4, 32
    v_readlane_b32 s49, v4, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v4, v40, v41
    v_readlane_b32 s46, v5, 0
    v_readlane_b32 s47, v5, 16
    v_readlane_b32 s48, v5, 32
    v_readlane_b32 s49, v5, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v5, v40, v41
    v_readlane_b32 s46, v6, 0
    v_readlane_b32 s47, v6, 16
    v_readlane_b32 s48, v6, 32
    v_readlane_b32 s49, v6, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v6, v40, v41
    v_readlane_b32 s46, v7, 0
    v_readlane_b32 s47, v7, 16
    v_readlane_b32 s48, v7, 32
    v_readlane_b32 s49, v7, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v7, v40, v41
    s_cmp_gt_u32 s18, 8
    s_cbranch_scc0 .Lsq_red_done
    v_add_f32_e32 v8, v16, v17
    v_add_f32_e32 v9, v18, v19
    v_add_f32_e32 v10, v20, v21
    v_add_f32_e32 v11, v22, v23
    s_nop 1
    v_mov_b32_dpp v40, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v9 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v11 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v8, v8, v40
    v_add_f32_e32 v9, v9, v41
    v_add_f32_e32 v10, v10, v42
    v_add_f32_e32 v11, v11, v43
    s_nop 1
    v_mov_b32_dpp v40, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v9 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v10 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v11 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v8, v8, v40
    v_add_f32_e32 v9, v9, v41
    v_add_f32_e32 v10, v10, v42
    v_add_f32_e32 v11, v11, v43
    s_nop 1
    v_mov_b32_dpp v40, v8 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v9 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v10 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v11 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v8, v8, v40
    v_add_f32_e32 v9, v9, v41
    v_add_f32_e32 v10, v10, v42
    v_add_f32_e32 v11, v11, v43
    s_nop 1
    v_mov_b32_dpp v40, v8 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v9 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v10 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v11 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v8, v8, v40
    v_add_f32_e32 v9, v9, v41
    v_add_f32_e32 v10, v10, v42
    v_add_f32_e32 v11, v11, v43
    s_nop 0
    v_readlane_b32 s46, v8, 0
    v_readlane_b32 s47, v8, 16
    v_readlane_b32 s48, v8, 32
    v_readlane_b32 s49, v8, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v8, v40, v41
    v_readlane_b32 s46, v9, 0
    v_readlane_b32 s47, v9, 16
    v_readlane_b32 s48, v9, 32
    v_readlane_b32 s49, v9, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v9, v40, v41
    v_readlane_b32 s46, v10, 0
    v_readlane_b32 s47, v10, 16
    v_readlane_b32 s48, v10, 32
    v_readlane_b32 s49, v10, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v10, v40, v41
    v_readlane_b32 s46, v11, 0
    v_readlane_b32 s47, v11, 16
    v_readlane_b32 s48, v11, 32
    v_readlane_b32 s49, v11, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v11, v40, v41
    s_cmp_gt_u32 s18, 12
    s_cbranch_scc0 .Lsq_red_done
    v_add_f32_e32 v12, v24, v25
    v_add_f32_e32 v13, v26, v27
    v_add_f32_e32 v14, v28, v29
    v_add_f32_e32 v15, v30, v31
    s_nop 1
    v_mov_b32_dpp v40, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v13 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v40
    v_add_f32_e32 v13, v13, v41
    v_add_f32_e32 v14, v14, v42
    v_add_f32_e32 v15, v15, v43
    s_nop 1
    v_mov_b32_dpp v40, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v13 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v15 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v40
    v_add_f32_e32 v13, v13, v41
    v_add_f32_e32 v14, v14, v42
    v_add_f32_e32 v15, v15, v43
    s_nop 1
    v_mov_b32_dpp v40, v12 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v13 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v14 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v15 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v40
    v_add_f32_e32 v13, v13, v41
    v_add_f32_e32 v14, v14, v42
    v_add_f32_e32 v15, v15, v43
    s_nop 1
    v_mov_b32_dpp v40, v12 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v13 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v14 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v15 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v40
    v_add_f32_e32 v13, v13, v41
    v_add_f32_e32 v14, v14, v42
    v_add_f32_e32 v15, v15, v43
    s_nop 0
    v_readlane_b32 s46, v12, 0
    v_readlane_b32 s47, v12, 16
    v_readlane_b32 s48, v12, 32
    v_readlane_b32 s49, v12, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v12, v40, v41
    v_readlane_b32 s46, v13, 0
    v_readlane_b32 s47, v13, 16
    v_readlane_b32 s48, v13, 32
    v_readlane_b32 s49, v13, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v13, v40, v41
    v_readlane_b32 s46, v14, 0
    v_readlane_b32 s47, v14, 16
    v_readlane_b32 s48, v14, 32
    v_readlane_b32 s49, v14, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v14, v40, v41
    v_readlane_b32 s46, v15, 0
    v_readlane_b32 s47, v15, 16
    v_readlane_b32 s48, v15, 32
    v_readlane_b32 s49, v15, 48
    v_mov_b32_e32 v40, s46
    v_add_f32_e32 v40, s47, v40
    v_mov_b32_e32 v41, s48
    v_add_f32_e32 v41, s49, v41
    v_add_f32_e32 v15, v40, v41
.Lsq_red_done:
    v_cmp_eq_u32_e32 vcc, 0, v55
    s_and_saveexec_b64 s[62:63], vcc
    s_lshl_b32 s50, s14, 6
    v_mov_b32_e32 v40, s50
    ds_write_b32 v40, v0 offset:0
    s_cmp_gt_u32 s18, 1
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v1 offset:4
    s_cmp_gt_u32 s18, 2
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v2 offset:8
    s_cmp_gt_u32 s18, 3
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v3 offset:12
    s_cmp_gt_u32 s18, 4
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v4 offset:16
    s_cmp_gt_u32 s18, 5
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v5 offset:20
    s_cmp_gt_u32 s18, 6
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v6 offset:24
    s_cmp_gt_u32 s18, 7
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v7 offset:28
    s_cmp_gt_u32 s18, 8
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v8 offset:32
    s_cmp_gt_u32 s18, 9
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v9 offset:36
    s_cmp_gt_u32 s18, 10
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v10 offset:40
    s_cmp_gt_u32 s18, 11
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v11 offset:44
    s_cmp_gt_u32 s18, 12
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v12 offset:48
    s_cmp_gt_u32 s18, 13
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v13 offset:52
    s_cmp_gt_u32 s18, 14
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v14 offset:56
    s_cmp_gt_u32 s18, 15
    s_cbranch_scc0 .Lsq_lds_wr_done
    ds_write_b32 v40, v15 offset:60
.Lsq_lds_wr_done:
    s_mov_b64 exec, s[62:63]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc0 .Lafter_partial_store
    v_cmp_gt_u32_e32 vcc, s18, v55
    s_and_saveexec_b64 s[62:63], vcc
    v_lshlrev_b32_e32 v40, 2, v55
    ds_read_b32 v41, v40 offset:0
    ds_read_b32 v42, v40 offset:64
    ds_read_b32 v43, v40 offset:128
    ds_read_b32 v44, v40 offset:192
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v41, v41, v42
    v_add_f32_e32 v43, v43, v44
    v_add_f32_e32 v41, v41, v43
    s_mul_i32 s50, s28, s45
    s_add_u32 s50, s50, 24
    s_lshl_b32 s50, s50, 2
    s_add_u32 s52, s12, s50
    s_addc_u32 s53, s13, 0
    v_mov_b32_e32 v45, 100
    v_mad_u32_u24 v45, v55, v45, 0
    global_store_dword v45, v41, s[52:53]
    s_mov_b64 exec, s[62:63]
.Lafter_partial_store:
    s_waitcnt vmcnt(0)
    s_barrier
    s_mul_i32 s50, s20, 7
    s_sub_u32 s50, s50, 1
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc0 .Lmhc_wait_last
    v_cmp_eq_u32_e32 vcc, 0, v55
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v0, 0
    v_mov_b32_e32 v1, 1
    global_atomic_add v2, v0, v1, s[16:17] glc
    s_waitcnt vmcnt(0)
    v_cmp_eq_u32_e32 vcc, s50, v2
    v_cndmask_b32_e32 v3, 0, v1, vcc
    ds_write_b32 v0, v3 offset:0
    s_mov_b64 exec, s[62:63]
    s_waitcnt lgkmcnt(0)
.Lmhc_wait_last:
    s_barrier
    v_mov_b32_e32 v0, 0
    ds_read_b32 v1, v0 offset:0
    s_waitcnt lgkmcnt(0)
    v_readfirstlane_b32 s51, v1
    s_cmp_eq_u32 s51, 1
    s_cbranch_scc0 .Lexit
    s_barrier
    buffer_wbinvl1_vol
    s_load_dwordx4 s[28:31], s[24:25], 0x38
    s_load_dwordx4 s[32:35], s[24:25], 0x48
    s_load_dwordx4 s[36:39], s[24:25], 0x58
    s_load_dwordx4 s[40:43], s[24:25], 0x68
    s_lshl_b32 s56, s45, 2
    v_mov_b32_e32 v15, v54
    v_cmp_gt_u32_e32 vcc, s45, v15
    s_and_saveexec_b64 s[62:63], vcc
    s_cbranch_execz .Lmhc_p0_skip
    v_lshlrev_b32_e32 v16, 2, v15
    global_load_dword v17, v16, s[12:13] glc
    s_waitcnt vmcnt(0)
    s_mov_b32 s57, 1
    v_mov_b32_e32 v18, v16
.Lmhc_p0_gloop:
    s_cmp_lt_u32 s57, s20
    s_cbranch_scc0 .Lmhc_p0_gdone
    v_add_u32_e32 v18, s56, v18
    global_load_dword v19, v18, s[12:13] glc
    s_waitcnt vmcnt(0)
    v_add_f32_e32 v17, v17, v19
    s_add_u32 s57, s57, 1
    s_branch .Lmhc_p0_gloop
.Lmhc_p0_gdone:
    ds_write_b32 v16, v17 offset:0
.Lmhc_p0_skip:
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v15, 256, v54
    v_cmp_gt_u32_e32 vcc, s45, v15
    s_and_saveexec_b64 s[62:63], vcc
    s_cbranch_execz .Lmhc_p1_skip
    v_lshlrev_b32_e32 v16, 2, v15
    global_load_dword v17, v16, s[12:13] glc
    s_waitcnt vmcnt(0)
    s_mov_b32 s57, 1
    v_mov_b32_e32 v18, v16
.Lmhc_p1_gloop:
    s_cmp_lt_u32 s57, s20
    s_cbranch_scc0 .Lmhc_p1_gdone
    v_add_u32_e32 v18, s56, v18
    global_load_dword v19, v18, s[12:13] glc
    s_waitcnt vmcnt(0)
    v_add_f32_e32 v17, v17, v19
    s_add_u32 s57, s57, 1
    s_branch .Lmhc_p1_gloop
.Lmhc_p1_gdone:
    ds_write_b32 v16, v17 offset:0
.Lmhc_p1_skip:
    s_mov_b64 exec, s[62:63]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_load_dword s46, s[28:29], 0x00
    s_load_dword s47, s[28:29], 0x04
    s_load_dword s48, s[28:29], 0x08
    s_mov_b32 s50, 0x3FB8AA3B
    s_mov_b32 s51, 0xBFB8AA3B
    s_mov_b32 s52, 0x7FFFFFFF
    s_mov_b32 s53, 0x7F800000
    s_mov_b32 s54, 0x80000000
    v_mov_b32_e32 v11, s41
    v_mov_b32_e32 v12, 0x3FC00000
    v_lshrrev_b32_e32 v0, 4, v54
    v_and_b32_e32 v1, 15, v54
    v_cmp_gt_u32_e32 vcc, s18, v0
    v_cndmask_b32_e32 v2, 0, v0, vcc
    v_mov_b32_e32 v15, 25
    v_mad_u32_u24 v3, v2, v15, 0
    v_xor_b32_e32 v13, 4, v55
    v_lshlrev_b32_e32 v13, 2, v13
    v_xor_b32_e32 v14, 8, v55
    v_lshlrev_b32_e32 v14, 2, v14
    v_lshlrev_b32_e32 v15, 2, v3
    v_lshl_add_u32 v16, v1, 2, v15
    ds_read_b32 v4, v15 offset:96
    ds_read_b32 v6, v16 offset:0
    ds_read_b32 v7, v16 offset:32
    v_lshlrev_b32_e32 v17, 2, v1
    global_load_dword v8, v17, s[30:31] offset:0
    global_load_dword v9, v17, s[30:31] offset:32
    s_waitcnt vmcnt(0) lgkmcnt(0)
    v_mov_b32_e32 v15, s39
    v_fma_f32 v15, v4, s38, v15
    v_rsq_f32_e32 v5, v15
    v_mul_f32_e32 v16, v5, v5
    v_mul_f32_e32 v16, v15, v16
    v_fma_f32 v16, v16, -0.5, v12
    v_mul_f32_e32 v5, v5, v16
    v_cmp_gt_u32_e64 s[66:67], s18, v0
    v_cmp_gt_u32_e32 vcc, 4, v1
    v_mov_b32_e32 v15, s46
    v_mov_b32_e32 v16, s47
    v_cndmask_b32_e32 v15, v16, v15, vcc
    v_mul_f32_e32 v15, v15, v5
    v_fma_f32 v15, v6, v15, v8
    v_mul_f32_e32 v15, s51, v15
    v_exp_f32_e32 v15, v15
    v_add_f32_e32 v15, 1.0, v15
    v_rcp_f32_e32 v17, v15
    v_xor_b32_e32 v18, s54, v15
    v_fma_f32 v18, v18, v17, 2.0
    v_mul_f32_e32 v17, v17, v18
    v_cmp_lt_f32_e64 s[58:59], 0, v15
    v_and_b32_e32 v18, s52, v15
    v_cmp_gt_u32_e64 s[60:61], s53, v18
    s_and_b64 vcc, s[58:59], s[60:61]
    v_cndmask_b32_e32 v16, 0, v17, vcc
    v_add_f32_e32 v17, s40, v16
    v_cmp_gt_u32_e64 s[58:59], 4, v1
    s_and_b64 s[58:59], s[58:59], s[66:67]
    s_and_saveexec_b64 s[62:63], s[58:59]
    v_lshl_add_u32 v18, v0, 2, v1
    v_lshlrev_b32_e32 v18, 2, v18
    global_store_dword v18, v17, s[32:33]
    s_mov_b64 exec, s[62:63]
    v_mul_f32_e32 v17, s42, v16
    v_add_u32_e32 v19, -4, v1
    v_cmp_gt_u32_e64 s[58:59], 4, v19
    s_and_b64 s[58:59], s[58:59], s[66:67]
    s_and_saveexec_b64 s[62:63], s[58:59]
    v_lshl_add_u32 v18, v0, 2, v19
    v_lshlrev_b32_e32 v18, 2, v18
    global_store_dword v18, v17, s[34:35]
    s_mov_b64 exec, s[62:63]
    v_mul_f32_e32 v15, s48, v5
    v_fma_f32 v15, v7, v15, v9
    v_and_b32_e32 v16, s52, v15
    v_cmp_gt_u32_e32 vcc, s53, v16
    v_cndmask_b32_e32 v15, 0, v15, vcc
    s_nop 1
    v_mov_b32_dpp v16, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_e32 v16, v15, v16
    s_nop 1
    v_mov_b32_dpp v17, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_e32 v16, v16, v17
    v_sub_f32_e32 v15, v15, v16
    v_mul_f32_e32 v15, s50, v15
    v_exp_f32_e32 v15, v15
    s_nop 1
    v_mov_b32_dpp v16, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v16, v15, v16
    s_nop 1
    v_mov_b32_dpp v17, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v16, v16, v17
    v_rcp_f32_e32 v18, v16
    v_xor_b32_e32 v19, s54, v16
    v_fma_f32 v19, v19, v18, 2.0
    v_mul_f32_e32 v18, v18, v19
    v_cmp_lt_f32_e64 s[58:59], 0, v16
    v_and_b32_e32 v19, s52, v16
    v_cmp_gt_u32_e64 s[60:61], s53, v19
    s_and_b64 vcc, s[58:59], s[60:61]
    v_cndmask_b32_e32 v17, 0, v18, vcc
    v_fma_f32 v10, v15, v17, v11
    ds_bpermute_b32 v16, v13, v10
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v16, v10, v16
    ds_bpermute_b32 v17, v14, v16
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v16, v16, v17
    v_add_f32_e32 v16, v16, v11
    v_rcp_f32_e32 v18, v16
    v_xor_b32_e32 v19, s54, v16
    v_fma_f32 v19, v19, v18, 2.0
    v_mul_f32_e32 v18, v18, v19
    v_cmp_lt_f32_e64 s[58:59], 0, v16
    v_and_b32_e32 v19, s52, v16
    v_cmp_gt_u32_e64 s[60:61], s53, v19
    s_and_b64 vcc, s[58:59], s[60:61]
    v_cndmask_b32_e32 v17, 0, v18, vcc
    v_mul_f32_e32 v10, v10, v17
    s_mov_b32 s55, 1
.Lsinkhorn_loop:
    s_cmp_lt_u32 s55, s23
    s_cbranch_scc0 .Lsinkhorn_done
    s_nop 1
    v_mov_b32_dpp v16, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v16, v10, v16
    s_nop 1
    v_mov_b32_dpp v17, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v16, v16, v17
    v_add_f32_e32 v16, v16, v11
    v_rcp_f32_e32 v18, v16
    v_xor_b32_e32 v19, s54, v16
    v_fma_f32 v19, v19, v18, 2.0
    v_mul_f32_e32 v18, v18, v19
    v_cmp_lt_f32_e64 s[58:59], 0, v16
    v_and_b32_e32 v19, s52, v16
    v_cmp_gt_u32_e64 s[60:61], s53, v19
    s_and_b64 vcc, s[58:59], s[60:61]
    v_cndmask_b32_e32 v17, 0, v18, vcc
    v_mul_f32_e32 v10, v10, v17
    ds_bpermute_b32 v16, v13, v10
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v16, v10, v16
    ds_bpermute_b32 v17, v14, v16
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v16, v16, v17
    v_add_f32_e32 v16, v16, v11
    v_rcp_f32_e32 v18, v16
    v_xor_b32_e32 v19, s54, v16
    v_fma_f32 v19, v19, v18, 2.0
    v_mul_f32_e32 v18, v18, v19
    v_cmp_lt_f32_e64 s[58:59], 0, v16
    v_and_b32_e32 v19, s52, v16
    v_cmp_gt_u32_e64 s[60:61], s53, v19
    s_and_b64 vcc, s[58:59], s[60:61]
    v_cndmask_b32_e32 v17, 0, v18, vcc
    v_mul_f32_e32 v10, v10, v17
    s_add_u32 s55, s55, 1
    s_branch .Lsinkhorn_loop
.Lsinkhorn_done:
    s_and_saveexec_b64 s[62:63], s[66:67]
    v_lshl_add_u32 v18, v0, 4, v1
    v_lshlrev_b32_e32 v18, 2, v18
    global_store_dword v18, v10, s[36:37]
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(0)
    s_barrier
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc0 .Lexit
    v_cmp_eq_u32_e32 vcc, 0, v55
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v0, 0
    global_store_dword v0, v0, s[16:17] glc
    s_waitcnt vmcnt(0)
    s_mov_b64 exec, s[62:63]
.Lexit:
    s_endpgm
.Lfunc_end_dsv41_c3_mhc_prenorm_sinkhorn_kp:
    .size dsv41_c3_mhc_prenorm_sinkhorn_kp, .Lfunc_end_dsv41_c3_mhc_prenorm_sinkhorn_kp-dsv41_c3_mhc_prenorm_sinkhorn_kp

.rodata
.p2align 6
.amdhsa_kernel dsv41_c3_mhc_prenorm_sinkhorn_kp
    .amdhsa_group_segment_fixed_size 1600
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 120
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
        .size: 4
        .value_kind: by_value
      - .offset: 44
        .size: 4
        .value_kind: by_value
      - .offset: 48
        .size: 4
        .value_kind: by_value
      - .offset: 52
        .size: 4
        .value_kind: by_value
      - .offset: 56
        .size: 8
        .value_kind: global_buffer
        .address_space: global
      - .offset: 64
        .size: 8
        .value_kind: global_buffer
        .address_space: global
      - .offset: 72
        .size: 8
        .value_kind: global_buffer
        .address_space: global
      - .offset: 80
        .size: 8
        .value_kind: global_buffer
        .address_space: global
      - .offset: 88
        .size: 8
        .value_kind: global_buffer
        .address_space: global
      - .offset: 96
        .size: 4
        .value_kind: by_value
      - .offset: 100
        .size: 4
        .value_kind: by_value
      - .offset: 104
        .size: 4
        .value_kind: by_value
      - .offset: 108
        .size: 4
        .value_kind: by_value
      - .offset: 112
        .size: 4
        .value_kind: by_value
      - .offset: 116
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 1600
    .kernarg_segment_align: 8
    .kernarg_segment_size: 120
    .max_flat_workgroup_size: 256
    .name: dsv41_c3_mhc_prenorm_sinkhorn_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 80
    .symbol: dsv41_c3_mhc_prenorm_sinkhorn_kp.kd
    .vgpr_count: 56
    .agpr_count: 0
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
