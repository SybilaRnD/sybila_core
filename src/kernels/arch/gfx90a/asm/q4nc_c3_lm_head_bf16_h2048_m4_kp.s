.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl q4nc_c3_lm_head_bf16_h2048_m4_kp
.p2align 8
.type q4nc_c3_lm_head_bf16_h2048_m4_kp,@function
q4nc_c3_lm_head_bf16_h2048_m4_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_load_dword s18, s[4:5], 0x28
    s_mov_b32 s19, s16
    v_mov_b32_e32     v52, v0
    v_lshrrev_b32_e32 v49, 6, v52
    v_and_b32_e32     v48, 63, v52
    v_lshlrev_b32_e32 v50, 4, v48
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    v_readfirstlane_b32 s20, v49
    s_mov_b32 s44, 0xFFFF0000
    s_mov_b32 s45, 0x7FFFFFFF
    s_mov_b32 s46, 0x7F800000
    s_mov_b32 s47, 0x80000000
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s21, s13, 1
    s_lshr_b32 s22, s13, 9
    s_lshr_b32 s23, s13, 8
    s_and_b32  s23, s23, 1
    s_lshl_b32 s24, s19, 2
    s_add_u32  s24, s24, s20
    s_lshl_b32 s25, s18, 2
    s_mul_i32    s30, s24, s21
    s_mul_hi_u32 s31, s24, s21
    s_add_u32    s26, s8, s30
    s_addc_u32   s27, s9, s31
    s_mul_i32    s28, s25, s21
    s_mul_hi_u32 s29, s25, s21
    s_mul_i32  s30, s12, s21
    s_cmp_le_u32 s30, 16384
    s_cbranch_scc0 .Lnon_lds_path
    s_cmp_eq_u32 s23, 0
    s_cbranch_scc0 .Lnon_lds_path
    s_cmp_ge_u32 s22, 2
    s_cbranch_scc0 .Lnon_lds_path
    v_lshlrev_b32_e32 v53, 4, v52
    s_mov_b32 s31, 4096
.Llds_x_load_loop:
    v_cmp_lt_u32_e64 s[60:61], v53, s30
    s_and_saveexec_b64 s[62:63], s[60:61]
    s_cbranch_execz .Llds_x_load_done
    global_load_dwordx4 v[0:3], v53, s[6:7]
    s_waitcnt vmcnt(0)
    ds_write_b128 v53, v[0:3] offset:0
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v53, s31, v53
    s_branch .Llds_x_load_loop
.Llds_x_load_done:
    s_mov_b64 exec, s[62:63]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_lt_u32 s24, s14
    s_cbranch_scc0 .Lcta_reduce
    s_mov_b32 s32, 1024
    global_load_dwordx4 v[0:3], v50, s[26:27] offset:0    slc
    global_load_dwordx4 v[4:7], v50, s[26:27] offset:1024 slc
.Llds_row_loop:
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_mov_b32_e32 v27, 0
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    v_mov_b32_e32 v30, 0
    v_mov_b32_e32 v31, 0
    v_mov_b32_e32 v51, v50
    s_add_u32  s34, s26, 2048
    s_addc_u32 s35, s27, 0
    s_sub_u32  s36, s22, 2
.Llds_ring_top:
    s_cmp_lt_u32 s36, 3
    s_cbranch_scc1 .Llds_ring_tail
    global_load_dwordx4 v[8:11], v50, s[34:35] offset:0 slc
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v12,     16, v0
    v_and_b32_e32     v13, s44, v0
    v_lshlrev_b32_e32 v14,     16, v1
    v_and_b32_e32     v15, s44, v1
    v_lshlrev_b32_e32 v16,     16, v2
    v_and_b32_e32     v17, s44, v2
    v_lshlrev_b32_e32 v18,     16, v3
    v_and_b32_e32     v19, s44, v3
    ds_read_b128 v[20:23], v51 offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lm4_t0_0
    v_add_u32_e32 v53, s21, v51
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lm4_t1_0
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[20:23], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lm4_t2_0
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[30:31], v[40:41], v[14:15], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[30:31], v[40:41], v[16:17], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[30:31], v[40:41], v[18:19], v[30:31]
    s_branch .Lm4_tdone_0
.Lm4_t0_0:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_branch .Lm4_tdone_0
.Lm4_t1_0:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_branch .Lm4_tdone_0
.Lm4_t2_0:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lm4_tdone_0:
    v_add_u32_e32 v51, s32, v51
    global_load_dwordx4 v[0:3], v50, s[34:35] offset:1024 slc
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v12,     16, v4
    v_and_b32_e32     v13, s44, v4
    v_lshlrev_b32_e32 v14,     16, v5
    v_and_b32_e32     v15, s44, v5
    v_lshlrev_b32_e32 v16,     16, v6
    v_and_b32_e32     v17, s44, v6
    v_lshlrev_b32_e32 v18,     16, v7
    v_and_b32_e32     v19, s44, v7
    ds_read_b128 v[20:23], v51 offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lm4_t0_1
    v_add_u32_e32 v53, s21, v51
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lm4_t1_1
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[20:23], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lm4_t2_1
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[30:31], v[40:41], v[14:15], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[30:31], v[40:41], v[16:17], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[30:31], v[40:41], v[18:19], v[30:31]
    s_branch .Lm4_tdone_1
.Lm4_t0_1:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_branch .Lm4_tdone_1
.Lm4_t1_1:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_branch .Lm4_tdone_1
.Lm4_t2_1:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lm4_tdone_1:
    v_add_u32_e32 v51, s32, v51
    global_load_dwordx4 v[4:7], v50, s[34:35] offset:2048 slc
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v12,     16, v8
    v_and_b32_e32     v13, s44, v8
    v_lshlrev_b32_e32 v14,     16, v9
    v_and_b32_e32     v15, s44, v9
    v_lshlrev_b32_e32 v16,     16, v10
    v_and_b32_e32     v17, s44, v10
    v_lshlrev_b32_e32 v18,     16, v11
    v_and_b32_e32     v19, s44, v11
    ds_read_b128 v[20:23], v51 offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lm4_t0_2
    v_add_u32_e32 v53, s21, v51
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lm4_t1_2
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[20:23], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lm4_t2_2
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[30:31], v[40:41], v[14:15], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[30:31], v[40:41], v[16:17], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[30:31], v[40:41], v[18:19], v[30:31]
    s_branch .Lm4_tdone_2
.Lm4_t0_2:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_branch .Lm4_tdone_2
.Lm4_t1_2:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_branch .Lm4_tdone_2
.Lm4_t2_2:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lm4_tdone_2:
    v_add_u32_e32 v51, s32, v51
    s_add_u32  s34, s34, 3072
    s_addc_u32 s35, s35, 0
    s_sub_u32  s36, s36, 3
    s_branch .Llds_ring_top
.Llds_ring_tail:
    s_cmp_eq_u32 s36, 0
    s_cbranch_scc1 .Llds_tail0
    s_cmp_eq_u32 s36, 1
    s_cbranch_scc1 .Llds_tail1
    global_load_dwordx4 v[8:11], v50, s[34:35] offset:0 slc
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v12,     16, v0
    v_and_b32_e32     v13, s44, v0
    v_lshlrev_b32_e32 v14,     16, v1
    v_and_b32_e32     v15, s44, v1
    v_lshlrev_b32_e32 v16,     16, v2
    v_and_b32_e32     v17, s44, v2
    v_lshlrev_b32_e32 v18,     16, v3
    v_and_b32_e32     v19, s44, v3
    ds_read_b128 v[20:23], v51 offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lm4_t0_3
    v_add_u32_e32 v53, s21, v51
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lm4_t1_3
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[20:23], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lm4_t2_3
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[30:31], v[40:41], v[14:15], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[30:31], v[40:41], v[16:17], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[30:31], v[40:41], v[18:19], v[30:31]
    s_branch .Lm4_tdone_3
.Lm4_t0_3:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_branch .Lm4_tdone_3
.Lm4_t1_3:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_branch .Lm4_tdone_3
.Lm4_t2_3:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lm4_tdone_3:
    v_add_u32_e32 v51, s32, v51
    global_load_dwordx4 v[0:3], v50, s[34:35] offset:1024 slc
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v12,     16, v4
    v_and_b32_e32     v13, s44, v4
    v_lshlrev_b32_e32 v14,     16, v5
    v_and_b32_e32     v15, s44, v5
    v_lshlrev_b32_e32 v16,     16, v6
    v_and_b32_e32     v17, s44, v6
    v_lshlrev_b32_e32 v18,     16, v7
    v_and_b32_e32     v19, s44, v7
    ds_read_b128 v[20:23], v51 offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lm4_t0_4
    v_add_u32_e32 v53, s21, v51
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lm4_t1_4
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[20:23], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lm4_t2_4
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[30:31], v[40:41], v[14:15], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[30:31], v[40:41], v[16:17], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[30:31], v[40:41], v[18:19], v[30:31]
    s_branch .Lm4_tdone_4
.Lm4_t0_4:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_branch .Lm4_tdone_4
.Lm4_t1_4:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_branch .Lm4_tdone_4
.Lm4_t2_4:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lm4_tdone_4:
    v_add_u32_e32 v51, s32, v51
    s_waitcnt vmcnt(1)
    v_lshlrev_b32_e32 v12,     16, v8
    v_and_b32_e32     v13, s44, v8
    v_lshlrev_b32_e32 v14,     16, v9
    v_and_b32_e32     v15, s44, v9
    v_lshlrev_b32_e32 v16,     16, v10
    v_and_b32_e32     v17, s44, v10
    v_lshlrev_b32_e32 v18,     16, v11
    v_and_b32_e32     v19, s44, v11
    ds_read_b128 v[20:23], v51 offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lm4_t0_5
    v_add_u32_e32 v53, s21, v51
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lm4_t1_5
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[20:23], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lm4_t2_5
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[30:31], v[40:41], v[14:15], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[30:31], v[40:41], v[16:17], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[30:31], v[40:41], v[18:19], v[30:31]
    s_branch .Lm4_tdone_5
.Lm4_t0_5:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_branch .Lm4_tdone_5
.Lm4_t1_5:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_branch .Lm4_tdone_5
.Lm4_t2_5:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lm4_tdone_5:
    v_add_u32_e32 v51, s32, v51
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v12,     16, v0
    v_and_b32_e32     v13, s44, v0
    v_lshlrev_b32_e32 v14,     16, v1
    v_and_b32_e32     v15, s44, v1
    v_lshlrev_b32_e32 v16,     16, v2
    v_and_b32_e32     v17, s44, v2
    v_lshlrev_b32_e32 v18,     16, v3
    v_and_b32_e32     v19, s44, v3
    ds_read_b128 v[20:23], v51 offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lm4_t0_6
    v_add_u32_e32 v53, s21, v51
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lm4_t1_6
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[20:23], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lm4_t2_6
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[30:31], v[40:41], v[14:15], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[30:31], v[40:41], v[16:17], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[30:31], v[40:41], v[18:19], v[30:31]
    s_branch .Lm4_tdone_6
.Lm4_t0_6:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_branch .Lm4_tdone_6
.Lm4_t1_6:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_branch .Lm4_tdone_6
.Lm4_t2_6:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lm4_tdone_6:
    v_add_u32_e32 v51, s32, v51
    s_branch .Llds_row_finish
.Llds_tail1:
    global_load_dwordx4 v[8:11], v50, s[34:35] offset:0 slc
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v12,     16, v0
    v_and_b32_e32     v13, s44, v0
    v_lshlrev_b32_e32 v14,     16, v1
    v_and_b32_e32     v15, s44, v1
    v_lshlrev_b32_e32 v16,     16, v2
    v_and_b32_e32     v17, s44, v2
    v_lshlrev_b32_e32 v18,     16, v3
    v_and_b32_e32     v19, s44, v3
    ds_read_b128 v[20:23], v51 offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lm4_t0_7
    v_add_u32_e32 v53, s21, v51
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lm4_t1_7
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[20:23], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lm4_t2_7
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[30:31], v[40:41], v[14:15], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[30:31], v[40:41], v[16:17], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[30:31], v[40:41], v[18:19], v[30:31]
    s_branch .Lm4_tdone_7
.Lm4_t0_7:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_branch .Lm4_tdone_7
.Lm4_t1_7:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_branch .Lm4_tdone_7
.Lm4_t2_7:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lm4_tdone_7:
    v_add_u32_e32 v51, s32, v51
    s_waitcnt vmcnt(1)
    v_lshlrev_b32_e32 v12,     16, v4
    v_and_b32_e32     v13, s44, v4
    v_lshlrev_b32_e32 v14,     16, v5
    v_and_b32_e32     v15, s44, v5
    v_lshlrev_b32_e32 v16,     16, v6
    v_and_b32_e32     v17, s44, v6
    v_lshlrev_b32_e32 v18,     16, v7
    v_and_b32_e32     v19, s44, v7
    ds_read_b128 v[20:23], v51 offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lm4_t0_8
    v_add_u32_e32 v53, s21, v51
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lm4_t1_8
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[20:23], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lm4_t2_8
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[30:31], v[40:41], v[14:15], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[30:31], v[40:41], v[16:17], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[30:31], v[40:41], v[18:19], v[30:31]
    s_branch .Lm4_tdone_8
.Lm4_t0_8:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_branch .Lm4_tdone_8
.Lm4_t1_8:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_branch .Lm4_tdone_8
.Lm4_t2_8:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lm4_tdone_8:
    v_add_u32_e32 v51, s32, v51
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v12,     16, v8
    v_and_b32_e32     v13, s44, v8
    v_lshlrev_b32_e32 v14,     16, v9
    v_and_b32_e32     v15, s44, v9
    v_lshlrev_b32_e32 v16,     16, v10
    v_and_b32_e32     v17, s44, v10
    v_lshlrev_b32_e32 v18,     16, v11
    v_and_b32_e32     v19, s44, v11
    ds_read_b128 v[20:23], v51 offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lm4_t0_9
    v_add_u32_e32 v53, s21, v51
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lm4_t1_9
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[20:23], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lm4_t2_9
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[30:31], v[40:41], v[14:15], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[30:31], v[40:41], v[16:17], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[30:31], v[40:41], v[18:19], v[30:31]
    s_branch .Lm4_tdone_9
.Lm4_t0_9:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_branch .Lm4_tdone_9
.Lm4_t1_9:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_branch .Lm4_tdone_9
.Lm4_t2_9:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lm4_tdone_9:
    v_add_u32_e32 v51, s32, v51
    s_branch .Llds_row_finish
.Llds_tail0:
    s_waitcnt vmcnt(1)
    v_lshlrev_b32_e32 v12,     16, v0
    v_and_b32_e32     v13, s44, v0
    v_lshlrev_b32_e32 v14,     16, v1
    v_and_b32_e32     v15, s44, v1
    v_lshlrev_b32_e32 v16,     16, v2
    v_and_b32_e32     v17, s44, v2
    v_lshlrev_b32_e32 v18,     16, v3
    v_and_b32_e32     v19, s44, v3
    ds_read_b128 v[20:23], v51 offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lm4_t0_10
    v_add_u32_e32 v53, s21, v51
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lm4_t1_10
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[20:23], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lm4_t2_10
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[30:31], v[40:41], v[14:15], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[30:31], v[40:41], v[16:17], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[30:31], v[40:41], v[18:19], v[30:31]
    s_branch .Lm4_tdone_10
.Lm4_t0_10:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_branch .Lm4_tdone_10
.Lm4_t1_10:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_branch .Lm4_tdone_10
.Lm4_t2_10:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lm4_tdone_10:
    v_add_u32_e32 v51, s32, v51
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v12,     16, v4
    v_and_b32_e32     v13, s44, v4
    v_lshlrev_b32_e32 v14,     16, v5
    v_and_b32_e32     v15, s44, v5
    v_lshlrev_b32_e32 v16,     16, v6
    v_and_b32_e32     v17, s44, v6
    v_lshlrev_b32_e32 v18,     16, v7
    v_and_b32_e32     v19, s44, v7
    ds_read_b128 v[20:23], v51 offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lm4_t0_11
    v_add_u32_e32 v53, s21, v51
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lm4_t1_11
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[20:23], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lm4_t2_11
    v_add_u32_e32 v53, s21, v53
    ds_read_b128 v[44:47], v53 offset:0
    s_waitcnt lgkmcnt(1)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[30:31], v[40:41], v[14:15], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[30:31], v[40:41], v[16:17], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[30:31], v[40:41], v[18:19], v[30:31]
    s_branch .Lm4_tdone_11
.Lm4_t0_11:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_branch .Lm4_tdone_11
.Lm4_t1_11:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_branch .Lm4_tdone_11
.Lm4_t2_11:
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lm4_tdone_11:
    v_add_u32_e32 v51, s32, v51
.Llds_row_finish:
    s_add_u32  s38, s24, s25
    s_add_u32  s40, s26, s28
    s_addc_u32 s41, s27, s29
    s_cmp_lt_u32 s38, s14
    s_cbranch_scc0 .Llds_nopref
    global_load_dwordx4 v[0:3], v50, s[40:41] offset:0    slc
    global_load_dwordx4 v[4:7], v50, s[40:41] offset:1024 slc
.Llds_nopref:
    v_add_f32_e32 v24, v24, v25
    v_add_f32_e32 v26, v26, v27
    v_add_f32_e32 v28, v28, v29
    v_add_f32_e32 v30, v30, v31
    s_nop 1
    v_mov_b32_dpp v44, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v45, v26 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v46, v28 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v47, v30 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v44
    v_add_f32_e32 v26, v26, v45
    v_add_f32_e32 v28, v28, v46
    v_add_f32_e32 v30, v30, v47
    s_nop 1
    v_mov_b32_dpp v44, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v45, v26 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v46, v28 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v47, v30 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v44
    v_add_f32_e32 v26, v26, v45
    v_add_f32_e32 v28, v28, v46
    v_add_f32_e32 v30, v30, v47
    s_nop 1
    v_mov_b32_dpp v44, v24 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v45, v26 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v46, v28 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v47, v30 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v44
    v_add_f32_e32 v26, v26, v45
    v_add_f32_e32 v28, v28, v46
    v_add_f32_e32 v30, v30, v47
    s_nop 1
    v_mov_b32_dpp v44, v24 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v45, v26 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v46, v28 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v47, v30 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v44
    v_add_f32_e32 v26, v26, v45
    v_add_f32_e32 v28, v28, v46
    v_add_f32_e32 v30, v30, v47
    s_nop 0
    v_readlane_b32 s50, v24, 0
    v_readlane_b32 s51, v24, 16
    v_readlane_b32 s52, v24, 32
    v_readlane_b32 s53, v24, 48
    v_mov_b32_e32 v44, s50
    v_add_f32_e32 v44, s51, v44
    v_mov_b32_e32 v45, s52
    v_add_f32_e32 v45, s53, v45
    v_add_f32_e32 v24, v44, v45
    v_readlane_b32 s50, v26, 0
    v_readlane_b32 s51, v26, 16
    v_readlane_b32 s52, v26, 32
    v_readlane_b32 s53, v26, 48
    v_mov_b32_e32 v44, s50
    v_add_f32_e32 v44, s51, v44
    v_mov_b32_e32 v45, s52
    v_add_f32_e32 v45, s53, v45
    v_add_f32_e32 v26, v44, v45
    v_readlane_b32 s50, v28, 0
    v_readlane_b32 s51, v28, 16
    v_readlane_b32 s52, v28, 32
    v_readlane_b32 s53, v28, 48
    v_mov_b32_e32 v44, s50
    v_add_f32_e32 v44, s51, v44
    v_mov_b32_e32 v45, s52
    v_add_f32_e32 v45, s53, v45
    v_add_f32_e32 v28, v44, v45
    v_readlane_b32 s50, v30, 0
    v_readlane_b32 s51, v30, 16
    v_readlane_b32 s52, v30, 32
    v_readlane_b32 s53, v30, 48
    v_mov_b32_e32 v44, s50
    v_add_f32_e32 v44, s51, v44
    v_mov_b32_e32 v45, s52
    v_add_f32_e32 v45, s53, v45
    v_add_f32_e32 v30, v44, v45
    s_add_u32     s50, s15, s24
    v_mov_b32_e32 v53, s50
    v_and_b32_e32     v44, s45, v24
    v_cmp_ne_u32_e32  vcc, 0, v44
    v_cndmask_b32_e32 v45, 0, v24, vcc
    v_not_b32_e32     v46, v45
    v_xor_b32_e32     v43, s47, v45
    v_cmp_gt_i32_e32  vcc, 0, v45
    v_cndmask_b32_e32 v43, v43, v46, vcc
    v_not_b32_e32     v42, v53
    v_cmp_ge_u32_e32  vcc, s46, v44
    v_cndmask_b32_e32 v43, 0, v43, vcc
    v_cndmask_b32_e32 v42, 0, v42, vcc
    v_cmp_gt_u64_e32  vcc, v[42:43], v[32:33]
    v_cndmask_b32_e32 v32,     v32,     v42,     vcc
    v_cndmask_b32_e32 v33, v33, v43, vcc
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Llds_pack_done
    v_and_b32_e32     v44, s45, v26
    v_cmp_ne_u32_e32  vcc, 0, v44
    v_cndmask_b32_e32 v45, 0, v26, vcc
    v_not_b32_e32     v46, v45
    v_xor_b32_e32     v43, s47, v45
    v_cmp_gt_i32_e32  vcc, 0, v45
    v_cndmask_b32_e32 v43, v43, v46, vcc
    v_not_b32_e32     v42, v53
    v_cmp_ge_u32_e32  vcc, s46, v44
    v_cndmask_b32_e32 v43, 0, v43, vcc
    v_cndmask_b32_e32 v42, 0, v42, vcc
    v_cmp_gt_u64_e32  vcc, v[42:43], v[34:35]
    v_cndmask_b32_e32 v34,     v34,     v42,     vcc
    v_cndmask_b32_e32 v35, v35, v43, vcc
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Llds_pack_done
    v_and_b32_e32     v44, s45, v28
    v_cmp_ne_u32_e32  vcc, 0, v44
    v_cndmask_b32_e32 v45, 0, v28, vcc
    v_not_b32_e32     v46, v45
    v_xor_b32_e32     v43, s47, v45
    v_cmp_gt_i32_e32  vcc, 0, v45
    v_cndmask_b32_e32 v43, v43, v46, vcc
    v_not_b32_e32     v42, v53
    v_cmp_ge_u32_e32  vcc, s46, v44
    v_cndmask_b32_e32 v43, 0, v43, vcc
    v_cndmask_b32_e32 v42, 0, v42, vcc
    v_cmp_gt_u64_e32  vcc, v[42:43], v[36:37]
    v_cndmask_b32_e32 v36,     v36,     v42,     vcc
    v_cndmask_b32_e32 v37, v37, v43, vcc
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Llds_pack_done
    v_and_b32_e32     v44, s45, v30
    v_cmp_ne_u32_e32  vcc, 0, v44
    v_cndmask_b32_e32 v45, 0, v30, vcc
    v_not_b32_e32     v46, v45
    v_xor_b32_e32     v43, s47, v45
    v_cmp_gt_i32_e32  vcc, 0, v45
    v_cndmask_b32_e32 v43, v43, v46, vcc
    v_not_b32_e32     v42, v53
    v_cmp_ge_u32_e32  vcc, s46, v44
    v_cndmask_b32_e32 v43, 0, v43, vcc
    v_cndmask_b32_e32 v42, 0, v42, vcc
    v_cmp_gt_u64_e32  vcc, v[42:43], v[38:39]
    v_cndmask_b32_e32 v38,     v38,     v42,     vcc
    v_cndmask_b32_e32 v39, v39, v43, vcc
.Llds_pack_done:
    s_mov_b32  s24, s38
    s_mov_b64  s[26:27], s[40:41]
    s_cmp_lt_u32 s24, s14
    s_cbranch_scc1 .Llds_row_loop
    s_branch .Lcta_reduce
.Lnon_lds_path:
    s_cmp_lt_u32 s24, s14
    s_cbranch_scc0 .Lcta_reduce
    s_add_u32  s54, s6, s21
    s_addc_u32 s55, s7, 0
    s_add_u32  s56, s54, s21
    s_addc_u32 s57, s55, 0
    s_add_u32  s58, s56, s21
    s_addc_u32 s59, s57, 0
.Lnl_row_loop:
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_mov_b32_e32 v27, 0
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    v_mov_b32_e32 v30, 0
    v_mov_b32_e32 v31, 0
    s_mov_b64 s[34:35], s[26:27]
    s_mov_b32 s36, 0
    s_mov_b32 s37, 0
    s_cmp_eq_u32 s22, 0
    s_cbranch_scc1 .Lnl_tail256
    global_load_dwordx4 v[0:3], v50, s[34:35] offset:0 slc
    s_mov_b32 s38, s22
    s_cmp_eq_u32 s38, 1
    s_cbranch_scc1 .Lnl_last_even
.Lnl_k_loop:
    s_add_u32  s64, s6, s36
    s_addc_u32 s65, s7, s37
    global_load_dwordx4 v[20:23], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lnlx_done_ev
    s_add_u32  s64, s54, s36
    s_addc_u32 s65, s55, s37
    global_load_dwordx4 v[44:47], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lnlx_done_ev
    s_add_u32  s64, s56, s36
    s_addc_u32 s65, s57, s37
    global_load_dwordx4 v[8:11], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lnlx_done_ev
    s_add_u32  s64, s58, s36
    s_addc_u32 s65, s59, s37
    global_load_dwordx4 v[16:19], v50, s[64:65] offset:0
.Lnlx_done_ev:
    global_load_dwordx4 v[4:7], v50, s[34:35] offset:1024 slc
    s_waitcnt vmcnt(1)
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lnlc_u_ev
    v_lshlrev_b32_e32 v40,     16, v16
    v_and_b32_e32     v41, s44, v16
    v_lshlrev_b32_e32 v12,     16, v0
    v_and_b32_e32     v13, s44, v0
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v17
    v_and_b32_e32     v41, s44, v17
    v_lshlrev_b32_e32 v12,     16, v1
    v_and_b32_e32     v13, s44, v1
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v18
    v_and_b32_e32     v41, s44, v18
    v_lshlrev_b32_e32 v12,     16, v2
    v_and_b32_e32     v13, s44, v2
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v19
    v_and_b32_e32     v41, s44, v19
    v_lshlrev_b32_e32 v12,     16, v3
    v_and_b32_e32     v13, s44, v3
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
.Lnlc_u_ev:
    v_lshlrev_b32_e32 v12,     16, v0
    v_and_b32_e32     v13, s44, v0
    v_lshlrev_b32_e32 v14,     16, v1
    v_and_b32_e32     v15, s44, v1
    v_lshlrev_b32_e32 v16,     16, v2
    v_and_b32_e32     v17, s44, v2
    v_lshlrev_b32_e32 v18,     16, v3
    v_and_b32_e32     v19, s44, v3
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lnlc_done_ev
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lnlc_done_ev
    v_lshlrev_b32_e32 v40,     16, v8
    v_and_b32_e32     v41, s44, v8
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v9
    v_and_b32_e32     v41, s44, v9
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v10
    v_and_b32_e32     v41, s44, v10
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v11
    v_and_b32_e32     v41, s44, v11
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lnlc_done_ev:
    s_add_u32  s36, s36, 1024
    s_addc_u32 s37, s37, 0
    s_add_u32  s34, s34, 2048
    s_addc_u32 s35, s35, 0
    s_sub_u32  s38, s38, 2
    s_cmp_eq_u32 s38, 0
    s_cbranch_scc1 .Lnl_last_odd
    s_add_u32  s64, s6, s36
    s_addc_u32 s65, s7, s37
    global_load_dwordx4 v[20:23], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lnlx_done_od
    s_add_u32  s64, s54, s36
    s_addc_u32 s65, s55, s37
    global_load_dwordx4 v[44:47], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lnlx_done_od
    s_add_u32  s64, s56, s36
    s_addc_u32 s65, s57, s37
    global_load_dwordx4 v[8:11], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lnlx_done_od
    s_add_u32  s64, s58, s36
    s_addc_u32 s65, s59, s37
    global_load_dwordx4 v[16:19], v50, s[64:65] offset:0
.Lnlx_done_od:
    global_load_dwordx4 v[0:3], v50, s[34:35] offset:0 slc
    s_waitcnt vmcnt(1)
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lnlc_u_od
    v_lshlrev_b32_e32 v40,     16, v16
    v_and_b32_e32     v41, s44, v16
    v_lshlrev_b32_e32 v12,     16, v4
    v_and_b32_e32     v13, s44, v4
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v17
    v_and_b32_e32     v41, s44, v17
    v_lshlrev_b32_e32 v12,     16, v5
    v_and_b32_e32     v13, s44, v5
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v18
    v_and_b32_e32     v41, s44, v18
    v_lshlrev_b32_e32 v12,     16, v6
    v_and_b32_e32     v13, s44, v6
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v19
    v_and_b32_e32     v41, s44, v19
    v_lshlrev_b32_e32 v12,     16, v7
    v_and_b32_e32     v13, s44, v7
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
.Lnlc_u_od:
    v_lshlrev_b32_e32 v12,     16, v4
    v_and_b32_e32     v13, s44, v4
    v_lshlrev_b32_e32 v14,     16, v5
    v_and_b32_e32     v15, s44, v5
    v_lshlrev_b32_e32 v16,     16, v6
    v_and_b32_e32     v17, s44, v6
    v_lshlrev_b32_e32 v18,     16, v7
    v_and_b32_e32     v19, s44, v7
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lnlc_done_od
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lnlc_done_od
    v_lshlrev_b32_e32 v40,     16, v8
    v_and_b32_e32     v41, s44, v8
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v9
    v_and_b32_e32     v41, s44, v9
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v10
    v_and_b32_e32     v41, s44, v10
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v11
    v_and_b32_e32     v41, s44, v11
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lnlc_done_od:
    s_add_u32  s36, s36, 1024
    s_addc_u32 s37, s37, 0
    s_cmp_gt_u32 s38, 1
    s_cbranch_scc1 .Lnl_k_loop
.Lnl_last_even:
    s_add_u32  s64, s6, s36
    s_addc_u32 s65, s7, s37
    global_load_dwordx4 v[20:23], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lnlx_done_lev
    s_add_u32  s64, s54, s36
    s_addc_u32 s65, s55, s37
    global_load_dwordx4 v[44:47], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lnlx_done_lev
    s_add_u32  s64, s56, s36
    s_addc_u32 s65, s57, s37
    global_load_dwordx4 v[8:11], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lnlx_done_lev
    s_add_u32  s64, s58, s36
    s_addc_u32 s65, s59, s37
    global_load_dwordx4 v[16:19], v50, s[64:65] offset:0
.Lnlx_done_lev:
    s_waitcnt vmcnt(0)
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lnlc_u_lev
    v_lshlrev_b32_e32 v40,     16, v16
    v_and_b32_e32     v41, s44, v16
    v_lshlrev_b32_e32 v12,     16, v0
    v_and_b32_e32     v13, s44, v0
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v17
    v_and_b32_e32     v41, s44, v17
    v_lshlrev_b32_e32 v12,     16, v1
    v_and_b32_e32     v13, s44, v1
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v18
    v_and_b32_e32     v41, s44, v18
    v_lshlrev_b32_e32 v12,     16, v2
    v_and_b32_e32     v13, s44, v2
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v19
    v_and_b32_e32     v41, s44, v19
    v_lshlrev_b32_e32 v12,     16, v3
    v_and_b32_e32     v13, s44, v3
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
.Lnlc_u_lev:
    v_lshlrev_b32_e32 v12,     16, v0
    v_and_b32_e32     v13, s44, v0
    v_lshlrev_b32_e32 v14,     16, v1
    v_and_b32_e32     v15, s44, v1
    v_lshlrev_b32_e32 v16,     16, v2
    v_and_b32_e32     v17, s44, v2
    v_lshlrev_b32_e32 v18,     16, v3
    v_and_b32_e32     v19, s44, v3
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lnlc_done_lev
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lnlc_done_lev
    v_lshlrev_b32_e32 v40,     16, v8
    v_and_b32_e32     v41, s44, v8
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v9
    v_and_b32_e32     v41, s44, v9
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v10
    v_and_b32_e32     v41, s44, v10
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v11
    v_and_b32_e32     v41, s44, v11
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lnlc_done_lev:
    s_add_u32  s34, s34, 1024
    s_addc_u32 s35, s35, 0
    s_add_u32  s36, s36, 1024
    s_addc_u32 s37, s37, 0
    s_branch .Lnl_tail256
.Lnl_last_odd:
    s_add_u32  s64, s6, s36
    s_addc_u32 s65, s7, s37
    global_load_dwordx4 v[20:23], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lnlx_done_lod
    s_add_u32  s64, s54, s36
    s_addc_u32 s65, s55, s37
    global_load_dwordx4 v[44:47], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lnlx_done_lod
    s_add_u32  s64, s56, s36
    s_addc_u32 s65, s57, s37
    global_load_dwordx4 v[8:11], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lnlx_done_lod
    s_add_u32  s64, s58, s36
    s_addc_u32 s65, s59, s37
    global_load_dwordx4 v[16:19], v50, s[64:65] offset:0
.Lnlx_done_lod:
    s_waitcnt vmcnt(0)
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lnlc_u_lod
    v_lshlrev_b32_e32 v40,     16, v16
    v_and_b32_e32     v41, s44, v16
    v_lshlrev_b32_e32 v12,     16, v4
    v_and_b32_e32     v13, s44, v4
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v17
    v_and_b32_e32     v41, s44, v17
    v_lshlrev_b32_e32 v12,     16, v5
    v_and_b32_e32     v13, s44, v5
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v18
    v_and_b32_e32     v41, s44, v18
    v_lshlrev_b32_e32 v12,     16, v6
    v_and_b32_e32     v13, s44, v6
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v19
    v_and_b32_e32     v41, s44, v19
    v_lshlrev_b32_e32 v12,     16, v7
    v_and_b32_e32     v13, s44, v7
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
.Lnlc_u_lod:
    v_lshlrev_b32_e32 v12,     16, v4
    v_and_b32_e32     v13, s44, v4
    v_lshlrev_b32_e32 v14,     16, v5
    v_and_b32_e32     v15, s44, v5
    v_lshlrev_b32_e32 v16,     16, v6
    v_and_b32_e32     v17, s44, v6
    v_lshlrev_b32_e32 v18,     16, v7
    v_and_b32_e32     v19, s44, v7
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lnlc_done_lod
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lnlc_done_lod
    v_lshlrev_b32_e32 v40,     16, v8
    v_and_b32_e32     v41, s44, v8
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v9
    v_and_b32_e32     v41, s44, v9
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v10
    v_and_b32_e32     v41, s44, v10
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v11
    v_and_b32_e32     v41, s44, v11
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lnlc_done_lod:
    s_add_u32  s36, s36, 1024
    s_addc_u32 s37, s37, 0
.Lnl_tail256:
    s_cmp_eq_u32 s23, 0
    s_cbranch_scc1 .Lnl_row_finish
    v_cmp_gt_u32_e32 vcc, 32, v48
    s_and_saveexec_b64 s[62:63], vcc
    global_load_dwordx4 v[0:3], v50, s[34:35] offset:0 slc
    s_add_u32  s64, s6, s36
    s_addc_u32 s65, s7, s37
    global_load_dwordx4 v[20:23], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lnlx_done_t256
    s_add_u32  s64, s54, s36
    s_addc_u32 s65, s55, s37
    global_load_dwordx4 v[44:47], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lnlx_done_t256
    s_add_u32  s64, s56, s36
    s_addc_u32 s65, s57, s37
    global_load_dwordx4 v[8:11], v50, s[64:65] offset:0
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lnlx_done_t256
    s_add_u32  s64, s58, s36
    s_addc_u32 s65, s59, s37
    global_load_dwordx4 v[16:19], v50, s[64:65] offset:0
.Lnlx_done_t256:
    s_waitcnt vmcnt(0)
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lnlc_u_t256
    v_lshlrev_b32_e32 v40,     16, v16
    v_and_b32_e32     v41, s44, v16
    v_lshlrev_b32_e32 v12,     16, v0
    v_and_b32_e32     v13, s44, v0
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v17
    v_and_b32_e32     v41, s44, v17
    v_lshlrev_b32_e32 v12,     16, v1
    v_and_b32_e32     v13, s44, v1
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v18
    v_and_b32_e32     v41, s44, v18
    v_lshlrev_b32_e32 v12,     16, v2
    v_and_b32_e32     v13, s44, v2
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
    v_lshlrev_b32_e32 v40,     16, v19
    v_and_b32_e32     v41, s44, v19
    v_lshlrev_b32_e32 v12,     16, v3
    v_and_b32_e32     v13, s44, v3
    v_pk_fma_f32 v[30:31], v[40:41], v[12:13], v[30:31]
.Lnlc_u_t256:
    v_lshlrev_b32_e32 v12,     16, v0
    v_and_b32_e32     v13, s44, v0
    v_lshlrev_b32_e32 v14,     16, v1
    v_and_b32_e32     v15, s44, v1
    v_lshlrev_b32_e32 v16,     16, v2
    v_and_b32_e32     v17, s44, v2
    v_lshlrev_b32_e32 v18,     16, v3
    v_and_b32_e32     v19, s44, v3
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[24:25], v[40:41], v[12:13], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[24:25], v[40:41], v[14:15], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[24:25], v[40:41], v[16:17], v[24:25]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[24:25], v[40:41], v[18:19], v[24:25]
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lnlc_done_t256
    v_lshlrev_b32_e32 v40,     16, v44
    v_and_b32_e32     v41, s44, v44
    v_pk_fma_f32 v[26:27], v[40:41], v[12:13], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v45
    v_and_b32_e32     v41, s44, v45
    v_pk_fma_f32 v[26:27], v[40:41], v[14:15], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v46
    v_and_b32_e32     v41, s44, v46
    v_pk_fma_f32 v[26:27], v[40:41], v[16:17], v[26:27]
    v_lshlrev_b32_e32 v40,     16, v47
    v_and_b32_e32     v41, s44, v47
    v_pk_fma_f32 v[26:27], v[40:41], v[18:19], v[26:27]
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lnlc_done_t256
    v_lshlrev_b32_e32 v40,     16, v8
    v_and_b32_e32     v41, s44, v8
    v_pk_fma_f32 v[28:29], v[40:41], v[12:13], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v9
    v_and_b32_e32     v41, s44, v9
    v_pk_fma_f32 v[28:29], v[40:41], v[14:15], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v10
    v_and_b32_e32     v41, s44, v10
    v_pk_fma_f32 v[28:29], v[40:41], v[16:17], v[28:29]
    v_lshlrev_b32_e32 v40,     16, v11
    v_and_b32_e32     v41, s44, v11
    v_pk_fma_f32 v[28:29], v[40:41], v[18:19], v[28:29]
.Lnlc_done_t256:
    s_mov_b64 exec, s[62:63]
.Lnl_row_finish:
    v_add_f32_e32 v24, v24, v25
    v_add_f32_e32 v26, v26, v27
    v_add_f32_e32 v28, v28, v29
    v_add_f32_e32 v30, v30, v31
    s_nop 1
    v_mov_b32_dpp v44, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v45, v26 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v46, v28 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v47, v30 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v44
    v_add_f32_e32 v26, v26, v45
    v_add_f32_e32 v28, v28, v46
    v_add_f32_e32 v30, v30, v47
    s_nop 1
    v_mov_b32_dpp v44, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v45, v26 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v46, v28 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v47, v30 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v44
    v_add_f32_e32 v26, v26, v45
    v_add_f32_e32 v28, v28, v46
    v_add_f32_e32 v30, v30, v47
    s_nop 1
    v_mov_b32_dpp v44, v24 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v45, v26 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v46, v28 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v47, v30 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v44
    v_add_f32_e32 v26, v26, v45
    v_add_f32_e32 v28, v28, v46
    v_add_f32_e32 v30, v30, v47
    s_nop 1
    v_mov_b32_dpp v44, v24 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v45, v26 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v46, v28 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v47, v30 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v44
    v_add_f32_e32 v26, v26, v45
    v_add_f32_e32 v28, v28, v46
    v_add_f32_e32 v30, v30, v47
    s_nop 0
    v_readlane_b32 s50, v24, 0
    v_readlane_b32 s51, v24, 16
    v_readlane_b32 s52, v24, 32
    v_readlane_b32 s53, v24, 48
    v_mov_b32_e32 v44, s50
    v_add_f32_e32 v44, s51, v44
    v_mov_b32_e32 v45, s52
    v_add_f32_e32 v45, s53, v45
    v_add_f32_e32 v24, v44, v45
    v_readlane_b32 s50, v26, 0
    v_readlane_b32 s51, v26, 16
    v_readlane_b32 s52, v26, 32
    v_readlane_b32 s53, v26, 48
    v_mov_b32_e32 v44, s50
    v_add_f32_e32 v44, s51, v44
    v_mov_b32_e32 v45, s52
    v_add_f32_e32 v45, s53, v45
    v_add_f32_e32 v26, v44, v45
    v_readlane_b32 s50, v28, 0
    v_readlane_b32 s51, v28, 16
    v_readlane_b32 s52, v28, 32
    v_readlane_b32 s53, v28, 48
    v_mov_b32_e32 v44, s50
    v_add_f32_e32 v44, s51, v44
    v_mov_b32_e32 v45, s52
    v_add_f32_e32 v45, s53, v45
    v_add_f32_e32 v28, v44, v45
    v_readlane_b32 s50, v30, 0
    v_readlane_b32 s51, v30, 16
    v_readlane_b32 s52, v30, 32
    v_readlane_b32 s53, v30, 48
    v_mov_b32_e32 v44, s50
    v_add_f32_e32 v44, s51, v44
    v_mov_b32_e32 v45, s52
    v_add_f32_e32 v45, s53, v45
    v_add_f32_e32 v30, v44, v45
    s_add_u32     s50, s15, s24
    v_mov_b32_e32 v53, s50
    v_and_b32_e32     v44, s45, v24
    v_cmp_ne_u32_e32  vcc, 0, v44
    v_cndmask_b32_e32 v45, 0, v24, vcc
    v_not_b32_e32     v46, v45
    v_xor_b32_e32     v43, s47, v45
    v_cmp_gt_i32_e32  vcc, 0, v45
    v_cndmask_b32_e32 v43, v43, v46, vcc
    v_not_b32_e32     v42, v53
    v_cmp_ge_u32_e32  vcc, s46, v44
    v_cndmask_b32_e32 v43, 0, v43, vcc
    v_cndmask_b32_e32 v42, 0, v42, vcc
    v_cmp_gt_u64_e32  vcc, v[42:43], v[32:33]
    v_cndmask_b32_e32 v32,     v32,     v42,     vcc
    v_cndmask_b32_e32 v33, v33, v43, vcc
    s_cmp_lt_u32 s12, 2
    s_cbranch_scc1 .Lnl_pack_done
    v_and_b32_e32     v44, s45, v26
    v_cmp_ne_u32_e32  vcc, 0, v44
    v_cndmask_b32_e32 v45, 0, v26, vcc
    v_not_b32_e32     v46, v45
    v_xor_b32_e32     v43, s47, v45
    v_cmp_gt_i32_e32  vcc, 0, v45
    v_cndmask_b32_e32 v43, v43, v46, vcc
    v_not_b32_e32     v42, v53
    v_cmp_ge_u32_e32  vcc, s46, v44
    v_cndmask_b32_e32 v43, 0, v43, vcc
    v_cndmask_b32_e32 v42, 0, v42, vcc
    v_cmp_gt_u64_e32  vcc, v[42:43], v[34:35]
    v_cndmask_b32_e32 v34,     v34,     v42,     vcc
    v_cndmask_b32_e32 v35, v35, v43, vcc
    s_cmp_lt_u32 s12, 3
    s_cbranch_scc1 .Lnl_pack_done
    v_and_b32_e32     v44, s45, v28
    v_cmp_ne_u32_e32  vcc, 0, v44
    v_cndmask_b32_e32 v45, 0, v28, vcc
    v_not_b32_e32     v46, v45
    v_xor_b32_e32     v43, s47, v45
    v_cmp_gt_i32_e32  vcc, 0, v45
    v_cndmask_b32_e32 v43, v43, v46, vcc
    v_not_b32_e32     v42, v53
    v_cmp_ge_u32_e32  vcc, s46, v44
    v_cndmask_b32_e32 v43, 0, v43, vcc
    v_cndmask_b32_e32 v42, 0, v42, vcc
    v_cmp_gt_u64_e32  vcc, v[42:43], v[36:37]
    v_cndmask_b32_e32 v36,     v36,     v42,     vcc
    v_cndmask_b32_e32 v37, v37, v43, vcc
    s_cmp_lt_u32 s12, 4
    s_cbranch_scc1 .Lnl_pack_done
    v_and_b32_e32     v44, s45, v30
    v_cmp_ne_u32_e32  vcc, 0, v44
    v_cndmask_b32_e32 v45, 0, v30, vcc
    v_not_b32_e32     v46, v45
    v_xor_b32_e32     v43, s47, v45
    v_cmp_gt_i32_e32  vcc, 0, v45
    v_cndmask_b32_e32 v43, v43, v46, vcc
    v_not_b32_e32     v42, v53
    v_cmp_ge_u32_e32  vcc, s46, v44
    v_cndmask_b32_e32 v43, 0, v43, vcc
    v_cndmask_b32_e32 v42, 0, v42, vcc
    v_cmp_gt_u64_e32  vcc, v[42:43], v[38:39]
    v_cndmask_b32_e32 v38,     v38,     v42,     vcc
    v_cndmask_b32_e32 v39, v39, v43, vcc
.Lnl_pack_done:
    s_add_u32  s24, s24, s25
    s_add_u32  s26, s26, s28
    s_addc_u32 s27, s27, s29
    s_cmp_lt_u32 s24, s14
    s_cbranch_scc1 .Lnl_row_loop
.Lcta_reduce:
    s_barrier
    v_cmp_eq_u32_e32 vcc, 0, v48
    s_and_saveexec_b64 s[62:63], vcc
    v_lshlrev_b32_e32 v44, 5, v49
    ds_write_b64 v44, v[32:33] offset:0
    ds_write_b64 v44, v[34:35] offset:8
    ds_write_b64 v44, v[36:37] offset:16
    ds_write_b64 v44, v[38:39] offset:24
    s_mov_b64 exec, s[62:63]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s20, 0
    s_cbranch_scc0 .Lexit
    v_cmp_gt_u32_e32 vcc, s12, v48
    s_and_saveexec_b64 s[62:63], vcc
    v_lshlrev_b32_e32 v44, 3, v48
    ds_read_b64 v[32:33], v44 offset:0
    ds_read_b64 v[34:35], v44 offset:32
    ds_read_b64 v[36:37], v44 offset:64
    ds_read_b64 v[38:39], v44 offset:96
    s_waitcnt lgkmcnt(0)
    v_cmp_gt_u64_e32  vcc, v[34:35], v[32:33]
    v_cndmask_b32_e32 v32,     v32,     v34,     vcc
    v_cndmask_b32_e32 v33, v33, v35, vcc
    v_cmp_gt_u64_e32  vcc, v[38:39], v[36:37]
    v_cndmask_b32_e32 v36,     v36,     v38,     vcc
    v_cndmask_b32_e32 v37, v37, v39, vcc
    v_cmp_gt_u64_e32  vcc, v[36:37], v[32:33]
    v_cndmask_b32_e32 v32,     v32,     v36,     vcc
    v_cndmask_b32_e32 v33, v33, v37, vcc
    global_load_dwordx2 v[42:43], v44, s[10:11] glc
    s_waitcnt vmcnt(0)
    v_cmp_gt_u64_e32 vcc, v[32:33], v[42:43]
    s_and_saveexec_b64 s[60:61], vcc
    s_cbranch_execz .Lskip_at_m4
    global_atomic_umax_x2 v44, v[32:33], s[10:11]
.Lskip_at_m4:
    s_mov_b64 exec, s[60:61]
    s_mov_b64 exec, s[62:63]
.Lexit:
    s_endpgm
.Lfunc_end_q4nc_c3_lm_head_bf16_h2048_m4_kp:
    .size q4nc_c3_lm_head_bf16_h2048_m4_kp, .Lfunc_end_q4nc_c3_lm_head_bf16_h2048_m4_kp-q4nc_c3_lm_head_bf16_h2048_m4_kp

.rodata
.p2align 6
.amdhsa_kernel q4nc_c3_lm_head_bf16_h2048_m4_kp
    .amdhsa_group_segment_fixed_size 16384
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
      - .offset: 44
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 16384
    .kernarg_segment_align: 8
    .kernarg_segment_size: 48
    .max_flat_workgroup_size: 256
    .name: q4nc_c3_lm_head_bf16_h2048_m4_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 80
    .symbol: q4nc_c3_lm_head_bf16_h2048_m4_kp.kd
    .vgpr_count: 56
    .agpr_count: 0
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
