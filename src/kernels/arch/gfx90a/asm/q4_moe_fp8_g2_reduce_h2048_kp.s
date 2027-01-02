.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl q4_moe_fp8_g2_reduce_h2048_kp
.p2align 8
.type q4_moe_fp8_g2_reduce_h2048_kp,@function
q4_moe_fp8_g2_reduce_h2048_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_mov_b32 s28, s16
    s_mov_b32 s29, s17
    s_load_dwordx2 s[20:21], s[4:5], 0x28
    s_load_dwordx4 s[24:27], s[4:5], 0x30
    v_mov_b32_e32 v32, v0
    v_lshrrev_b32_e32 v40, 6, v32
    v_and_b32_e32 v33, 63, v32
    v_lshrrev_b32_e32 v34, 3, v33
    v_and_b32_e32 v35, 7, v33
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_readfirstlane_b32 s30, v40
    s_mov_b32 s44, 0x80008000
    s_mov_b32 s45, 0x3F803F80
    s_mov_b32 s46, 0x5C005C00
    s_mov_b32 s47, 0xFFFF0000
    s_mov_b32 s48, 0x477FE000
    v_mov_b32_e32 v49, 0xC77FE000
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s31, s28, 4
    s_lshr_b32 s32, s28, 3
    s_sub_u32 s33, s25, 1
    s_mul_i32 s34, s29, s26
    s_and_b32 s50, s24, 127
    s_cmp_eq_u32 s50, 0
    s_cbranch_scc0 .Lpath_k64
    v_lshlrev_b32_e32 v40, 1, v34
    v_mul_lo_u32 v38, v40, s24
    v_lshl_add_u32 v38, v35, 4, v38
    v_add_u32_e32 v48, s24, v38
    v_lshlrev_b32_e32 v39, 5, v35
    s_lshr_b32 s35, s24, 7
    s_mov_b32 s49, s30
.Lb_exp_loop:
    s_cmp_lt_u32 s49, s26
    s_cbranch_scc0 .Lreduce_lds
    s_add_u32 s50, s34, s49
    s_lshl_b32 s51, s50, 2
    s_load_dword s52, s[12:13], s51
    s_load_dword s53, s[14:15], s51
    s_waitcnt lgkmcnt(0)
    s_cmp_lt_i32 s52, 0
    s_cbranch_scc1 .Lb_next_exp
    s_lshl_b32 s51, s52, 11
    s_add_u32 s51, s51, s31
    s_mul_i32 s54, s51, s24
    s_mul_hi_u32 s55, s51, s24
    s_add_u32 s36, s8, s54
    s_addc_u32 s37, s9, s55
    s_mul_i32 s54, s50, s24
    s_mul_hi_u32 s55, s50, s24
    s_lshl_b64 s[54:55], s[54:55], 1
    s_add_u32 s38, s6, s54
    s_addc_u32 s39, s7, s55
    s_lshl_b32 s51, s52, 4
    s_add_u32 s51, s51, s32
    s_mul_i32 s54, s51, s25
    s_mul_hi_u32 s55, s51, s25
    s_lshl_b64 s[54:55], s[54:55], 2
    s_add_u32 s40, s10, s54
    s_addc_u32 s41, s11, s55
    global_load_dwordx4 v[0:3],   v38, s[36:37] offset:0 slc
    global_load_dwordx4 v[4:7],   v48, s[36:37] offset:0 slc
    global_load_dwordx4 v[16:19], v39, s[38:39] offset:0
    global_load_dwordx4 v[20:23], v39, s[38:39] offset:16
    s_load_dword s54, s[40:41], 0x00
    s_mov_b32 s55, 0
.Lb_kb_loop:
    s_add_u32 s56, s55, 1
    s_cmp_lt_u32 s56, s35
    s_cbranch_scc0 .Lb_A_nopref
    s_add_u32 s36, s36, 128
    s_addc_u32 s37, s37, 0
    s_add_u32 s38, s38, 256
    s_addc_u32 s39, s39, 0
    global_load_dwordx4 v[8:11], v38, s[36:37] offset:0 slc
    global_load_dwordx4 v[12:15], v48, s[36:37] offset:0 slc
    s_waitcnt vmcnt(2)
    s_branch .Lb_A_comp
.Lb_A_nopref:
    s_waitcnt vmcnt(0)
.Lb_A_comp:
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v50, s54
    v_mul_f32_e32 v50, s53, v50
    v_lshlrev_b32_e32 v40, 16, v16
    v_and_b32_e32 v41, s47, v16
    v_lshlrev_b32_e32 v42, 16, v17
    v_and_b32_e32 v43, s47, v17
    v_cvt_pkrtz_f16_f32 v24, v40, v42
    v_cvt_pkrtz_f16_f32 v25, v41, v43
    v_lshlrev_b32_e32 v40, 16, v18
    v_and_b32_e32 v41, s47, v18
    v_lshlrev_b32_e32 v42, 16, v19
    v_and_b32_e32 v43, s47, v19
    v_cvt_pkrtz_f16_f32 v26, v40, v42
    v_cvt_pkrtz_f16_f32 v27, v41, v43
    v_lshlrev_b32_e32 v40, 16, v20
    v_and_b32_e32 v41, s47, v20
    v_lshlrev_b32_e32 v42, 16, v21
    v_and_b32_e32 v43, s47, v21
    v_cvt_pkrtz_f16_f32 v28, v40, v42
    v_cvt_pkrtz_f16_f32 v29, v41, v43
    v_lshlrev_b32_e32 v40, 16, v22
    v_and_b32_e32 v41, s47, v22
    v_lshlrev_b32_e32 v42, 16, v23
    v_and_b32_e32 v43, s47, v23
    v_cvt_pkrtz_f16_f32 v30, v40, v42
    v_cvt_pkrtz_f16_f32 v31, v41, v43
    v_mov_b32_e32 v44, 0
    v_mov_b32_e32 v46, 0
    v_lshlrev_b32_e32 v40, 8, v0
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v0
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v0
    v_lshrrev_b32_e32 v41, 1, v0
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v44, v24, v42, v44
    v_lshlrev_b32_e32 v40, 8, v1
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v1
    v_dot2_f32_f16 v46, v25, v43, v46
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v1
    v_lshrrev_b32_e32 v41, 1, v1
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v44, v26, v42, v44
    v_lshlrev_b32_e32 v40, 8, v2
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v2
    v_dot2_f32_f16 v46, v27, v43, v46
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v2
    v_lshrrev_b32_e32 v41, 1, v2
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v44, v28, v42, v44
    v_lshlrev_b32_e32 v40, 8, v3
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v3
    v_dot2_f32_f16 v46, v29, v43, v46
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v3
    v_lshrrev_b32_e32 v41, 1, v3
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v44, v30, v42, v44
    s_nop 1
    v_dot2_f32_f16 v46, v31, v43, v46
    s_nop 3
    v_add_f32_e32 v44, v44, v46
    v_fma_f32 v36, v44, v50, v36
    v_mov_b32_e32 v45, 0
    v_mov_b32_e32 v47, 0
    v_lshlrev_b32_e32 v40, 8, v4
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v4
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v4
    v_lshrrev_b32_e32 v41, 1, v4
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v45, v24, v42, v45
    v_lshlrev_b32_e32 v40, 8, v5
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v5
    v_dot2_f32_f16 v47, v25, v43, v47
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v5
    v_lshrrev_b32_e32 v41, 1, v5
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v45, v26, v42, v45
    v_lshlrev_b32_e32 v40, 8, v6
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v6
    v_dot2_f32_f16 v47, v27, v43, v47
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v6
    v_lshrrev_b32_e32 v41, 1, v6
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v45, v28, v42, v45
    v_lshlrev_b32_e32 v40, 8, v7
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v7
    v_dot2_f32_f16 v47, v29, v43, v47
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v7
    v_lshrrev_b32_e32 v41, 1, v7
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v45, v30, v42, v45
    s_nop 1
    v_dot2_f32_f16 v47, v31, v43, v47
    s_nop 3
    v_add_f32_e32 v45, v45, v47
    v_fma_f32 v37, v45, v50, v37
    s_mov_b32 s55, s56
    s_cmp_lt_u32 s55, s35
    s_cbranch_scc0 .Lb_next_exp
    global_load_dwordx4 v[16:19], v39, s[38:39] offset:0
    global_load_dwordx4 v[20:23], v39, s[38:39] offset:16
    s_min_u32 s57, s55, s33
    s_lshl_b32 s57, s57, 2
    s_load_dword s54, s[40:41], s57
    s_add_u32 s56, s55, 1
    s_cmp_lt_u32 s56, s35
    s_cbranch_scc0 .Lb_B_nopref
    s_add_u32 s36, s36, 128
    s_addc_u32 s37, s37, 0
    s_add_u32 s38, s38, 256
    s_addc_u32 s39, s39, 0
    global_load_dwordx4 v[0:3], v38, s[36:37] offset:0 slc
    global_load_dwordx4 v[4:7], v48, s[36:37] offset:0 slc
    s_waitcnt vmcnt(2)
    s_branch .Lb_B_comp
.Lb_B_nopref:
    s_waitcnt vmcnt(0)
.Lb_B_comp:
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v50, s54
    v_mul_f32_e32 v50, s53, v50
    v_lshlrev_b32_e32 v40, 16, v16
    v_and_b32_e32 v41, s47, v16
    v_lshlrev_b32_e32 v42, 16, v17
    v_and_b32_e32 v43, s47, v17
    v_cvt_pkrtz_f16_f32 v24, v40, v42
    v_cvt_pkrtz_f16_f32 v25, v41, v43
    v_lshlrev_b32_e32 v40, 16, v18
    v_and_b32_e32 v41, s47, v18
    v_lshlrev_b32_e32 v42, 16, v19
    v_and_b32_e32 v43, s47, v19
    v_cvt_pkrtz_f16_f32 v26, v40, v42
    v_cvt_pkrtz_f16_f32 v27, v41, v43
    v_lshlrev_b32_e32 v40, 16, v20
    v_and_b32_e32 v41, s47, v20
    v_lshlrev_b32_e32 v42, 16, v21
    v_and_b32_e32 v43, s47, v21
    v_cvt_pkrtz_f16_f32 v28, v40, v42
    v_cvt_pkrtz_f16_f32 v29, v41, v43
    v_lshlrev_b32_e32 v40, 16, v22
    v_and_b32_e32 v41, s47, v22
    v_lshlrev_b32_e32 v42, 16, v23
    v_and_b32_e32 v43, s47, v23
    v_cvt_pkrtz_f16_f32 v30, v40, v42
    v_cvt_pkrtz_f16_f32 v31, v41, v43
    v_mov_b32_e32 v44, 0
    v_mov_b32_e32 v46, 0
    v_lshlrev_b32_e32 v40, 8, v8
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v8
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v8
    v_lshrrev_b32_e32 v41, 1, v8
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v44, v24, v42, v44
    v_lshlrev_b32_e32 v40, 8, v9
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v9
    v_dot2_f32_f16 v46, v25, v43, v46
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v9
    v_lshrrev_b32_e32 v41, 1, v9
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v44, v26, v42, v44
    v_lshlrev_b32_e32 v40, 8, v10
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v10
    v_dot2_f32_f16 v46, v27, v43, v46
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v10
    v_lshrrev_b32_e32 v41, 1, v10
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v44, v28, v42, v44
    v_lshlrev_b32_e32 v40, 8, v11
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v11
    v_dot2_f32_f16 v46, v29, v43, v46
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v11
    v_lshrrev_b32_e32 v41, 1, v11
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v44, v30, v42, v44
    s_nop 1
    v_dot2_f32_f16 v46, v31, v43, v46
    s_nop 3
    v_add_f32_e32 v44, v44, v46
    v_fma_f32 v36, v44, v50, v36
    v_mov_b32_e32 v45, 0
    v_mov_b32_e32 v47, 0
    v_lshlrev_b32_e32 v40, 8, v12
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v12
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v12
    v_lshrrev_b32_e32 v41, 1, v12
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v45, v24, v42, v45
    v_lshlrev_b32_e32 v40, 8, v13
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v13
    v_dot2_f32_f16 v47, v25, v43, v47
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v13
    v_lshrrev_b32_e32 v41, 1, v13
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v45, v26, v42, v45
    v_lshlrev_b32_e32 v40, 8, v14
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v14
    v_dot2_f32_f16 v47, v27, v43, v47
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v14
    v_lshrrev_b32_e32 v41, 1, v14
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v45, v28, v42, v45
    v_lshlrev_b32_e32 v40, 8, v15
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v15
    v_dot2_f32_f16 v47, v29, v43, v47
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v15
    v_lshrrev_b32_e32 v41, 1, v15
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v45, v30, v42, v45
    s_nop 1
    v_dot2_f32_f16 v47, v31, v43, v47
    s_nop 3
    v_add_f32_e32 v45, v45, v47
    v_fma_f32 v37, v45, v50, v37
    s_mov_b32 s55, s56
    s_cmp_lt_u32 s55, s35
    s_cbranch_scc0 .Lb_next_exp
    global_load_dwordx4 v[16:19], v39, s[38:39] offset:0
    global_load_dwordx4 v[20:23], v39, s[38:39] offset:16
    s_min_u32 s57, s55, s33
    s_lshl_b32 s57, s57, 2
    s_load_dword s54, s[40:41], s57
    s_branch .Lb_kb_loop
.Lb_next_exp:
    s_add_u32 s49, s49, 4
    s_branch .Lb_exp_loop
.Lpath_k64:
    v_lshlrev_b32_e32 v40, 1, v34
    v_mul_lo_u32 v38, v40, s24
    v_lshl_add_u32 v38, v35, 3, v38
    v_add_u32_e32 v48, s24, v38
    v_lshlrev_b32_e32 v39, 4, v35
    s_lshr_b32 s35, s24, 6
    s_mov_b32 s49, s30
.La_exp_loop:
    s_cmp_lt_u32 s49, s26
    s_cbranch_scc0 .Lreduce_lds
    s_add_u32 s50, s34, s49
    s_lshl_b32 s51, s50, 2
    s_load_dword s52, s[12:13], s51
    s_load_dword s53, s[14:15], s51
    s_waitcnt lgkmcnt(0)
    s_cmp_lt_i32 s52, 0
    s_cbranch_scc1 .La_next_exp
    s_lshl_b32 s51, s52, 11
    s_add_u32 s51, s51, s31
    s_mul_i32 s54, s51, s24
    s_mul_hi_u32 s55, s51, s24
    s_add_u32 s36, s8, s54
    s_addc_u32 s37, s9, s55
    s_mul_i32 s54, s50, s24
    s_mul_hi_u32 s55, s50, s24
    s_lshl_b64 s[54:55], s[54:55], 1
    s_add_u32 s38, s6, s54
    s_addc_u32 s39, s7, s55
    s_lshl_b32 s51, s52, 4
    s_add_u32 s51, s51, s32
    s_mul_i32 s54, s51, s25
    s_mul_hi_u32 s55, s51, s25
    s_lshl_b64 s[54:55], s[54:55], 2
    s_add_u32 s40, s10, s54
    s_addc_u32 s41, s11, s55
    s_mov_b32 s55, 0
.La_k64_loop:
    s_lshr_b32 s57, s55, 1
    s_min_u32 s57, s57, s33
    s_lshl_b32 s57, s57, 2
    s_load_dword s54, s[40:41], s57
    global_load_dwordx2 v[0:1],   v38, s[36:37] offset:0 slc
    global_load_dwordx2 v[4:5],   v48, s[36:37] offset:0 slc
    global_load_dwordx4 v[16:19], v39, s[38:39] offset:0
    s_waitcnt vmcnt(0) lgkmcnt(0)
    v_mov_b32_e32 v50, s54
    v_mul_f32_e32 v50, s53, v50
    v_lshlrev_b32_e32 v40, 16, v16
    v_and_b32_e32 v41, s47, v16
    v_lshlrev_b32_e32 v42, 16, v17
    v_and_b32_e32 v43, s47, v17
    v_cvt_pkrtz_f16_f32 v24, v40, v42
    v_cvt_pkrtz_f16_f32 v25, v41, v43
    v_lshlrev_b32_e32 v40, 16, v18
    v_and_b32_e32 v41, s47, v18
    v_lshlrev_b32_e32 v42, 16, v19
    v_and_b32_e32 v43, s47, v19
    v_cvt_pkrtz_f16_f32 v26, v40, v42
    v_cvt_pkrtz_f16_f32 v27, v41, v43
    v_mov_b32_e32 v44, 0
    v_mov_b32_e32 v46, 0
    v_lshlrev_b32_e32 v40, 8, v0
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v0
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v0
    v_lshrrev_b32_e32 v41, 1, v0
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v44, v24, v42, v44
    v_lshlrev_b32_e32 v40, 8, v1
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v1
    v_dot2_f32_f16 v46, v25, v43, v46
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v1
    v_lshrrev_b32_e32 v41, 1, v1
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v44, v26, v42, v44
    s_nop 1
    v_dot2_f32_f16 v46, v27, v43, v46
    s_nop 3
    v_add_f32_e32 v44, v44, v46
    v_fma_f32 v36, v44, v50, v36
    v_mov_b32_e32 v45, 0
    v_mov_b32_e32 v47, 0
    v_lshlrev_b32_e32 v40, 8, v4
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v4
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v4
    v_lshrrev_b32_e32 v41, 1, v4
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v45, v24, v42, v45
    v_lshlrev_b32_e32 v40, 8, v5
    v_and_b32_e32 v40, s44, v40
    v_lshlrev_b32_e32 v41, 7, v5
    v_dot2_f32_f16 v47, v25, v43, v47
    v_and_or_b32 v42, v41, s45, v40
    v_pk_mul_f16 v42, v42, s46
    v_and_b32_e32 v40, s44, v5
    v_lshrrev_b32_e32 v41, 1, v5
    v_and_or_b32 v43, v41, s45, v40
    v_pk_mul_f16 v43, v43, s46
    v_dot2_f32_f16 v45, v26, v42, v45
    s_nop 1
    v_dot2_f32_f16 v47, v27, v43, v47
    s_nop 3
    v_add_f32_e32 v45, v45, v47
    v_fma_f32 v37, v45, v50, v37
    s_add_u32 s55, s55, 1
    s_cmp_lt_u32 s55, s35
    s_cbranch_scc0 .La_next_exp
    s_add_u32 s36, s36, 64
    s_addc_u32 s37, s37, 0
    s_add_u32 s38, s38, 128
    s_addc_u32 s39, s39, 0
    s_branch .La_k64_loop
.La_next_exp:
    s_add_u32 s49, s49, 4
    s_branch .La_exp_loop
.Lreduce_lds:
    s_nop 1
    v_mov_b32_dpp v40, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v37 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v36, v36, v40
    v_add_f32_e32 v37, v37, v41
    s_nop 1
    v_mov_b32_dpp v40, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v37 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v36, v36, v40
    v_add_f32_e32 v37, v37, v41
    s_nop 1
    v_mov_b32_dpp v40, v36 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v37 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v36, v36, v40
    v_add_f32_e32 v37, v37, v41
    v_cmp_eq_u32_e32 vcc, 0, v35
    s_and_saveexec_b64 s[58:59], vcc
    s_lshl_b32 s50, s30, 6
    v_lshl_add_u32 v40, v34, 3, s50
    ds_write_b64 v40, v[36:37] offset:0
    s_mov_b64 exec, s[58:59]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s30, 0
    s_cbranch_scc0 .Lexit
    v_cmp_gt_u32_e32 vcc, 16, v32
    s_and_saveexec_b64 s[58:59], vcc
    v_lshlrev_b32_e32 v44, 2, v32
    ds_read_b32 v40, v44 offset:0
    ds_read_b32 v41, v44 offset:64
    ds_read_b32 v42, v44 offset:128
    ds_read_b32 v43, v44 offset:192
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v40, v40, v41
    v_add_f32_e32 v42, v42, v43
    v_add_f32_e32 v40, v40, v42
    s_lshl_b32 s50, s29, 11
    s_add_u32 s50, s50, s31
    s_lshl_b32 s52, s50, 2
    s_lshr_b32 s53, s50, 30
    s_add_u32 s60, s20, s52
    s_addc_u32 s61, s21, s53
    global_store_dword v44, v40, s[60:61]
    s_mov_b64 exec, s[58:59]
.Lexit:
    s_endpgm
.Lfunc_end_q4_moe_fp8_g2_reduce_h2048_kp:
    .size q4_moe_fp8_g2_reduce_h2048_kp, .Lfunc_end_q4_moe_fp8_g2_reduce_h2048_kp-q4_moe_fp8_g2_reduce_h2048_kp

.rodata
.p2align 6
.amdhsa_kernel q4_moe_fp8_g2_reduce_h2048_kp
    .amdhsa_group_segment_fixed_size 256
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
    .amdhsa_next_free_vgpr 52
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
        .size: 4
        .value_kind: by_value
      - .offset: 52
        .size: 4
        .value_kind: by_value
      - .offset: 56
        .size: 4
        .value_kind: by_value
      - .offset: 60
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 256
    .kernarg_segment_align: 8
    .kernarg_segment_size: 64
    .max_flat_workgroup_size: 256
    .name: q4_moe_fp8_g2_reduce_h2048_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 72
    .symbol: q4_moe_fp8_g2_reduce_h2048_kp.kd
    .vgpr_count: 52
    .agpr_count: 0
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
