.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl q4_moe_fp8_g1_swiglu_h2048_kp
.p2align 8
.type q4_moe_fp8_g1_swiglu_h2048_kp,@function
q4_moe_fp8_g1_swiglu_h2048_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_mov_b32 s24, s16
    s_mov_b32 s25, s17
    s_mov_b32 s26, s18
    s_load_dwordx4 s[20:23], s[4:5], 0x28
    v_mov_b32_e32 v32, v0
    v_lshlrev_b32_e32 v33, 4, v32
    v_lshlrev_b32_e32 v34, 5, v32
    v_lshrrev_b32_e32 v35, 3, v32
    v_lshlrev_b32_e32 v35, 2, v35
    s_waitcnt lgkmcnt(0)
    s_mul_i32 s27, s26, s22
    s_add_u32 s27, s27, s25
    s_lshl_b32 s49, s27, 2
    s_load_dword s28, s[12:13], s49
    s_lshl_b32 s29, s24, 1
    s_waitcnt lgkmcnt(0)
    s_cmp_lt_i32 s28, 0
    s_cbranch_scc1 .Lexit
    s_lshl_b32 s50, s26, 12
    s_lshr_b32 s51, s26, 20
    s_add_u32 s30, s6, s50
    s_addc_u32 s31, s7, s51
    s_lshl_b32 s49, s20, 1
    s_mul_i32 s50, s28, s49
    s_add_u32 s50, s50, s29
    s_lshl_b32 s51, s50, 11
    s_lshr_b32 s52, s50, 21
    s_add_u32 s32, s8, s51
    s_addc_u32 s33, s9, s52
    s_add_u32 s34, s32, 2048
    s_addc_u32 s35, s33, 0
    s_lshl_b32 s51, s20, 11
    s_lshr_b32 s52, s20, 21
    s_add_u32 s36, s32, s51
    s_addc_u32 s37, s33, s52
    s_add_u32 s38, s36, 2048
    s_addc_u32 s39, s37, 0
    s_lshr_b32 s49, s29, 7
    s_sub_u32 s50, s21, 1
    s_min_u32 s49, s49, s50
    s_lshl_b32 s50, s21, 1
    s_mul_i32 s50, s28, s50
    s_add_u32 s50, s50, s49
    s_lshl_b32 s51, s50, 6
    s_lshr_b32 s52, s50, 26
    s_add_u32 s40, s10, s51
    s_addc_u32 s41, s11, s52
    s_lshl_b32 s51, s21, 6
    s_add_u32 s42, s40, s51
    s_addc_u32 s43, s41, 0
    s_mov_b32 s44, 0x80008000
    s_mov_b32 s45, 0x3F803F80
    s_mov_b32 s46, 0x5C005C00
    s_mov_b32 s47, 0xFFFF0000
    s_mov_b32 s48, 0x477FE000
    v_mov_b32_e32 v49, 0xC77FE000
    global_load_dwordx4 v[16:19], v34, s[30:31] offset:0
    global_load_dwordx4 v[20:23], v34, s[30:31] offset:16
    global_load_dword v36, v35, s[40:41] offset:0
    global_load_dword v37, v35, s[40:41] offset:32
    global_load_dword v38, v35, s[42:43] offset:0
    global_load_dword v39, v35, s[42:43] offset:32
    global_load_dwordx4 v[0:3],   v33, s[32:33] offset:0 slc
    global_load_dwordx4 v[4:7],   v33, s[34:35] offset:0 slc
    global_load_dwordx4 v[8:11],  v33, s[36:37] offset:0 slc
    global_load_dwordx4 v[12:15], v33, s[38:39] offset:0 slc
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v44, 16, v16
    v_and_b32_e32 v45, s47, v16
    v_lshlrev_b32_e32 v46, 16, v17
    v_and_b32_e32 v47, s47, v17
    v_cvt_pkrtz_f16_f32 v24, v44, v46
    v_cvt_pkrtz_f16_f32 v25, v45, v47
    v_lshlrev_b32_e32 v44, 16, v18
    v_and_b32_e32 v45, s47, v18
    v_lshlrev_b32_e32 v46, 16, v19
    v_and_b32_e32 v47, s47, v19
    v_cvt_pkrtz_f16_f32 v26, v44, v46
    v_cvt_pkrtz_f16_f32 v27, v45, v47
    v_lshlrev_b32_e32 v44, 16, v20
    v_and_b32_e32 v45, s47, v20
    v_lshlrev_b32_e32 v46, 16, v21
    v_and_b32_e32 v47, s47, v21
    v_cvt_pkrtz_f16_f32 v28, v44, v46
    v_cvt_pkrtz_f16_f32 v29, v45, v47
    v_lshlrev_b32_e32 v44, 16, v22
    v_and_b32_e32 v45, s47, v22
    v_lshlrev_b32_e32 v46, 16, v23
    v_and_b32_e32 v47, s47, v23
    v_cvt_pkrtz_f16_f32 v30, v44, v46
    v_cvt_pkrtz_f16_f32 v31, v45, v47
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v50, 0
    v_lshlrev_b32_e32 v44, 8, v0
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v0
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v0
    v_lshrrev_b32_e32 v45, 1, v0
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v24, v46, v48
    v_lshlrev_b32_e32 v44, 8, v1
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v1
    v_dot2_f32_f16 v50, v25, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v1
    v_lshrrev_b32_e32 v45, 1, v1
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v26, v46, v48
    v_lshlrev_b32_e32 v44, 8, v2
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v2
    v_dot2_f32_f16 v50, v27, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v2
    v_lshrrev_b32_e32 v45, 1, v2
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v28, v46, v48
    v_lshlrev_b32_e32 v44, 8, v3
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v3
    v_dot2_f32_f16 v50, v29, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v3
    v_lshrrev_b32_e32 v45, 1, v3
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v30, v46, v48
    s_nop 1
    v_dot2_f32_f16 v50, v31, v47, v50
    s_nop 3
    v_add_f32_e32 v48, v48, v50
    v_mul_f32_e32 v40, v48, v36
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v50, 0
    v_lshlrev_b32_e32 v44, 8, v4
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v4
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v4
    v_lshrrev_b32_e32 v45, 1, v4
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v24, v46, v48
    v_lshlrev_b32_e32 v44, 8, v5
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v5
    v_dot2_f32_f16 v50, v25, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v5
    v_lshrrev_b32_e32 v45, 1, v5
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v26, v46, v48
    v_lshlrev_b32_e32 v44, 8, v6
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v6
    v_dot2_f32_f16 v50, v27, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v6
    v_lshrrev_b32_e32 v45, 1, v6
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v28, v46, v48
    v_lshlrev_b32_e32 v44, 8, v7
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v7
    v_dot2_f32_f16 v50, v29, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v7
    v_lshrrev_b32_e32 v45, 1, v7
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v30, v46, v48
    s_nop 1
    v_dot2_f32_f16 v50, v31, v47, v50
    s_nop 3
    v_add_f32_e32 v48, v48, v50
    v_mul_f32_e32 v41, v48, v36
    global_load_dwordx4 v[0:3], v33, s[32:33] offset:1024 slc
    global_load_dwordx4 v[4:7], v33, s[34:35] offset:1024 slc
    s_waitcnt vmcnt(2)
    global_load_dwordx4 v[16:19], v34, s[30:31] offset:2048
    global_load_dwordx4 v[20:23], v34, s[30:31] offset:2064
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v50, 0
    v_lshlrev_b32_e32 v44, 8, v8
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v8
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v8
    v_lshrrev_b32_e32 v45, 1, v8
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v24, v46, v48
    v_lshlrev_b32_e32 v44, 8, v9
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v9
    v_dot2_f32_f16 v50, v25, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v9
    v_lshrrev_b32_e32 v45, 1, v9
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v26, v46, v48
    v_lshlrev_b32_e32 v44, 8, v10
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v10
    v_dot2_f32_f16 v50, v27, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v10
    v_lshrrev_b32_e32 v45, 1, v10
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v28, v46, v48
    v_lshlrev_b32_e32 v44, 8, v11
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v11
    v_dot2_f32_f16 v50, v29, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v11
    v_lshrrev_b32_e32 v45, 1, v11
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v30, v46, v48
    s_nop 1
    v_dot2_f32_f16 v50, v31, v47, v50
    s_nop 3
    v_add_f32_e32 v48, v48, v50
    v_mul_f32_e32 v42, v48, v38
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v50, 0
    v_lshlrev_b32_e32 v44, 8, v12
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v12
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v12
    v_lshrrev_b32_e32 v45, 1, v12
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v24, v46, v48
    v_lshlrev_b32_e32 v44, 8, v13
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v13
    v_dot2_f32_f16 v50, v25, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v13
    v_lshrrev_b32_e32 v45, 1, v13
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v26, v46, v48
    v_lshlrev_b32_e32 v44, 8, v14
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v14
    v_dot2_f32_f16 v50, v27, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v14
    v_lshrrev_b32_e32 v45, 1, v14
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v28, v46, v48
    v_lshlrev_b32_e32 v44, 8, v15
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v15
    v_dot2_f32_f16 v50, v29, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v15
    v_lshrrev_b32_e32 v45, 1, v15
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v30, v46, v48
    s_nop 1
    v_dot2_f32_f16 v50, v31, v47, v50
    s_nop 3
    v_add_f32_e32 v48, v48, v50
    v_mul_f32_e32 v43, v48, v38
    global_load_dwordx4 v[8:11],  v33, s[36:37] offset:1024 slc
    global_load_dwordx4 v[12:15], v33, s[38:39] offset:1024 slc
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v44, 16, v16
    v_and_b32_e32 v45, s47, v16
    v_lshlrev_b32_e32 v46, 16, v17
    v_and_b32_e32 v47, s47, v17
    v_cvt_pkrtz_f16_f32 v24, v44, v46
    v_cvt_pkrtz_f16_f32 v25, v45, v47
    v_lshlrev_b32_e32 v44, 16, v18
    v_and_b32_e32 v45, s47, v18
    v_lshlrev_b32_e32 v46, 16, v19
    v_and_b32_e32 v47, s47, v19
    v_cvt_pkrtz_f16_f32 v26, v44, v46
    v_cvt_pkrtz_f16_f32 v27, v45, v47
    v_lshlrev_b32_e32 v44, 16, v20
    v_and_b32_e32 v45, s47, v20
    v_lshlrev_b32_e32 v46, 16, v21
    v_and_b32_e32 v47, s47, v21
    v_cvt_pkrtz_f16_f32 v28, v44, v46
    v_cvt_pkrtz_f16_f32 v29, v45, v47
    v_lshlrev_b32_e32 v44, 16, v22
    v_and_b32_e32 v45, s47, v22
    v_lshlrev_b32_e32 v46, 16, v23
    v_and_b32_e32 v47, s47, v23
    v_cvt_pkrtz_f16_f32 v30, v44, v46
    v_cvt_pkrtz_f16_f32 v31, v45, v47
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v50, 0
    v_lshlrev_b32_e32 v44, 8, v0
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v0
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v0
    v_lshrrev_b32_e32 v45, 1, v0
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v24, v46, v48
    v_lshlrev_b32_e32 v44, 8, v1
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v1
    v_dot2_f32_f16 v50, v25, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v1
    v_lshrrev_b32_e32 v45, 1, v1
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v26, v46, v48
    v_lshlrev_b32_e32 v44, 8, v2
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v2
    v_dot2_f32_f16 v50, v27, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v2
    v_lshrrev_b32_e32 v45, 1, v2
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v28, v46, v48
    v_lshlrev_b32_e32 v44, 8, v3
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v3
    v_dot2_f32_f16 v50, v29, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v3
    v_lshrrev_b32_e32 v45, 1, v3
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v30, v46, v48
    s_nop 1
    v_dot2_f32_f16 v50, v31, v47, v50
    s_nop 3
    v_add_f32_e32 v48, v48, v50
    v_fma_f32 v40, v48, v37, v40
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v50, 0
    v_lshlrev_b32_e32 v44, 8, v4
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v4
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v4
    v_lshrrev_b32_e32 v45, 1, v4
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v24, v46, v48
    v_lshlrev_b32_e32 v44, 8, v5
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v5
    v_dot2_f32_f16 v50, v25, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v5
    v_lshrrev_b32_e32 v45, 1, v5
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v26, v46, v48
    v_lshlrev_b32_e32 v44, 8, v6
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v6
    v_dot2_f32_f16 v50, v27, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v6
    v_lshrrev_b32_e32 v45, 1, v6
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v28, v46, v48
    v_lshlrev_b32_e32 v44, 8, v7
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v7
    v_dot2_f32_f16 v50, v29, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v7
    v_lshrrev_b32_e32 v45, 1, v7
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v30, v46, v48
    s_nop 1
    v_dot2_f32_f16 v50, v31, v47, v50
    s_nop 3
    v_add_f32_e32 v48, v48, v50
    v_fma_f32 v41, v48, v37, v41
    s_waitcnt vmcnt(0)
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v50, 0
    v_lshlrev_b32_e32 v44, 8, v8
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v8
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v8
    v_lshrrev_b32_e32 v45, 1, v8
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v24, v46, v48
    v_lshlrev_b32_e32 v44, 8, v9
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v9
    v_dot2_f32_f16 v50, v25, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v9
    v_lshrrev_b32_e32 v45, 1, v9
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v26, v46, v48
    v_lshlrev_b32_e32 v44, 8, v10
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v10
    v_dot2_f32_f16 v50, v27, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v10
    v_lshrrev_b32_e32 v45, 1, v10
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v28, v46, v48
    v_lshlrev_b32_e32 v44, 8, v11
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v11
    v_dot2_f32_f16 v50, v29, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v11
    v_lshrrev_b32_e32 v45, 1, v11
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v30, v46, v48
    s_nop 1
    v_dot2_f32_f16 v50, v31, v47, v50
    s_nop 3
    v_add_f32_e32 v48, v48, v50
    v_fma_f32 v42, v48, v39, v42
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v50, 0
    v_lshlrev_b32_e32 v44, 8, v12
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v12
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v12
    v_lshrrev_b32_e32 v45, 1, v12
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v24, v46, v48
    v_lshlrev_b32_e32 v44, 8, v13
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v13
    v_dot2_f32_f16 v50, v25, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v13
    v_lshrrev_b32_e32 v45, 1, v13
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v26, v46, v48
    v_lshlrev_b32_e32 v44, 8, v14
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v14
    v_dot2_f32_f16 v50, v27, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v14
    v_lshrrev_b32_e32 v45, 1, v14
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v28, v46, v48
    v_lshlrev_b32_e32 v44, 8, v15
    v_and_b32_e32 v44, s44, v44
    v_lshlrev_b32_e32 v45, 7, v15
    v_dot2_f32_f16 v50, v29, v47, v50
    v_and_or_b32 v46, v45, s45, v44
    v_pk_mul_f16 v46, v46, s46
    v_and_b32_e32 v44, s44, v15
    v_lshrrev_b32_e32 v45, 1, v15
    v_and_or_b32 v47, v45, s45, v44
    v_pk_mul_f16 v47, v47, s46
    v_dot2_f32_f16 v48, v30, v46, v48
    s_nop 1
    v_dot2_f32_f16 v50, v31, v47, v50
    s_nop 3
    v_add_f32_e32 v48, v48, v50
    v_fma_f32 v43, v48, v39, v43
    s_nop 1
    v_mov_b32_dpp v44, v40 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v45, v41 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v46, v42 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v47, v43 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v40, v40, v44
    v_add_f32_e32 v41, v41, v45
    v_add_f32_e32 v42, v42, v46
    v_add_f32_e32 v43, v43, v47
    s_nop 1
    v_mov_b32_dpp v44, v40 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v45, v41 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v46, v42 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v47, v43 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v40, v40, v44
    v_add_f32_e32 v41, v41, v45
    v_add_f32_e32 v42, v42, v46
    v_add_f32_e32 v43, v43, v47
    s_nop 1
    v_mov_b32_dpp v44, v40 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v45, v41 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v46, v42 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v47, v43 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v40, v40, v44
    v_add_f32_e32 v41, v41, v45
    v_add_f32_e32 v42, v42, v46
    v_add_f32_e32 v43, v43, v47
    s_nop 1
    v_mov_b32_dpp v44, v40 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v45, v41 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v46, v42 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v47, v43 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v40, v40, v44
    v_add_f32_e32 v41, v41, v45
    v_add_f32_e32 v42, v42, v46
    v_add_f32_e32 v43, v43, v47
    s_nop 0
    v_readlane_b32 s49, v40, 0
    v_readlane_b32 s50, v40, 16
    v_readlane_b32 s51, v40, 32
    v_readlane_b32 s52, v40, 48
    v_mov_b32_e32 v44, s49
    v_add_f32_e32 v44, s50, v44
    v_mov_b32_e32 v45, s51
    v_add_f32_e32 v45, s52, v45
    v_add_f32_e32 v40, v44, v45
    v_readlane_b32 s49, v41, 0
    v_readlane_b32 s50, v41, 16
    v_readlane_b32 s51, v41, 32
    v_readlane_b32 s52, v41, 48
    v_mov_b32_e32 v44, s49
    v_add_f32_e32 v44, s50, v44
    v_mov_b32_e32 v45, s51
    v_add_f32_e32 v45, s52, v45
    v_add_f32_e32 v41, v44, v45
    v_readlane_b32 s49, v42, 0
    v_readlane_b32 s50, v42, 16
    v_readlane_b32 s51, v42, 32
    v_readlane_b32 s52, v42, 48
    v_mov_b32_e32 v44, s49
    v_add_f32_e32 v44, s50, v44
    v_mov_b32_e32 v45, s51
    v_add_f32_e32 v45, s52, v45
    v_add_f32_e32 v42, v44, v45
    v_readlane_b32 s49, v43, 0
    v_readlane_b32 s50, v43, 16
    v_readlane_b32 s51, v43, 32
    v_readlane_b32 s52, v43, 48
    v_mov_b32_e32 v44, s49
    v_add_f32_e32 v44, s50, v44
    v_mov_b32_e32 v45, s51
    v_add_f32_e32 v45, s52, v45
    v_add_f32_e32 v43, v44, v45
    v_cmp_eq_u32_e32 vcc, 0, v32
    s_and_saveexec_b64 s[56:57], vcc
    s_mov_b32 s49, 0xBFB8AA3B
    s_mov_b32 s50, 0x00007FFF
    s_mov_b32 s51, 0x7FFFFFFF
    s_mov_b32 s52, 0x7F800000
    v_mul_f32_e32 v44, s49, v40
    v_exp_f32_e32 v44, v44
    v_add_f32_e32 v44, 1.0, v44
    v_rcp_f32_e32 v44, v44
    v_mul_f32_e32 v40, v40, v44
    v_mul_f32_e32 v40, v40, v42
    v_bfe_u32 v44, v40, 16, 1
    v_add_u32_e32 v44, s50, v44
    v_add_u32_e32 v44, v40, v44
    v_lshrrev_b32_e32 v44, 16, v44
    v_lshrrev_b32_e32 v45, 16, v40
    v_or_b32_e32 v45, 64, v45
    v_and_b32_e32 v40, s51, v40
    v_cmp_lt_u32_e32 vcc, s52, v40
    v_cndmask_b32_e32 v40, v44, v45, vcc
    v_mul_f32_e32 v44, s49, v41
    v_exp_f32_e32 v44, v44
    v_add_f32_e32 v44, 1.0, v44
    v_rcp_f32_e32 v44, v44
    v_mul_f32_e32 v41, v41, v44
    v_mul_f32_e32 v41, v41, v43
    v_bfe_u32 v44, v41, 16, 1
    v_add_u32_e32 v44, s50, v44
    v_add_u32_e32 v44, v41, v44
    v_lshrrev_b32_e32 v44, 16, v44
    v_lshrrev_b32_e32 v45, 16, v41
    v_or_b32_e32 v45, 64, v45
    v_and_b32_e32 v41, s51, v41
    v_cmp_lt_u32_e32 vcc, s52, v41
    v_cndmask_b32_e32 v41, v44, v45, vcc
    v_lshl_or_b32 v40, v41, 16, v40
    s_mul_i32 s52, s27, s20
    s_mul_hi_u32 s53, s27, s20
    s_add_u32 s52, s52, s29
    s_addc_u32 s53, s53, 0
    s_lshl_b64 s[52:53], s[52:53], 1
    s_add_u32 s54, s14, s52
    s_addc_u32 s55, s15, s53
    v_mov_b32_e32 v44, 0
    global_store_dword v44, v40, s[54:55]
    s_mov_b64 exec, s[56:57]
.Lexit:
    s_endpgm
.Lfunc_end_q4_moe_fp8_g1_swiglu_h2048_kp:
    .size q4_moe_fp8_g1_swiglu_h2048_kp, .Lfunc_end_q4_moe_fp8_g1_swiglu_h2048_kp-q4_moe_fp8_g1_swiglu_h2048_kp

.rodata
.p2align 6
.amdhsa_kernel q4_moe_fp8_g1_swiglu_h2048_kp
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 56
    .amdhsa_user_sgpr_count 16
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_kernarg_preload_length 10
    .amdhsa_user_sgpr_kernarg_preload_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 1
    .amdhsa_system_sgpr_workgroup_id_z 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 52
    .amdhsa_next_free_sgpr 64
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
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 56
    .max_flat_workgroup_size: 64
    .name: q4_moe_fp8_g1_swiglu_h2048_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 64
    .symbol: q4_moe_fp8_g1_swiglu_h2048_kp.kd
    .vgpr_count: 52
    .agpr_count: 0
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
