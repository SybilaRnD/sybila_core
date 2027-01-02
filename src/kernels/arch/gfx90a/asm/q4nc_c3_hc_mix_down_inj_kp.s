.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl q4nc_c3_hc_mix_down_inj_kp
.p2align 8
.type q4nc_c3_hc_mix_down_inj_kp,@function
q4nc_c3_hc_mix_down_inj_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx2 s[12:13], s[4:5], 0x18
    s_load_dword   s14,      s[4:5], 0x20
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_mov_b32 s16, s15
    s_cmp_lt_u32 s16, 256
    s_cbranch_scc1 .Ln_ok
    s_or_b32 s17, s12, s13
    s_cmp_eq_u32 s17, 0
    s_cbranch_scc1 .Lexit
.Ln_ok:
    v_mov_b32_e32     v46, v0
    v_lshrrev_b32_e32 v47, 6, v46
    v_and_b32_e32     v48, 63, v46
    v_lshlrev_b32_e32 v49, 4, v48
    v_readfirstlane_b32 s17, v47
    s_mov_b32 s44, 0xFFFF0000
    s_mov_b32 s45, 0x3E800000
    s_mov_b32 s46, 0x7FFFFFFF
    s_mov_b32 s47, 0xBFB8AA3B
    s_mov_b32 s48, 0x00007FFF
    s_mov_b32 s49, 0x7F800000
    s_lshl_b32 s18, s17, 11
    s_lshl_b32 s19, s16, 14
    s_add_u32  s19, s19, s18
    s_add_u32  s20, s8, s19
    s_addc_u32 s21, s9, 0
    s_add_u32  s22, s6, s18
    s_addc_u32 s23, s7, 0
    s_add_u32  s24, s22, 16384
    s_addc_u32 s25, s23, 0
    s_add_u32  s26, s24, 16384
    s_addc_u32 s27, s25, 0
    s_add_u32  s28, s26, 16384
    s_addc_u32 s29, s27, 0
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_cmp_eq_u32 s14, 1
    s_cbranch_scc1 .Ldo_t1
    s_cmp_eq_u32 s14, 2
    s_cbranch_scc1 .Ldo_t2
    s_cmp_eq_u32 s14, 3
    s_cbranch_scc1 .Ldo_t3
.Ldo_t4:
    global_load_dwordx4 v[0:3], v49, s[20:21] offset:0 slc
    global_load_dwordx4 v[8:11], v49, s[22:23] offset:0
    global_load_dwordx4 v[12:15], v49, s[24:25] offset:0
    global_load_dwordx4 v[16:19], v49, s[26:27] offset:0
    global_load_dwordx4 v[20:23], v49, s[28:29] offset:0
    global_load_dwordx4 v[4:7], v49, s[20:21] offset:1024 slc
    s_waitcnt vmcnt(1)
    v_lshlrev_b32_e32 v24,     16, v0
    v_and_b32_e32     v25, s44, v0
    v_lshlrev_b32_e32 v26,     16, v1
    v_and_b32_e32     v27, s44, v1
    v_lshlrev_b32_e32 v28,     16, v2
    v_and_b32_e32     v29, s44, v2
    v_lshlrev_b32_e32 v30,     16, v3
    v_and_b32_e32     v31, s44, v3
    v_lshlrev_b32_e32 v40,     16, v8
    v_and_b32_e32     v41, s44, v8
    v_pk_fma_f32 v[32:33], v[40:41], v[24:25], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v9
    v_and_b32_e32     v41, s44, v9
    v_pk_fma_f32 v[32:33], v[40:41], v[26:27], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v10
    v_and_b32_e32     v41, s44, v10
    v_pk_fma_f32 v[32:33], v[40:41], v[28:29], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v11
    v_and_b32_e32     v41, s44, v11
    v_pk_fma_f32 v[32:33], v[40:41], v[30:31], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v12
    v_and_b32_e32     v41, s44, v12
    v_pk_fma_f32 v[34:35], v[40:41], v[24:25], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v13
    v_and_b32_e32     v41, s44, v13
    v_pk_fma_f32 v[34:35], v[40:41], v[26:27], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v14
    v_and_b32_e32     v41, s44, v14
    v_pk_fma_f32 v[34:35], v[40:41], v[28:29], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v15
    v_and_b32_e32     v41, s44, v15
    v_pk_fma_f32 v[34:35], v[40:41], v[30:31], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v16
    v_and_b32_e32     v41, s44, v16
    v_pk_fma_f32 v[36:37], v[40:41], v[24:25], v[36:37]
    v_lshlrev_b32_e32 v40,     16, v17
    v_and_b32_e32     v41, s44, v17
    v_pk_fma_f32 v[36:37], v[40:41], v[26:27], v[36:37]
    v_lshlrev_b32_e32 v40,     16, v18
    v_and_b32_e32     v41, s44, v18
    v_pk_fma_f32 v[36:37], v[40:41], v[28:29], v[36:37]
    v_lshlrev_b32_e32 v40,     16, v19
    v_and_b32_e32     v41, s44, v19
    v_pk_fma_f32 v[36:37], v[40:41], v[30:31], v[36:37]
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[38:39], v[40:41], v[24:25], v[38:39]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[38:39], v[40:41], v[26:27], v[38:39]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[38:39], v[40:41], v[28:29], v[38:39]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[38:39], v[40:41], v[30:31], v[38:39]
    global_load_dwordx4 v[8:11], v49, s[22:23] offset:1024
    global_load_dwordx4 v[12:15], v49, s[24:25] offset:1024
    global_load_dwordx4 v[16:19], v49, s[26:27] offset:1024
    global_load_dwordx4 v[20:23], v49, s[28:29] offset:1024
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v24,     16, v4
    v_and_b32_e32     v25, s44, v4
    v_lshlrev_b32_e32 v26,     16, v5
    v_and_b32_e32     v27, s44, v5
    v_lshlrev_b32_e32 v28,     16, v6
    v_and_b32_e32     v29, s44, v6
    v_lshlrev_b32_e32 v30,     16, v7
    v_and_b32_e32     v31, s44, v7
    v_lshlrev_b32_e32 v40,     16, v8
    v_and_b32_e32     v41, s44, v8
    v_pk_fma_f32 v[32:33], v[40:41], v[24:25], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v9
    v_and_b32_e32     v41, s44, v9
    v_pk_fma_f32 v[32:33], v[40:41], v[26:27], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v10
    v_and_b32_e32     v41, s44, v10
    v_pk_fma_f32 v[32:33], v[40:41], v[28:29], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v11
    v_and_b32_e32     v41, s44, v11
    v_pk_fma_f32 v[32:33], v[40:41], v[30:31], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v12
    v_and_b32_e32     v41, s44, v12
    v_pk_fma_f32 v[34:35], v[40:41], v[24:25], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v13
    v_and_b32_e32     v41, s44, v13
    v_pk_fma_f32 v[34:35], v[40:41], v[26:27], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v14
    v_and_b32_e32     v41, s44, v14
    v_pk_fma_f32 v[34:35], v[40:41], v[28:29], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v15
    v_and_b32_e32     v41, s44, v15
    v_pk_fma_f32 v[34:35], v[40:41], v[30:31], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v16
    v_and_b32_e32     v41, s44, v16
    v_pk_fma_f32 v[36:37], v[40:41], v[24:25], v[36:37]
    v_lshlrev_b32_e32 v40,     16, v17
    v_and_b32_e32     v41, s44, v17
    v_pk_fma_f32 v[36:37], v[40:41], v[26:27], v[36:37]
    v_lshlrev_b32_e32 v40,     16, v18
    v_and_b32_e32     v41, s44, v18
    v_pk_fma_f32 v[36:37], v[40:41], v[28:29], v[36:37]
    v_lshlrev_b32_e32 v40,     16, v19
    v_and_b32_e32     v41, s44, v19
    v_pk_fma_f32 v[36:37], v[40:41], v[30:31], v[36:37]
    v_lshlrev_b32_e32 v40,     16, v20
    v_and_b32_e32     v41, s44, v20
    v_pk_fma_f32 v[38:39], v[40:41], v[24:25], v[38:39]
    v_lshlrev_b32_e32 v40,     16, v21
    v_and_b32_e32     v41, s44, v21
    v_pk_fma_f32 v[38:39], v[40:41], v[26:27], v[38:39]
    v_lshlrev_b32_e32 v40,     16, v22
    v_and_b32_e32     v41, s44, v22
    v_pk_fma_f32 v[38:39], v[40:41], v[28:29], v[38:39]
    v_lshlrev_b32_e32 v40,     16, v23
    v_and_b32_e32     v41, s44, v23
    v_pk_fma_f32 v[38:39], v[40:41], v[30:31], v[38:39]
    v_add_f32_e32 v32, v32, v33
    v_add_f32_e32 v34, v34, v35
    v_add_f32_e32 v36, v36, v37
    v_add_f32_e32 v38, v38, v39
    s_nop 1
    v_mov_b32_dpp v40, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v34 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v38 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    v_add_f32_e32 v34, v34, v41
    v_add_f32_e32 v36, v36, v42
    v_add_f32_e32 v38, v38, v43
    s_nop 1
    v_mov_b32_dpp v40, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v34 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v38 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    v_add_f32_e32 v34, v34, v41
    v_add_f32_e32 v36, v36, v42
    v_add_f32_e32 v38, v38, v43
    s_nop 1
    v_mov_b32_dpp v40, v32 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v34 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v36 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v38 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    v_add_f32_e32 v34, v34, v41
    v_add_f32_e32 v36, v36, v42
    v_add_f32_e32 v38, v38, v43
    s_nop 1
    v_mov_b32_dpp v40, v32 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v34 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v36 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v43, v38 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    v_add_f32_e32 v34, v34, v41
    v_add_f32_e32 v36, v36, v42
    v_add_f32_e32 v38, v38, v43
    s_nop 0
    v_readlane_b32 s30, v32, 0
    v_readlane_b32 s31, v32, 16
    v_readlane_b32 s32, v32, 32
    v_readlane_b32 s33, v32, 48
    v_mov_b32_e32 v40, s30
    v_add_f32_e32 v40, s31, v40
    v_mov_b32_e32 v41, s32
    v_add_f32_e32 v41, s33, v41
    v_add_f32_e32 v32, v40, v41
    v_readlane_b32 s30, v34, 0
    v_readlane_b32 s31, v34, 16
    v_readlane_b32 s32, v34, 32
    v_readlane_b32 s33, v34, 48
    v_mov_b32_e32 v40, s30
    v_add_f32_e32 v40, s31, v40
    v_mov_b32_e32 v41, s32
    v_add_f32_e32 v41, s33, v41
    v_add_f32_e32 v34, v40, v41
    v_readlane_b32 s30, v36, 0
    v_readlane_b32 s31, v36, 16
    v_readlane_b32 s32, v36, 32
    v_readlane_b32 s33, v36, 48
    v_mov_b32_e32 v40, s30
    v_add_f32_e32 v40, s31, v40
    v_mov_b32_e32 v41, s32
    v_add_f32_e32 v41, s33, v41
    v_add_f32_e32 v36, v40, v41
    v_readlane_b32 s30, v38, 0
    v_readlane_b32 s31, v38, 16
    v_readlane_b32 s32, v38, 32
    v_readlane_b32 s33, v38, 48
    v_mov_b32_e32 v40, s30
    v_add_f32_e32 v40, s31, v40
    v_mov_b32_e32 v41, s32
    v_add_f32_e32 v41, s33, v41
    v_add_f32_e32 v38, v40, v41
    s_branch .Llds_red
.Ldo_t1:
    global_load_dwordx4 v[0:3], v49, s[20:21] offset:0 slc
    global_load_dwordx4 v[8:11], v49, s[22:23] offset:0
    global_load_dwordx4 v[4:7], v49, s[20:21] offset:1024 slc
    s_waitcnt vmcnt(1)
    v_lshlrev_b32_e32 v24,     16, v0
    v_and_b32_e32     v25, s44, v0
    v_lshlrev_b32_e32 v26,     16, v1
    v_and_b32_e32     v27, s44, v1
    v_lshlrev_b32_e32 v28,     16, v2
    v_and_b32_e32     v29, s44, v2
    v_lshlrev_b32_e32 v30,     16, v3
    v_and_b32_e32     v31, s44, v3
    v_lshlrev_b32_e32 v40,     16, v8
    v_and_b32_e32     v41, s44, v8
    v_pk_fma_f32 v[32:33], v[40:41], v[24:25], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v9
    v_and_b32_e32     v41, s44, v9
    v_pk_fma_f32 v[32:33], v[40:41], v[26:27], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v10
    v_and_b32_e32     v41, s44, v10
    v_pk_fma_f32 v[32:33], v[40:41], v[28:29], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v11
    v_and_b32_e32     v41, s44, v11
    v_pk_fma_f32 v[32:33], v[40:41], v[30:31], v[32:33]
    global_load_dwordx4 v[8:11], v49, s[22:23] offset:1024
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v24,     16, v4
    v_and_b32_e32     v25, s44, v4
    v_lshlrev_b32_e32 v26,     16, v5
    v_and_b32_e32     v27, s44, v5
    v_lshlrev_b32_e32 v28,     16, v6
    v_and_b32_e32     v29, s44, v6
    v_lshlrev_b32_e32 v30,     16, v7
    v_and_b32_e32     v31, s44, v7
    v_lshlrev_b32_e32 v40,     16, v8
    v_and_b32_e32     v41, s44, v8
    v_pk_fma_f32 v[32:33], v[40:41], v[24:25], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v9
    v_and_b32_e32     v41, s44, v9
    v_pk_fma_f32 v[32:33], v[40:41], v[26:27], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v10
    v_and_b32_e32     v41, s44, v10
    v_pk_fma_f32 v[32:33], v[40:41], v[28:29], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v11
    v_and_b32_e32     v41, s44, v11
    v_pk_fma_f32 v[32:33], v[40:41], v[30:31], v[32:33]
    v_add_f32_e32 v32, v32, v33
    s_nop 1
    v_mov_b32_dpp v40, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    s_nop 1
    v_mov_b32_dpp v40, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    s_nop 1
    v_mov_b32_dpp v40, v32 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    s_nop 1
    v_mov_b32_dpp v40, v32 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    s_nop 0
    v_readlane_b32 s30, v32, 0
    v_readlane_b32 s31, v32, 16
    v_readlane_b32 s32, v32, 32
    v_readlane_b32 s33, v32, 48
    v_mov_b32_e32 v40, s30
    v_add_f32_e32 v40, s31, v40
    v_mov_b32_e32 v41, s32
    v_add_f32_e32 v41, s33, v41
    v_add_f32_e32 v32, v40, v41
    s_branch .Llds_red
.Ldo_t2:
    global_load_dwordx4 v[0:3], v49, s[20:21] offset:0 slc
    global_load_dwordx4 v[8:11], v49, s[22:23] offset:0
    global_load_dwordx4 v[12:15], v49, s[24:25] offset:0
    global_load_dwordx4 v[4:7], v49, s[20:21] offset:1024 slc
    s_waitcnt vmcnt(1)
    v_lshlrev_b32_e32 v24,     16, v0
    v_and_b32_e32     v25, s44, v0
    v_lshlrev_b32_e32 v26,     16, v1
    v_and_b32_e32     v27, s44, v1
    v_lshlrev_b32_e32 v28,     16, v2
    v_and_b32_e32     v29, s44, v2
    v_lshlrev_b32_e32 v30,     16, v3
    v_and_b32_e32     v31, s44, v3
    v_lshlrev_b32_e32 v40,     16, v8
    v_and_b32_e32     v41, s44, v8
    v_pk_fma_f32 v[32:33], v[40:41], v[24:25], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v9
    v_and_b32_e32     v41, s44, v9
    v_pk_fma_f32 v[32:33], v[40:41], v[26:27], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v10
    v_and_b32_e32     v41, s44, v10
    v_pk_fma_f32 v[32:33], v[40:41], v[28:29], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v11
    v_and_b32_e32     v41, s44, v11
    v_pk_fma_f32 v[32:33], v[40:41], v[30:31], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v12
    v_and_b32_e32     v41, s44, v12
    v_pk_fma_f32 v[34:35], v[40:41], v[24:25], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v13
    v_and_b32_e32     v41, s44, v13
    v_pk_fma_f32 v[34:35], v[40:41], v[26:27], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v14
    v_and_b32_e32     v41, s44, v14
    v_pk_fma_f32 v[34:35], v[40:41], v[28:29], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v15
    v_and_b32_e32     v41, s44, v15
    v_pk_fma_f32 v[34:35], v[40:41], v[30:31], v[34:35]
    global_load_dwordx4 v[8:11], v49, s[22:23] offset:1024
    global_load_dwordx4 v[12:15], v49, s[24:25] offset:1024
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v24,     16, v4
    v_and_b32_e32     v25, s44, v4
    v_lshlrev_b32_e32 v26,     16, v5
    v_and_b32_e32     v27, s44, v5
    v_lshlrev_b32_e32 v28,     16, v6
    v_and_b32_e32     v29, s44, v6
    v_lshlrev_b32_e32 v30,     16, v7
    v_and_b32_e32     v31, s44, v7
    v_lshlrev_b32_e32 v40,     16, v8
    v_and_b32_e32     v41, s44, v8
    v_pk_fma_f32 v[32:33], v[40:41], v[24:25], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v9
    v_and_b32_e32     v41, s44, v9
    v_pk_fma_f32 v[32:33], v[40:41], v[26:27], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v10
    v_and_b32_e32     v41, s44, v10
    v_pk_fma_f32 v[32:33], v[40:41], v[28:29], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v11
    v_and_b32_e32     v41, s44, v11
    v_pk_fma_f32 v[32:33], v[40:41], v[30:31], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v12
    v_and_b32_e32     v41, s44, v12
    v_pk_fma_f32 v[34:35], v[40:41], v[24:25], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v13
    v_and_b32_e32     v41, s44, v13
    v_pk_fma_f32 v[34:35], v[40:41], v[26:27], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v14
    v_and_b32_e32     v41, s44, v14
    v_pk_fma_f32 v[34:35], v[40:41], v[28:29], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v15
    v_and_b32_e32     v41, s44, v15
    v_pk_fma_f32 v[34:35], v[40:41], v[30:31], v[34:35]
    v_add_f32_e32 v32, v32, v33
    v_add_f32_e32 v34, v34, v35
    s_nop 1
    v_mov_b32_dpp v40, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v34 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    v_add_f32_e32 v34, v34, v41
    s_nop 1
    v_mov_b32_dpp v40, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v34 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    v_add_f32_e32 v34, v34, v41
    s_nop 1
    v_mov_b32_dpp v40, v32 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v34 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    v_add_f32_e32 v34, v34, v41
    s_nop 1
    v_mov_b32_dpp v40, v32 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v34 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    v_add_f32_e32 v34, v34, v41
    s_nop 0
    v_readlane_b32 s30, v32, 0
    v_readlane_b32 s31, v32, 16
    v_readlane_b32 s32, v32, 32
    v_readlane_b32 s33, v32, 48
    v_mov_b32_e32 v40, s30
    v_add_f32_e32 v40, s31, v40
    v_mov_b32_e32 v41, s32
    v_add_f32_e32 v41, s33, v41
    v_add_f32_e32 v32, v40, v41
    v_readlane_b32 s30, v34, 0
    v_readlane_b32 s31, v34, 16
    v_readlane_b32 s32, v34, 32
    v_readlane_b32 s33, v34, 48
    v_mov_b32_e32 v40, s30
    v_add_f32_e32 v40, s31, v40
    v_mov_b32_e32 v41, s32
    v_add_f32_e32 v41, s33, v41
    v_add_f32_e32 v34, v40, v41
    s_branch .Llds_red
.Ldo_t3:
    global_load_dwordx4 v[0:3], v49, s[20:21] offset:0 slc
    global_load_dwordx4 v[8:11], v49, s[22:23] offset:0
    global_load_dwordx4 v[12:15], v49, s[24:25] offset:0
    global_load_dwordx4 v[16:19], v49, s[26:27] offset:0
    global_load_dwordx4 v[4:7], v49, s[20:21] offset:1024 slc
    s_waitcnt vmcnt(1)
    v_lshlrev_b32_e32 v24,     16, v0
    v_and_b32_e32     v25, s44, v0
    v_lshlrev_b32_e32 v26,     16, v1
    v_and_b32_e32     v27, s44, v1
    v_lshlrev_b32_e32 v28,     16, v2
    v_and_b32_e32     v29, s44, v2
    v_lshlrev_b32_e32 v30,     16, v3
    v_and_b32_e32     v31, s44, v3
    v_lshlrev_b32_e32 v40,     16, v8
    v_and_b32_e32     v41, s44, v8
    v_pk_fma_f32 v[32:33], v[40:41], v[24:25], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v9
    v_and_b32_e32     v41, s44, v9
    v_pk_fma_f32 v[32:33], v[40:41], v[26:27], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v10
    v_and_b32_e32     v41, s44, v10
    v_pk_fma_f32 v[32:33], v[40:41], v[28:29], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v11
    v_and_b32_e32     v41, s44, v11
    v_pk_fma_f32 v[32:33], v[40:41], v[30:31], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v12
    v_and_b32_e32     v41, s44, v12
    v_pk_fma_f32 v[34:35], v[40:41], v[24:25], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v13
    v_and_b32_e32     v41, s44, v13
    v_pk_fma_f32 v[34:35], v[40:41], v[26:27], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v14
    v_and_b32_e32     v41, s44, v14
    v_pk_fma_f32 v[34:35], v[40:41], v[28:29], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v15
    v_and_b32_e32     v41, s44, v15
    v_pk_fma_f32 v[34:35], v[40:41], v[30:31], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v16
    v_and_b32_e32     v41, s44, v16
    v_pk_fma_f32 v[36:37], v[40:41], v[24:25], v[36:37]
    v_lshlrev_b32_e32 v40,     16, v17
    v_and_b32_e32     v41, s44, v17
    v_pk_fma_f32 v[36:37], v[40:41], v[26:27], v[36:37]
    v_lshlrev_b32_e32 v40,     16, v18
    v_and_b32_e32     v41, s44, v18
    v_pk_fma_f32 v[36:37], v[40:41], v[28:29], v[36:37]
    v_lshlrev_b32_e32 v40,     16, v19
    v_and_b32_e32     v41, s44, v19
    v_pk_fma_f32 v[36:37], v[40:41], v[30:31], v[36:37]
    global_load_dwordx4 v[8:11], v49, s[22:23] offset:1024
    global_load_dwordx4 v[12:15], v49, s[24:25] offset:1024
    global_load_dwordx4 v[16:19], v49, s[26:27] offset:1024
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v24,     16, v4
    v_and_b32_e32     v25, s44, v4
    v_lshlrev_b32_e32 v26,     16, v5
    v_and_b32_e32     v27, s44, v5
    v_lshlrev_b32_e32 v28,     16, v6
    v_and_b32_e32     v29, s44, v6
    v_lshlrev_b32_e32 v30,     16, v7
    v_and_b32_e32     v31, s44, v7
    v_lshlrev_b32_e32 v40,     16, v8
    v_and_b32_e32     v41, s44, v8
    v_pk_fma_f32 v[32:33], v[40:41], v[24:25], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v9
    v_and_b32_e32     v41, s44, v9
    v_pk_fma_f32 v[32:33], v[40:41], v[26:27], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v10
    v_and_b32_e32     v41, s44, v10
    v_pk_fma_f32 v[32:33], v[40:41], v[28:29], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v11
    v_and_b32_e32     v41, s44, v11
    v_pk_fma_f32 v[32:33], v[40:41], v[30:31], v[32:33]
    v_lshlrev_b32_e32 v40,     16, v12
    v_and_b32_e32     v41, s44, v12
    v_pk_fma_f32 v[34:35], v[40:41], v[24:25], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v13
    v_and_b32_e32     v41, s44, v13
    v_pk_fma_f32 v[34:35], v[40:41], v[26:27], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v14
    v_and_b32_e32     v41, s44, v14
    v_pk_fma_f32 v[34:35], v[40:41], v[28:29], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v15
    v_and_b32_e32     v41, s44, v15
    v_pk_fma_f32 v[34:35], v[40:41], v[30:31], v[34:35]
    v_lshlrev_b32_e32 v40,     16, v16
    v_and_b32_e32     v41, s44, v16
    v_pk_fma_f32 v[36:37], v[40:41], v[24:25], v[36:37]
    v_lshlrev_b32_e32 v40,     16, v17
    v_and_b32_e32     v41, s44, v17
    v_pk_fma_f32 v[36:37], v[40:41], v[26:27], v[36:37]
    v_lshlrev_b32_e32 v40,     16, v18
    v_and_b32_e32     v41, s44, v18
    v_pk_fma_f32 v[36:37], v[40:41], v[28:29], v[36:37]
    v_lshlrev_b32_e32 v40,     16, v19
    v_and_b32_e32     v41, s44, v19
    v_pk_fma_f32 v[36:37], v[40:41], v[30:31], v[36:37]
    v_add_f32_e32 v32, v32, v33
    v_add_f32_e32 v34, v34, v35
    v_add_f32_e32 v36, v36, v37
    s_nop 1
    v_mov_b32_dpp v40, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v34 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v36 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    v_add_f32_e32 v34, v34, v41
    v_add_f32_e32 v36, v36, v42
    s_nop 1
    v_mov_b32_dpp v40, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v34 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v36 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    v_add_f32_e32 v34, v34, v41
    v_add_f32_e32 v36, v36, v42
    s_nop 1
    v_mov_b32_dpp v40, v32 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v34 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v36 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    v_add_f32_e32 v34, v34, v41
    v_add_f32_e32 v36, v36, v42
    s_nop 1
    v_mov_b32_dpp v40, v32 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v41, v34 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v42, v36 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v40
    v_add_f32_e32 v34, v34, v41
    v_add_f32_e32 v36, v36, v42
    s_nop 0
    v_readlane_b32 s30, v32, 0
    v_readlane_b32 s31, v32, 16
    v_readlane_b32 s32, v32, 32
    v_readlane_b32 s33, v32, 48
    v_mov_b32_e32 v40, s30
    v_add_f32_e32 v40, s31, v40
    v_mov_b32_e32 v41, s32
    v_add_f32_e32 v41, s33, v41
    v_add_f32_e32 v32, v40, v41
    v_readlane_b32 s30, v34, 0
    v_readlane_b32 s31, v34, 16
    v_readlane_b32 s32, v34, 32
    v_readlane_b32 s33, v34, 48
    v_mov_b32_e32 v40, s30
    v_add_f32_e32 v40, s31, v40
    v_mov_b32_e32 v41, s32
    v_add_f32_e32 v41, s33, v41
    v_add_f32_e32 v34, v40, v41
    v_readlane_b32 s30, v36, 0
    v_readlane_b32 s31, v36, 16
    v_readlane_b32 s32, v36, 32
    v_readlane_b32 s33, v36, 48
    v_mov_b32_e32 v40, s30
    v_add_f32_e32 v40, s31, v40
    v_mov_b32_e32 v41, s32
    v_add_f32_e32 v41, s33, v41
    v_add_f32_e32 v36, v40, v41
    s_branch .Llds_red
.Llds_red:
    v_cmp_eq_u32_e32 vcc, 0, v48
    s_and_saveexec_b64 s[58:59], vcc
    v_lshlrev_b32_e32 v40, 2, v47
    ds_write_b32 v40, v32 offset:0
    ds_write_b32 v40, v34 offset:32
    ds_write_b32 v40, v36 offset:64
    ds_write_b32 v40, v38 offset:96
    s_mov_b64 exec, s[58:59]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s17, 0
    s_cbranch_scc0 .Lexit
    v_cmp_gt_u32_e32 vcc, s14, v46
    s_and_saveexec_b64 s[58:59], vcc
    v_lshlrev_b32_e32 v40, 5, v46
    ds_read_b32 v0, v40 offset:0
    ds_read_b32 v1, v40 offset:4
    ds_read_b32 v2, v40 offset:8
    ds_read_b32 v3, v40 offset:12
    ds_read_b32 v4, v40 offset:16
    ds_read_b32 v5, v40 offset:20
    ds_read_b32 v6, v40 offset:24
    ds_read_b32 v7, v40 offset:28
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v0, v0, v1
    v_add_f32_e32 v2, v2, v3
    v_add_f32_e32 v4, v4, v5
    v_add_f32_e32 v6, v6, v7
    v_add_f32_e32 v0, v0, v2
    v_add_f32_e32 v4, v4, v6
    v_add_f32_e32 v0, v0, v4
    v_mul_f32_e32 v0, s45, v0
    v_and_b32_e32     v9, s46, v0
    v_mul_f32_e32     v9, s47, v9
    v_exp_f32_e32     v9, v9
    v_add_f32_e32     v10, 1.0, v9
    v_rcp_f32_e32     v10, v10
    v_mul_f32_e32     v11, v9, v10
    v_cmp_le_f32_e32  vcc, 0, v0
    v_cndmask_b32_e32 v8, v11, v10, vcc
    s_cmp_lt_u32 s16, 256
    s_cbranch_scc0 .Lstore_inj
    v_mul_f32_e32 v0, v0, v8
    v_bfe_u32         v9, v0, 16, 1
    v_add_u32_e32     v9, s48, v9
    v_add_u32_e32     v9, v0, v9
    v_lshrrev_b32_e32 v9, 16, v9
    v_lshrrev_b32_e32 v10, 16, v0
    v_or_b32_e32      v10, 64, v10
    v_and_b32_e32     v0, s46, v0
    v_cmp_lt_u32_e32  vcc, s49, v0
    v_cndmask_b32_e32 v0, v9, v10, vcc
    s_lshl_b32 s34, s16, 1
    v_lshlrev_b32_e32 v9, 9, v46
    v_add_u32_e32 v9, s34, v9
    global_store_short v9, v0, s[10:11]
    s_branch .Lstore_done
.Lstore_inj:
    v_mul_f32_e32 v0, 2.0, v8
    s_sub_u32 s34, s16, 256
    s_lshl_b32 s34, s34, 2
    v_lshlrev_b32_e32 v9, 4, v46
    v_add_u32_e32 v9, s34, v9
    global_store_dword v9, v0, s[12:13]
.Lstore_done:
    s_mov_b64 exec, s[58:59]
.Lexit:
    s_endpgm
.Lfunc_end_q4nc_c3_hc_mix_down_inj_kp:
    .size q4nc_c3_hc_mix_down_inj_kp, .Lfunc_end_q4nc_c3_hc_mix_down_inj_kp-q4nc_c3_hc_mix_down_inj_kp

.rodata
.p2align 6
.amdhsa_kernel q4nc_c3_hc_mix_down_inj_kp
    .amdhsa_group_segment_fixed_size 128
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 40
    .amdhsa_user_sgpr_count 15
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_kernarg_preload_length 9
    .amdhsa_user_sgpr_kernarg_preload_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 0
    .amdhsa_system_sgpr_workgroup_id_z 0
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
        .size: 4
        .value_kind: by_value
      - .offset: 36
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 128
    .kernarg_segment_align: 8
    .kernarg_segment_size: 40
    .max_flat_workgroup_size: 512
    .name: q4nc_c3_hc_mix_down_inj_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 64
    .symbol: q4nc_c3_hc_mix_down_inj_kp.kd
    .vgpr_count: 52
    .agpr_count: 0
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
