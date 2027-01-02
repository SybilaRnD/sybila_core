.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl q4nc_c3_hc_mix_up_reduce_kp
.p2align 8
.type q4nc_c3_hc_mix_up_reduce_kp,@function
q4nc_c3_hc_mix_up_reduce_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx2 s[12:13], s[4:5], 0x18
    s_load_dword   s14,      s[4:5], 0x20
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_lshl_b32 s46, s15, 2
    v_mov_b32_e32     v52, v0
    v_lshrrev_b32_e32 v53, 5, v52
    v_and_b32_e32     v54, 31, v52
    v_lshlrev_b32_e32 v48, 4, v54
    v_lshl_add_u32    v49, v53, 9, v48
    s_mov_b32 s40, 0xFFFF0000
    s_mov_b32 s41, 0x7FFFFFFF
    s_mov_b32 s42, 0xBFB8AA3B
    s_mov_b32 s43, 0x3E800000
    s_mov_b32 s44, 0x00007FFF
    s_mov_b32 s45, 0x7F800000
    s_lshl_b32 s47, s15, 10
    s_add_u32  s16, s10, s47
    s_addc_u32 s17, s11, 0
    s_mov_b32  s47, 0x100000
    s_add_u32  s18, s16, s47
    s_addc_u32 s19, s17, 0
    s_add_u32  s20, s18, s47
    s_addc_u32 s21, s19, 0
    s_add_u32  s22, s20, s47
    s_addc_u32 s23, s21, 0
    s_mov_b64  s[24:25], s[6:7]
    s_add_u32  s26, s24, 512
    s_addc_u32 s27, s25, 0
    s_add_u32  s28, s26, 512
    s_addc_u32 s29, s27, 0
    s_add_u32  s30, s28, 512
    s_addc_u32 s31, s29, 0
    s_add_u32  s32, s8, s46
    s_addc_u32 s33, s9, 0
    s_add_u32  s34, s32, 16384
    s_addc_u32 s35, s33, 0
    s_add_u32  s36, s34, 16384
    s_addc_u32 s37, s35, 0
    s_add_u32  s38, s36, 16384
    s_addc_u32 s39, s37, 0
    v_mov_b32_e32 v42, 0
    v_mov_b32_e32 v43, 0
    v_mov_b32_e32 v44, 0
    v_mov_b32_e32 v45, 0
    s_cmp_eq_u32 s14, 1
    s_cbranch_scc1 .Lup_t1
    s_cmp_eq_u32 s14, 2
    s_cbranch_scc1 .Lup_t2
    s_cmp_eq_u32 s14, 3
    s_cbranch_scc1 .Lup_t3
.Lup_t4:
    global_load_dwordx4 v[16:19], v48, s[24:25] offset:0
    global_load_dwordx4 v[20:23], v48, s[26:27] offset:0
    global_load_dwordx4 v[24:27], v48, s[28:29] offset:0
    global_load_dwordx4 v[28:31], v48, s[30:31] offset:0
    global_load_dwordx4 v[0:3], v49, s[16:17] offset:0 slc
    global_load_dwordx4 v[4:7], v49, s[18:19] offset:0 slc
    global_load_dwordx4 v[8:11], v49, s[20:21] offset:0 slc
    global_load_dwordx4 v[12:15], v49, s[22:23] offset:0 slc
    s_load_dword s48, s[32:33], 0x0000
    s_load_dword s49, s[32:33], 0x1000
    s_load_dword s50, s[32:33], 0x2000
    s_load_dword s51, s[32:33], 0x3000
    s_load_dword s52, s[34:35], 0x0000
    s_load_dword s53, s[34:35], 0x1000
    s_load_dword s54, s[34:35], 0x2000
    s_load_dword s55, s[34:35], 0x3000
    s_load_dword s56, s[36:37], 0x0000
    s_load_dword s57, s[36:37], 0x1000
    s_load_dword s58, s[36:37], 0x2000
    s_load_dword s59, s[36:37], 0x3000
    s_load_dword s60, s[38:39], 0x0000
    s_load_dword s61, s[38:39], 0x1000
    s_load_dword s62, s[38:39], 0x2000
    s_load_dword s63, s[38:39], 0x3000
    s_waitcnt vmcnt(3) lgkmcnt(0)
    v_lshlrev_b32_e32 v32,     16, v0
    v_and_b32_e32     v33, s40, v0
    v_lshlrev_b32_e32 v34,     16, v1
    v_and_b32_e32     v35, s40, v1
    v_lshlrev_b32_e32 v36,     16, v2
    v_and_b32_e32     v37, s40, v2
    v_lshlrev_b32_e32 v38,     16, v3
    v_and_b32_e32     v39, s40, v3
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v20
    v_and_b32_e32     v47, s40, v20
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v21
    v_and_b32_e32     v47, s40, v21
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v22
    v_and_b32_e32     v47, s40, v22
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v23
    v_and_b32_e32     v47, s40, v23
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v49, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v24
    v_and_b32_e32     v47, s40, v24
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v25
    v_and_b32_e32     v47, s40, v25
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v26
    v_and_b32_e32     v47, s40, v26
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v27
    v_and_b32_e32     v47, s40, v27
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v50, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v28
    v_and_b32_e32     v47, s40, v28
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v29
    v_and_b32_e32     v47, s40, v29
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v30
    v_and_b32_e32     v47, s40, v30
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v31
    v_and_b32_e32     v47, s40, v31
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v51, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s48, 16
    s_and_b32  s65, s48, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    v_readlane_b32 s64, v49, 0
    v_readlane_b32 s65, v49, 16
    v_readlane_b32 s66, v49, 32
    v_readlane_b32 s67, v49, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s52, 16
    s_and_b32  s65, s52, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v43, v32, v33, v43
    v_readlane_b32 s64, v50, 0
    v_readlane_b32 s65, v50, 16
    v_readlane_b32 s66, v50, 32
    v_readlane_b32 s67, v50, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s56, 16
    s_and_b32  s65, s56, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v44, v32, v33, v44
    v_readlane_b32 s64, v51, 0
    v_readlane_b32 s65, v51, 16
    v_readlane_b32 s66, v51, 32
    v_readlane_b32 s67, v51, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s60, 16
    s_and_b32  s65, s60, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v45, v32, v33, v45
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v32,     16, v4
    v_and_b32_e32     v33, s40, v4
    v_lshlrev_b32_e32 v34,     16, v5
    v_and_b32_e32     v35, s40, v5
    v_lshlrev_b32_e32 v36,     16, v6
    v_and_b32_e32     v37, s40, v6
    v_lshlrev_b32_e32 v38,     16, v7
    v_and_b32_e32     v39, s40, v7
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v20
    v_and_b32_e32     v47, s40, v20
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v21
    v_and_b32_e32     v47, s40, v21
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v22
    v_and_b32_e32     v47, s40, v22
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v23
    v_and_b32_e32     v47, s40, v23
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v49, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v24
    v_and_b32_e32     v47, s40, v24
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v25
    v_and_b32_e32     v47, s40, v25
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v26
    v_and_b32_e32     v47, s40, v26
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v27
    v_and_b32_e32     v47, s40, v27
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v50, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v28
    v_and_b32_e32     v47, s40, v28
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v29
    v_and_b32_e32     v47, s40, v29
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v30
    v_and_b32_e32     v47, s40, v30
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v31
    v_and_b32_e32     v47, s40, v31
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v51, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s49, 16
    s_and_b32  s65, s49, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    v_readlane_b32 s64, v49, 0
    v_readlane_b32 s65, v49, 16
    v_readlane_b32 s66, v49, 32
    v_readlane_b32 s67, v49, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s53, 16
    s_and_b32  s65, s53, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v43, v32, v33, v43
    v_readlane_b32 s64, v50, 0
    v_readlane_b32 s65, v50, 16
    v_readlane_b32 s66, v50, 32
    v_readlane_b32 s67, v50, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s57, 16
    s_and_b32  s65, s57, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v44, v32, v33, v44
    v_readlane_b32 s64, v51, 0
    v_readlane_b32 s65, v51, 16
    v_readlane_b32 s66, v51, 32
    v_readlane_b32 s67, v51, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s61, 16
    s_and_b32  s65, s61, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v45, v32, v33, v45
    s_waitcnt vmcnt(1)
    v_lshlrev_b32_e32 v32,     16, v8
    v_and_b32_e32     v33, s40, v8
    v_lshlrev_b32_e32 v34,     16, v9
    v_and_b32_e32     v35, s40, v9
    v_lshlrev_b32_e32 v36,     16, v10
    v_and_b32_e32     v37, s40, v10
    v_lshlrev_b32_e32 v38,     16, v11
    v_and_b32_e32     v39, s40, v11
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v20
    v_and_b32_e32     v47, s40, v20
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v21
    v_and_b32_e32     v47, s40, v21
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v22
    v_and_b32_e32     v47, s40, v22
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v23
    v_and_b32_e32     v47, s40, v23
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v49, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v24
    v_and_b32_e32     v47, s40, v24
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v25
    v_and_b32_e32     v47, s40, v25
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v26
    v_and_b32_e32     v47, s40, v26
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v27
    v_and_b32_e32     v47, s40, v27
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v50, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v28
    v_and_b32_e32     v47, s40, v28
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v29
    v_and_b32_e32     v47, s40, v29
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v30
    v_and_b32_e32     v47, s40, v30
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v31
    v_and_b32_e32     v47, s40, v31
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v51, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s50, 16
    s_and_b32  s65, s50, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    v_readlane_b32 s64, v49, 0
    v_readlane_b32 s65, v49, 16
    v_readlane_b32 s66, v49, 32
    v_readlane_b32 s67, v49, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s54, 16
    s_and_b32  s65, s54, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v43, v32, v33, v43
    v_readlane_b32 s64, v50, 0
    v_readlane_b32 s65, v50, 16
    v_readlane_b32 s66, v50, 32
    v_readlane_b32 s67, v50, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s58, 16
    s_and_b32  s65, s58, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v44, v32, v33, v44
    v_readlane_b32 s64, v51, 0
    v_readlane_b32 s65, v51, 16
    v_readlane_b32 s66, v51, 32
    v_readlane_b32 s67, v51, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s62, 16
    s_and_b32  s65, s62, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v45, v32, v33, v45
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v32,     16, v12
    v_and_b32_e32     v33, s40, v12
    v_lshlrev_b32_e32 v34,     16, v13
    v_and_b32_e32     v35, s40, v13
    v_lshlrev_b32_e32 v36,     16, v14
    v_and_b32_e32     v37, s40, v14
    v_lshlrev_b32_e32 v38,     16, v15
    v_and_b32_e32     v39, s40, v15
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v20
    v_and_b32_e32     v47, s40, v20
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v21
    v_and_b32_e32     v47, s40, v21
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v22
    v_and_b32_e32     v47, s40, v22
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v23
    v_and_b32_e32     v47, s40, v23
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v49, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v24
    v_and_b32_e32     v47, s40, v24
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v25
    v_and_b32_e32     v47, s40, v25
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v26
    v_and_b32_e32     v47, s40, v26
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v27
    v_and_b32_e32     v47, s40, v27
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v50, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v28
    v_and_b32_e32     v47, s40, v28
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v29
    v_and_b32_e32     v47, s40, v29
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v30
    v_and_b32_e32     v47, s40, v30
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v31
    v_and_b32_e32     v47, s40, v31
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v51, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v35, v51 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    v_add_f32_e32 v51, v51, v35
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s51, 16
    s_and_b32  s65, s51, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    v_readlane_b32 s64, v49, 0
    v_readlane_b32 s65, v49, 16
    v_readlane_b32 s66, v49, 32
    v_readlane_b32 s67, v49, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s55, 16
    s_and_b32  s65, s55, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v43, v32, v33, v43
    v_readlane_b32 s64, v50, 0
    v_readlane_b32 s65, v50, 16
    v_readlane_b32 s66, v50, 32
    v_readlane_b32 s67, v50, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s59, 16
    s_and_b32  s65, s59, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v44, v32, v33, v44
    v_readlane_b32 s64, v51, 0
    v_readlane_b32 s65, v51, 16
    v_readlane_b32 s66, v51, 32
    v_readlane_b32 s67, v51, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s63, 16
    s_and_b32  s65, s63, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v45, v32, v33, v45
    v_mul_f32_e32 v42, s43, v42
    v_bfe_u32         v32, v42, 16, 1
    v_add_u32_e32     v32, s44, v32
    v_add_u32_e32     v32, v42, v32
    v_lshrrev_b32_e32 v32, 16, v32
    v_lshrrev_b32_e32 v33, 16, v42
    v_or_b32_e32      v33, 64, v33
    v_and_b32_e32     v42, s41, v42
    v_cmp_lt_u32_e32  vcc, s45, v42
    v_cndmask_b32_e32 v42, v32, v33, vcc
    v_mul_f32_e32 v43, s43, v43
    v_bfe_u32         v32, v43, 16, 1
    v_add_u32_e32     v32, s44, v32
    v_add_u32_e32     v32, v43, v32
    v_lshrrev_b32_e32 v32, 16, v32
    v_lshrrev_b32_e32 v33, 16, v43
    v_or_b32_e32      v33, 64, v33
    v_and_b32_e32     v43, s41, v43
    v_cmp_lt_u32_e32  vcc, s45, v43
    v_cndmask_b32_e32 v43, v32, v33, vcc
    v_mul_f32_e32 v44, s43, v44
    v_bfe_u32         v32, v44, 16, 1
    v_add_u32_e32     v32, s44, v32
    v_add_u32_e32     v32, v44, v32
    v_lshrrev_b32_e32 v32, 16, v32
    v_lshrrev_b32_e32 v33, 16, v44
    v_or_b32_e32      v33, 64, v33
    v_and_b32_e32     v44, s41, v44
    v_cmp_lt_u32_e32  vcc, s45, v44
    v_cndmask_b32_e32 v44, v32, v33, vcc
    v_mul_f32_e32 v45, s43, v45
    v_bfe_u32         v32, v45, 16, 1
    v_add_u32_e32     v32, s44, v32
    v_add_u32_e32     v32, v45, v32
    v_lshrrev_b32_e32 v32, 16, v32
    v_lshrrev_b32_e32 v33, 16, v45
    v_or_b32_e32      v33, 64, v33
    v_and_b32_e32     v45, s41, v45
    v_cmp_lt_u32_e32  vcc, s45, v45
    v_cndmask_b32_e32 v45, v32, v33, vcc
    s_nop 0
    v_readlane_b32 s64, v42, 0
    v_readlane_b32 s65, v42, 32
    s_lshl_b32 s65, s65, 16
    s_or_b32   s64, s64, s65
    v_mov_b32_e32 v48, s64
    v_readlane_b32 s64, v43, 0
    v_readlane_b32 s65, v43, 32
    s_lshl_b32 s65, s65, 16
    s_or_b32   s64, s64, s65
    v_mov_b32_e32 v49, s64
    v_readlane_b32 s64, v44, 0
    v_readlane_b32 s65, v44, 32
    s_lshl_b32 s65, s65, 16
    s_or_b32   s64, s64, s65
    v_mov_b32_e32 v50, s64
    v_readlane_b32 s64, v45, 0
    v_readlane_b32 s65, v45, 32
    s_lshl_b32 s65, s65, 16
    s_or_b32   s64, s64, s65
    v_mov_b32_e32 v51, s64
    s_add_u32  s66, s12, s46
    s_addc_u32 s67, s13, 0
    v_cmp_eq_u32_e32 vcc, 0, v52
    s_and_saveexec_b64 s[68:69], vcc
    v_mov_b32_e32 v32, 0
    global_store_dword v32, v48, s[66:67]
    s_add_u32  s66, s66, 4096
    s_addc_u32 s67, s67, 0
    global_store_dword v32, v49, s[66:67]
    s_add_u32  s66, s66, 4096
    s_addc_u32 s67, s67, 0
    global_store_dword v32, v50, s[66:67]
    s_add_u32  s66, s66, 4096
    s_addc_u32 s67, s67, 0
    global_store_dword v32, v51, s[66:67]
    s_mov_b64 exec, s[68:69]
    s_branch .Lexit
.Lup_t1:
    global_load_dwordx4 v[16:19], v48, s[24:25] offset:0
    global_load_dwordx4 v[0:3], v49, s[16:17] offset:0 slc
    global_load_dwordx4 v[4:7], v49, s[18:19] offset:0 slc
    global_load_dwordx4 v[8:11], v49, s[20:21] offset:0 slc
    global_load_dwordx4 v[12:15], v49, s[22:23] offset:0 slc
    s_load_dword s48, s[32:33], 0x0000
    s_load_dword s49, s[32:33], 0x1000
    s_load_dword s50, s[32:33], 0x2000
    s_load_dword s51, s[32:33], 0x3000
    s_waitcnt vmcnt(3) lgkmcnt(0)
    v_lshlrev_b32_e32 v32,     16, v0
    v_and_b32_e32     v33, s40, v0
    v_lshlrev_b32_e32 v34,     16, v1
    v_and_b32_e32     v35, s40, v1
    v_lshlrev_b32_e32 v36,     16, v2
    v_and_b32_e32     v37, s40, v2
    v_lshlrev_b32_e32 v38,     16, v3
    v_and_b32_e32     v39, s40, v3
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s48, 16
    s_and_b32  s65, s48, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v32,     16, v4
    v_and_b32_e32     v33, s40, v4
    v_lshlrev_b32_e32 v34,     16, v5
    v_and_b32_e32     v35, s40, v5
    v_lshlrev_b32_e32 v36,     16, v6
    v_and_b32_e32     v37, s40, v6
    v_lshlrev_b32_e32 v38,     16, v7
    v_and_b32_e32     v39, s40, v7
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s49, 16
    s_and_b32  s65, s49, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    s_waitcnt vmcnt(1)
    v_lshlrev_b32_e32 v32,     16, v8
    v_and_b32_e32     v33, s40, v8
    v_lshlrev_b32_e32 v34,     16, v9
    v_and_b32_e32     v35, s40, v9
    v_lshlrev_b32_e32 v36,     16, v10
    v_and_b32_e32     v37, s40, v10
    v_lshlrev_b32_e32 v38,     16, v11
    v_and_b32_e32     v39, s40, v11
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s50, 16
    s_and_b32  s65, s50, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v32,     16, v12
    v_and_b32_e32     v33, s40, v12
    v_lshlrev_b32_e32 v34,     16, v13
    v_and_b32_e32     v35, s40, v13
    v_lshlrev_b32_e32 v36,     16, v14
    v_and_b32_e32     v37, s40, v14
    v_lshlrev_b32_e32 v38,     16, v15
    v_and_b32_e32     v39, s40, v15
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s51, 16
    s_and_b32  s65, s51, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    v_mul_f32_e32 v42, s43, v42
    v_bfe_u32         v32, v42, 16, 1
    v_add_u32_e32     v32, s44, v32
    v_add_u32_e32     v32, v42, v32
    v_lshrrev_b32_e32 v32, 16, v32
    v_lshrrev_b32_e32 v33, 16, v42
    v_or_b32_e32      v33, 64, v33
    v_and_b32_e32     v42, s41, v42
    v_cmp_lt_u32_e32  vcc, s45, v42
    v_cndmask_b32_e32 v42, v32, v33, vcc
    s_nop 0
    v_readlane_b32 s64, v42, 0
    v_readlane_b32 s65, v42, 32
    s_lshl_b32 s65, s65, 16
    s_or_b32   s64, s64, s65
    v_mov_b32_e32 v48, s64
    s_add_u32  s66, s12, s46
    s_addc_u32 s67, s13, 0
    v_cmp_eq_u32_e32 vcc, 0, v52
    s_and_saveexec_b64 s[68:69], vcc
    v_mov_b32_e32 v32, 0
    global_store_dword v32, v48, s[66:67]
    s_mov_b64 exec, s[68:69]
    s_branch .Lexit
.Lup_t2:
    global_load_dwordx4 v[16:19], v48, s[24:25] offset:0
    global_load_dwordx4 v[20:23], v48, s[26:27] offset:0
    global_load_dwordx4 v[0:3], v49, s[16:17] offset:0 slc
    global_load_dwordx4 v[4:7], v49, s[18:19] offset:0 slc
    global_load_dwordx4 v[8:11], v49, s[20:21] offset:0 slc
    global_load_dwordx4 v[12:15], v49, s[22:23] offset:0 slc
    s_load_dword s48, s[32:33], 0x0000
    s_load_dword s49, s[32:33], 0x1000
    s_load_dword s50, s[32:33], 0x2000
    s_load_dword s51, s[32:33], 0x3000
    s_load_dword s52, s[34:35], 0x0000
    s_load_dword s53, s[34:35], 0x1000
    s_load_dword s54, s[34:35], 0x2000
    s_load_dword s55, s[34:35], 0x3000
    s_waitcnt vmcnt(3) lgkmcnt(0)
    v_lshlrev_b32_e32 v32,     16, v0
    v_and_b32_e32     v33, s40, v0
    v_lshlrev_b32_e32 v34,     16, v1
    v_and_b32_e32     v35, s40, v1
    v_lshlrev_b32_e32 v36,     16, v2
    v_and_b32_e32     v37, s40, v2
    v_lshlrev_b32_e32 v38,     16, v3
    v_and_b32_e32     v39, s40, v3
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v20
    v_and_b32_e32     v47, s40, v20
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v21
    v_and_b32_e32     v47, s40, v21
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v22
    v_and_b32_e32     v47, s40, v22
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v23
    v_and_b32_e32     v47, s40, v23
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v49, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s48, 16
    s_and_b32  s65, s48, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    v_readlane_b32 s64, v49, 0
    v_readlane_b32 s65, v49, 16
    v_readlane_b32 s66, v49, 32
    v_readlane_b32 s67, v49, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s52, 16
    s_and_b32  s65, s52, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v43, v32, v33, v43
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v32,     16, v4
    v_and_b32_e32     v33, s40, v4
    v_lshlrev_b32_e32 v34,     16, v5
    v_and_b32_e32     v35, s40, v5
    v_lshlrev_b32_e32 v36,     16, v6
    v_and_b32_e32     v37, s40, v6
    v_lshlrev_b32_e32 v38,     16, v7
    v_and_b32_e32     v39, s40, v7
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v20
    v_and_b32_e32     v47, s40, v20
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v21
    v_and_b32_e32     v47, s40, v21
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v22
    v_and_b32_e32     v47, s40, v22
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v23
    v_and_b32_e32     v47, s40, v23
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v49, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s49, 16
    s_and_b32  s65, s49, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    v_readlane_b32 s64, v49, 0
    v_readlane_b32 s65, v49, 16
    v_readlane_b32 s66, v49, 32
    v_readlane_b32 s67, v49, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s53, 16
    s_and_b32  s65, s53, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v43, v32, v33, v43
    s_waitcnt vmcnt(1)
    v_lshlrev_b32_e32 v32,     16, v8
    v_and_b32_e32     v33, s40, v8
    v_lshlrev_b32_e32 v34,     16, v9
    v_and_b32_e32     v35, s40, v9
    v_lshlrev_b32_e32 v36,     16, v10
    v_and_b32_e32     v37, s40, v10
    v_lshlrev_b32_e32 v38,     16, v11
    v_and_b32_e32     v39, s40, v11
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v20
    v_and_b32_e32     v47, s40, v20
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v21
    v_and_b32_e32     v47, s40, v21
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v22
    v_and_b32_e32     v47, s40, v22
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v23
    v_and_b32_e32     v47, s40, v23
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v49, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s50, 16
    s_and_b32  s65, s50, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    v_readlane_b32 s64, v49, 0
    v_readlane_b32 s65, v49, 16
    v_readlane_b32 s66, v49, 32
    v_readlane_b32 s67, v49, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s54, 16
    s_and_b32  s65, s54, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v43, v32, v33, v43
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v32,     16, v12
    v_and_b32_e32     v33, s40, v12
    v_lshlrev_b32_e32 v34,     16, v13
    v_and_b32_e32     v35, s40, v13
    v_lshlrev_b32_e32 v36,     16, v14
    v_and_b32_e32     v37, s40, v14
    v_lshlrev_b32_e32 v38,     16, v15
    v_and_b32_e32     v39, s40, v15
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v20
    v_and_b32_e32     v47, s40, v20
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v21
    v_and_b32_e32     v47, s40, v21
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v22
    v_and_b32_e32     v47, s40, v22
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v23
    v_and_b32_e32     v47, s40, v23
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v49, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s51, 16
    s_and_b32  s65, s51, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    v_readlane_b32 s64, v49, 0
    v_readlane_b32 s65, v49, 16
    v_readlane_b32 s66, v49, 32
    v_readlane_b32 s67, v49, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s55, 16
    s_and_b32  s65, s55, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v43, v32, v33, v43
    v_mul_f32_e32 v42, s43, v42
    v_bfe_u32         v32, v42, 16, 1
    v_add_u32_e32     v32, s44, v32
    v_add_u32_e32     v32, v42, v32
    v_lshrrev_b32_e32 v32, 16, v32
    v_lshrrev_b32_e32 v33, 16, v42
    v_or_b32_e32      v33, 64, v33
    v_and_b32_e32     v42, s41, v42
    v_cmp_lt_u32_e32  vcc, s45, v42
    v_cndmask_b32_e32 v42, v32, v33, vcc
    v_mul_f32_e32 v43, s43, v43
    v_bfe_u32         v32, v43, 16, 1
    v_add_u32_e32     v32, s44, v32
    v_add_u32_e32     v32, v43, v32
    v_lshrrev_b32_e32 v32, 16, v32
    v_lshrrev_b32_e32 v33, 16, v43
    v_or_b32_e32      v33, 64, v33
    v_and_b32_e32     v43, s41, v43
    v_cmp_lt_u32_e32  vcc, s45, v43
    v_cndmask_b32_e32 v43, v32, v33, vcc
    s_nop 0
    v_readlane_b32 s64, v42, 0
    v_readlane_b32 s65, v42, 32
    s_lshl_b32 s65, s65, 16
    s_or_b32   s64, s64, s65
    v_mov_b32_e32 v48, s64
    v_readlane_b32 s64, v43, 0
    v_readlane_b32 s65, v43, 32
    s_lshl_b32 s65, s65, 16
    s_or_b32   s64, s64, s65
    v_mov_b32_e32 v49, s64
    s_add_u32  s66, s12, s46
    s_addc_u32 s67, s13, 0
    v_cmp_eq_u32_e32 vcc, 0, v52
    s_and_saveexec_b64 s[68:69], vcc
    v_mov_b32_e32 v32, 0
    global_store_dword v32, v48, s[66:67]
    s_add_u32  s66, s66, 4096
    s_addc_u32 s67, s67, 0
    global_store_dword v32, v49, s[66:67]
    s_mov_b64 exec, s[68:69]
    s_branch .Lexit
.Lup_t3:
    global_load_dwordx4 v[16:19], v48, s[24:25] offset:0
    global_load_dwordx4 v[20:23], v48, s[26:27] offset:0
    global_load_dwordx4 v[24:27], v48, s[28:29] offset:0
    global_load_dwordx4 v[0:3], v49, s[16:17] offset:0 slc
    global_load_dwordx4 v[4:7], v49, s[18:19] offset:0 slc
    global_load_dwordx4 v[8:11], v49, s[20:21] offset:0 slc
    global_load_dwordx4 v[12:15], v49, s[22:23] offset:0 slc
    s_load_dword s48, s[32:33], 0x0000
    s_load_dword s49, s[32:33], 0x1000
    s_load_dword s50, s[32:33], 0x2000
    s_load_dword s51, s[32:33], 0x3000
    s_load_dword s52, s[34:35], 0x0000
    s_load_dword s53, s[34:35], 0x1000
    s_load_dword s54, s[34:35], 0x2000
    s_load_dword s55, s[34:35], 0x3000
    s_load_dword s56, s[36:37], 0x0000
    s_load_dword s57, s[36:37], 0x1000
    s_load_dword s58, s[36:37], 0x2000
    s_load_dword s59, s[36:37], 0x3000
    s_waitcnt vmcnt(3) lgkmcnt(0)
    v_lshlrev_b32_e32 v32,     16, v0
    v_and_b32_e32     v33, s40, v0
    v_lshlrev_b32_e32 v34,     16, v1
    v_and_b32_e32     v35, s40, v1
    v_lshlrev_b32_e32 v36,     16, v2
    v_and_b32_e32     v37, s40, v2
    v_lshlrev_b32_e32 v38,     16, v3
    v_and_b32_e32     v39, s40, v3
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v20
    v_and_b32_e32     v47, s40, v20
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v21
    v_and_b32_e32     v47, s40, v21
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v22
    v_and_b32_e32     v47, s40, v22
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v23
    v_and_b32_e32     v47, s40, v23
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v49, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v24
    v_and_b32_e32     v47, s40, v24
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v25
    v_and_b32_e32     v47, s40, v25
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v26
    v_and_b32_e32     v47, s40, v26
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v27
    v_and_b32_e32     v47, s40, v27
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v50, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s48, 16
    s_and_b32  s65, s48, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    v_readlane_b32 s64, v49, 0
    v_readlane_b32 s65, v49, 16
    v_readlane_b32 s66, v49, 32
    v_readlane_b32 s67, v49, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s52, 16
    s_and_b32  s65, s52, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v43, v32, v33, v43
    v_readlane_b32 s64, v50, 0
    v_readlane_b32 s65, v50, 16
    v_readlane_b32 s66, v50, 32
    v_readlane_b32 s67, v50, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s56, 16
    s_and_b32  s65, s56, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v44, v32, v33, v44
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v32,     16, v4
    v_and_b32_e32     v33, s40, v4
    v_lshlrev_b32_e32 v34,     16, v5
    v_and_b32_e32     v35, s40, v5
    v_lshlrev_b32_e32 v36,     16, v6
    v_and_b32_e32     v37, s40, v6
    v_lshlrev_b32_e32 v38,     16, v7
    v_and_b32_e32     v39, s40, v7
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v20
    v_and_b32_e32     v47, s40, v20
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v21
    v_and_b32_e32     v47, s40, v21
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v22
    v_and_b32_e32     v47, s40, v22
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v23
    v_and_b32_e32     v47, s40, v23
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v49, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v24
    v_and_b32_e32     v47, s40, v24
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v25
    v_and_b32_e32     v47, s40, v25
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v26
    v_and_b32_e32     v47, s40, v26
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v27
    v_and_b32_e32     v47, s40, v27
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v50, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s49, 16
    s_and_b32  s65, s49, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    v_readlane_b32 s64, v49, 0
    v_readlane_b32 s65, v49, 16
    v_readlane_b32 s66, v49, 32
    v_readlane_b32 s67, v49, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s53, 16
    s_and_b32  s65, s53, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v43, v32, v33, v43
    v_readlane_b32 s64, v50, 0
    v_readlane_b32 s65, v50, 16
    v_readlane_b32 s66, v50, 32
    v_readlane_b32 s67, v50, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s57, 16
    s_and_b32  s65, s57, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v44, v32, v33, v44
    s_waitcnt vmcnt(1)
    v_lshlrev_b32_e32 v32,     16, v8
    v_and_b32_e32     v33, s40, v8
    v_lshlrev_b32_e32 v34,     16, v9
    v_and_b32_e32     v35, s40, v9
    v_lshlrev_b32_e32 v36,     16, v10
    v_and_b32_e32     v37, s40, v10
    v_lshlrev_b32_e32 v38,     16, v11
    v_and_b32_e32     v39, s40, v11
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v20
    v_and_b32_e32     v47, s40, v20
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v21
    v_and_b32_e32     v47, s40, v21
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v22
    v_and_b32_e32     v47, s40, v22
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v23
    v_and_b32_e32     v47, s40, v23
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v49, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v24
    v_and_b32_e32     v47, s40, v24
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v25
    v_and_b32_e32     v47, s40, v25
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v26
    v_and_b32_e32     v47, s40, v26
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v27
    v_and_b32_e32     v47, s40, v27
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v50, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s50, 16
    s_and_b32  s65, s50, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    v_readlane_b32 s64, v49, 0
    v_readlane_b32 s65, v49, 16
    v_readlane_b32 s66, v49, 32
    v_readlane_b32 s67, v49, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s54, 16
    s_and_b32  s65, s54, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v43, v32, v33, v43
    v_readlane_b32 s64, v50, 0
    v_readlane_b32 s65, v50, 16
    v_readlane_b32 s66, v50, 32
    v_readlane_b32 s67, v50, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s58, 16
    s_and_b32  s65, s58, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v44, v32, v33, v44
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v32,     16, v12
    v_and_b32_e32     v33, s40, v12
    v_lshlrev_b32_e32 v34,     16, v13
    v_and_b32_e32     v35, s40, v13
    v_lshlrev_b32_e32 v36,     16, v14
    v_and_b32_e32     v37, s40, v14
    v_lshlrev_b32_e32 v38,     16, v15
    v_and_b32_e32     v39, s40, v15
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v16
    v_and_b32_e32     v47, s40, v16
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v17
    v_and_b32_e32     v47, s40, v17
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v18
    v_and_b32_e32     v47, s40, v18
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v19
    v_and_b32_e32     v47, s40, v19
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v48, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v20
    v_and_b32_e32     v47, s40, v20
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v21
    v_and_b32_e32     v47, s40, v21
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v22
    v_and_b32_e32     v47, s40, v22
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v23
    v_and_b32_e32     v47, s40, v23
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v49, v40, v41
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_lshlrev_b32_e32 v46,     16, v24
    v_and_b32_e32     v47, s40, v24
    v_pk_fma_f32 v[40:41], v[46:47], v[32:33], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v25
    v_and_b32_e32     v47, s40, v25
    v_pk_fma_f32 v[40:41], v[46:47], v[34:35], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v26
    v_and_b32_e32     v47, s40, v26
    v_pk_fma_f32 v[40:41], v[46:47], v[36:37], v[40:41]
    v_lshlrev_b32_e32 v46,     16, v27
    v_and_b32_e32     v47, s40, v27
    v_pk_fma_f32 v[40:41], v[46:47], v[38:39], v[40:41]
    v_add_f32_e32 v50, v40, v41
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 1
    v_mov_b32_dpp v32, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 1
    v_mov_b32_dpp v32, v48 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 1
    v_mov_b32_dpp v32, v48 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v33, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v34, v50 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v48, v48, v32
    v_add_f32_e32 v49, v49, v33
    v_add_f32_e32 v50, v50, v34
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v48, 16
    v_readlane_b32 s66, v48, 32
    v_readlane_b32 s67, v48, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s51, 16
    s_and_b32  s65, s51, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v42, v32, v33, v42
    v_readlane_b32 s64, v49, 0
    v_readlane_b32 s65, v49, 16
    v_readlane_b32 s66, v49, 32
    v_readlane_b32 s67, v49, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s55, 16
    s_and_b32  s65, s55, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v43, v32, v33, v43
    v_readlane_b32 s64, v50, 0
    v_readlane_b32 s65, v50, 16
    v_readlane_b32 s66, v50, 32
    v_readlane_b32 s67, v50, 48
    v_mov_b32_e32 v32, s64
    v_add_f32_e32 v32, s65, v32
    v_mov_b32_e32 v33, s66
    v_add_f32_e32 v33, s67, v33
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v32, v33, v32, vcc
    v_and_b32_e32     v33, s41, v32
    v_mul_f32_e32     v33, s42, v33
    v_exp_f32_e32     v33, v33
    v_add_f32_e32     v34, 1.0, v33
    v_rcp_f32_e32     v34, v34
    v_mul_f32_e32     v35, v33, v34
    v_cmp_le_f32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v32, v35, v34, vcc
    s_lshl_b32 s64, s59, 16
    s_and_b32  s65, s59, s40
    v_mov_b32_e32 v33, s64
    v_mov_b32_e32 v34, s65
    v_cmp_eq_u32_e32 vcc, 0, v53
    v_cndmask_b32_e32 v33, v34, v33, vcc
    v_fma_f32 v44, v32, v33, v44
    v_mul_f32_e32 v42, s43, v42
    v_bfe_u32         v32, v42, 16, 1
    v_add_u32_e32     v32, s44, v32
    v_add_u32_e32     v32, v42, v32
    v_lshrrev_b32_e32 v32, 16, v32
    v_lshrrev_b32_e32 v33, 16, v42
    v_or_b32_e32      v33, 64, v33
    v_and_b32_e32     v42, s41, v42
    v_cmp_lt_u32_e32  vcc, s45, v42
    v_cndmask_b32_e32 v42, v32, v33, vcc
    v_mul_f32_e32 v43, s43, v43
    v_bfe_u32         v32, v43, 16, 1
    v_add_u32_e32     v32, s44, v32
    v_add_u32_e32     v32, v43, v32
    v_lshrrev_b32_e32 v32, 16, v32
    v_lshrrev_b32_e32 v33, 16, v43
    v_or_b32_e32      v33, 64, v33
    v_and_b32_e32     v43, s41, v43
    v_cmp_lt_u32_e32  vcc, s45, v43
    v_cndmask_b32_e32 v43, v32, v33, vcc
    v_mul_f32_e32 v44, s43, v44
    v_bfe_u32         v32, v44, 16, 1
    v_add_u32_e32     v32, s44, v32
    v_add_u32_e32     v32, v44, v32
    v_lshrrev_b32_e32 v32, 16, v32
    v_lshrrev_b32_e32 v33, 16, v44
    v_or_b32_e32      v33, 64, v33
    v_and_b32_e32     v44, s41, v44
    v_cmp_lt_u32_e32  vcc, s45, v44
    v_cndmask_b32_e32 v44, v32, v33, vcc
    s_nop 0
    v_readlane_b32 s64, v42, 0
    v_readlane_b32 s65, v42, 32
    s_lshl_b32 s65, s65, 16
    s_or_b32   s64, s64, s65
    v_mov_b32_e32 v48, s64
    v_readlane_b32 s64, v43, 0
    v_readlane_b32 s65, v43, 32
    s_lshl_b32 s65, s65, 16
    s_or_b32   s64, s64, s65
    v_mov_b32_e32 v49, s64
    v_readlane_b32 s64, v44, 0
    v_readlane_b32 s65, v44, 32
    s_lshl_b32 s65, s65, 16
    s_or_b32   s64, s64, s65
    v_mov_b32_e32 v50, s64
    s_add_u32  s66, s12, s46
    s_addc_u32 s67, s13, 0
    v_cmp_eq_u32_e32 vcc, 0, v52
    s_and_saveexec_b64 s[68:69], vcc
    v_mov_b32_e32 v32, 0
    global_store_dword v32, v48, s[66:67]
    s_add_u32  s66, s66, 4096
    s_addc_u32 s67, s67, 0
    global_store_dword v32, v49, s[66:67]
    s_add_u32  s66, s66, 4096
    s_addc_u32 s67, s67, 0
    global_store_dword v32, v50, s[66:67]
    s_mov_b64 exec, s[68:69]
    s_branch .Lexit
.Lexit:
    s_endpgm
.Lfunc_end_q4nc_c3_hc_mix_up_reduce_kp:
    .size q4nc_c3_hc_mix_up_reduce_kp, .Lfunc_end_q4nc_c3_hc_mix_up_reduce_kp-q4nc_c3_hc_mix_up_reduce_kp

.rodata
.p2align 6
.amdhsa_kernel q4nc_c3_hc_mix_up_reduce_kp
    .amdhsa_group_segment_fixed_size 0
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
        .size: 4
        .value_kind: by_value
      - .offset: 36
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 40
    .max_flat_workgroup_size: 64
    .name: q4nc_c3_hc_mix_up_reduce_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 72
    .symbol: q4nc_c3_hc_mix_up_reduce_kp.kd
    .vgpr_count: 56
    .agpr_count: 0
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
