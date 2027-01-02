.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl q4nc_c3_lm_head_bf16_h2048_m1_kp
.p2align 8
.type q4nc_c3_lm_head_bf16_h2048_m1_kp,@function
q4nc_c3_lm_head_bf16_h2048_m1_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_load_dword s18, s[4:5], 0x28
    s_mov_b32 s19, s16
    v_mov_b32_e32     v48, v0
    v_lshrrev_b32_e32 v49, 6, v48
    v_and_b32_e32     v30, 63, v48
    v_lshlrev_b32_e32 v31, 4, v30
    v_mov_b32_e32     v22, 0
    v_mov_b32_e32     v23, 0
    v_readfirstlane_b32 s20, v49
    s_mov_b32 s44, 0xFFFF0000
    s_mov_b32 s45, 0x7FFFFFFF
    s_mov_b32 s46, 0x7F800000
    s_mov_b32 s47, 0x80000000
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s24, s19, 2
    s_add_u32  s24, s24, s20
    s_lshl_b32 s25, s18, 2
    s_cmp_lt_u32 s24, s14
    s_cbranch_scc0 .Lcta_reduce
    s_cmp_eq_u32 s13, 2048
    s_cbranch_scc0 .Lgen_path
    s_lshl_b32 s30, s24, 12
    s_lshr_b32 s31, s24, 20
    s_add_u32  s26, s8, s30
    s_addc_u32 s27, s9, s31
    s_lshl_b32 s28, s25, 12
    s_lshr_b32 s29, s25, 20
    global_load_dwordx4 v[32:35], v31, s[6:7] offset:0
    global_load_dwordx4 v[36:39], v31, s[6:7] offset:1024
    global_load_dwordx4 v[40:43], v31, s[6:7] offset:2048
    global_load_dwordx4 v[44:47], v31, s[6:7] offset:3072
    global_load_dwordx4 v[0:3],   v31, s[26:27] offset:0    slc
    global_load_dwordx4 v[4:7],   v31, s[26:27] offset:1024 slc
.Lh2048_loop:
    s_add_u32  s32, s24, s25
    s_add_u32  s34, s26, s28
    s_addc_u32 s35, s27, s29
    global_load_dwordx4 v[8:11], v31, s[26:27] offset:2048 slc
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v14,     16, v32
    v_and_b32_e32     v15, s44, v32
    v_lshlrev_b32_e32 v16,     16, v0
    v_and_b32_e32     v17, s44, v0
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v33
    v_and_b32_e32     v15, s44, v33
    v_lshlrev_b32_e32 v16,     16, v1
    v_and_b32_e32     v17, s44, v1
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v34
    v_and_b32_e32     v15, s44, v34
    v_lshlrev_b32_e32 v16,     16, v2
    v_and_b32_e32     v17, s44, v2
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v35
    v_and_b32_e32     v15, s44, v35
    v_lshlrev_b32_e32 v16,     16, v3
    v_and_b32_e32     v17, s44, v3
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    global_load_dwordx4 v[0:3], v31, s[26:27] offset:3072 slc
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v14,     16, v36
    v_and_b32_e32     v15, s44, v36
    v_lshlrev_b32_e32 v16,     16, v4
    v_and_b32_e32     v17, s44, v4
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v37
    v_and_b32_e32     v15, s44, v37
    v_lshlrev_b32_e32 v16,     16, v5
    v_and_b32_e32     v17, s44, v5
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v38
    v_and_b32_e32     v15, s44, v38
    v_lshlrev_b32_e32 v16,     16, v6
    v_and_b32_e32     v17, s44, v6
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v39
    v_and_b32_e32     v15, s44, v39
    v_lshlrev_b32_e32 v16,     16, v7
    v_and_b32_e32     v17, s44, v7
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    s_waitcnt vmcnt(1)
    v_lshlrev_b32_e32 v14,     16, v40
    v_and_b32_e32     v15, s44, v40
    v_lshlrev_b32_e32 v16,     16, v8
    v_and_b32_e32     v17, s44, v8
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v41
    v_and_b32_e32     v15, s44, v41
    v_lshlrev_b32_e32 v16,     16, v9
    v_and_b32_e32     v17, s44, v9
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v42
    v_and_b32_e32     v15, s44, v42
    v_lshlrev_b32_e32 v16,     16, v10
    v_and_b32_e32     v17, s44, v10
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v43
    v_and_b32_e32     v15, s44, v43
    v_lshlrev_b32_e32 v16,     16, v11
    v_and_b32_e32     v17, s44, v11
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v14,     16, v44
    v_and_b32_e32     v15, s44, v44
    v_lshlrev_b32_e32 v16,     16, v0
    v_and_b32_e32     v17, s44, v0
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v45
    v_and_b32_e32     v15, s44, v45
    v_lshlrev_b32_e32 v16,     16, v1
    v_and_b32_e32     v17, s44, v1
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v46
    v_and_b32_e32     v15, s44, v46
    v_lshlrev_b32_e32 v16,     16, v2
    v_and_b32_e32     v17, s44, v2
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v47
    v_and_b32_e32     v15, s44, v47
    v_lshlrev_b32_e32 v16,     16, v3
    v_and_b32_e32     v17, s44, v3
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    s_cmp_lt_u32 s32, s14
    s_cbranch_scc0 .Lh2048_nopref
    global_load_dwordx4 v[0:3], v31, s[34:35] offset:0    slc
    global_load_dwordx4 v[4:7], v31, s[34:35] offset:1024 slc
.Lh2048_nopref:
    v_add_f32_e32 v12, v12, v13
    s_nop 1
    v_mov_b32_dpp v26, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v26
    s_nop 1
    v_mov_b32_dpp v26, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v26
    s_nop 1
    v_mov_b32_dpp v26, v12 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v26
    s_nop 1
    v_mov_b32_dpp v26, v12 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v26
    s_nop 0
    v_readlane_b32 s40, v12, 0
    v_readlane_b32 s41, v12, 16
    v_readlane_b32 s42, v12, 32
    v_readlane_b32 s43, v12, 48
    v_mov_b32_e32 v26, s40
    v_add_f32_e32 v26, s41, v26
    v_mov_b32_e32 v27, s42
    v_add_f32_e32 v27, s43, v27
    v_add_f32_e32 v12, v26, v27
    s_add_u32     s36, s15, s24
    v_mov_b32_e32 v29, s36
    v_and_b32_e32     v26, s45, v12
    v_cmp_ne_u32_e32  vcc, 0, v26
    v_cndmask_b32_e32 v27, 0, v12, vcc
    v_not_b32_e32     v28, v27
    v_xor_b32_e32     v25, s47, v27
    v_cmp_gt_i32_e32  vcc, 0, v27
    v_cndmask_b32_e32 v25, v25, v28, vcc
    v_not_b32_e32     v24, v29
    v_cmp_ge_u32_e32  vcc, s46, v26
    v_cndmask_b32_e32 v25, 0, v25, vcc
    v_cndmask_b32_e32 v24, 0, v24, vcc
    v_cmp_gt_u64_e32  vcc, v[24:25], v[22:23]
    v_cndmask_b32_e32 v22,     v22,     v24,     vcc
    v_cndmask_b32_e32 v23, v23, v25, vcc
    s_mov_b32  s24, s32
    s_mov_b64  s[26:27], s[34:35]
    s_cmp_lt_u32 s24, s14
    s_cbranch_scc1 .Lh2048_loop
    s_branch .Lcta_reduce
.Lgen_path:
    s_lshl_b32   s36, s13, 1
    s_lshr_b32   s37, s13, 9
    s_lshr_b32   s38, s13, 8
    s_and_b32    s38, s38, 1
    s_mul_i32    s30, s24, s36
    s_mul_hi_u32 s31, s24, s36
    s_add_u32    s26, s8, s30
    s_addc_u32   s27, s9, s31
    s_mul_i32    s28, s25, s36
    s_mul_hi_u32 s29, s25, s36
.Lgen_row_loop:
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    s_mov_b64     s[32:33], s[26:27]
    s_mov_b64     s[34:35], s[6:7]
    s_cmp_eq_u32 s37, 0
    s_cbranch_scc1 .Lgen_tail256
    global_load_dwordx4 v[0:3],   v31, s[32:33] offset:0 slc
    global_load_dwordx4 v[32:35], v31, s[34:35] offset:0
    s_mov_b32 s39, s37
    s_cmp_eq_u32 s39, 1
    s_cbranch_scc1 .Lgen_last_even
.Lgen_k_loop:
    global_load_dwordx4 v[4:7],   v31, s[32:33] offset:1024 slc
    global_load_dwordx4 v[36:39], v31, s[34:35] offset:1024
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v14,     16, v32
    v_and_b32_e32     v15, s44, v32
    v_lshlrev_b32_e32 v16,     16, v0
    v_and_b32_e32     v17, s44, v0
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v33
    v_and_b32_e32     v15, s44, v33
    v_lshlrev_b32_e32 v16,     16, v1
    v_and_b32_e32     v17, s44, v1
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v34
    v_and_b32_e32     v15, s44, v34
    v_lshlrev_b32_e32 v16,     16, v2
    v_and_b32_e32     v17, s44, v2
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v35
    v_and_b32_e32     v15, s44, v35
    v_lshlrev_b32_e32 v16,     16, v3
    v_and_b32_e32     v17, s44, v3
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    s_add_u32  s32, s32, 2048
    s_addc_u32 s33, s33, 0
    s_add_u32  s34, s34, 2048
    s_addc_u32 s35, s35, 0
    s_sub_u32  s39, s39, 2
    s_cmp_eq_u32 s39, 0
    s_cbranch_scc1 .Lgen_last_odd
    global_load_dwordx4 v[0:3],   v31, s[32:33] offset:0 slc
    global_load_dwordx4 v[32:35], v31, s[34:35] offset:0
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v14,     16, v36
    v_and_b32_e32     v15, s44, v36
    v_lshlrev_b32_e32 v16,     16, v4
    v_and_b32_e32     v17, s44, v4
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v37
    v_and_b32_e32     v15, s44, v37
    v_lshlrev_b32_e32 v16,     16, v5
    v_and_b32_e32     v17, s44, v5
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v38
    v_and_b32_e32     v15, s44, v38
    v_lshlrev_b32_e32 v16,     16, v6
    v_and_b32_e32     v17, s44, v6
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v39
    v_and_b32_e32     v15, s44, v39
    v_lshlrev_b32_e32 v16,     16, v7
    v_and_b32_e32     v17, s44, v7
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    s_cmp_gt_u32 s39, 1
    s_cbranch_scc1 .Lgen_k_loop
.Lgen_last_even:
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v14,     16, v32
    v_and_b32_e32     v15, s44, v32
    v_lshlrev_b32_e32 v16,     16, v0
    v_and_b32_e32     v17, s44, v0
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v33
    v_and_b32_e32     v15, s44, v33
    v_lshlrev_b32_e32 v16,     16, v1
    v_and_b32_e32     v17, s44, v1
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v34
    v_and_b32_e32     v15, s44, v34
    v_lshlrev_b32_e32 v16,     16, v2
    v_and_b32_e32     v17, s44, v2
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v35
    v_and_b32_e32     v15, s44, v35
    v_lshlrev_b32_e32 v16,     16, v3
    v_and_b32_e32     v17, s44, v3
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    s_add_u32  s32, s32, 1024
    s_addc_u32 s33, s33, 0
    s_add_u32  s34, s34, 1024
    s_addc_u32 s35, s35, 0
    s_branch .Lgen_tail256
.Lgen_last_odd:
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v14,     16, v36
    v_and_b32_e32     v15, s44, v36
    v_lshlrev_b32_e32 v16,     16, v4
    v_and_b32_e32     v17, s44, v4
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v37
    v_and_b32_e32     v15, s44, v37
    v_lshlrev_b32_e32 v16,     16, v5
    v_and_b32_e32     v17, s44, v5
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v38
    v_and_b32_e32     v15, s44, v38
    v_lshlrev_b32_e32 v16,     16, v6
    v_and_b32_e32     v17, s44, v6
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v39
    v_and_b32_e32     v15, s44, v39
    v_lshlrev_b32_e32 v16,     16, v7
    v_and_b32_e32     v17, s44, v7
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
.Lgen_tail256:
    s_cmp_eq_u32 s38, 0
    s_cbranch_scc1 .Lgen_row_end
    v_cmp_gt_u32_e32 vcc, 32, v30
    s_and_saveexec_b64 s[58:59], vcc
    global_load_dwordx4 v[0:3],   v31, s[32:33] offset:0 slc
    global_load_dwordx4 v[32:35], v31, s[34:35] offset:0
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v14,     16, v32
    v_and_b32_e32     v15, s44, v32
    v_lshlrev_b32_e32 v16,     16, v0
    v_and_b32_e32     v17, s44, v0
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v33
    v_and_b32_e32     v15, s44, v33
    v_lshlrev_b32_e32 v16,     16, v1
    v_and_b32_e32     v17, s44, v1
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v34
    v_and_b32_e32     v15, s44, v34
    v_lshlrev_b32_e32 v16,     16, v2
    v_and_b32_e32     v17, s44, v2
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    v_lshlrev_b32_e32 v14,     16, v35
    v_and_b32_e32     v15, s44, v35
    v_lshlrev_b32_e32 v16,     16, v3
    v_and_b32_e32     v17, s44, v3
    v_pk_fma_f32 v[12:13], v[14:15], v[16:17], v[12:13]
    s_mov_b64 exec, s[58:59]
.Lgen_row_end:
    v_add_f32_e32 v12, v12, v13
    s_nop 1
    v_mov_b32_dpp v26, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v26
    s_nop 1
    v_mov_b32_dpp v26, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v26
    s_nop 1
    v_mov_b32_dpp v26, v12 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v26
    s_nop 1
    v_mov_b32_dpp v26, v12 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v12, v12, v26
    s_nop 0
    v_readlane_b32 s40, v12, 0
    v_readlane_b32 s41, v12, 16
    v_readlane_b32 s42, v12, 32
    v_readlane_b32 s43, v12, 48
    v_mov_b32_e32 v26, s40
    v_add_f32_e32 v26, s41, v26
    v_mov_b32_e32 v27, s42
    v_add_f32_e32 v27, s43, v27
    v_add_f32_e32 v12, v26, v27
    s_add_u32     s40, s15, s24
    v_mov_b32_e32 v29, s40
    v_and_b32_e32     v26, s45, v12
    v_cmp_ne_u32_e32  vcc, 0, v26
    v_cndmask_b32_e32 v27, 0, v12, vcc
    v_not_b32_e32     v28, v27
    v_xor_b32_e32     v25, s47, v27
    v_cmp_gt_i32_e32  vcc, 0, v27
    v_cndmask_b32_e32 v25, v25, v28, vcc
    v_not_b32_e32     v24, v29
    v_cmp_ge_u32_e32  vcc, s46, v26
    v_cndmask_b32_e32 v25, 0, v25, vcc
    v_cndmask_b32_e32 v24, 0, v24, vcc
    v_cmp_gt_u64_e32  vcc, v[24:25], v[22:23]
    v_cndmask_b32_e32 v22,     v22,     v24,     vcc
    v_cndmask_b32_e32 v23, v23, v25, vcc
    s_add_u32  s24, s24, s25
    s_add_u32  s26, s26, s28
    s_addc_u32 s27, s27, s29
    s_cmp_lt_u32 s24, s14
    s_cbranch_scc1 .Lgen_row_loop
.Lcta_reduce:
    v_cmp_eq_u32_e32 vcc, 0, v30
    s_and_saveexec_b64 s[58:59], vcc
    v_lshlrev_b32_e32 v26, 3, v49
    ds_write_b64 v26, v[22:23] offset:0
    s_mov_b64 exec, s[58:59]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s20, 0
    s_cbranch_scc0 .Lexit
    v_cmp_eq_u32_e32 vcc, 0, v30
    s_and_saveexec_b64 s[58:59], vcc
    v_mov_b32_e32 v26, 0
    ds_read_b64 v[22:23], v26 offset:0
    ds_read_b64 v[24:25], v26 offset:8
    ds_read_b64 v[28:29], v26 offset:16
    ds_read_b64 v[32:33], v26 offset:24
    s_waitcnt lgkmcnt(0)
    v_cmp_gt_u64_e32  vcc, v[24:25], v[22:23]
    v_cndmask_b32_e32 v22,     v22,     v24,     vcc
    v_cndmask_b32_e32 v23, v23, v25, vcc
    v_cmp_gt_u64_e32  vcc, v[32:33], v[28:29]
    v_cndmask_b32_e32 v28,     v28,     v32,     vcc
    v_cndmask_b32_e32 v29, v29, v33, vcc
    v_cmp_gt_u64_e32  vcc, v[28:29], v[22:23]
    v_cndmask_b32_e32 v22,     v22,     v28,     vcc
    v_cndmask_b32_e32 v23, v23, v29, vcc
    global_load_dwordx2 v[24:25], v26, s[10:11] glc
    s_waitcnt vmcnt(0)
    v_cmp_gt_u64_e32 vcc, v[22:23], v[24:25]
    s_and_saveexec_b64 s[56:57], vcc
    s_cbranch_execz .Lskip_at_m1
    global_atomic_umax_x2 v26, v[22:23], s[10:11]
.Lskip_at_m1:
    s_mov_b64 exec, s[56:57]
    s_mov_b64 exec, s[58:59]
.Lexit:
    s_endpgm
.Lfunc_end_q4nc_c3_lm_head_bf16_h2048_m1_kp:
    .size q4nc_c3_lm_head_bf16_h2048_m1_kp, .Lfunc_end_q4nc_c3_lm_head_bf16_h2048_m1_kp-q4nc_c3_lm_head_bf16_h2048_m1_kp

.rodata
.p2align 6
.amdhsa_kernel q4nc_c3_lm_head_bf16_h2048_m1_kp
    .amdhsa_group_segment_fixed_size 32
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
    .group_segment_fixed_size: 32
    .kernarg_segment_align: 8
    .kernarg_segment_size: 48
    .max_flat_workgroup_size: 256
    .name: q4nc_c3_lm_head_bf16_h2048_m1_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 64
    .symbol: q4nc_c3_lm_head_bf16_h2048_m1_kp.kd
    .vgpr_count: 52
    .agpr_count: 0
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
