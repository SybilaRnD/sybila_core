.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl dec_g2_w2_perm_s1_p2_k6_v20
.p2align 8
.type dec_g2_w2_perm_s1_p2_k6_v20,@function
dec_g2_w2_perm_s1_p2_k6_v20:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_mov_b32 s32, s16
    s_mov_b32 s33, s17
    s_load_dwordx2 s[18:19], s[4:5], 0x28
    s_load_dwordx4 s[20:23], s[4:5], 0x30
    s_load_dwordx2 s[24:25], s[4:5], 0x40
    s_mov_b64 s[16:17], s[14:15]
    s_mov_b64 s[14:15], s[12:13]
    s_mov_b64 s[12:13], s[10:11]
    s_mov_b64 s[10:11], s[8:9]
    s_mov_b64 s[8:9],   s[6:7]
    s_lshl_b32 s35, s33, 2
    s_load_dword s36, s[14:15], s35
    s_load_dword s37, s[16:17], s35
    s_waitcnt lgkmcnt(0)
    s_load_dword s38, s[18:19], s35
    s_waitcnt lgkmcnt(0)
    s_cmp_lt_i32 s36, 0
    s_cbranch_scc1 .Lexit
    s_cmp_le_i32 s38, 0
    s_cbranch_scc1 .Lexit
    v_and_b32_e32 v49, 63, v0
    v_lshrrev_b32_e32 v51, 6, v0
    v_readfirstlane_b32 s39, v51
    v_lshrrev_b32_e32 v50, 5, v49
    v_and_b32_e32 v48, 31, v49
    v_lshlrev_b32_e32 v47, 3, v48
    s_mul_i32 s40, s32, 2
    s_add_u32 s40, s40, s39
    s_mul_i32 s42, s36, 160
    s_lshl_b32 s43, s40, 1
    s_add_u32 s42, s42, s43
    s_mul_i32 s42, s42, 9
    v_mad_u32_u24 v1, v50, 9, s42
    v_mov_b32_e32 v2, 512
    v_mad_u64_u32 v[52:53], s[44:45], v1, v2, s[10:11]
    v_add_co_u32_e32 v52, vcc, v52, v47
    v_addc_co_u32_e32 v53, vcc, 0, v53, vcc
    v_mov_b32_e32 v2, 32
    v_mad_u64_u32 v[54:55], s[44:45], v1, v2, s[12:13]
    v_add_co_u32_e32 v54, vcc, v54, v48
    v_addc_co_u32_e32 v55, vcc, 0, v55, vcc
    s_mov_b32 s47, 0x07070707
    s_mov_b32 s48, 0x08080808
    s_mov_b32 s49, 0x40404040
    v_mov_b32_e32 v42, 0x3F3F3F00
    s_mov_b32 s51, 0xC0804000
    v_mov_b32_e32 v43, 0xC0800000
    s_mov_b32 s53, 0x05010400
    s_mov_b32 s54, 0x07030602
    v_mov_b32_e32 v20, 0
    v_mov_b32_e32 v21, 0
    v_mov_b32_e32 v22, 0
    v_mov_b32_e32 v23, 0
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_mov_b32_e32 v27, 0
    s_cmp_eq_u32 s38, 1
    s_cbranch_scc0 .Lg2_cnt_gt1
    s_mul_i32 s44, s37, 576
    s_add_u32 s56, s8, s44
    s_addc_u32 s57, s9, 0
    s_lshl_b32 s42, s37, 2
    s_load_dword s58, s[20:21], s42
    s_load_dwordx16 s[64:79], s[56:57], 0x00
    global_load_dwordx2 v[0:1], v[52:53], off offset:0 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:256 slc
    global_load_ubyte v44, v[54:55], off offset:0 slc
    global_load_dwordx2 v[4:5], v[52:53], off offset:512 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:768 slc
    global_load_ubyte v45, v[54:55], off offset:32 slc
    v_accvgpr_write_b32 a4, v20
    v_mov_b32_e32 v22, 0
    global_load_dwordx2 v[38:39], v[52:53], off offset:1024 slc
    global_load_dwordx2 v[40:41], v[52:53], off offset:1280 slc
    global_load_ubyte v21, v[54:55], off offset:64 slc
    s_load_dwordx16 s[80:95], s[56:57], 64
    s_waitcnt vmcnt(6) lgkmcnt(1)
    v_lshlrev_b32_e32 v46, 23, v44
    v_and_b32_e32 v16, s47, v0
    v_and_b32_e32 v17, s48, v0
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v0
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s64
    v_mov_b32_e32 v13, s65
    v_mov_b32_e32 v24, s68
    v_mov_b32_e32 v25, s69
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v2
    v_and_b32_e32 v17, s48, v2
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v2
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s66
    v_mov_b32_e32 v13, s67
    v_mov_b32_e32 v24, s70
    v_mov_b32_e32 v25, s71
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v1
    v_and_b32_e32 v17, s48, v1
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v1
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s72
    v_mov_b32_e32 v13, s73
    v_mov_b32_e32 v24, s76
    v_mov_b32_e32 v25, s77
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v3
    v_and_b32_e32 v17, s48, v3
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v3
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s74
    v_mov_b32_e32 v13, s75
    v_mov_b32_e32 v24, s78
    v_mov_b32_e32 v25, s79
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_mov_b32_e32 v22, v46
    global_load_dwordx2 v[0:1], v[52:53], off offset:1536 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:1792 slc
    global_load_ubyte v44, v[54:55], off offset:96 slc
    s_load_dwordx16 s[64:79], s[56:57], 128
    s_waitcnt vmcnt(6) lgkmcnt(1)
    v_lshlrev_b32_e32 v46, 23, v45
    v_and_b32_e32 v16, s47, v4
    v_and_b32_e32 v17, s48, v4
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v4
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v22, v20
    v_mov_b32_e32 v12, s80
    v_mov_b32_e32 v13, s81
    v_mov_b32_e32 v24, s84
    v_mov_b32_e32 v25, s85
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_and_b32_e32 v16, s47, v6
    v_and_b32_e32 v17, s48, v6
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v6
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s82
    v_mov_b32_e32 v13, s83
    v_mov_b32_e32 v24, s86
    v_mov_b32_e32 v25, s87
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_and_b32_e32 v16, s47, v5
    v_and_b32_e32 v17, s48, v5
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v5
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s88
    v_mov_b32_e32 v13, s89
    v_mov_b32_e32 v24, s92
    v_mov_b32_e32 v25, s93
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_and_b32_e32 v16, s47, v7
    v_and_b32_e32 v17, s48, v7
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v7
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s90
    v_mov_b32_e32 v13, s91
    v_mov_b32_e32 v24, s94
    v_mov_b32_e32 v25, s95
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_mov_b32_e32 v22, v46
    global_load_dwordx2 v[4:5], v[52:53], off offset:2048 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:2304 slc
    global_load_ubyte v45, v[54:55], off offset:128 slc
    s_load_dwordx16 s[80:95], s[56:57], 192
    s_waitcnt vmcnt(6) lgkmcnt(1)
    v_lshlrev_b32_e32 v46, 23, v21
    v_and_b32_e32 v16, s47, v38
    v_and_b32_e32 v17, s48, v38
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v38
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v20, v14, v22, v20
    v_mov_b32_e32 v12, s64
    v_mov_b32_e32 v13, s65
    v_mov_b32_e32 v24, s68
    v_mov_b32_e32 v25, s69
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v40
    v_and_b32_e32 v17, s48, v40
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v40
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s66
    v_mov_b32_e32 v13, s67
    v_mov_b32_e32 v24, s70
    v_mov_b32_e32 v25, s71
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v39
    v_and_b32_e32 v17, s48, v39
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v39
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s72
    v_mov_b32_e32 v13, s73
    v_mov_b32_e32 v24, s76
    v_mov_b32_e32 v25, s77
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v41
    v_and_b32_e32 v17, s48, v41
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v41
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s74
    v_mov_b32_e32 v13, s75
    v_mov_b32_e32 v24, s78
    v_mov_b32_e32 v25, s79
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_mov_b32_e32 v22, v46
    v_add_co_u32_e32 v52, vcc, 2048, v52
    v_addc_co_u32_e32 v53, vcc, 0, v53, vcc
    v_add_co_u32_e32 v54, vcc, 128, v54
    v_addc_co_u32_e32 v55, vcc, 0, v55, vcc
    global_load_dwordx2 v[38:39], v[52:53], off offset:512 slc
    global_load_dwordx2 v[40:41], v[52:53], off offset:768 slc
    global_load_ubyte v21, v[54:55], off offset:32 slc
    s_load_dwordx16 s[64:79], s[56:57], 256
    s_waitcnt vmcnt(6) lgkmcnt(1)
    v_lshlrev_b32_e32 v46, 23, v44
    v_and_b32_e32 v16, s47, v0
    v_and_b32_e32 v17, s48, v0
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v0
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v22, v20
    v_mov_b32_e32 v12, s80
    v_mov_b32_e32 v13, s81
    v_mov_b32_e32 v24, s84
    v_mov_b32_e32 v25, s85
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_and_b32_e32 v16, s47, v2
    v_and_b32_e32 v17, s48, v2
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v2
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s82
    v_mov_b32_e32 v13, s83
    v_mov_b32_e32 v24, s86
    v_mov_b32_e32 v25, s87
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_and_b32_e32 v16, s47, v1
    v_and_b32_e32 v17, s48, v1
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v1
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s88
    v_mov_b32_e32 v13, s89
    v_mov_b32_e32 v24, s92
    v_mov_b32_e32 v25, s93
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_and_b32_e32 v16, s47, v3
    v_and_b32_e32 v17, s48, v3
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v3
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s90
    v_mov_b32_e32 v13, s91
    v_mov_b32_e32 v24, s94
    v_mov_b32_e32 v25, s95
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_mov_b32_e32 v22, v46
    global_load_dwordx2 v[0:1], v[52:53], off offset:1024 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:1280 slc
    global_load_ubyte v44, v[54:55], off offset:64 slc
    s_load_dwordx16 s[80:95], s[56:57], 320
    s_waitcnt vmcnt(6) lgkmcnt(1)
    v_lshlrev_b32_e32 v46, 23, v45
    v_and_b32_e32 v16, s47, v4
    v_and_b32_e32 v17, s48, v4
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v4
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v20, v14, v22, v20
    v_mov_b32_e32 v12, s64
    v_mov_b32_e32 v13, s65
    v_mov_b32_e32 v24, s68
    v_mov_b32_e32 v25, s69
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v6
    v_and_b32_e32 v17, s48, v6
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v6
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s66
    v_mov_b32_e32 v13, s67
    v_mov_b32_e32 v24, s70
    v_mov_b32_e32 v25, s71
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v5
    v_and_b32_e32 v17, s48, v5
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v5
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s72
    v_mov_b32_e32 v13, s73
    v_mov_b32_e32 v24, s76
    v_mov_b32_e32 v25, s77
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v7
    v_and_b32_e32 v17, s48, v7
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v7
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s74
    v_mov_b32_e32 v13, s75
    v_mov_b32_e32 v24, s78
    v_mov_b32_e32 v25, s79
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_mov_b32_e32 v22, v46
    global_load_dwordx2 v[4:5], v[52:53], off offset:1536 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:1792 slc
    global_load_ubyte v45, v[54:55], off offset:96 slc
    s_load_dwordx16 s[64:79], s[56:57], 384
    s_waitcnt vmcnt(6) lgkmcnt(1)
    v_lshlrev_b32_e32 v46, 23, v21
    v_and_b32_e32 v16, s47, v38
    v_and_b32_e32 v17, s48, v38
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v38
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v22, v20
    v_mov_b32_e32 v12, s80
    v_mov_b32_e32 v13, s81
    v_mov_b32_e32 v24, s84
    v_mov_b32_e32 v25, s85
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_and_b32_e32 v16, s47, v40
    v_and_b32_e32 v17, s48, v40
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v40
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s82
    v_mov_b32_e32 v13, s83
    v_mov_b32_e32 v24, s86
    v_mov_b32_e32 v25, s87
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_and_b32_e32 v16, s47, v39
    v_and_b32_e32 v17, s48, v39
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v39
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s88
    v_mov_b32_e32 v13, s89
    v_mov_b32_e32 v24, s92
    v_mov_b32_e32 v25, s93
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_and_b32_e32 v16, s47, v41
    v_and_b32_e32 v17, s48, v41
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v41
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s90
    v_mov_b32_e32 v13, s91
    v_mov_b32_e32 v24, s94
    v_mov_b32_e32 v25, s95
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_mov_b32_e32 v22, v46
    global_load_dwordx2 v[38:39], v[52:53], off offset:2048 slc
    global_load_dwordx2 v[40:41], v[52:53], off offset:2304 slc
    global_load_ubyte v21, v[54:55], off offset:128 slc
    s_load_dwordx16 s[80:95], s[56:57], 448
    s_waitcnt vmcnt(6) lgkmcnt(1)
    v_lshlrev_b32_e32 v46, 23, v44
    v_and_b32_e32 v16, s47, v0
    v_and_b32_e32 v17, s48, v0
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v0
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v20, v14, v22, v20
    v_mov_b32_e32 v12, s64
    v_mov_b32_e32 v13, s65
    v_mov_b32_e32 v24, s68
    v_mov_b32_e32 v25, s69
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v2
    v_and_b32_e32 v17, s48, v2
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v2
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s66
    v_mov_b32_e32 v13, s67
    v_mov_b32_e32 v24, s70
    v_mov_b32_e32 v25, s71
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v1
    v_and_b32_e32 v17, s48, v1
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v1
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s72
    v_mov_b32_e32 v13, s73
    v_mov_b32_e32 v24, s76
    v_mov_b32_e32 v25, s77
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v3
    v_and_b32_e32 v17, s48, v3
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v3
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s74
    v_mov_b32_e32 v13, s75
    v_mov_b32_e32 v24, s78
    v_mov_b32_e32 v25, s79
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_mov_b32_e32 v22, v46
    s_load_dwordx16 s[64:79], s[56:57], 512
    s_waitcnt vmcnt(3) lgkmcnt(1)
    v_lshlrev_b32_e32 v46, 23, v45
    v_and_b32_e32 v16, s47, v4
    v_and_b32_e32 v17, s48, v4
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v4
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v22, v20
    v_mov_b32_e32 v12, s80
    v_mov_b32_e32 v13, s81
    v_mov_b32_e32 v24, s84
    v_mov_b32_e32 v25, s85
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_and_b32_e32 v16, s47, v6
    v_and_b32_e32 v17, s48, v6
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v6
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s82
    v_mov_b32_e32 v13, s83
    v_mov_b32_e32 v24, s86
    v_mov_b32_e32 v25, s87
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_and_b32_e32 v16, s47, v5
    v_and_b32_e32 v17, s48, v5
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v5
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s88
    v_mov_b32_e32 v13, s89
    v_mov_b32_e32 v24, s92
    v_mov_b32_e32 v25, s93
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_and_b32_e32 v16, s47, v7
    v_and_b32_e32 v17, s48, v7
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v7
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s90
    v_mov_b32_e32 v13, s91
    v_mov_b32_e32 v24, s94
    v_mov_b32_e32 v25, s95
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_mov_b32_e32 v22, v46
    s_waitcnt vmcnt(0) lgkmcnt(0)
    v_lshlrev_b32_e32 v46, 23, v21
    v_and_b32_e32 v16, s47, v38
    v_and_b32_e32 v17, s48, v38
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v38
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v20, v14, v22, v20
    v_mov_b32_e32 v12, s64
    v_mov_b32_e32 v13, s65
    v_mov_b32_e32 v24, s68
    v_mov_b32_e32 v25, s69
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v40
    v_and_b32_e32 v17, s48, v40
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v40
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s66
    v_mov_b32_e32 v13, s67
    v_mov_b32_e32 v24, s70
    v_mov_b32_e32 v25, s71
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v39
    v_and_b32_e32 v17, s48, v39
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v39
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s72
    v_mov_b32_e32 v13, s73
    v_mov_b32_e32 v24, s76
    v_mov_b32_e32 v25, s77
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_and_b32_e32 v16, s47, v41
    v_and_b32_e32 v17, s48, v41
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v41
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mov_b32_e32 v12, s74
    v_mov_b32_e32 v13, s75
    v_mov_b32_e32 v24, s78
    v_mov_b32_e32 v25, s79
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_mov_b32_e32 v22, v46
    s_nop 5
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v22, v20
    s_lshl_b32 s42, s58, 2
    s_load_dword s59, s[22:23], s42
    s_mov_b32 s44, 0x2aaaaaab
    s_mul_hi_u32 s58, s58, s44
    s_mul_i32 s44, s58, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s60, s24, s44
    s_addc_u32 s61, s25, 0
    v_lshlrev_b32_e32 v2, 2, v49
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v20, s59, v20
    global_atomic_add_f32 v2, v20, s[60:61]
    s_branch .Lexit
.Lg2_cnt_gt1:
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    v_mov_b32_e32 v30, 0
    v_mov_b32_e32 v31, 0
    s_min_u32 s59, s38, 4
    v_cmp_gt_u32_e64 s[60:61], s59, v49
    s_and_saveexec_b64 s[64:65], s[60:61]
    v_add_u32_e32 v1, s37, v49
    v_mov_b32_e32 v2, 576
    v_mad_u64_u32 v[28:29], s[44:45], v1, v2, s[8:9]
    s_mov_b64 exec, s[64:65]
    s_mov_b64 s[62:63], 0
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lg2_no_hi4
    s_sub_u32 s59, s38, 4
    s_min_u32 s59, s59, 4
    v_cmp_gt_u32_e64 s[62:63], s59, v49
    s_and_saveexec_b64 s[64:65], s[62:63]
    v_add_u32_e32 v1, 4, v49
    v_add_u32_e32 v1, s37, v1
    v_mov_b32_e32 v2, 576
    v_mad_u64_u32 v[30:31], s[44:45], v1, v2, s[8:9]
    s_mov_b64 exec, s[64:65]
.Lg2_no_hi4:
    global_load_dwordx2 v[0:1], v[52:53], off offset:0 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:256 slc
    global_load_ubyte v44, v[54:55], off offset:0 slc
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:0
    global_load_dwordx4 v[36:39], v[28:29], off offset:16
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v46, 23, v44
    v_and_b32_e32 v16, s47, v0
    v_and_b32_e32 v17, s48, v0
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v0
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v2
    v_and_b32_e32 v17, s48, v2
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v2
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:32
    global_load_dwordx4 v[36:39], v[28:29], off offset:48
    s_mov_b64 exec, s[64:65]
    s_cmp_le_u32 s38, 4
    s_cbranch_scc0 .Lg2_k0_no_p0
    global_load_dwordx2 v[4:5], v[52:53], off offset:512 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:768 slc
    global_load_ubyte v45, v[54:55], off offset:32 slc
    s_waitcnt vmcnt(3)
    s_branch .Lg2_k0_hi0
.Lg2_k0_no_p0:
    s_waitcnt vmcnt(0)
.Lg2_k0_hi0:
    v_and_b32_e32 v16, s47, v1
    v_and_b32_e32 v17, s48, v1
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v1
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v3
    v_and_b32_e32 v17, s48, v3
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v3
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v46, v20
    v_accvgpr_read_b32 v15, a1
    v_fma_f32 v21, v15, v46, v21
    v_accvgpr_read_b32 v16, a2
    v_fma_f32 v22, v16, v46, v22
    v_accvgpr_read_b32 v17, a3
    v_fma_f32 v23, v17, v46, v23
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lg2_k0_skip_hi4
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:0
    global_load_dwordx4 v[36:39], v[30:31], off offset:16
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_and_b32_e32 v16, s47, v0
    v_and_b32_e32 v17, s48, v0
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v0
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v2
    v_and_b32_e32 v17, s48, v2
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v2
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:32
    global_load_dwordx4 v[36:39], v[30:31], off offset:48
    s_mov_b64 exec, s[64:65]
    global_load_dwordx2 v[4:5], v[52:53], off offset:512 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:768 slc
    global_load_ubyte v45, v[54:55], off offset:32 slc
    s_waitcnt vmcnt(3)
    v_and_b32_e32 v16, s47, v1
    v_and_b32_e32 v17, s48, v1
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v1
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v3
    v_and_b32_e32 v17, s48, v3
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v3
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v24, v14, v46, v24
    v_accvgpr_read_b32 v15, a5
    v_fma_f32 v25, v15, v46, v25
    v_accvgpr_read_b32 v16, a6
    v_fma_f32 v26, v16, v46, v26
    v_accvgpr_read_b32 v17, a7
    v_fma_f32 v27, v17, v46, v27
.Lg2_k0_skip_hi4:
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:64
    global_load_dwordx4 v[36:39], v[28:29], off offset:80
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v46, 23, v45
    v_and_b32_e32 v16, s47, v4
    v_and_b32_e32 v17, s48, v4
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v4
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v6
    v_and_b32_e32 v17, s48, v6
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v6
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:96
    global_load_dwordx4 v[36:39], v[28:29], off offset:112
    s_mov_b64 exec, s[64:65]
    s_cmp_le_u32 s38, 4
    s_cbranch_scc0 .Lg2_k1_no_p0
    global_load_dwordx2 v[0:1], v[52:53], off offset:1024 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:1280 slc
    global_load_ubyte v44, v[54:55], off offset:64 slc
    s_waitcnt vmcnt(3)
    s_branch .Lg2_k1_hi0
.Lg2_k1_no_p0:
    s_waitcnt vmcnt(0)
.Lg2_k1_hi0:
    v_and_b32_e32 v16, s47, v5
    v_and_b32_e32 v17, s48, v5
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v5
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v7
    v_and_b32_e32 v17, s48, v7
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v7
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v46, v20
    v_accvgpr_read_b32 v15, a1
    v_fma_f32 v21, v15, v46, v21
    v_accvgpr_read_b32 v16, a2
    v_fma_f32 v22, v16, v46, v22
    v_accvgpr_read_b32 v17, a3
    v_fma_f32 v23, v17, v46, v23
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lg2_k1_skip_hi4
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:64
    global_load_dwordx4 v[36:39], v[30:31], off offset:80
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_and_b32_e32 v16, s47, v4
    v_and_b32_e32 v17, s48, v4
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v4
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v6
    v_and_b32_e32 v17, s48, v6
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v6
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:96
    global_load_dwordx4 v[36:39], v[30:31], off offset:112
    s_mov_b64 exec, s[64:65]
    global_load_dwordx2 v[0:1], v[52:53], off offset:1024 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:1280 slc
    global_load_ubyte v44, v[54:55], off offset:64 slc
    s_waitcnt vmcnt(3)
    v_and_b32_e32 v16, s47, v5
    v_and_b32_e32 v17, s48, v5
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v5
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v7
    v_and_b32_e32 v17, s48, v7
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v7
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v24, v14, v46, v24
    v_accvgpr_read_b32 v15, a5
    v_fma_f32 v25, v15, v46, v25
    v_accvgpr_read_b32 v16, a6
    v_fma_f32 v26, v16, v46, v26
    v_accvgpr_read_b32 v17, a7
    v_fma_f32 v27, v17, v46, v27
.Lg2_k1_skip_hi4:
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:128
    global_load_dwordx4 v[36:39], v[28:29], off offset:144
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v46, 23, v44
    v_and_b32_e32 v16, s47, v0
    v_and_b32_e32 v17, s48, v0
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v0
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v2
    v_and_b32_e32 v17, s48, v2
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v2
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:160
    global_load_dwordx4 v[36:39], v[28:29], off offset:176
    s_mov_b64 exec, s[64:65]
    s_cmp_le_u32 s38, 4
    s_cbranch_scc0 .Lg2_k2_no_p0
    global_load_dwordx2 v[4:5], v[52:53], off offset:1536 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:1792 slc
    global_load_ubyte v45, v[54:55], off offset:96 slc
    s_waitcnt vmcnt(3)
    s_branch .Lg2_k2_hi0
.Lg2_k2_no_p0:
    s_waitcnt vmcnt(0)
.Lg2_k2_hi0:
    v_and_b32_e32 v16, s47, v1
    v_and_b32_e32 v17, s48, v1
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v1
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v3
    v_and_b32_e32 v17, s48, v3
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v3
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v46, v20
    v_accvgpr_read_b32 v15, a1
    v_fma_f32 v21, v15, v46, v21
    v_accvgpr_read_b32 v16, a2
    v_fma_f32 v22, v16, v46, v22
    v_accvgpr_read_b32 v17, a3
    v_fma_f32 v23, v17, v46, v23
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lg2_k2_skip_hi4
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:128
    global_load_dwordx4 v[36:39], v[30:31], off offset:144
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_and_b32_e32 v16, s47, v0
    v_and_b32_e32 v17, s48, v0
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v0
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v2
    v_and_b32_e32 v17, s48, v2
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v2
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:160
    global_load_dwordx4 v[36:39], v[30:31], off offset:176
    s_mov_b64 exec, s[64:65]
    global_load_dwordx2 v[4:5], v[52:53], off offset:1536 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:1792 slc
    global_load_ubyte v45, v[54:55], off offset:96 slc
    s_waitcnt vmcnt(3)
    v_and_b32_e32 v16, s47, v1
    v_and_b32_e32 v17, s48, v1
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v1
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v3
    v_and_b32_e32 v17, s48, v3
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v3
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v24, v14, v46, v24
    v_accvgpr_read_b32 v15, a5
    v_fma_f32 v25, v15, v46, v25
    v_accvgpr_read_b32 v16, a6
    v_fma_f32 v26, v16, v46, v26
    v_accvgpr_read_b32 v17, a7
    v_fma_f32 v27, v17, v46, v27
.Lg2_k2_skip_hi4:
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:192
    global_load_dwordx4 v[36:39], v[28:29], off offset:208
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v46, 23, v45
    v_and_b32_e32 v16, s47, v4
    v_and_b32_e32 v17, s48, v4
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v4
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v6
    v_and_b32_e32 v17, s48, v6
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v6
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:224
    global_load_dwordx4 v[36:39], v[28:29], off offset:240
    s_mov_b64 exec, s[64:65]
    s_cmp_le_u32 s38, 4
    s_cbranch_scc0 .Lg2_k3_no_p0
    global_load_dwordx2 v[0:1], v[52:53], off offset:2048 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:2304 slc
    global_load_ubyte v44, v[54:55], off offset:128 slc
    s_waitcnt vmcnt(3)
    s_branch .Lg2_k3_hi0
.Lg2_k3_no_p0:
    s_waitcnt vmcnt(0)
.Lg2_k3_hi0:
    v_and_b32_e32 v16, s47, v5
    v_and_b32_e32 v17, s48, v5
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v5
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v7
    v_and_b32_e32 v17, s48, v7
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v7
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v46, v20
    v_accvgpr_read_b32 v15, a1
    v_fma_f32 v21, v15, v46, v21
    v_accvgpr_read_b32 v16, a2
    v_fma_f32 v22, v16, v46, v22
    v_accvgpr_read_b32 v17, a3
    v_fma_f32 v23, v17, v46, v23
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lg2_k3_skip_hi4
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:192
    global_load_dwordx4 v[36:39], v[30:31], off offset:208
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_and_b32_e32 v16, s47, v4
    v_and_b32_e32 v17, s48, v4
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v4
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v6
    v_and_b32_e32 v17, s48, v6
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v6
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:224
    global_load_dwordx4 v[36:39], v[30:31], off offset:240
    s_mov_b64 exec, s[64:65]
    global_load_dwordx2 v[0:1], v[52:53], off offset:2048 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:2304 slc
    global_load_ubyte v44, v[54:55], off offset:128 slc
    s_waitcnt vmcnt(3)
    v_and_b32_e32 v16, s47, v5
    v_and_b32_e32 v17, s48, v5
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v5
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v7
    v_and_b32_e32 v17, s48, v7
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v7
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v24, v14, v46, v24
    v_accvgpr_read_b32 v15, a5
    v_fma_f32 v25, v15, v46, v25
    v_accvgpr_read_b32 v16, a6
    v_fma_f32 v26, v16, v46, v26
    v_accvgpr_read_b32 v17, a7
    v_fma_f32 v27, v17, v46, v27
.Lg2_k3_skip_hi4:
    v_add_co_u32_e32 v52, vcc, 2048, v52
    v_addc_co_u32_e32 v53, vcc, 0, v53, vcc
    v_add_co_u32_e32 v54, vcc, 128, v54
    v_addc_co_u32_e32 v55, vcc, 0, v55, vcc
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:256
    global_load_dwordx4 v[36:39], v[28:29], off offset:272
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v46, 23, v44
    v_and_b32_e32 v16, s47, v0
    v_and_b32_e32 v17, s48, v0
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v0
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v2
    v_and_b32_e32 v17, s48, v2
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v2
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:288
    global_load_dwordx4 v[36:39], v[28:29], off offset:304
    s_mov_b64 exec, s[64:65]
    s_cmp_le_u32 s38, 4
    s_cbranch_scc0 .Lg2_k4_no_p0
    global_load_dwordx2 v[4:5], v[52:53], off offset:512 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:768 slc
    global_load_ubyte v45, v[54:55], off offset:32 slc
    s_waitcnt vmcnt(3)
    s_branch .Lg2_k4_hi0
.Lg2_k4_no_p0:
    s_waitcnt vmcnt(0)
.Lg2_k4_hi0:
    v_and_b32_e32 v16, s47, v1
    v_and_b32_e32 v17, s48, v1
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v1
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v3
    v_and_b32_e32 v17, s48, v3
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v3
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v46, v20
    v_accvgpr_read_b32 v15, a1
    v_fma_f32 v21, v15, v46, v21
    v_accvgpr_read_b32 v16, a2
    v_fma_f32 v22, v16, v46, v22
    v_accvgpr_read_b32 v17, a3
    v_fma_f32 v23, v17, v46, v23
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lg2_k4_skip_hi4
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:256
    global_load_dwordx4 v[36:39], v[30:31], off offset:272
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_and_b32_e32 v16, s47, v0
    v_and_b32_e32 v17, s48, v0
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v0
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v2
    v_and_b32_e32 v17, s48, v2
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v2
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:288
    global_load_dwordx4 v[36:39], v[30:31], off offset:304
    s_mov_b64 exec, s[64:65]
    global_load_dwordx2 v[4:5], v[52:53], off offset:512 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:768 slc
    global_load_ubyte v45, v[54:55], off offset:32 slc
    s_waitcnt vmcnt(3)
    v_and_b32_e32 v16, s47, v1
    v_and_b32_e32 v17, s48, v1
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v1
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v3
    v_and_b32_e32 v17, s48, v3
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v3
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v24, v14, v46, v24
    v_accvgpr_read_b32 v15, a5
    v_fma_f32 v25, v15, v46, v25
    v_accvgpr_read_b32 v16, a6
    v_fma_f32 v26, v16, v46, v26
    v_accvgpr_read_b32 v17, a7
    v_fma_f32 v27, v17, v46, v27
.Lg2_k4_skip_hi4:
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:320
    global_load_dwordx4 v[36:39], v[28:29], off offset:336
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v46, 23, v45
    v_and_b32_e32 v16, s47, v4
    v_and_b32_e32 v17, s48, v4
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v4
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v6
    v_and_b32_e32 v17, s48, v6
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v6
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:352
    global_load_dwordx4 v[36:39], v[28:29], off offset:368
    s_mov_b64 exec, s[64:65]
    s_cmp_le_u32 s38, 4
    s_cbranch_scc0 .Lg2_k5_no_p0
    global_load_dwordx2 v[0:1], v[52:53], off offset:1024 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:1280 slc
    global_load_ubyte v44, v[54:55], off offset:64 slc
    s_waitcnt vmcnt(3)
    s_branch .Lg2_k5_hi0
.Lg2_k5_no_p0:
    s_waitcnt vmcnt(0)
.Lg2_k5_hi0:
    v_and_b32_e32 v16, s47, v5
    v_and_b32_e32 v17, s48, v5
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v5
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v7
    v_and_b32_e32 v17, s48, v7
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v7
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v46, v20
    v_accvgpr_read_b32 v15, a1
    v_fma_f32 v21, v15, v46, v21
    v_accvgpr_read_b32 v16, a2
    v_fma_f32 v22, v16, v46, v22
    v_accvgpr_read_b32 v17, a3
    v_fma_f32 v23, v17, v46, v23
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lg2_k5_skip_hi4
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:320
    global_load_dwordx4 v[36:39], v[30:31], off offset:336
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_and_b32_e32 v16, s47, v4
    v_and_b32_e32 v17, s48, v4
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v4
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v6
    v_and_b32_e32 v17, s48, v6
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v6
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:352
    global_load_dwordx4 v[36:39], v[30:31], off offset:368
    s_mov_b64 exec, s[64:65]
    global_load_dwordx2 v[0:1], v[52:53], off offset:1024 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:1280 slc
    global_load_ubyte v44, v[54:55], off offset:64 slc
    s_waitcnt vmcnt(3)
    v_and_b32_e32 v16, s47, v5
    v_and_b32_e32 v17, s48, v5
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v5
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v7
    v_and_b32_e32 v17, s48, v7
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v7
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v24, v14, v46, v24
    v_accvgpr_read_b32 v15, a5
    v_fma_f32 v25, v15, v46, v25
    v_accvgpr_read_b32 v16, a6
    v_fma_f32 v26, v16, v46, v26
    v_accvgpr_read_b32 v17, a7
    v_fma_f32 v27, v17, v46, v27
.Lg2_k5_skip_hi4:
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:384
    global_load_dwordx4 v[36:39], v[28:29], off offset:400
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v46, 23, v44
    v_and_b32_e32 v16, s47, v0
    v_and_b32_e32 v17, s48, v0
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v0
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v2
    v_and_b32_e32 v17, s48, v2
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v2
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:416
    global_load_dwordx4 v[36:39], v[28:29], off offset:432
    s_mov_b64 exec, s[64:65]
    s_cmp_le_u32 s38, 4
    s_cbranch_scc0 .Lg2_k6_no_p0
    global_load_dwordx2 v[4:5], v[52:53], off offset:1536 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:1792 slc
    global_load_ubyte v45, v[54:55], off offset:96 slc
    s_waitcnt vmcnt(3)
    s_branch .Lg2_k6_hi0
.Lg2_k6_no_p0:
    s_waitcnt vmcnt(0)
.Lg2_k6_hi0:
    v_and_b32_e32 v16, s47, v1
    v_and_b32_e32 v17, s48, v1
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v1
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v3
    v_and_b32_e32 v17, s48, v3
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v3
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v46, v20
    v_accvgpr_read_b32 v15, a1
    v_fma_f32 v21, v15, v46, v21
    v_accvgpr_read_b32 v16, a2
    v_fma_f32 v22, v16, v46, v22
    v_accvgpr_read_b32 v17, a3
    v_fma_f32 v23, v17, v46, v23
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lg2_k6_skip_hi4
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:384
    global_load_dwordx4 v[36:39], v[30:31], off offset:400
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_and_b32_e32 v16, s47, v0
    v_and_b32_e32 v17, s48, v0
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v0
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v2
    v_and_b32_e32 v17, s48, v2
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v2
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:416
    global_load_dwordx4 v[36:39], v[30:31], off offset:432
    s_mov_b64 exec, s[64:65]
    global_load_dwordx2 v[4:5], v[52:53], off offset:1536 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:1792 slc
    global_load_ubyte v45, v[54:55], off offset:96 slc
    s_waitcnt vmcnt(3)
    v_and_b32_e32 v16, s47, v1
    v_and_b32_e32 v17, s48, v1
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v1
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v3
    v_and_b32_e32 v17, s48, v3
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v3
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v24, v14, v46, v24
    v_accvgpr_read_b32 v15, a5
    v_fma_f32 v25, v15, v46, v25
    v_accvgpr_read_b32 v16, a6
    v_fma_f32 v26, v16, v46, v26
    v_accvgpr_read_b32 v17, a7
    v_fma_f32 v27, v17, v46, v27
.Lg2_k6_skip_hi4:
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:448
    global_load_dwordx4 v[36:39], v[28:29], off offset:464
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v46, 23, v45
    v_and_b32_e32 v16, s47, v4
    v_and_b32_e32 v17, s48, v4
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v4
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v6
    v_and_b32_e32 v17, s48, v6
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v6
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:480
    global_load_dwordx4 v[36:39], v[28:29], off offset:496
    s_mov_b64 exec, s[64:65]
    s_cmp_le_u32 s38, 4
    s_cbranch_scc0 .Lg2_k7_no_p0
    global_load_dwordx2 v[0:1], v[52:53], off offset:2048 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:2304 slc
    global_load_ubyte v44, v[54:55], off offset:128 slc
    s_waitcnt vmcnt(3)
    s_branch .Lg2_k7_hi0
.Lg2_k7_no_p0:
    s_waitcnt vmcnt(0)
.Lg2_k7_hi0:
    v_and_b32_e32 v16, s47, v5
    v_and_b32_e32 v17, s48, v5
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v5
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v7
    v_and_b32_e32 v17, s48, v7
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v7
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v46, v20
    v_accvgpr_read_b32 v15, a1
    v_fma_f32 v21, v15, v46, v21
    v_accvgpr_read_b32 v16, a2
    v_fma_f32 v22, v16, v46, v22
    v_accvgpr_read_b32 v17, a3
    v_fma_f32 v23, v17, v46, v23
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lg2_k7_skip_hi4
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:448
    global_load_dwordx4 v[36:39], v[30:31], off offset:464
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_and_b32_e32 v16, s47, v4
    v_and_b32_e32 v17, s48, v4
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v4
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v6
    v_and_b32_e32 v17, s48, v6
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v6
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:480
    global_load_dwordx4 v[36:39], v[30:31], off offset:496
    s_mov_b64 exec, s[64:65]
    global_load_dwordx2 v[0:1], v[52:53], off offset:2048 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:2304 slc
    global_load_ubyte v44, v[54:55], off offset:128 slc
    s_waitcnt vmcnt(3)
    v_and_b32_e32 v16, s47, v5
    v_and_b32_e32 v17, s48, v5
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v5
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v7
    v_and_b32_e32 v17, s48, v7
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v7
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v24, v14, v46, v24
    v_accvgpr_read_b32 v15, a5
    v_fma_f32 v25, v15, v46, v25
    v_accvgpr_read_b32 v16, a6
    v_fma_f32 v26, v16, v46, v26
    v_accvgpr_read_b32 v17, a7
    v_fma_f32 v27, v17, v46, v27
.Lg2_k7_skip_hi4:
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:512
    global_load_dwordx4 v[36:39], v[28:29], off offset:528
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v46, 23, v44
    v_and_b32_e32 v16, s47, v0
    v_and_b32_e32 v17, s48, v0
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v0
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v2
    v_and_b32_e32 v17, s48, v2
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v2
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_and_saveexec_b64 s[64:65], s[60:61]
    global_load_dwordx4 v[32:35], v[28:29], off offset:544
    global_load_dwordx4 v[36:39], v[28:29], off offset:560
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_and_b32_e32 v16, s47, v1
    v_and_b32_e32 v17, s48, v1
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v1
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4
    v_and_b32_e32 v16, s47, v3
    v_and_b32_e32 v17, s48, v3
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v3
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v46, v20
    v_accvgpr_read_b32 v15, a1
    v_fma_f32 v21, v15, v46, v21
    v_accvgpr_read_b32 v16, a2
    v_fma_f32 v22, v16, v46, v22
    v_accvgpr_read_b32 v17, a3
    v_fma_f32 v23, v17, v46, v23
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lg2_k8_skip_hi4
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:512
    global_load_dwordx4 v[36:39], v[30:31], off offset:528
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_and_b32_e32 v16, s47, v0
    v_and_b32_e32 v17, s48, v0
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v0
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v2
    v_and_b32_e32 v17, s48, v2
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v2
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_and_saveexec_b64 s[64:65], s[62:63]
    global_load_dwordx4 v[32:35], v[30:31], off offset:544
    global_load_dwordx4 v[36:39], v[30:31], off offset:560
    s_mov_b64 exec, s[64:65]
    s_waitcnt vmcnt(0)
    v_and_b32_e32 v16, s47, v1
    v_and_b32_e32 v17, s48, v1
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v1
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4
    v_and_b32_e32 v16, s47, v3
    v_and_b32_e32 v17, s48, v3
    v_perm_b32 v14, s49, v42, v16
    v_lshl_or_b32 v14, v17, 4, v14
    v_perm_b32 v15, s51, v43, v16
    v_lshrrev_b32_e32 v18, 4, v3
    v_and_b32_e32 v19, s47, v18
    v_and_b32_e32 v18, s48, v18
    v_perm_b32 v16, s49, v42, v19
    v_lshl_or_b32 v16, v18, 4, v16
    v_perm_b32 v17, s51, v43, v19
    v_perm_b32 v18, v16, v14, s53
    v_perm_b32 v19, v17, v15, s53
    v_perm_b32 v8,   v18, v19, s53
    v_perm_b32 v9, v18, v19, s54
    v_perm_b32 v18, v16, v14, s54
    v_perm_b32 v19, v17, v15, s54
    v_perm_b32 v10,   v18, v19, s53
    v_perm_b32 v11, v18, v19, s54
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v24, v14, v46, v24
    v_accvgpr_read_b32 v15, a5
    v_fma_f32 v25, v15, v46, v25
    v_accvgpr_read_b32 v16, a6
    v_fma_f32 v26, v16, v46, v26
    v_accvgpr_read_b32 v17, a7
    v_fma_f32 v27, v17, v46, v27
.Lg2_k8_skip_hi4:
    v_lshlrev_b32_e32 v2, 2, v49
    s_cmp_gt_u32 s38, 0
    s_cbranch_scc0 .Lexit
    s_mov_b32 s42, s37
    s_lshl_b32 s42, s42, 2
    s_load_dword s66, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s66, 2
    s_load_dword s67, s[22:23], s42
    s_mov_b32 s44, 0x2aaaaaab
    s_mul_hi_u32 s66, s66, s44
    s_mul_i32 s44, s66, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s68, s24, s44
    s_addc_u32 s69, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s67, v20
    global_atomic_add_f32 v2, v14, s[68:69]
    s_cmp_gt_u32 s38, 1
    s_cbranch_scc0 .Lexit
    s_add_u32 s42, s37, 1
    s_lshl_b32 s42, s42, 2
    s_load_dword s66, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s66, 2
    s_load_dword s67, s[22:23], s42
    s_mov_b32 s44, 0x2aaaaaab
    s_mul_hi_u32 s66, s66, s44
    s_mul_i32 s44, s66, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s68, s24, s44
    s_addc_u32 s69, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s67, v21
    global_atomic_add_f32 v2, v14, s[68:69]
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lexit
    s_add_u32 s42, s37, 2
    s_lshl_b32 s42, s42, 2
    s_load_dword s66, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s66, 2
    s_load_dword s67, s[22:23], s42
    s_mov_b32 s44, 0x2aaaaaab
    s_mul_hi_u32 s66, s66, s44
    s_mul_i32 s44, s66, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s68, s24, s44
    s_addc_u32 s69, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s67, v22
    global_atomic_add_f32 v2, v14, s[68:69]
    s_cmp_gt_u32 s38, 3
    s_cbranch_scc0 .Lexit
    s_add_u32 s42, s37, 3
    s_lshl_b32 s42, s42, 2
    s_load_dword s66, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s66, 2
    s_load_dword s67, s[22:23], s42
    s_mov_b32 s44, 0x2aaaaaab
    s_mul_hi_u32 s66, s66, s44
    s_mul_i32 s44, s66, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s68, s24, s44
    s_addc_u32 s69, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s67, v23
    global_atomic_add_f32 v2, v14, s[68:69]
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lexit
    s_add_u32 s42, s37, 4
    s_lshl_b32 s42, s42, 2
    s_load_dword s66, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s66, 2
    s_load_dword s67, s[22:23], s42
    s_mov_b32 s44, 0x2aaaaaab
    s_mul_hi_u32 s66, s66, s44
    s_mul_i32 s44, s66, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s68, s24, s44
    s_addc_u32 s69, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s67, v24
    global_atomic_add_f32 v2, v14, s[68:69]
    s_cmp_gt_u32 s38, 5
    s_cbranch_scc0 .Lexit
    s_add_u32 s42, s37, 5
    s_lshl_b32 s42, s42, 2
    s_load_dword s66, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s66, 2
    s_load_dword s67, s[22:23], s42
    s_mov_b32 s44, 0x2aaaaaab
    s_mul_hi_u32 s66, s66, s44
    s_mul_i32 s44, s66, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s68, s24, s44
    s_addc_u32 s69, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s67, v25
    global_atomic_add_f32 v2, v14, s[68:69]
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lexit
    s_add_u32 s42, s37, 6
    s_lshl_b32 s42, s42, 2
    s_load_dword s66, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s66, 2
    s_load_dword s67, s[22:23], s42
    s_mov_b32 s44, 0x2aaaaaab
    s_mul_hi_u32 s66, s66, s44
    s_mul_i32 s44, s66, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s68, s24, s44
    s_addc_u32 s69, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s67, v26
    global_atomic_add_f32 v2, v14, s[68:69]
    s_cmp_gt_u32 s38, 7
    s_cbranch_scc0 .Lexit
    s_add_u32 s42, s37, 7
    s_lshl_b32 s42, s42, 2
    s_load_dword s66, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s66, 2
    s_load_dword s67, s[22:23], s42
    s_mov_b32 s44, 0x2aaaaaab
    s_mul_hi_u32 s66, s66, s44
    s_mul_i32 s44, s66, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s68, s24, s44
    s_addc_u32 s69, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s67, v27
    global_atomic_add_f32 v2, v14, s[68:69]
.Lexit:
    s_endpgm
.Lfunc_end_dec_g2_w2_perm_s1_p2_k6_v20:
    .size dec_g2_w2_perm_s1_p2_k6_v20, .Lfunc_end_dec_g2_w2_perm_s1_p2_k6_v20-dec_g2_w2_perm_s1_p2_k6_v20

.rodata
.p2align 6
.amdhsa_kernel dec_g2_w2_perm_s1_p2_k6_v20
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 80
    .amdhsa_user_sgpr_count 16
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_kernarg_preload_length 10
    .amdhsa_user_sgpr_kernarg_preload_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 1
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 64
    .amdhsa_next_free_sgpr 96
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
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 80
    .max_flat_workgroup_size: 128
    .name: dec_g2_w2_perm_s1_p2_k6_v20
    .private_segment_fixed_size: 0
    .sgpr_count: 96
    .symbol: dec_g2_w2_perm_s1_p2_k6_v20.kd
    .vgpr_count: 64
    .agpr_count: 8
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
