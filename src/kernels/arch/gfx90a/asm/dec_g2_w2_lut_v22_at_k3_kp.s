.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl dec_g2_w2_lut_v22_at_k3_kp
.p2align 8
.type dec_g2_w2_lut_v22_at_k3_kp,@function
dec_g2_w2_lut_v22_at_k3_kp:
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
    s_load_dwordx4 s[24:27], s[4:5], 0x40
    s_mov_b64 s[16:17], s[14:15]
    s_mov_b64 s[14:15], s[12:13]
    s_mov_b64 s[12:13], s[10:11]
    s_mov_b64 s[10:11], s[8:9]
    s_mov_b64 s[8:9],   s[6:7]
    s_lshl_b32 s35, s33, 2
    s_waitcnt lgkmcnt(0)
    s_load_dword s36, s[14:15], s35
    s_load_dword s37, s[16:17], s35
    s_load_dword s38, s[18:19], s35
    v_and_b32_e32 v49, 63, v0
    v_lshrrev_b32_e32 v51, 6, v0
    v_readfirstlane_b32 s39, v51
    v_lshrrev_b32_e32 v50, 5, v49
    v_and_b32_e32 v48, 31, v49
    v_lshlrev_b32_e32 v47, 3, v48
    s_waitcnt lgkmcnt(0)
    s_cmp_lt_i32 s36, 0
    s_cbranch_scc1 .Lexit
    s_cmp_le_i32 s38, 0
    s_cbranch_scc1 .Lexit
    v_lshlrev_b32_e32 v12, 3, v0
    global_load_dwordx2 v[8:9], v12, s[26:27]
    s_lshl_b32 s42, s37, 2
    s_load_dword s58, s[20:21], s42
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
    s_waitcnt vmcnt(0)
    ds_write_b64 v12, v[8:9] offset:0
    global_load_dwordx2 v[0:1], v[52:53], off offset:0 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:256 slc
    global_load_ubyte v44, v[54:55], off offset:0
    global_load_dwordx2 v[4:5], v[52:53], off offset:512 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:768 slc
    global_load_ubyte v45, v[54:55], off offset:32
    s_mov_b32 s55, 0x000003FC
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s38, 1
    s_cbranch_scc0 .Lg2_cnt_gt1
    s_mul_i32 s44, s37, 576
    s_add_u32 s56, s8, s44
    s_addc_u32 s57, s9, 0
    s_load_dwordx16 s[64:79], s[56:57], 0x00
    s_lshl_b32 s42, s58, 2
    s_load_dword s59, s[22:23], s42
    s_mov_b32 s44, 0x55555556
    s_mul_hi_u32 s58, s58, s44
    s_mul_i32 s44, s58, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s60, s24, s44
    s_addc_u32 s61, s25, 0
    v_mov_b32_e32 v20, 0
    v_mov_b32_e32 v22, 0
    v_accvgpr_write_b32 a4, v20
    global_load_dwordx2 v[38:39], v[52:53], off offset:1024 slc
    global_load_dwordx2 v[40:41], v[52:53], off offset:1280 slc
    global_load_ubyte v21, v[54:55], off offset:64
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v44
    v_lshlrev_b32_e32 v14, 2, v0
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v0
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v0
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v0
    v_and_b32_e32 v17, s55, v17
    v_lshlrev_b32_e32 v30, 2, v2
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v2
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v2
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v2
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v14 offset:0
    ds_read_b32 v9, v15 offset:0
    ds_read_b32 v10,   v16 offset:0
    ds_read_b32 v11, v17 offset:0
    ds_read_b32 v26,   v30 offset:0
    ds_read_b32 v27, v31 offset:0
    ds_read_b32 v28,   v32 offset:0
    ds_read_b32 v29, v33 offset:0
    v_lshlrev_b32_e32 v14, 2, v1
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v1
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v1
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v1
    v_and_b32_e32 v17, s55, v17
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s64
    v_mov_b32_e32 v13, s65
    v_mov_b32_e32 v24, s68
    v_mov_b32_e32 v25, s69
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    ds_read_b32 v34,   v14 offset:0
    ds_read_b32 v35, v15 offset:0
    ds_read_b32 v36,   v16 offset:0
    ds_read_b32 v37, v17 offset:0
    v_lshlrev_b32_e32 v30, 2, v3
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v3
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v3
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v3
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s66
    v_mov_b32_e32 v13, s67
    v_mov_b32_e32 v24, s70
    v_mov_b32_e32 v25, s71
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[26:27], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[28:29], a[0:3]
    ds_read_b32 v8,   v30 offset:0
    ds_read_b32 v9, v31 offset:0
    ds_read_b32 v10,   v32 offset:0
    ds_read_b32 v11, v33 offset:0
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s72
    v_mov_b32_e32 v13, s73
    v_mov_b32_e32 v24, s76
    v_mov_b32_e32 v25, s77
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[34:35], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[36:37], a[0:3]
    s_waitcnt lgkmcnt(0)
    s_load_dwordx16 s[80:95], s[56:57], 64
    v_mov_b32_e32 v12, s74
    v_mov_b32_e32 v13, s75
    v_mov_b32_e32 v24, s78
    v_mov_b32_e32 v25, s79
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_mov_b32_e32 v22, v46
    global_load_dwordx2 v[0:1], v[52:53], off offset:1536 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:1792 slc
    global_load_ubyte v44, v[54:55], off offset:96
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v45
    v_lshlrev_b32_e32 v14, 2, v4
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v4
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v4
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v4
    v_and_b32_e32 v17, s55, v17
    v_lshlrev_b32_e32 v30, 2, v6
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v6
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v6
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v6
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v14 offset:0
    ds_read_b32 v9, v15 offset:0
    ds_read_b32 v10,   v16 offset:0
    ds_read_b32 v11, v17 offset:0
    ds_read_b32 v26,   v30 offset:0
    ds_read_b32 v27, v31 offset:0
    ds_read_b32 v28,   v32 offset:0
    ds_read_b32 v29, v33 offset:0
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v22, v20
    v_lshlrev_b32_e32 v14, 2, v5
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v5
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v5
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v5
    v_and_b32_e32 v17, s55, v17
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s80
    v_mov_b32_e32 v13, s81
    v_mov_b32_e32 v24, s84
    v_mov_b32_e32 v25, s85
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    ds_read_b32 v34,   v14 offset:0
    ds_read_b32 v35, v15 offset:0
    ds_read_b32 v36,   v16 offset:0
    ds_read_b32 v37, v17 offset:0
    v_lshlrev_b32_e32 v30, 2, v7
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v7
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v7
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v7
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s82
    v_mov_b32_e32 v13, s83
    v_mov_b32_e32 v24, s86
    v_mov_b32_e32 v25, s87
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[26:27], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[28:29], a[4:7]
    ds_read_b32 v8,   v30 offset:0
    ds_read_b32 v9, v31 offset:0
    ds_read_b32 v10,   v32 offset:0
    ds_read_b32 v11, v33 offset:0
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s88
    v_mov_b32_e32 v13, s89
    v_mov_b32_e32 v24, s92
    v_mov_b32_e32 v25, s93
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[34:35], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[36:37], a[4:7]
    s_waitcnt lgkmcnt(0)
    s_load_dwordx16 s[64:79], s[56:57], 128
    v_mov_b32_e32 v12, s90
    v_mov_b32_e32 v13, s91
    v_mov_b32_e32 v24, s94
    v_mov_b32_e32 v25, s95
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_mov_b32_e32 v22, v46
    global_load_dwordx2 v[4:5], v[52:53], off offset:2048 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:2304 slc
    global_load_ubyte v45, v[54:55], off offset:128
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v21
    v_lshlrev_b32_e32 v14, 2, v38
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v38
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v38
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v38
    v_and_b32_e32 v17, s55, v17
    v_lshlrev_b32_e32 v30, 2, v40
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v40
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v40
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v40
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v14 offset:0
    ds_read_b32 v9, v15 offset:0
    ds_read_b32 v10,   v16 offset:0
    ds_read_b32 v11, v17 offset:0
    ds_read_b32 v26,   v30 offset:0
    ds_read_b32 v27, v31 offset:0
    ds_read_b32 v28,   v32 offset:0
    ds_read_b32 v29, v33 offset:0
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v20, v14, v22, v20
    v_lshlrev_b32_e32 v14, 2, v39
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v39
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v39
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v39
    v_and_b32_e32 v17, s55, v17
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s64
    v_mov_b32_e32 v13, s65
    v_mov_b32_e32 v24, s68
    v_mov_b32_e32 v25, s69
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    ds_read_b32 v34,   v14 offset:0
    ds_read_b32 v35, v15 offset:0
    ds_read_b32 v36,   v16 offset:0
    ds_read_b32 v37, v17 offset:0
    v_lshlrev_b32_e32 v30, 2, v41
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v41
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v41
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v41
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s66
    v_mov_b32_e32 v13, s67
    v_mov_b32_e32 v24, s70
    v_mov_b32_e32 v25, s71
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[26:27], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[28:29], a[0:3]
    ds_read_b32 v8,   v30 offset:0
    ds_read_b32 v9, v31 offset:0
    ds_read_b32 v10,   v32 offset:0
    ds_read_b32 v11, v33 offset:0
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s72
    v_mov_b32_e32 v13, s73
    v_mov_b32_e32 v24, s76
    v_mov_b32_e32 v25, s77
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[34:35], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[36:37], a[0:3]
    s_waitcnt lgkmcnt(0)
    s_load_dwordx16 s[80:95], s[56:57], 192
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
    global_load_ubyte v21, v[54:55], off offset:32
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v44
    v_lshlrev_b32_e32 v14, 2, v0
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v0
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v0
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v0
    v_and_b32_e32 v17, s55, v17
    v_lshlrev_b32_e32 v30, 2, v2
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v2
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v2
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v2
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v14 offset:0
    ds_read_b32 v9, v15 offset:0
    ds_read_b32 v10,   v16 offset:0
    ds_read_b32 v11, v17 offset:0
    ds_read_b32 v26,   v30 offset:0
    ds_read_b32 v27, v31 offset:0
    ds_read_b32 v28,   v32 offset:0
    ds_read_b32 v29, v33 offset:0
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v22, v20
    v_lshlrev_b32_e32 v14, 2, v1
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v1
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v1
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v1
    v_and_b32_e32 v17, s55, v17
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s80
    v_mov_b32_e32 v13, s81
    v_mov_b32_e32 v24, s84
    v_mov_b32_e32 v25, s85
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    ds_read_b32 v34,   v14 offset:0
    ds_read_b32 v35, v15 offset:0
    ds_read_b32 v36,   v16 offset:0
    ds_read_b32 v37, v17 offset:0
    v_lshlrev_b32_e32 v30, 2, v3
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v3
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v3
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v3
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s82
    v_mov_b32_e32 v13, s83
    v_mov_b32_e32 v24, s86
    v_mov_b32_e32 v25, s87
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[26:27], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[28:29], a[4:7]
    ds_read_b32 v8,   v30 offset:0
    ds_read_b32 v9, v31 offset:0
    ds_read_b32 v10,   v32 offset:0
    ds_read_b32 v11, v33 offset:0
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s88
    v_mov_b32_e32 v13, s89
    v_mov_b32_e32 v24, s92
    v_mov_b32_e32 v25, s93
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[34:35], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[36:37], a[4:7]
    s_waitcnt lgkmcnt(0)
    s_load_dwordx16 s[64:79], s[56:57], 256
    v_mov_b32_e32 v12, s90
    v_mov_b32_e32 v13, s91
    v_mov_b32_e32 v24, s94
    v_mov_b32_e32 v25, s95
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_mov_b32_e32 v22, v46
    global_load_dwordx2 v[0:1], v[52:53], off offset:1024 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:1280 slc
    global_load_ubyte v44, v[54:55], off offset:64
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v45
    v_lshlrev_b32_e32 v14, 2, v4
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v4
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v4
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v4
    v_and_b32_e32 v17, s55, v17
    v_lshlrev_b32_e32 v30, 2, v6
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v6
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v6
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v6
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v14 offset:0
    ds_read_b32 v9, v15 offset:0
    ds_read_b32 v10,   v16 offset:0
    ds_read_b32 v11, v17 offset:0
    ds_read_b32 v26,   v30 offset:0
    ds_read_b32 v27, v31 offset:0
    ds_read_b32 v28,   v32 offset:0
    ds_read_b32 v29, v33 offset:0
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v20, v14, v22, v20
    v_lshlrev_b32_e32 v14, 2, v5
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v5
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v5
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v5
    v_and_b32_e32 v17, s55, v17
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s64
    v_mov_b32_e32 v13, s65
    v_mov_b32_e32 v24, s68
    v_mov_b32_e32 v25, s69
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    ds_read_b32 v34,   v14 offset:0
    ds_read_b32 v35, v15 offset:0
    ds_read_b32 v36,   v16 offset:0
    ds_read_b32 v37, v17 offset:0
    v_lshlrev_b32_e32 v30, 2, v7
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v7
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v7
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v7
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s66
    v_mov_b32_e32 v13, s67
    v_mov_b32_e32 v24, s70
    v_mov_b32_e32 v25, s71
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[26:27], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[28:29], a[0:3]
    ds_read_b32 v8,   v30 offset:0
    ds_read_b32 v9, v31 offset:0
    ds_read_b32 v10,   v32 offset:0
    ds_read_b32 v11, v33 offset:0
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s72
    v_mov_b32_e32 v13, s73
    v_mov_b32_e32 v24, s76
    v_mov_b32_e32 v25, s77
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[34:35], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[36:37], a[0:3]
    s_waitcnt lgkmcnt(0)
    s_load_dwordx16 s[80:95], s[56:57], 320
    v_mov_b32_e32 v12, s74
    v_mov_b32_e32 v13, s75
    v_mov_b32_e32 v24, s78
    v_mov_b32_e32 v25, s79
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_mov_b32_e32 v22, v46
    global_load_dwordx2 v[4:5], v[52:53], off offset:1536 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:1792 slc
    global_load_ubyte v45, v[54:55], off offset:96
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v21
    v_lshlrev_b32_e32 v14, 2, v38
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v38
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v38
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v38
    v_and_b32_e32 v17, s55, v17
    v_lshlrev_b32_e32 v30, 2, v40
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v40
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v40
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v40
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v14 offset:0
    ds_read_b32 v9, v15 offset:0
    ds_read_b32 v10,   v16 offset:0
    ds_read_b32 v11, v17 offset:0
    ds_read_b32 v26,   v30 offset:0
    ds_read_b32 v27, v31 offset:0
    ds_read_b32 v28,   v32 offset:0
    ds_read_b32 v29, v33 offset:0
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v22, v20
    v_lshlrev_b32_e32 v14, 2, v39
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v39
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v39
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v39
    v_and_b32_e32 v17, s55, v17
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s80
    v_mov_b32_e32 v13, s81
    v_mov_b32_e32 v24, s84
    v_mov_b32_e32 v25, s85
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    ds_read_b32 v34,   v14 offset:0
    ds_read_b32 v35, v15 offset:0
    ds_read_b32 v36,   v16 offset:0
    ds_read_b32 v37, v17 offset:0
    v_lshlrev_b32_e32 v30, 2, v41
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v41
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v41
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v41
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s82
    v_mov_b32_e32 v13, s83
    v_mov_b32_e32 v24, s86
    v_mov_b32_e32 v25, s87
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[26:27], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[28:29], a[4:7]
    ds_read_b32 v8,   v30 offset:0
    ds_read_b32 v9, v31 offset:0
    ds_read_b32 v10,   v32 offset:0
    ds_read_b32 v11, v33 offset:0
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s88
    v_mov_b32_e32 v13, s89
    v_mov_b32_e32 v24, s92
    v_mov_b32_e32 v25, s93
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[34:35], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[36:37], a[4:7]
    s_waitcnt lgkmcnt(0)
    s_load_dwordx16 s[64:79], s[56:57], 384
    v_mov_b32_e32 v12, s90
    v_mov_b32_e32 v13, s91
    v_mov_b32_e32 v24, s94
    v_mov_b32_e32 v25, s95
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_mov_b32_e32 v22, v46
    global_load_dwordx2 v[38:39], v[52:53], off offset:2048 slc
    global_load_dwordx2 v[40:41], v[52:53], off offset:2304 slc
    global_load_ubyte v21, v[54:55], off offset:128
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v44
    v_lshlrev_b32_e32 v14, 2, v0
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v0
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v0
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v0
    v_and_b32_e32 v17, s55, v17
    v_lshlrev_b32_e32 v30, 2, v2
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v2
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v2
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v2
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v14 offset:0
    ds_read_b32 v9, v15 offset:0
    ds_read_b32 v10,   v16 offset:0
    ds_read_b32 v11, v17 offset:0
    ds_read_b32 v26,   v30 offset:0
    ds_read_b32 v27, v31 offset:0
    ds_read_b32 v28,   v32 offset:0
    ds_read_b32 v29, v33 offset:0
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v20, v14, v22, v20
    v_lshlrev_b32_e32 v14, 2, v1
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v1
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v1
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v1
    v_and_b32_e32 v17, s55, v17
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s64
    v_mov_b32_e32 v13, s65
    v_mov_b32_e32 v24, s68
    v_mov_b32_e32 v25, s69
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    ds_read_b32 v34,   v14 offset:0
    ds_read_b32 v35, v15 offset:0
    ds_read_b32 v36,   v16 offset:0
    ds_read_b32 v37, v17 offset:0
    v_lshlrev_b32_e32 v30, 2, v3
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v3
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v3
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v3
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s66
    v_mov_b32_e32 v13, s67
    v_mov_b32_e32 v24, s70
    v_mov_b32_e32 v25, s71
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[26:27], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[28:29], a[0:3]
    ds_read_b32 v8,   v30 offset:0
    ds_read_b32 v9, v31 offset:0
    ds_read_b32 v10,   v32 offset:0
    ds_read_b32 v11, v33 offset:0
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s72
    v_mov_b32_e32 v13, s73
    v_mov_b32_e32 v24, s76
    v_mov_b32_e32 v25, s77
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[34:35], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[36:37], a[0:3]
    s_waitcnt lgkmcnt(0)
    s_load_dwordx16 s[80:95], s[56:57], 448
    v_mov_b32_e32 v12, s74
    v_mov_b32_e32 v13, s75
    v_mov_b32_e32 v24, s78
    v_mov_b32_e32 v25, s79
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    v_mov_b32_e32 v22, v46
    s_waitcnt vmcnt(3)
    v_lshlrev_b32_e32 v46, 23, v45
    v_lshlrev_b32_e32 v14, 2, v4
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v4
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v4
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v4
    v_and_b32_e32 v17, s55, v17
    v_lshlrev_b32_e32 v30, 2, v6
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v6
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v6
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v6
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v14 offset:0
    ds_read_b32 v9, v15 offset:0
    ds_read_b32 v10,   v16 offset:0
    ds_read_b32 v11, v17 offset:0
    ds_read_b32 v26,   v30 offset:0
    ds_read_b32 v27, v31 offset:0
    ds_read_b32 v28,   v32 offset:0
    ds_read_b32 v29, v33 offset:0
    v_accvgpr_read_b32 v14, a0
    v_fma_f32 v20, v14, v22, v20
    v_lshlrev_b32_e32 v14, 2, v5
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v5
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v5
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v5
    v_and_b32_e32 v17, s55, v17
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s80
    v_mov_b32_e32 v13, s81
    v_mov_b32_e32 v24, s84
    v_mov_b32_e32 v25, s85
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    ds_read_b32 v34,   v14 offset:0
    ds_read_b32 v35, v15 offset:0
    ds_read_b32 v36,   v16 offset:0
    ds_read_b32 v37, v17 offset:0
    v_lshlrev_b32_e32 v30, 2, v7
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v7
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v7
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v7
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s82
    v_mov_b32_e32 v13, s83
    v_mov_b32_e32 v24, s86
    v_mov_b32_e32 v25, s87
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[26:27], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[28:29], a[4:7]
    ds_read_b32 v8,   v30 offset:0
    ds_read_b32 v9, v31 offset:0
    ds_read_b32 v10,   v32 offset:0
    ds_read_b32 v11, v33 offset:0
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s88
    v_mov_b32_e32 v13, s89
    v_mov_b32_e32 v24, s92
    v_mov_b32_e32 v25, s93
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[34:35], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[36:37], a[4:7]
    s_waitcnt lgkmcnt(0)
    s_load_dwordx16 s[64:79], s[56:57], 512
    v_mov_b32_e32 v12, s90
    v_mov_b32_e32 v13, s91
    v_mov_b32_e32 v24, s94
    v_mov_b32_e32 v25, s95
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7]
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[24:25], v[10:11], a[4:7]
    v_mov_b32_e32 v22, v46
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v46, 23, v21
    v_lshlrev_b32_e32 v14, 2, v38
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v38
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v38
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v38
    v_and_b32_e32 v17, s55, v17
    v_lshlrev_b32_e32 v30, 2, v40
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v40
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v40
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v40
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v14 offset:0
    ds_read_b32 v9, v15 offset:0
    ds_read_b32 v10,   v16 offset:0
    ds_read_b32 v11, v17 offset:0
    ds_read_b32 v26,   v30 offset:0
    ds_read_b32 v27, v31 offset:0
    ds_read_b32 v28,   v32 offset:0
    ds_read_b32 v29, v33 offset:0
    v_accvgpr_read_b32 v14, a4
    v_fma_f32 v20, v14, v22, v20
    v_lshlrev_b32_e32 v14, 2, v39
    v_and_b32_e32 v14, s55, v14
    v_lshrrev_b32_e32 v15, 6, v39
    v_and_b32_e32 v15, s55, v15
    v_lshrrev_b32_e32 v16, 14, v39
    v_and_b32_e32 v16, s55, v16
    v_lshrrev_b32_e32 v17, 22, v39
    v_and_b32_e32 v17, s55, v17
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s64
    v_mov_b32_e32 v13, s65
    v_mov_b32_e32 v24, s68
    v_mov_b32_e32 v25, s69
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], 0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[10:11], a[0:3]
    ds_read_b32 v34,   v14 offset:0
    ds_read_b32 v35, v15 offset:0
    ds_read_b32 v36,   v16 offset:0
    ds_read_b32 v37, v17 offset:0
    v_lshlrev_b32_e32 v30, 2, v41
    v_and_b32_e32 v30, s55, v30
    v_lshrrev_b32_e32 v31, 6, v41
    v_and_b32_e32 v31, s55, v31
    v_lshrrev_b32_e32 v32, 14, v41
    v_and_b32_e32 v32, s55, v32
    v_lshrrev_b32_e32 v33, 22, v41
    v_and_b32_e32 v33, s55, v33
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s66
    v_mov_b32_e32 v13, s67
    v_mov_b32_e32 v24, s70
    v_mov_b32_e32 v25, s71
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[26:27], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[28:29], a[0:3]
    ds_read_b32 v8,   v30 offset:0
    ds_read_b32 v9, v31 offset:0
    ds_read_b32 v10,   v32 offset:0
    ds_read_b32 v11, v33 offset:0
    s_waitcnt lgkmcnt(4)
    v_mov_b32_e32 v12, s72
    v_mov_b32_e32 v13, s73
    v_mov_b32_e32 v24, s76
    v_mov_b32_e32 v25, s77
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[34:35], a[0:3]
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[24:25], v[36:37], a[0:3]
    s_waitcnt lgkmcnt(0)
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
    v_lshlrev_b32_e32 v2, 2, v49
    v_mul_f32_e32 v20, s59, v20
    global_atomic_add_f32 v2, v20, s[60:61]
    s_branch .Lexit
.Lg2_cnt_gt1:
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
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    s_mov_b32 s42, s37
    s_mul_i32 s44, s42, 576
    s_add_u32 s60, s8, s44
    s_addc_u32 s61, s9, 0
    s_add_u32 s42, s37, 1
    s_mul_i32 s44, s42, 576
    s_add_u32 s62, s8, s44
    s_addc_u32 s63, s9, 0
    s_mov_b64 s[66:67], s[60:61]
    s_mov_b64 s[70:71], s[60:61]
    s_mov_b64 s[74:75], s[60:61]
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lg2_ptrs_done
    s_add_u32 s42, s37, 2
    s_mul_i32 s44, s42, 576
    s_add_u32 s64, s8, s44
    s_addc_u32 s65, s9, 0
    s_cmp_gt_u32 s38, 3
    s_cbranch_scc0 .Lg2_ptrs_done
    s_add_u32 s42, s37, 3
    s_mul_i32 s44, s42, 576
    s_add_u32 s66, s8, s44
    s_addc_u32 s67, s9, 0
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lg2_ptrs_done
    s_add_u32 s42, s37, 4
    s_mul_i32 s44, s42, 576
    s_add_u32 s68, s8, s44
    s_addc_u32 s69, s9, 0
    s_cmp_gt_u32 s38, 5
    s_cbranch_scc0 .Lg2_ptrs_done
    s_add_u32 s42, s37, 5
    s_mul_i32 s44, s42, 576
    s_add_u32 s70, s8, s44
    s_addc_u32 s71, s9, 0
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lg2_ptrs_done
    s_add_u32 s42, s37, 6
    s_mul_i32 s44, s42, 576
    s_add_u32 s72, s8, s44
    s_addc_u32 s73, s9, 0
    s_cmp_gt_u32 s38, 7
    s_cbranch_scc0 .Lg2_ptrs_done
    s_add_u32 s42, s37, 7
    s_mul_i32 s44, s42, 576
    s_add_u32 s74, s8, s44
    s_addc_u32 s75, s9, 0
.Lg2_ptrs_done:
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc1 .Lg2_cnt_58
    v_accvgpr_write_b32 a4, v20
    v_accvgpr_write_b32 a5, v20
    v_accvgpr_write_b32 a6, v20
    v_accvgpr_write_b32 a7, v20
    v_mov_b32_e32 v24, 0
    global_load_dwordx2 v[38:39], v[52:53], off offset:1024 slc
    global_load_dwordx2 v[40:41], v[52:53], off offset:1280 slc
    global_load_ubyte v47, v[54:55], off offset:64
    s_load_dwordx16 s[80:95], s[60:61], 0
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v12, s88, 0
    v_writelane_b32 v13, s89, 0
    v_writelane_b32 v14, s90, 0
    v_writelane_b32 v15, s91, 0
    v_writelane_b32 v16, s92, 0
    v_writelane_b32 v17, s93, 0
    v_writelane_b32 v18, s94, 0
    v_writelane_b32 v19, s95, 0
    s_load_dwordx16 s[80:95], s[62:63], 0
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 1
    v_writelane_b32 v29, s81, 1
    v_writelane_b32 v30, s82, 1
    v_writelane_b32 v31, s83, 1
    v_writelane_b32 v32, s84, 1
    v_writelane_b32 v33, s85, 1
    v_writelane_b32 v34, s86, 1
    v_writelane_b32 v35, s87, 1
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lc24_g2c0_xok
    s_load_dwordx16 s[80:95], s[64:65], 0
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v12, s88, 2
    v_writelane_b32 v13, s89, 2
    v_writelane_b32 v14, s90, 2
    v_writelane_b32 v15, s91, 2
    v_writelane_b32 v16, s92, 2
    v_writelane_b32 v17, s93, 2
    v_writelane_b32 v18, s94, 2
    v_writelane_b32 v19, s95, 2
    s_cmp_gt_u32 s38, 3
    s_cbranch_scc0 .Lc24_g2c0_xok
    s_load_dwordx16 s[80:95], s[66:67], 0
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 3
    v_writelane_b32 v29, s81, 3
    v_writelane_b32 v30, s82, 3
    v_writelane_b32 v31, s83, 3
    v_writelane_b32 v32, s84, 3
    v_writelane_b32 v33, s85, 3
    v_writelane_b32 v34, s86, 3
    v_writelane_b32 v35, s87, 3
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lc24_g2c0_xok:
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v44
    v_lshlrev_b32_e32 v36, 2, v0
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v0
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v0
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v0
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v2
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v2
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v2
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v2
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    v_lshlrev_b32_e32 v25, 2, v1
    v_and_b32_e32 v25, s55, v25
    v_lshrrev_b32_e32 v26, 6, v1
    v_and_b32_e32 v26, s55, v26
    v_lshrrev_b32_e32 v27, 14, v1
    v_and_b32_e32 v27, s55, v27
    v_lshrrev_b32_e32 v48, 22, v1
    v_and_b32_e32 v48, s55, v48
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v25 offset:0
    ds_read_b32 v9, v26 offset:0
    ds_read_b32 v10,   v27 offset:0
    ds_read_b32 v11, v48 offset:0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    v_lshlrev_b32_e32 v36, 2, v3
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v3
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v3
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v3
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[16:17], v[10:11], a[0:3] cbsz:4
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[14:15], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[18:19], v[42:43], a[0:3] cbsz:4
    v_mov_b32_e32 v24, v46
    global_load_dwordx2 v[0:1], v[52:53], off offset:1536 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:1792 slc
    global_load_ubyte v44, v[54:55], off offset:96
    s_load_dwordx16 s[80:95], s[60:61], 64
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v12, s88, 0
    v_writelane_b32 v13, s89, 0
    v_writelane_b32 v14, s90, 0
    v_writelane_b32 v15, s91, 0
    v_writelane_b32 v16, s92, 0
    v_writelane_b32 v17, s93, 0
    v_writelane_b32 v18, s94, 0
    v_writelane_b32 v19, s95, 0
    s_load_dwordx16 s[80:95], s[62:63], 64
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v24, v20
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v24, v21
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v24, v22
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v24, v23
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 1
    v_writelane_b32 v29, s81, 1
    v_writelane_b32 v30, s82, 1
    v_writelane_b32 v31, s83, 1
    v_writelane_b32 v32, s84, 1
    v_writelane_b32 v33, s85, 1
    v_writelane_b32 v34, s86, 1
    v_writelane_b32 v35, s87, 1
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lc24_g2c1_xok
    s_load_dwordx16 s[80:95], s[64:65], 64
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v12, s88, 2
    v_writelane_b32 v13, s89, 2
    v_writelane_b32 v14, s90, 2
    v_writelane_b32 v15, s91, 2
    v_writelane_b32 v16, s92, 2
    v_writelane_b32 v17, s93, 2
    v_writelane_b32 v18, s94, 2
    v_writelane_b32 v19, s95, 2
    s_cmp_gt_u32 s38, 3
    s_cbranch_scc0 .Lc24_g2c1_xok
    s_load_dwordx16 s[80:95], s[66:67], 64
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 3
    v_writelane_b32 v29, s81, 3
    v_writelane_b32 v30, s82, 3
    v_writelane_b32 v31, s83, 3
    v_writelane_b32 v32, s84, 3
    v_writelane_b32 v33, s85, 3
    v_writelane_b32 v34, s86, 3
    v_writelane_b32 v35, s87, 3
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lc24_g2c1_xok:
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v45
    v_lshlrev_b32_e32 v36, 2, v4
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v4
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v4
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v4
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v6
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v6
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v6
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v6
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[10:11], a[4:7] cbsz:4
    v_lshlrev_b32_e32 v25, 2, v5
    v_and_b32_e32 v25, s55, v25
    v_lshrrev_b32_e32 v26, 6, v5
    v_and_b32_e32 v26, s55, v26
    v_lshrrev_b32_e32 v27, 14, v5
    v_and_b32_e32 v27, s55, v27
    v_lshrrev_b32_e32 v48, 22, v5
    v_and_b32_e32 v48, s55, v48
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v25 offset:0
    ds_read_b32 v9, v26 offset:0
    ds_read_b32 v10,   v27 offset:0
    ds_read_b32 v11, v48 offset:0
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[30:31], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[42:43], a[4:7] cbsz:4
    v_lshlrev_b32_e32 v36, 2, v7
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v7
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v7
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v7
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
    v_mov_b32_e32 v24, v46
    global_load_dwordx2 v[4:5], v[52:53], off offset:2048 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:2304 slc
    global_load_ubyte v45, v[54:55], off offset:128
    s_load_dwordx16 s[80:95], s[60:61], 128
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v12, s88, 0
    v_writelane_b32 v13, s89, 0
    v_writelane_b32 v14, s90, 0
    v_writelane_b32 v15, s91, 0
    v_writelane_b32 v16, s92, 0
    v_writelane_b32 v17, s93, 0
    v_writelane_b32 v18, s94, 0
    v_writelane_b32 v19, s95, 0
    s_load_dwordx16 s[80:95], s[62:63], 128
    v_accvgpr_read_b32 v36, a4
    v_fma_f32 v20, v36, v24, v20
    v_accvgpr_read_b32 v36, a5
    v_fma_f32 v21, v36, v24, v21
    v_accvgpr_read_b32 v36, a6
    v_fma_f32 v22, v36, v24, v22
    v_accvgpr_read_b32 v36, a7
    v_fma_f32 v23, v36, v24, v23
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 1
    v_writelane_b32 v29, s81, 1
    v_writelane_b32 v30, s82, 1
    v_writelane_b32 v31, s83, 1
    v_writelane_b32 v32, s84, 1
    v_writelane_b32 v33, s85, 1
    v_writelane_b32 v34, s86, 1
    v_writelane_b32 v35, s87, 1
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lc24_g2c2_xok
    s_load_dwordx16 s[80:95], s[64:65], 128
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v12, s88, 2
    v_writelane_b32 v13, s89, 2
    v_writelane_b32 v14, s90, 2
    v_writelane_b32 v15, s91, 2
    v_writelane_b32 v16, s92, 2
    v_writelane_b32 v17, s93, 2
    v_writelane_b32 v18, s94, 2
    v_writelane_b32 v19, s95, 2
    s_cmp_gt_u32 s38, 3
    s_cbranch_scc0 .Lc24_g2c2_xok
    s_load_dwordx16 s[80:95], s[66:67], 128
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 3
    v_writelane_b32 v29, s81, 3
    v_writelane_b32 v30, s82, 3
    v_writelane_b32 v31, s83, 3
    v_writelane_b32 v32, s84, 3
    v_writelane_b32 v33, s85, 3
    v_writelane_b32 v34, s86, 3
    v_writelane_b32 v35, s87, 3
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lc24_g2c2_xok:
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v47
    v_lshlrev_b32_e32 v36, 2, v38
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v38
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v38
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v38
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v40
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v40
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v40
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v40
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    v_lshlrev_b32_e32 v25, 2, v39
    v_and_b32_e32 v25, s55, v25
    v_lshrrev_b32_e32 v26, 6, v39
    v_and_b32_e32 v26, s55, v26
    v_lshrrev_b32_e32 v27, 14, v39
    v_and_b32_e32 v27, s55, v27
    v_lshrrev_b32_e32 v48, 22, v39
    v_and_b32_e32 v48, s55, v48
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v25 offset:0
    ds_read_b32 v9, v26 offset:0
    ds_read_b32 v10,   v27 offset:0
    ds_read_b32 v11, v48 offset:0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    v_lshlrev_b32_e32 v36, 2, v41
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v41
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v41
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v41
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[16:17], v[10:11], a[0:3] cbsz:4
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[14:15], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[18:19], v[42:43], a[0:3] cbsz:4
    v_mov_b32_e32 v24, v46
    v_add_co_u32_e32 v52, vcc, 2048, v52
    v_addc_co_u32_e32 v53, vcc, 0, v53, vcc
    v_add_co_u32_e32 v54, vcc, 128, v54
    v_addc_co_u32_e32 v55, vcc, 0, v55, vcc
    global_load_dwordx2 v[38:39], v[52:53], off offset:512 slc
    global_load_dwordx2 v[40:41], v[52:53], off offset:768 slc
    global_load_ubyte v47, v[54:55], off offset:32
    s_load_dwordx16 s[80:95], s[60:61], 192
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v12, s88, 0
    v_writelane_b32 v13, s89, 0
    v_writelane_b32 v14, s90, 0
    v_writelane_b32 v15, s91, 0
    v_writelane_b32 v16, s92, 0
    v_writelane_b32 v17, s93, 0
    v_writelane_b32 v18, s94, 0
    v_writelane_b32 v19, s95, 0
    s_load_dwordx16 s[80:95], s[62:63], 192
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v24, v20
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v24, v21
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v24, v22
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v24, v23
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 1
    v_writelane_b32 v29, s81, 1
    v_writelane_b32 v30, s82, 1
    v_writelane_b32 v31, s83, 1
    v_writelane_b32 v32, s84, 1
    v_writelane_b32 v33, s85, 1
    v_writelane_b32 v34, s86, 1
    v_writelane_b32 v35, s87, 1
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lc24_g2c3_xok
    s_load_dwordx16 s[80:95], s[64:65], 192
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v12, s88, 2
    v_writelane_b32 v13, s89, 2
    v_writelane_b32 v14, s90, 2
    v_writelane_b32 v15, s91, 2
    v_writelane_b32 v16, s92, 2
    v_writelane_b32 v17, s93, 2
    v_writelane_b32 v18, s94, 2
    v_writelane_b32 v19, s95, 2
    s_cmp_gt_u32 s38, 3
    s_cbranch_scc0 .Lc24_g2c3_xok
    s_load_dwordx16 s[80:95], s[66:67], 192
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 3
    v_writelane_b32 v29, s81, 3
    v_writelane_b32 v30, s82, 3
    v_writelane_b32 v31, s83, 3
    v_writelane_b32 v32, s84, 3
    v_writelane_b32 v33, s85, 3
    v_writelane_b32 v34, s86, 3
    v_writelane_b32 v35, s87, 3
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lc24_g2c3_xok:
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v44
    v_lshlrev_b32_e32 v36, 2, v0
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v0
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v0
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v0
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v2
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v2
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v2
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v2
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[10:11], a[4:7] cbsz:4
    v_lshlrev_b32_e32 v25, 2, v1
    v_and_b32_e32 v25, s55, v25
    v_lshrrev_b32_e32 v26, 6, v1
    v_and_b32_e32 v26, s55, v26
    v_lshrrev_b32_e32 v27, 14, v1
    v_and_b32_e32 v27, s55, v27
    v_lshrrev_b32_e32 v48, 22, v1
    v_and_b32_e32 v48, s55, v48
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v25 offset:0
    ds_read_b32 v9, v26 offset:0
    ds_read_b32 v10,   v27 offset:0
    ds_read_b32 v11, v48 offset:0
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[30:31], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[42:43], a[4:7] cbsz:4
    v_lshlrev_b32_e32 v36, 2, v3
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v3
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v3
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v3
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
    v_mov_b32_e32 v24, v46
    global_load_dwordx2 v[0:1], v[52:53], off offset:1024 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:1280 slc
    global_load_ubyte v44, v[54:55], off offset:64
    s_load_dwordx16 s[80:95], s[60:61], 256
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v12, s88, 0
    v_writelane_b32 v13, s89, 0
    v_writelane_b32 v14, s90, 0
    v_writelane_b32 v15, s91, 0
    v_writelane_b32 v16, s92, 0
    v_writelane_b32 v17, s93, 0
    v_writelane_b32 v18, s94, 0
    v_writelane_b32 v19, s95, 0
    s_load_dwordx16 s[80:95], s[62:63], 256
    v_accvgpr_read_b32 v36, a4
    v_fma_f32 v20, v36, v24, v20
    v_accvgpr_read_b32 v36, a5
    v_fma_f32 v21, v36, v24, v21
    v_accvgpr_read_b32 v36, a6
    v_fma_f32 v22, v36, v24, v22
    v_accvgpr_read_b32 v36, a7
    v_fma_f32 v23, v36, v24, v23
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 1
    v_writelane_b32 v29, s81, 1
    v_writelane_b32 v30, s82, 1
    v_writelane_b32 v31, s83, 1
    v_writelane_b32 v32, s84, 1
    v_writelane_b32 v33, s85, 1
    v_writelane_b32 v34, s86, 1
    v_writelane_b32 v35, s87, 1
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lc24_g2c4_xok
    s_load_dwordx16 s[80:95], s[64:65], 256
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v12, s88, 2
    v_writelane_b32 v13, s89, 2
    v_writelane_b32 v14, s90, 2
    v_writelane_b32 v15, s91, 2
    v_writelane_b32 v16, s92, 2
    v_writelane_b32 v17, s93, 2
    v_writelane_b32 v18, s94, 2
    v_writelane_b32 v19, s95, 2
    s_cmp_gt_u32 s38, 3
    s_cbranch_scc0 .Lc24_g2c4_xok
    s_load_dwordx16 s[80:95], s[66:67], 256
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 3
    v_writelane_b32 v29, s81, 3
    v_writelane_b32 v30, s82, 3
    v_writelane_b32 v31, s83, 3
    v_writelane_b32 v32, s84, 3
    v_writelane_b32 v33, s85, 3
    v_writelane_b32 v34, s86, 3
    v_writelane_b32 v35, s87, 3
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lc24_g2c4_xok:
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v45
    v_lshlrev_b32_e32 v36, 2, v4
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v4
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v4
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v4
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v6
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v6
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v6
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v6
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    v_lshlrev_b32_e32 v25, 2, v5
    v_and_b32_e32 v25, s55, v25
    v_lshrrev_b32_e32 v26, 6, v5
    v_and_b32_e32 v26, s55, v26
    v_lshrrev_b32_e32 v27, 14, v5
    v_and_b32_e32 v27, s55, v27
    v_lshrrev_b32_e32 v48, 22, v5
    v_and_b32_e32 v48, s55, v48
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v25 offset:0
    ds_read_b32 v9, v26 offset:0
    ds_read_b32 v10,   v27 offset:0
    ds_read_b32 v11, v48 offset:0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    v_lshlrev_b32_e32 v36, 2, v7
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v7
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v7
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v7
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[16:17], v[10:11], a[0:3] cbsz:4
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[14:15], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[18:19], v[42:43], a[0:3] cbsz:4
    v_mov_b32_e32 v24, v46
    global_load_dwordx2 v[4:5], v[52:53], off offset:1536 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:1792 slc
    global_load_ubyte v45, v[54:55], off offset:96
    s_load_dwordx16 s[80:95], s[60:61], 320
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v12, s88, 0
    v_writelane_b32 v13, s89, 0
    v_writelane_b32 v14, s90, 0
    v_writelane_b32 v15, s91, 0
    v_writelane_b32 v16, s92, 0
    v_writelane_b32 v17, s93, 0
    v_writelane_b32 v18, s94, 0
    v_writelane_b32 v19, s95, 0
    s_load_dwordx16 s[80:95], s[62:63], 320
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v24, v20
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v24, v21
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v24, v22
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v24, v23
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 1
    v_writelane_b32 v29, s81, 1
    v_writelane_b32 v30, s82, 1
    v_writelane_b32 v31, s83, 1
    v_writelane_b32 v32, s84, 1
    v_writelane_b32 v33, s85, 1
    v_writelane_b32 v34, s86, 1
    v_writelane_b32 v35, s87, 1
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lc24_g2c5_xok
    s_load_dwordx16 s[80:95], s[64:65], 320
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v12, s88, 2
    v_writelane_b32 v13, s89, 2
    v_writelane_b32 v14, s90, 2
    v_writelane_b32 v15, s91, 2
    v_writelane_b32 v16, s92, 2
    v_writelane_b32 v17, s93, 2
    v_writelane_b32 v18, s94, 2
    v_writelane_b32 v19, s95, 2
    s_cmp_gt_u32 s38, 3
    s_cbranch_scc0 .Lc24_g2c5_xok
    s_load_dwordx16 s[80:95], s[66:67], 320
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 3
    v_writelane_b32 v29, s81, 3
    v_writelane_b32 v30, s82, 3
    v_writelane_b32 v31, s83, 3
    v_writelane_b32 v32, s84, 3
    v_writelane_b32 v33, s85, 3
    v_writelane_b32 v34, s86, 3
    v_writelane_b32 v35, s87, 3
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lc24_g2c5_xok:
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v47
    v_lshlrev_b32_e32 v36, 2, v38
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v38
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v38
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v38
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v40
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v40
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v40
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v40
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[10:11], a[4:7] cbsz:4
    v_lshlrev_b32_e32 v25, 2, v39
    v_and_b32_e32 v25, s55, v25
    v_lshrrev_b32_e32 v26, 6, v39
    v_and_b32_e32 v26, s55, v26
    v_lshrrev_b32_e32 v27, 14, v39
    v_and_b32_e32 v27, s55, v27
    v_lshrrev_b32_e32 v48, 22, v39
    v_and_b32_e32 v48, s55, v48
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v25 offset:0
    ds_read_b32 v9, v26 offset:0
    ds_read_b32 v10,   v27 offset:0
    ds_read_b32 v11, v48 offset:0
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[30:31], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[42:43], a[4:7] cbsz:4
    v_lshlrev_b32_e32 v36, 2, v41
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v41
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v41
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v41
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
    v_mov_b32_e32 v24, v46
    global_load_dwordx2 v[38:39], v[52:53], off offset:2048 slc
    global_load_dwordx2 v[40:41], v[52:53], off offset:2304 slc
    global_load_ubyte v47, v[54:55], off offset:128
    s_load_dwordx16 s[80:95], s[60:61], 384
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v12, s88, 0
    v_writelane_b32 v13, s89, 0
    v_writelane_b32 v14, s90, 0
    v_writelane_b32 v15, s91, 0
    v_writelane_b32 v16, s92, 0
    v_writelane_b32 v17, s93, 0
    v_writelane_b32 v18, s94, 0
    v_writelane_b32 v19, s95, 0
    s_load_dwordx16 s[80:95], s[62:63], 384
    v_accvgpr_read_b32 v36, a4
    v_fma_f32 v20, v36, v24, v20
    v_accvgpr_read_b32 v36, a5
    v_fma_f32 v21, v36, v24, v21
    v_accvgpr_read_b32 v36, a6
    v_fma_f32 v22, v36, v24, v22
    v_accvgpr_read_b32 v36, a7
    v_fma_f32 v23, v36, v24, v23
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 1
    v_writelane_b32 v29, s81, 1
    v_writelane_b32 v30, s82, 1
    v_writelane_b32 v31, s83, 1
    v_writelane_b32 v32, s84, 1
    v_writelane_b32 v33, s85, 1
    v_writelane_b32 v34, s86, 1
    v_writelane_b32 v35, s87, 1
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lc24_g2c6_xok
    s_load_dwordx16 s[80:95], s[64:65], 384
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v12, s88, 2
    v_writelane_b32 v13, s89, 2
    v_writelane_b32 v14, s90, 2
    v_writelane_b32 v15, s91, 2
    v_writelane_b32 v16, s92, 2
    v_writelane_b32 v17, s93, 2
    v_writelane_b32 v18, s94, 2
    v_writelane_b32 v19, s95, 2
    s_cmp_gt_u32 s38, 3
    s_cbranch_scc0 .Lc24_g2c6_xok
    s_load_dwordx16 s[80:95], s[66:67], 384
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 3
    v_writelane_b32 v29, s81, 3
    v_writelane_b32 v30, s82, 3
    v_writelane_b32 v31, s83, 3
    v_writelane_b32 v32, s84, 3
    v_writelane_b32 v33, s85, 3
    v_writelane_b32 v34, s86, 3
    v_writelane_b32 v35, s87, 3
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lc24_g2c6_xok:
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v44
    v_lshlrev_b32_e32 v36, 2, v0
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v0
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v0
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v0
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v2
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v2
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v2
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v2
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    v_lshlrev_b32_e32 v25, 2, v1
    v_and_b32_e32 v25, s55, v25
    v_lshrrev_b32_e32 v26, 6, v1
    v_and_b32_e32 v26, s55, v26
    v_lshrrev_b32_e32 v27, 14, v1
    v_and_b32_e32 v27, s55, v27
    v_lshrrev_b32_e32 v48, 22, v1
    v_and_b32_e32 v48, s55, v48
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v25 offset:0
    ds_read_b32 v9, v26 offset:0
    ds_read_b32 v10,   v27 offset:0
    ds_read_b32 v11, v48 offset:0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    v_lshlrev_b32_e32 v36, 2, v3
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v3
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v3
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v3
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[16:17], v[10:11], a[0:3] cbsz:4
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[14:15], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[18:19], v[42:43], a[0:3] cbsz:4
    v_mov_b32_e32 v24, v46
    s_load_dwordx16 s[80:95], s[60:61], 448
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v12, s88, 0
    v_writelane_b32 v13, s89, 0
    v_writelane_b32 v14, s90, 0
    v_writelane_b32 v15, s91, 0
    v_writelane_b32 v16, s92, 0
    v_writelane_b32 v17, s93, 0
    v_writelane_b32 v18, s94, 0
    v_writelane_b32 v19, s95, 0
    s_load_dwordx16 s[80:95], s[62:63], 448
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v24, v20
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v24, v21
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v24, v22
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v24, v23
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 1
    v_writelane_b32 v29, s81, 1
    v_writelane_b32 v30, s82, 1
    v_writelane_b32 v31, s83, 1
    v_writelane_b32 v32, s84, 1
    v_writelane_b32 v33, s85, 1
    v_writelane_b32 v34, s86, 1
    v_writelane_b32 v35, s87, 1
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lc24_g2c7_xok
    s_load_dwordx16 s[80:95], s[64:65], 448
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v12, s88, 2
    v_writelane_b32 v13, s89, 2
    v_writelane_b32 v14, s90, 2
    v_writelane_b32 v15, s91, 2
    v_writelane_b32 v16, s92, 2
    v_writelane_b32 v17, s93, 2
    v_writelane_b32 v18, s94, 2
    v_writelane_b32 v19, s95, 2
    s_cmp_gt_u32 s38, 3
    s_cbranch_scc0 .Lc24_g2c7_xok
    s_load_dwordx16 s[80:95], s[66:67], 448
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 3
    v_writelane_b32 v29, s81, 3
    v_writelane_b32 v30, s82, 3
    v_writelane_b32 v31, s83, 3
    v_writelane_b32 v32, s84, 3
    v_writelane_b32 v33, s85, 3
    v_writelane_b32 v34, s86, 3
    v_writelane_b32 v35, s87, 3
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lc24_g2c7_xok:
    s_waitcnt vmcnt(3)
    v_lshlrev_b32_e32 v46, 23, v45
    v_lshlrev_b32_e32 v36, 2, v4
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v4
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v4
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v4
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v6
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v6
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v6
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v6
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[10:11], a[4:7] cbsz:4
    v_lshlrev_b32_e32 v25, 2, v5
    v_and_b32_e32 v25, s55, v25
    v_lshrrev_b32_e32 v26, 6, v5
    v_and_b32_e32 v26, s55, v26
    v_lshrrev_b32_e32 v27, 14, v5
    v_and_b32_e32 v27, s55, v27
    v_lshrrev_b32_e32 v48, 22, v5
    v_and_b32_e32 v48, s55, v48
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v25 offset:0
    ds_read_b32 v9, v26 offset:0
    ds_read_b32 v10,   v27 offset:0
    ds_read_b32 v11, v48 offset:0
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[30:31], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[42:43], a[4:7] cbsz:4
    v_lshlrev_b32_e32 v36, 2, v7
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v7
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v7
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v7
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
    v_mov_b32_e32 v24, v46
    s_load_dwordx16 s[80:95], s[60:61], 512
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v12, s88, 0
    v_writelane_b32 v13, s89, 0
    v_writelane_b32 v14, s90, 0
    v_writelane_b32 v15, s91, 0
    v_writelane_b32 v16, s92, 0
    v_writelane_b32 v17, s93, 0
    v_writelane_b32 v18, s94, 0
    v_writelane_b32 v19, s95, 0
    s_load_dwordx16 s[80:95], s[62:63], 512
    v_accvgpr_read_b32 v36, a4
    v_fma_f32 v20, v36, v24, v20
    v_accvgpr_read_b32 v36, a5
    v_fma_f32 v21, v36, v24, v21
    v_accvgpr_read_b32 v36, a6
    v_fma_f32 v22, v36, v24, v22
    v_accvgpr_read_b32 v36, a7
    v_fma_f32 v23, v36, v24, v23
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 1
    v_writelane_b32 v29, s81, 1
    v_writelane_b32 v30, s82, 1
    v_writelane_b32 v31, s83, 1
    v_writelane_b32 v32, s84, 1
    v_writelane_b32 v33, s85, 1
    v_writelane_b32 v34, s86, 1
    v_writelane_b32 v35, s87, 1
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lc24_g2c8_xok
    s_load_dwordx16 s[80:95], s[64:65], 512
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v12, s88, 2
    v_writelane_b32 v13, s89, 2
    v_writelane_b32 v14, s90, 2
    v_writelane_b32 v15, s91, 2
    v_writelane_b32 v16, s92, 2
    v_writelane_b32 v17, s93, 2
    v_writelane_b32 v18, s94, 2
    v_writelane_b32 v19, s95, 2
    s_cmp_gt_u32 s38, 3
    s_cbranch_scc0 .Lc24_g2c8_xok
    s_load_dwordx16 s[80:95], s[66:67], 512
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 3
    v_writelane_b32 v29, s81, 3
    v_writelane_b32 v30, s82, 3
    v_writelane_b32 v31, s83, 3
    v_writelane_b32 v32, s84, 3
    v_writelane_b32 v33, s85, 3
    v_writelane_b32 v34, s86, 3
    v_writelane_b32 v35, s87, 3
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lc24_g2c8_xok:
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v46, 23, v47
    v_lshlrev_b32_e32 v36, 2, v38
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v38
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v38
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v38
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v40
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v40
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v40
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v40
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    v_lshlrev_b32_e32 v25, 2, v39
    v_and_b32_e32 v25, s55, v25
    v_lshrrev_b32_e32 v26, 6, v39
    v_and_b32_e32 v26, s55, v26
    v_lshrrev_b32_e32 v27, 14, v39
    v_and_b32_e32 v27, s55, v27
    v_lshrrev_b32_e32 v48, 22, v39
    v_and_b32_e32 v48, s55, v48
    s_waitcnt lgkmcnt(0)
    ds_read_b32 v8,   v25 offset:0
    ds_read_b32 v9, v26 offset:0
    ds_read_b32 v10,   v27 offset:0
    ds_read_b32 v11, v48 offset:0
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    v_lshlrev_b32_e32 v36, 2, v41
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v41
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v41
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v41
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[12:13], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[16:17], v[10:11], a[0:3] cbsz:4
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[14:15], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[18:19], v[42:43], a[0:3] cbsz:4
    v_mov_b32_e32 v24, v46
    s_nop 5
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v24, v20
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v24, v21
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v24, v22
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v24, v23
    s_branch .Lg2_store
.Lg2_cnt_58:
    s_mov_b32 s58, 2
.Lg2_gt_loop:
    global_load_dwordx2 v[38:39], v[52:53], off offset:1024 slc
    global_load_dwordx2 v[40:41], v[52:53], off offset:1280 slc
    global_load_ubyte v47, v[54:55], off offset:64
    s_load_dwordx8 s[80:87], s[60:61], 0
    s_load_dwordx8 s[88:95], s[62:63], 0
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v28, s88, 1
    v_writelane_b32 v29, s89, 1
    v_writelane_b32 v30, s90, 1
    v_writelane_b32 v31, s91, 1
    v_writelane_b32 v32, s92, 1
    v_writelane_b32 v33, s93, 1
    v_writelane_b32 v34, s94, 1
    v_writelane_b32 v35, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lfx_g2l0_h0_done
    s_load_dwordx8 s[80:87], s[64:65], 0
    s_load_dwordx8 s[88:95], s[66:67], 0
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v28, s88, 3
    v_writelane_b32 v29, s89, 3
    v_writelane_b32 v30, s90, 3
    v_writelane_b32 v31, s91, 3
    v_writelane_b32 v32, s92, 3
    v_writelane_b32 v33, s93, 3
    v_writelane_b32 v34, s94, 3
    v_writelane_b32 v35, s95, 3
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lfx_g2l0_h0_done
    s_load_dwordx8 s[80:87], s[68:69], 0
    s_load_dwordx8 s[88:95], s[70:71], 0
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 0
    v_writelane_b32 v13, s81, 0
    v_writelane_b32 v14, s82, 0
    v_writelane_b32 v15, s83, 0
    v_writelane_b32 v16, s84, 0
    v_writelane_b32 v17, s85, 0
    v_writelane_b32 v18, s86, 0
    v_writelane_b32 v19, s87, 0
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lfx_g2l0_h0_done
    s_load_dwordx8 s[80:87], s[72:73], 0
    s_load_dwordx8 s[88:95], s[74:75], 0
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 2
    v_writelane_b32 v13, s81, 2
    v_writelane_b32 v14, s82, 2
    v_writelane_b32 v15, s83, 2
    v_writelane_b32 v16, s84, 2
    v_writelane_b32 v17, s85, 2
    v_writelane_b32 v18, s86, 2
    v_writelane_b32 v19, s87, 2
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lfx_g2l0_h0_done:
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v44
    v_lshlrev_b32_e32 v36, 2, v0
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v0
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v0
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v0
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v2
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v2
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v2
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v2
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2l0_p0_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
.Lgt_g2l0_p0_lo:
    s_waitcnt lgkmcnt(0)
    s_load_dwordx8 s[80:87], s[60:61], 32
    s_load_dwordx8 s[88:95], s[62:63], 32
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2l0_p1_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
.Lgt_g2l0_p1_lo:
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v28, s88, 1
    v_writelane_b32 v29, s89, 1
    v_writelane_b32 v30, s90, 1
    v_writelane_b32 v31, s91, 1
    v_writelane_b32 v32, s92, 1
    v_writelane_b32 v33, s93, 1
    v_writelane_b32 v34, s94, 1
    v_writelane_b32 v35, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lfx_g2l0_h1_done
    s_load_dwordx8 s[80:87], s[64:65], 32
    s_load_dwordx8 s[88:95], s[66:67], 32
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v28, s88, 3
    v_writelane_b32 v29, s89, 3
    v_writelane_b32 v30, s90, 3
    v_writelane_b32 v31, s91, 3
    v_writelane_b32 v32, s92, 3
    v_writelane_b32 v33, s93, 3
    v_writelane_b32 v34, s94, 3
    v_writelane_b32 v35, s95, 3
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lfx_g2l0_h1_done
    s_load_dwordx8 s[80:87], s[68:69], 32
    s_load_dwordx8 s[88:95], s[70:71], 32
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 0
    v_writelane_b32 v13, s81, 0
    v_writelane_b32 v14, s82, 0
    v_writelane_b32 v15, s83, 0
    v_writelane_b32 v16, s84, 0
    v_writelane_b32 v17, s85, 0
    v_writelane_b32 v18, s86, 0
    v_writelane_b32 v19, s87, 0
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lfx_g2l0_h1_done
    s_load_dwordx8 s[80:87], s[72:73], 32
    s_load_dwordx8 s[88:95], s[74:75], 32
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 2
    v_writelane_b32 v13, s81, 2
    v_writelane_b32 v14, s82, 2
    v_writelane_b32 v15, s83, 2
    v_writelane_b32 v16, s84, 2
    v_writelane_b32 v17, s85, 2
    v_writelane_b32 v18, s86, 2
    v_writelane_b32 v19, s87, 2
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lfx_g2l0_h1_done:
    v_lshlrev_b32_e32 v36, 2, v1
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v1
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v1
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v1
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v3
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v3
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v3
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v3
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2l0_p2_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
.Lgt_g2l0_p2_lo:
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2l0_p3_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v46, v20
    v_accvgpr_read_b32 v37, a4
    v_fma_f32 v24, v37, v46, v24
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v46, v21
    v_accvgpr_read_b32 v37, a5
    v_fma_f32 v25, v37, v46, v25
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v46, v22
    v_accvgpr_read_b32 v37, a6
    v_fma_f32 v26, v37, v46, v26
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v46, v23
    v_accvgpr_read_b32 v37, a7
    v_fma_f32 v27, v37, v46, v27
    s_branch .Lgt_g2l0_done
.Lgt_g2l0_p3_lo:
    s_nop 5
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v46, v20
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v46, v21
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v46, v22
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v46, v23
.Lgt_g2l0_done:
    global_load_dwordx2 v[0:1], v[52:53], off offset:1536 slc
    global_load_dwordx2 v[2:3], v[52:53], off offset:1792 slc
    global_load_ubyte v44, v[54:55], off offset:96
    s_load_dwordx8 s[80:87], s[60:61], 64
    s_load_dwordx8 s[88:95], s[62:63], 64
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v28, s88, 1
    v_writelane_b32 v29, s89, 1
    v_writelane_b32 v30, s90, 1
    v_writelane_b32 v31, s91, 1
    v_writelane_b32 v32, s92, 1
    v_writelane_b32 v33, s93, 1
    v_writelane_b32 v34, s94, 1
    v_writelane_b32 v35, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lfx_g2l1_h0_done
    s_load_dwordx8 s[80:87], s[64:65], 64
    s_load_dwordx8 s[88:95], s[66:67], 64
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v28, s88, 3
    v_writelane_b32 v29, s89, 3
    v_writelane_b32 v30, s90, 3
    v_writelane_b32 v31, s91, 3
    v_writelane_b32 v32, s92, 3
    v_writelane_b32 v33, s93, 3
    v_writelane_b32 v34, s94, 3
    v_writelane_b32 v35, s95, 3
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lfx_g2l1_h0_done
    s_load_dwordx8 s[80:87], s[68:69], 64
    s_load_dwordx8 s[88:95], s[70:71], 64
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 0
    v_writelane_b32 v13, s81, 0
    v_writelane_b32 v14, s82, 0
    v_writelane_b32 v15, s83, 0
    v_writelane_b32 v16, s84, 0
    v_writelane_b32 v17, s85, 0
    v_writelane_b32 v18, s86, 0
    v_writelane_b32 v19, s87, 0
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lfx_g2l1_h0_done
    s_load_dwordx8 s[80:87], s[72:73], 64
    s_load_dwordx8 s[88:95], s[74:75], 64
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 2
    v_writelane_b32 v13, s81, 2
    v_writelane_b32 v14, s82, 2
    v_writelane_b32 v15, s83, 2
    v_writelane_b32 v16, s84, 2
    v_writelane_b32 v17, s85, 2
    v_writelane_b32 v18, s86, 2
    v_writelane_b32 v19, s87, 2
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lfx_g2l1_h0_done:
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v45
    v_lshlrev_b32_e32 v36, 2, v4
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v4
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v4
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v4
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v6
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v6
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v6
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v6
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2l1_p0_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
.Lgt_g2l1_p0_lo:
    s_waitcnt lgkmcnt(0)
    s_load_dwordx8 s[80:87], s[60:61], 96
    s_load_dwordx8 s[88:95], s[62:63], 96
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2l1_p1_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
.Lgt_g2l1_p1_lo:
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v28, s88, 1
    v_writelane_b32 v29, s89, 1
    v_writelane_b32 v30, s90, 1
    v_writelane_b32 v31, s91, 1
    v_writelane_b32 v32, s92, 1
    v_writelane_b32 v33, s93, 1
    v_writelane_b32 v34, s94, 1
    v_writelane_b32 v35, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lfx_g2l1_h1_done
    s_load_dwordx8 s[80:87], s[64:65], 96
    s_load_dwordx8 s[88:95], s[66:67], 96
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v28, s88, 3
    v_writelane_b32 v29, s89, 3
    v_writelane_b32 v30, s90, 3
    v_writelane_b32 v31, s91, 3
    v_writelane_b32 v32, s92, 3
    v_writelane_b32 v33, s93, 3
    v_writelane_b32 v34, s94, 3
    v_writelane_b32 v35, s95, 3
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lfx_g2l1_h1_done
    s_load_dwordx8 s[80:87], s[68:69], 96
    s_load_dwordx8 s[88:95], s[70:71], 96
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 0
    v_writelane_b32 v13, s81, 0
    v_writelane_b32 v14, s82, 0
    v_writelane_b32 v15, s83, 0
    v_writelane_b32 v16, s84, 0
    v_writelane_b32 v17, s85, 0
    v_writelane_b32 v18, s86, 0
    v_writelane_b32 v19, s87, 0
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lfx_g2l1_h1_done
    s_load_dwordx8 s[80:87], s[72:73], 96
    s_load_dwordx8 s[88:95], s[74:75], 96
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 2
    v_writelane_b32 v13, s81, 2
    v_writelane_b32 v14, s82, 2
    v_writelane_b32 v15, s83, 2
    v_writelane_b32 v16, s84, 2
    v_writelane_b32 v17, s85, 2
    v_writelane_b32 v18, s86, 2
    v_writelane_b32 v19, s87, 2
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lfx_g2l1_h1_done:
    v_lshlrev_b32_e32 v36, 2, v5
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v5
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v5
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v5
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v7
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v7
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v7
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v7
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2l1_p2_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
.Lgt_g2l1_p2_lo:
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2l1_p3_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v46, v20
    v_accvgpr_read_b32 v37, a4
    v_fma_f32 v24, v37, v46, v24
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v46, v21
    v_accvgpr_read_b32 v37, a5
    v_fma_f32 v25, v37, v46, v25
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v46, v22
    v_accvgpr_read_b32 v37, a6
    v_fma_f32 v26, v37, v46, v26
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v46, v23
    v_accvgpr_read_b32 v37, a7
    v_fma_f32 v27, v37, v46, v27
    s_branch .Lgt_g2l1_done
.Lgt_g2l1_p3_lo:
    s_nop 5
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v46, v20
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v46, v21
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v46, v22
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v46, v23
.Lgt_g2l1_done:
    global_load_dwordx2 v[4:5], v[52:53], off offset:2048 slc
    global_load_dwordx2 v[6:7], v[52:53], off offset:2304 slc
    global_load_ubyte v45, v[54:55], off offset:128
    s_load_dwordx8 s[80:87], s[60:61], 128
    s_load_dwordx8 s[88:95], s[62:63], 128
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v28, s88, 1
    v_writelane_b32 v29, s89, 1
    v_writelane_b32 v30, s90, 1
    v_writelane_b32 v31, s91, 1
    v_writelane_b32 v32, s92, 1
    v_writelane_b32 v33, s93, 1
    v_writelane_b32 v34, s94, 1
    v_writelane_b32 v35, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lfx_g2l2_h0_done
    s_load_dwordx8 s[80:87], s[64:65], 128
    s_load_dwordx8 s[88:95], s[66:67], 128
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v28, s88, 3
    v_writelane_b32 v29, s89, 3
    v_writelane_b32 v30, s90, 3
    v_writelane_b32 v31, s91, 3
    v_writelane_b32 v32, s92, 3
    v_writelane_b32 v33, s93, 3
    v_writelane_b32 v34, s94, 3
    v_writelane_b32 v35, s95, 3
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lfx_g2l2_h0_done
    s_load_dwordx8 s[80:87], s[68:69], 128
    s_load_dwordx8 s[88:95], s[70:71], 128
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 0
    v_writelane_b32 v13, s81, 0
    v_writelane_b32 v14, s82, 0
    v_writelane_b32 v15, s83, 0
    v_writelane_b32 v16, s84, 0
    v_writelane_b32 v17, s85, 0
    v_writelane_b32 v18, s86, 0
    v_writelane_b32 v19, s87, 0
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lfx_g2l2_h0_done
    s_load_dwordx8 s[80:87], s[72:73], 128
    s_load_dwordx8 s[88:95], s[74:75], 128
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 2
    v_writelane_b32 v13, s81, 2
    v_writelane_b32 v14, s82, 2
    v_writelane_b32 v15, s83, 2
    v_writelane_b32 v16, s84, 2
    v_writelane_b32 v17, s85, 2
    v_writelane_b32 v18, s86, 2
    v_writelane_b32 v19, s87, 2
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lfx_g2l2_h0_done:
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v47
    v_lshlrev_b32_e32 v36, 2, v38
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v38
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v38
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v38
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v40
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v40
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v40
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v40
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2l2_p0_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
.Lgt_g2l2_p0_lo:
    s_waitcnt lgkmcnt(0)
    s_load_dwordx8 s[80:87], s[60:61], 160
    s_load_dwordx8 s[88:95], s[62:63], 160
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2l2_p1_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
.Lgt_g2l2_p1_lo:
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v28, s88, 1
    v_writelane_b32 v29, s89, 1
    v_writelane_b32 v30, s90, 1
    v_writelane_b32 v31, s91, 1
    v_writelane_b32 v32, s92, 1
    v_writelane_b32 v33, s93, 1
    v_writelane_b32 v34, s94, 1
    v_writelane_b32 v35, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lfx_g2l2_h1_done
    s_load_dwordx8 s[80:87], s[64:65], 160
    s_load_dwordx8 s[88:95], s[66:67], 160
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v28, s88, 3
    v_writelane_b32 v29, s89, 3
    v_writelane_b32 v30, s90, 3
    v_writelane_b32 v31, s91, 3
    v_writelane_b32 v32, s92, 3
    v_writelane_b32 v33, s93, 3
    v_writelane_b32 v34, s94, 3
    v_writelane_b32 v35, s95, 3
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lfx_g2l2_h1_done
    s_load_dwordx8 s[80:87], s[68:69], 160
    s_load_dwordx8 s[88:95], s[70:71], 160
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 0
    v_writelane_b32 v13, s81, 0
    v_writelane_b32 v14, s82, 0
    v_writelane_b32 v15, s83, 0
    v_writelane_b32 v16, s84, 0
    v_writelane_b32 v17, s85, 0
    v_writelane_b32 v18, s86, 0
    v_writelane_b32 v19, s87, 0
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lfx_g2l2_h1_done
    s_load_dwordx8 s[80:87], s[72:73], 160
    s_load_dwordx8 s[88:95], s[74:75], 160
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 2
    v_writelane_b32 v13, s81, 2
    v_writelane_b32 v14, s82, 2
    v_writelane_b32 v15, s83, 2
    v_writelane_b32 v16, s84, 2
    v_writelane_b32 v17, s85, 2
    v_writelane_b32 v18, s86, 2
    v_writelane_b32 v19, s87, 2
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lfx_g2l2_h1_done:
    v_lshlrev_b32_e32 v36, 2, v39
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v39
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v39
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v39
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v41
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v41
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v41
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v41
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2l2_p2_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
.Lgt_g2l2_p2_lo:
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2l2_p3_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v46, v20
    v_accvgpr_read_b32 v37, a4
    v_fma_f32 v24, v37, v46, v24
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v46, v21
    v_accvgpr_read_b32 v37, a5
    v_fma_f32 v25, v37, v46, v25
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v46, v22
    v_accvgpr_read_b32 v37, a6
    v_fma_f32 v26, v37, v46, v26
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v46, v23
    v_accvgpr_read_b32 v37, a7
    v_fma_f32 v27, v37, v46, v27
    s_branch .Lgt_g2l2_done
.Lgt_g2l2_p3_lo:
    s_nop 5
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v46, v20
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v46, v21
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v46, v22
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v46, v23
.Lgt_g2l2_done:
    v_add_co_u32_e32 v52, vcc, 1536, v52
    v_addc_co_u32_e32 v53, vcc, 0, v53, vcc
    v_add_co_u32_e32 v54, vcc, 96, v54
    v_addc_co_u32_e32 v55, vcc, 0, v55, vcc
    s_add_u32 s60, s60, 192
    s_addc_u32 s61, s61, 0
    s_add_u32 s62, s62, 192
    s_addc_u32 s63, s63, 0
    s_add_u32 s64, s64, 192
    s_addc_u32 s65, s65, 0
    s_add_u32 s66, s66, 192
    s_addc_u32 s67, s67, 0
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lg2_adv_lo
    s_add_u32 s68, s68, 192
    s_addc_u32 s69, s69, 0
    s_add_u32 s70, s70, 192
    s_addc_u32 s71, s71, 0
    s_add_u32 s72, s72, 192
    s_addc_u32 s73, s73, 0
    s_add_u32 s74, s74, 192
    s_addc_u32 s75, s75, 0
.Lg2_adv_lo:
    s_sub_u32 s58, s58, 1
    s_cmp_gt_u32 s58, 0
    s_cbranch_scc1 .Lg2_gt_loop
    global_load_dwordx2 v[38:39], v[52:53], off offset:1024 slc
    global_load_dwordx2 v[40:41], v[52:53], off offset:1280 slc
    global_load_ubyte v47, v[54:55], off offset:64
    s_load_dwordx8 s[80:87], s[60:61], 0
    s_load_dwordx8 s[88:95], s[62:63], 0
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v28, s88, 1
    v_writelane_b32 v29, s89, 1
    v_writelane_b32 v30, s90, 1
    v_writelane_b32 v31, s91, 1
    v_writelane_b32 v32, s92, 1
    v_writelane_b32 v33, s93, 1
    v_writelane_b32 v34, s94, 1
    v_writelane_b32 v35, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lfx_g2t0_h0_done
    s_load_dwordx8 s[80:87], s[64:65], 0
    s_load_dwordx8 s[88:95], s[66:67], 0
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v28, s88, 3
    v_writelane_b32 v29, s89, 3
    v_writelane_b32 v30, s90, 3
    v_writelane_b32 v31, s91, 3
    v_writelane_b32 v32, s92, 3
    v_writelane_b32 v33, s93, 3
    v_writelane_b32 v34, s94, 3
    v_writelane_b32 v35, s95, 3
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lfx_g2t0_h0_done
    s_load_dwordx8 s[80:87], s[68:69], 0
    s_load_dwordx8 s[88:95], s[70:71], 0
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 0
    v_writelane_b32 v13, s81, 0
    v_writelane_b32 v14, s82, 0
    v_writelane_b32 v15, s83, 0
    v_writelane_b32 v16, s84, 0
    v_writelane_b32 v17, s85, 0
    v_writelane_b32 v18, s86, 0
    v_writelane_b32 v19, s87, 0
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lfx_g2t0_h0_done
    s_load_dwordx8 s[80:87], s[72:73], 0
    s_load_dwordx8 s[88:95], s[74:75], 0
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 2
    v_writelane_b32 v13, s81, 2
    v_writelane_b32 v14, s82, 2
    v_writelane_b32 v15, s83, 2
    v_writelane_b32 v16, s84, 2
    v_writelane_b32 v17, s85, 2
    v_writelane_b32 v18, s86, 2
    v_writelane_b32 v19, s87, 2
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lfx_g2t0_h0_done:
    s_waitcnt vmcnt(6)
    v_lshlrev_b32_e32 v46, 23, v44
    v_lshlrev_b32_e32 v36, 2, v0
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v0
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v0
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v0
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v2
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v2
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v2
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v2
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2t0_p0_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
.Lgt_g2t0_p0_lo:
    s_waitcnt lgkmcnt(0)
    s_load_dwordx8 s[80:87], s[60:61], 32
    s_load_dwordx8 s[88:95], s[62:63], 32
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2t0_p1_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
.Lgt_g2t0_p1_lo:
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v28, s88, 1
    v_writelane_b32 v29, s89, 1
    v_writelane_b32 v30, s90, 1
    v_writelane_b32 v31, s91, 1
    v_writelane_b32 v32, s92, 1
    v_writelane_b32 v33, s93, 1
    v_writelane_b32 v34, s94, 1
    v_writelane_b32 v35, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lfx_g2t0_h1_done
    s_load_dwordx8 s[80:87], s[64:65], 32
    s_load_dwordx8 s[88:95], s[66:67], 32
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v28, s88, 3
    v_writelane_b32 v29, s89, 3
    v_writelane_b32 v30, s90, 3
    v_writelane_b32 v31, s91, 3
    v_writelane_b32 v32, s92, 3
    v_writelane_b32 v33, s93, 3
    v_writelane_b32 v34, s94, 3
    v_writelane_b32 v35, s95, 3
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lfx_g2t0_h1_done
    s_load_dwordx8 s[80:87], s[68:69], 32
    s_load_dwordx8 s[88:95], s[70:71], 32
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 0
    v_writelane_b32 v13, s81, 0
    v_writelane_b32 v14, s82, 0
    v_writelane_b32 v15, s83, 0
    v_writelane_b32 v16, s84, 0
    v_writelane_b32 v17, s85, 0
    v_writelane_b32 v18, s86, 0
    v_writelane_b32 v19, s87, 0
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lfx_g2t0_h1_done
    s_load_dwordx8 s[80:87], s[72:73], 32
    s_load_dwordx8 s[88:95], s[74:75], 32
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 2
    v_writelane_b32 v13, s81, 2
    v_writelane_b32 v14, s82, 2
    v_writelane_b32 v15, s83, 2
    v_writelane_b32 v16, s84, 2
    v_writelane_b32 v17, s85, 2
    v_writelane_b32 v18, s86, 2
    v_writelane_b32 v19, s87, 2
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lfx_g2t0_h1_done:
    v_lshlrev_b32_e32 v36, 2, v1
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v1
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v1
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v1
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v3
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v3
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v3
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v3
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2t0_p2_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
.Lgt_g2t0_p2_lo:
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2t0_p3_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v46, v20
    v_accvgpr_read_b32 v37, a4
    v_fma_f32 v24, v37, v46, v24
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v46, v21
    v_accvgpr_read_b32 v37, a5
    v_fma_f32 v25, v37, v46, v25
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v46, v22
    v_accvgpr_read_b32 v37, a6
    v_fma_f32 v26, v37, v46, v26
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v46, v23
    v_accvgpr_read_b32 v37, a7
    v_fma_f32 v27, v37, v46, v27
    s_branch .Lgt_g2t0_done
.Lgt_g2t0_p3_lo:
    s_nop 5
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v46, v20
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v46, v21
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v46, v22
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v46, v23
.Lgt_g2t0_done:
    s_load_dwordx8 s[80:87], s[60:61], 64
    s_load_dwordx8 s[88:95], s[62:63], 64
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v28, s88, 1
    v_writelane_b32 v29, s89, 1
    v_writelane_b32 v30, s90, 1
    v_writelane_b32 v31, s91, 1
    v_writelane_b32 v32, s92, 1
    v_writelane_b32 v33, s93, 1
    v_writelane_b32 v34, s94, 1
    v_writelane_b32 v35, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lfx_g2t1_h0_done
    s_load_dwordx8 s[80:87], s[64:65], 64
    s_load_dwordx8 s[88:95], s[66:67], 64
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v28, s88, 3
    v_writelane_b32 v29, s89, 3
    v_writelane_b32 v30, s90, 3
    v_writelane_b32 v31, s91, 3
    v_writelane_b32 v32, s92, 3
    v_writelane_b32 v33, s93, 3
    v_writelane_b32 v34, s94, 3
    v_writelane_b32 v35, s95, 3
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lfx_g2t1_h0_done
    s_load_dwordx8 s[80:87], s[68:69], 64
    s_load_dwordx8 s[88:95], s[70:71], 64
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 0
    v_writelane_b32 v13, s81, 0
    v_writelane_b32 v14, s82, 0
    v_writelane_b32 v15, s83, 0
    v_writelane_b32 v16, s84, 0
    v_writelane_b32 v17, s85, 0
    v_writelane_b32 v18, s86, 0
    v_writelane_b32 v19, s87, 0
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lfx_g2t1_h0_done
    s_load_dwordx8 s[80:87], s[72:73], 64
    s_load_dwordx8 s[88:95], s[74:75], 64
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 2
    v_writelane_b32 v13, s81, 2
    v_writelane_b32 v14, s82, 2
    v_writelane_b32 v15, s83, 2
    v_writelane_b32 v16, s84, 2
    v_writelane_b32 v17, s85, 2
    v_writelane_b32 v18, s86, 2
    v_writelane_b32 v19, s87, 2
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lfx_g2t1_h0_done:
    s_waitcnt vmcnt(3)
    v_lshlrev_b32_e32 v46, 23, v45
    v_lshlrev_b32_e32 v36, 2, v4
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v4
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v4
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v4
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v6
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v6
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v6
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v6
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2t1_p0_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
.Lgt_g2t1_p0_lo:
    s_waitcnt lgkmcnt(0)
    s_load_dwordx8 s[80:87], s[60:61], 96
    s_load_dwordx8 s[88:95], s[62:63], 96
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2t1_p1_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
.Lgt_g2t1_p1_lo:
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v28, s88, 1
    v_writelane_b32 v29, s89, 1
    v_writelane_b32 v30, s90, 1
    v_writelane_b32 v31, s91, 1
    v_writelane_b32 v32, s92, 1
    v_writelane_b32 v33, s93, 1
    v_writelane_b32 v34, s94, 1
    v_writelane_b32 v35, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lfx_g2t1_h1_done
    s_load_dwordx8 s[80:87], s[64:65], 96
    s_load_dwordx8 s[88:95], s[66:67], 96
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v28, s88, 3
    v_writelane_b32 v29, s89, 3
    v_writelane_b32 v30, s90, 3
    v_writelane_b32 v31, s91, 3
    v_writelane_b32 v32, s92, 3
    v_writelane_b32 v33, s93, 3
    v_writelane_b32 v34, s94, 3
    v_writelane_b32 v35, s95, 3
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lfx_g2t1_h1_done
    s_load_dwordx8 s[80:87], s[68:69], 96
    s_load_dwordx8 s[88:95], s[70:71], 96
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 0
    v_writelane_b32 v13, s81, 0
    v_writelane_b32 v14, s82, 0
    v_writelane_b32 v15, s83, 0
    v_writelane_b32 v16, s84, 0
    v_writelane_b32 v17, s85, 0
    v_writelane_b32 v18, s86, 0
    v_writelane_b32 v19, s87, 0
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lfx_g2t1_h1_done
    s_load_dwordx8 s[80:87], s[72:73], 96
    s_load_dwordx8 s[88:95], s[74:75], 96
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 2
    v_writelane_b32 v13, s81, 2
    v_writelane_b32 v14, s82, 2
    v_writelane_b32 v15, s83, 2
    v_writelane_b32 v16, s84, 2
    v_writelane_b32 v17, s85, 2
    v_writelane_b32 v18, s86, 2
    v_writelane_b32 v19, s87, 2
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lfx_g2t1_h1_done:
    v_lshlrev_b32_e32 v36, 2, v5
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v5
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v5
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v5
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v7
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v7
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v7
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v7
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2t1_p2_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
.Lgt_g2t1_p2_lo:
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2t1_p3_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v46, v20
    v_accvgpr_read_b32 v37, a4
    v_fma_f32 v24, v37, v46, v24
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v46, v21
    v_accvgpr_read_b32 v37, a5
    v_fma_f32 v25, v37, v46, v25
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v46, v22
    v_accvgpr_read_b32 v37, a6
    v_fma_f32 v26, v37, v46, v26
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v46, v23
    v_accvgpr_read_b32 v37, a7
    v_fma_f32 v27, v37, v46, v27
    s_branch .Lgt_g2t1_done
.Lgt_g2t1_p3_lo:
    s_nop 5
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v46, v20
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v46, v21
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v46, v22
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v46, v23
.Lgt_g2t1_done:
    s_load_dwordx8 s[80:87], s[60:61], 128
    s_load_dwordx8 s[88:95], s[62:63], 128
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v28, s88, 1
    v_writelane_b32 v29, s89, 1
    v_writelane_b32 v30, s90, 1
    v_writelane_b32 v31, s91, 1
    v_writelane_b32 v32, s92, 1
    v_writelane_b32 v33, s93, 1
    v_writelane_b32 v34, s94, 1
    v_writelane_b32 v35, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lfx_g2t2_h0_done
    s_load_dwordx8 s[80:87], s[64:65], 128
    s_load_dwordx8 s[88:95], s[66:67], 128
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v28, s88, 3
    v_writelane_b32 v29, s89, 3
    v_writelane_b32 v30, s90, 3
    v_writelane_b32 v31, s91, 3
    v_writelane_b32 v32, s92, 3
    v_writelane_b32 v33, s93, 3
    v_writelane_b32 v34, s94, 3
    v_writelane_b32 v35, s95, 3
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lfx_g2t2_h0_done
    s_load_dwordx8 s[80:87], s[68:69], 128
    s_load_dwordx8 s[88:95], s[70:71], 128
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 0
    v_writelane_b32 v13, s81, 0
    v_writelane_b32 v14, s82, 0
    v_writelane_b32 v15, s83, 0
    v_writelane_b32 v16, s84, 0
    v_writelane_b32 v17, s85, 0
    v_writelane_b32 v18, s86, 0
    v_writelane_b32 v19, s87, 0
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lfx_g2t2_h0_done
    s_load_dwordx8 s[80:87], s[72:73], 128
    s_load_dwordx8 s[88:95], s[74:75], 128
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 2
    v_writelane_b32 v13, s81, 2
    v_writelane_b32 v14, s82, 2
    v_writelane_b32 v15, s83, 2
    v_writelane_b32 v16, s84, 2
    v_writelane_b32 v17, s85, 2
    v_writelane_b32 v18, s86, 2
    v_writelane_b32 v19, s87, 2
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lfx_g2t2_h0_done:
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v46, 23, v47
    v_lshlrev_b32_e32 v36, 2, v38
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v38
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v38
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v38
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v40
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v40
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v40
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v40
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2t2_p0_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], 0 cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
.Lgt_g2t2_p0_lo:
    s_waitcnt lgkmcnt(0)
    s_load_dwordx8 s[80:87], s[60:61], 160
    s_load_dwordx8 s[88:95], s[62:63], 160
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2t2_p1_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
.Lgt_g2t2_p1_lo:
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 0
    v_writelane_b32 v29, s81, 0
    v_writelane_b32 v30, s82, 0
    v_writelane_b32 v31, s83, 0
    v_writelane_b32 v32, s84, 0
    v_writelane_b32 v33, s85, 0
    v_writelane_b32 v34, s86, 0
    v_writelane_b32 v35, s87, 0
    v_writelane_b32 v28, s88, 1
    v_writelane_b32 v29, s89, 1
    v_writelane_b32 v30, s90, 1
    v_writelane_b32 v31, s91, 1
    v_writelane_b32 v32, s92, 1
    v_writelane_b32 v33, s93, 1
    v_writelane_b32 v34, s94, 1
    v_writelane_b32 v35, s95, 1
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lfx_g2t2_h1_done
    s_load_dwordx8 s[80:87], s[64:65], 160
    s_load_dwordx8 s[88:95], s[66:67], 160
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v28, s80, 2
    v_writelane_b32 v29, s81, 2
    v_writelane_b32 v30, s82, 2
    v_writelane_b32 v31, s83, 2
    v_writelane_b32 v32, s84, 2
    v_writelane_b32 v33, s85, 2
    v_writelane_b32 v34, s86, 2
    v_writelane_b32 v35, s87, 2
    v_writelane_b32 v28, s88, 3
    v_writelane_b32 v29, s89, 3
    v_writelane_b32 v30, s90, 3
    v_writelane_b32 v31, s91, 3
    v_writelane_b32 v32, s92, 3
    v_writelane_b32 v33, s93, 3
    v_writelane_b32 v34, s94, 3
    v_writelane_b32 v35, s95, 3
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lfx_g2t2_h1_done
    s_load_dwordx8 s[80:87], s[68:69], 160
    s_load_dwordx8 s[88:95], s[70:71], 160
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 0
    v_writelane_b32 v13, s81, 0
    v_writelane_b32 v14, s82, 0
    v_writelane_b32 v15, s83, 0
    v_writelane_b32 v16, s84, 0
    v_writelane_b32 v17, s85, 0
    v_writelane_b32 v18, s86, 0
    v_writelane_b32 v19, s87, 0
    v_writelane_b32 v12, s88, 1
    v_writelane_b32 v13, s89, 1
    v_writelane_b32 v14, s90, 1
    v_writelane_b32 v15, s91, 1
    v_writelane_b32 v16, s92, 1
    v_writelane_b32 v17, s93, 1
    v_writelane_b32 v18, s94, 1
    v_writelane_b32 v19, s95, 1
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lfx_g2t2_h1_done
    s_load_dwordx8 s[80:87], s[72:73], 160
    s_load_dwordx8 s[88:95], s[74:75], 160
    s_waitcnt lgkmcnt(0)
    v_writelane_b32 v12, s80, 2
    v_writelane_b32 v13, s81, 2
    v_writelane_b32 v14, s82, 2
    v_writelane_b32 v15, s83, 2
    v_writelane_b32 v16, s84, 2
    v_writelane_b32 v17, s85, 2
    v_writelane_b32 v18, s86, 2
    v_writelane_b32 v19, s87, 2
    v_writelane_b32 v12, s88, 3
    v_writelane_b32 v13, s89, 3
    v_writelane_b32 v14, s90, 3
    v_writelane_b32 v15, s91, 3
    v_writelane_b32 v16, s92, 3
    v_writelane_b32 v17, s93, 3
    v_writelane_b32 v18, s94, 3
    v_writelane_b32 v19, s95, 3
.Lfx_g2t2_h1_done:
    v_lshlrev_b32_e32 v36, 2, v39
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v39
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v39
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v39
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v8,   v36 offset:0
    ds_read_b32 v9, v37 offset:0
    ds_read_b32 v10,   v42 offset:0
    ds_read_b32 v11, v43 offset:0
    v_lshlrev_b32_e32 v36, 2, v41
    v_and_b32_e32 v36, s55, v36
    v_lshrrev_b32_e32 v37, 6, v41
    v_and_b32_e32 v37, s55, v37
    v_lshrrev_b32_e32 v42, 14, v41
    v_and_b32_e32 v42, s55, v42
    v_lshrrev_b32_e32 v43, 22, v41
    v_and_b32_e32 v43, s55, v43
    ds_read_b32 v36, v36 offset:0
    ds_read_b32 v37, v37 offset:0
    ds_read_b32 v42, v42 offset:0
    ds_read_b32 v43, v43 offset:0
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[28:29], v[8:9], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[10:11], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2t2_p2_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[12:13], v[8:9], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[16:17], v[10:11], a[4:7] cbsz:4
.Lgt_g2t2_p2_lo:
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[30:31], v[36:37], a[0:3] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[42:43], a[0:3] cbsz:4
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lgt_g2t2_p3_lo
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[14:15], v[36:37], a[4:7] cbsz:4
    v_mfma_f32_4x4x4bf16_1k a[4:7], v[18:19], v[42:43], a[4:7] cbsz:4
    s_nop 5
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v46, v20
    v_accvgpr_read_b32 v37, a4
    v_fma_f32 v24, v37, v46, v24
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v46, v21
    v_accvgpr_read_b32 v37, a5
    v_fma_f32 v25, v37, v46, v25
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v46, v22
    v_accvgpr_read_b32 v37, a6
    v_fma_f32 v26, v37, v46, v26
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v46, v23
    v_accvgpr_read_b32 v37, a7
    v_fma_f32 v27, v37, v46, v27
    s_branch .Lgt_g2t2_done
.Lgt_g2t2_p3_lo:
    s_nop 5
    v_accvgpr_read_b32 v36, a0
    v_fma_f32 v20, v36, v46, v20
    v_accvgpr_read_b32 v36, a1
    v_fma_f32 v21, v36, v46, v21
    v_accvgpr_read_b32 v36, a2
    v_fma_f32 v22, v36, v46, v22
    v_accvgpr_read_b32 v36, a3
    v_fma_f32 v23, v36, v46, v23
.Lgt_g2t2_done:
.Lg2_store:
    v_lshlrev_b32_e32 v2, 2, v49
    s_cmp_gt_u32 s38, 0
    s_cbranch_scc0 .Lexit
    s_mov_b32 s42, s37
    s_lshl_b32 s42, s42, 2
    s_load_dword s80, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s80, 2
    s_load_dword s81, s[22:23], s42
    s_mov_b32 s44, 0x55555556
    s_mul_hi_u32 s80, s80, s44
    s_mul_i32 s44, s80, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s82, s24, s44
    s_addc_u32 s83, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s81, v20
    global_atomic_add_f32 v2, v14, s[82:83]
    s_cmp_gt_u32 s38, 1
    s_cbranch_scc0 .Lexit
    s_add_u32 s42, s37, 1
    s_lshl_b32 s42, s42, 2
    s_load_dword s80, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s80, 2
    s_load_dword s81, s[22:23], s42
    s_mov_b32 s44, 0x55555556
    s_mul_hi_u32 s80, s80, s44
    s_mul_i32 s44, s80, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s82, s24, s44
    s_addc_u32 s83, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s81, v21
    global_atomic_add_f32 v2, v14, s[82:83]
    s_cmp_gt_u32 s38, 2
    s_cbranch_scc0 .Lexit
    s_add_u32 s42, s37, 2
    s_lshl_b32 s42, s42, 2
    s_load_dword s80, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s80, 2
    s_load_dword s81, s[22:23], s42
    s_mov_b32 s44, 0x55555556
    s_mul_hi_u32 s80, s80, s44
    s_mul_i32 s44, s80, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s82, s24, s44
    s_addc_u32 s83, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s81, v22
    global_atomic_add_f32 v2, v14, s[82:83]
    s_cmp_gt_u32 s38, 3
    s_cbranch_scc0 .Lexit
    s_add_u32 s42, s37, 3
    s_lshl_b32 s42, s42, 2
    s_load_dword s80, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s80, 2
    s_load_dword s81, s[22:23], s42
    s_mov_b32 s44, 0x55555556
    s_mul_hi_u32 s80, s80, s44
    s_mul_i32 s44, s80, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s82, s24, s44
    s_addc_u32 s83, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s81, v23
    global_atomic_add_f32 v2, v14, s[82:83]
    s_cmp_gt_u32 s38, 4
    s_cbranch_scc0 .Lexit
    s_add_u32 s42, s37, 4
    s_lshl_b32 s42, s42, 2
    s_load_dword s80, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s80, 2
    s_load_dword s81, s[22:23], s42
    s_mov_b32 s44, 0x55555556
    s_mul_hi_u32 s80, s80, s44
    s_mul_i32 s44, s80, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s82, s24, s44
    s_addc_u32 s83, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s81, v24
    global_atomic_add_f32 v2, v14, s[82:83]
    s_cmp_gt_u32 s38, 5
    s_cbranch_scc0 .Lexit
    s_add_u32 s42, s37, 5
    s_lshl_b32 s42, s42, 2
    s_load_dword s80, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s80, 2
    s_load_dword s81, s[22:23], s42
    s_mov_b32 s44, 0x55555556
    s_mul_hi_u32 s80, s80, s44
    s_mul_i32 s44, s80, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s82, s24, s44
    s_addc_u32 s83, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s81, v25
    global_atomic_add_f32 v2, v14, s[82:83]
    s_cmp_gt_u32 s38, 6
    s_cbranch_scc0 .Lexit
    s_add_u32 s42, s37, 6
    s_lshl_b32 s42, s42, 2
    s_load_dword s80, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s80, 2
    s_load_dword s81, s[22:23], s42
    s_mov_b32 s44, 0x55555556
    s_mul_hi_u32 s80, s80, s44
    s_mul_i32 s44, s80, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s82, s24, s44
    s_addc_u32 s83, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s81, v26
    global_atomic_add_f32 v2, v14, s[82:83]
    s_cmp_gt_u32 s38, 7
    s_cbranch_scc0 .Lexit
    s_add_u32 s42, s37, 7
    s_lshl_b32 s42, s42, 2
    s_load_dword s80, s[20:21], s42
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s42, s80, 2
    s_load_dword s81, s[22:23], s42
    s_mov_b32 s44, 0x55555556
    s_mul_hi_u32 s80, s80, s44
    s_mul_i32 s44, s80, 20480
    s_lshl_b32 s45, s40, 8
    s_add_u32 s44, s44, s45
    s_add_u32 s82, s24, s44
    s_addc_u32 s83, s25, 0
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v14, s81, v27
    global_atomic_add_f32 v2, v14, s[82:83]
.Lexit:
    s_endpgm
.Lfunc_end_dec_g2_w2_lut_v22_at_k3_kp:
    .size dec_g2_w2_lut_v22_at_k3_kp, .Lfunc_end_dec_g2_w2_lut_v22_at_k3_kp-dec_g2_w2_lut_v22_at_k3_kp

.rodata
.p2align 6
.amdhsa_kernel dec_g2_w2_lut_v22_at_k3_kp
    .amdhsa_group_segment_fixed_size 1024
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
    .group_segment_fixed_size: 1024
    .kernarg_segment_align: 8
    .kernarg_segment_size: 80
    .max_flat_workgroup_size: 128
    .name: dec_g2_w2_lut_v22_at_k3_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 96
    .symbol: dec_g2_w2_lut_v22_at_k3_kp.kd
    .vgpr_count: 64
    .agpr_count: 8
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
