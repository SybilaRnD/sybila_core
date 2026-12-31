.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.globl mxfp4_g2_w8_l2swiz_k3
.p2align 8
.type mxfp4_g2_w8_l2swiz_k3,@function
mxfp4_g2_w8_l2swiz_k3:
    s_load_dwordx4 s[8:11],  s[4:5], 0x00
    s_load_dwordx4 s[12:15], s[4:5], 0x10
    s_load_dwordx4 s[16:19], s[4:5], 0x20
    s_load_dwordx4 s[20:23], s[4:5], 0x30
    s_load_dwordx4 s[24:27], s[4:5], 0x40
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s32, s7, 2
    s_load_dword s28, s[14:15], s32
    s_load_dword s29, s[16:17], s32
    s_load_dword s30, s[18:19], s32
    s_waitcnt lgkmcnt(0)
    s_cmp_lt_i32 s28, 0
    s_cbranch_scc1 .Lexit
    v_mov_b32_e32 v18, v0
    v_and_b32_e32 v19, 63, v18
    v_lshlrev_b32_e32 v26, 3, v19
    v_and_b32_e32 v27, 31, v19
    v_lshrrev_b32_e32 v1, 6, v18
    v_readfirstlane_b32 s33, v1
    s_mov_b32 s64, 0x07070707
    s_mov_b32 s65, 0x08080808
    s_mov_b32 s66, 0x40404040
    s_mov_b32 s67, 0x3f3f3f00
    s_mov_b32 s68, 0xc0804000
    s_mov_b32 s69, 0xc0800000
    s_mov_b32 s70, 0x05010400
    s_mov_b32 s71, 0x07030602
    v_cmp_gt_u32_e32 vcc, 64, v18
    s_and_saveexec_b64 s[34:35], vcc
    v_mov_b32_e32 v2, 0
    v_mov_b32_e32 v4, 0
    v_cmp_gt_u32_e32 vcc, s30, v18
    s_and_saveexec_b64 s[36:37], vcc
    v_add_u32_e32 v3, s29, v18
    v_lshlrev_b32_e32 v3, 2, v3
    global_load_dword v2, v3, s[20:21]
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v3, 2, v2
    global_load_dword v4, v3, s[22:23]
    s_waitcnt vmcnt(0)
    s_mov_b64 exec, s[36:37]
    v_lshlrev_b32_e32 v1, 2, v18
    ds_write_b32 v1, v2 offset:0
    ds_write_b32 v1, v4 offset:256
    s_mov_b64 exec, s[34:35]
    s_mov_b32 s56, 72
    v_mov_b32_e32 v16, 0
    v_mov_b32_e32 v17, 0
    v_mov_b32_e32 v29, 0
    s_mov_b32 s57, 256
    v_cmp_gt_u32_e64 s[50:51], s57, v18
    v_lshrrev_b32_e32 v1, 2, v18
    v_and_b32_e32 v2, 3, v18
    v_cmp_gt_u32_e64 s[48:49], s30, v1
    s_and_b64 s[48:49], s[48:49], s[50:51]
    s_and_saveexec_b64 s[34:35], s[50:51]
    v_mul_lo_u32 v3, v1, s56
    v_lshl_add_u32 v29, v2, 4, v3
    s_and_saveexec_b64 s[36:37], s[48:49]
    v_add_u32_e32 v3, s29, v1
    v_mov_b32_e32 v4, 576
    v_mad_u64_u32 v[16:17], s[38:39], v3, v4, s[8:9]
    v_lshlrev_b32_e32 v3, 4, v2
    v_add_co_u32_e32 v16, vcc, v16, v3
    v_addc_co_u32_e32 v17, vcc, 0, v17, vcc
    s_mov_b64 exec, s[36:37]
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_and_saveexec_b64 s[36:37], s[48:49]
    global_load_dwordx4 v[12:15], v[16:17], off
    s_waitcnt vmcnt(0)
    s_mov_b64 exec, s[36:37]
    v_add_u32_e32 v3, 2048, v29
    ds_write_b128 v3, v[12:15]
    s_mov_b64 exec, s[34:35]
    v_add_co_u32_e32 v16, vcc, 64, v16
    v_addc_co_u32_e32 v17, vcc, 0, v17, vcc
    v_lshrrev_b32_e32 v1, 5, v19
    v_mul_lo_u32 v2, v27, s56
    v_lshl_add_u32 v28, v1, 3, v2
    s_mul_i32 s34, s6, 16
    s_lshl_b32 s35, s33, 1
    s_add_u32 s34, s34, s35
    s_mov_b32 s44, s34
    s_mul_i32 s35, s28, 160
    s_add_u32 s35, s35, s34
    s_mul_i32 s36, s35, 4608
    s_mul_hi_u32 s37, s35, 4608
    s_add_u32 s40, s10, s36
    s_addc_u32 s41, s11, s37
    s_mul_i32 s36, s35, 288
    s_mul_hi_u32 s37, s35, 288
    s_add_u32 s42, s12, s36
    s_addc_u32 s43, s13, s37
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_mov_b32_e32 v42, 0
    v_mov_b32_e32 v43, 0
    v_mov_b32_e32 v44, 0
    v_mov_b32_e32 v45, 0
    v_mov_b32_e32 v46, 0
    v_mov_b32_e32 v47, 0
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_mov_b32_e32 v50, 0
    v_mov_b32_e32 v51, 0
    v_mov_b32_e32 v52, 0
    v_mov_b32_e32 v53, 0
    v_mov_b32_e32 v54, 0
    v_mov_b32_e32 v55, 0
    v_mov_b32_e32 v56, 0
    v_mov_b32_e32 v57, 0
    v_mov_b32_e32 v58, 0
    v_mov_b32_e32 v59, 0
    v_mov_b32_e32 v60, 0
    v_mov_b32_e32 v61, 0
    v_mov_b32_e32 v62, 0
    v_mov_b32_e32 v63, 0
    v_mov_b32_e32 v64, 0
    v_mov_b32_e32 v65, 0
    v_mov_b32_e32 v66, 0
    v_mov_b32_e32 v67, 0
    v_mov_b32_e32 v68, 0
    v_mov_b32_e32 v69, 0
    v_mov_b32_e32 v70, 0
    v_mov_b32_e32 v71, 0
    v_mov_b32_e32 v72, 0
    v_mov_b32_e32 v73, 0
    v_mov_b32_e32 v74, 0
    v_mov_b32_e32 v75, 0
    v_mov_b32_e32 v76, 0
    v_mov_b32_e32 v77, 0
    v_mov_b32_e32 v78, 0
    v_mov_b32_e32 v79, 0
    v_mov_b32_e32 v80, 0
    v_mov_b32_e32 v81, 0
    v_mov_b32_e32 v82, 0
    v_mov_b32_e32 v83, 0
    v_mov_b32_e32 v84, 0
    v_mov_b32_e32 v85, 0
    v_mov_b32_e32 v86, 0
    v_mov_b32_e32 v87, 0
    v_mov_b32_e32 v88, 0
    v_mov_b32_e32 v89, 0
    v_mov_b32_e32 v90, 0
    v_mov_b32_e32 v91, 0
    v_mov_b32_e32 v92, 0
    v_mov_b32_e32 v93, 0
    v_mov_b32_e32 v94, 0
    v_mov_b32_e32 v95, 0
    v_mov_b32_e32 v112, 0
    v_mov_b32_e32 v113, 0
    v_mov_b32_e32 v114, 0
    v_mov_b32_e32 v115, 0
    v_mov_b32_e32 v116, 0
    v_mov_b32_e32 v117, 0
    v_mov_b32_e32 v118, 0
    v_mov_b32_e32 v119, 0
    v_mov_b32_e32 v120, 0
    v_mov_b32_e32 v121, 0
    v_mov_b32_e32 v122, 0
    v_mov_b32_e32 v123, 0
    v_mov_b32_e32 v124, 0
    v_mov_b32_e32 v125, 0
    v_mov_b32_e32 v126, 0
    v_mov_b32_e32 v127, 0
    global_load_dwordx2 v[0:1], v26, s[40:41]
    global_load_ubyte v30, v27, s[42:43]
    v_add_u32_e32 v22, 4608, v26
    global_load_dwordx2 v[2:3], v22, s[40:41]
    v_add_u32_e32 v23, 288, v27
    global_load_ubyte v31, v23, s[42:43]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_mov_b32 s45, 8
    s_mov_b32 s46, 2048
.Lk_loop:
    s_waitcnt vmcnt(2)
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_and_saveexec_b64 s[34:35], s[48:49]
    global_load_dwordx4 v[12:15], v[16:17], off
    s_mov_b64 exec, s[34:35]
    v_add_co_u32_e32 v16, vcc, 64, v16
    v_addc_co_u32_e32 v17, vcc, 0, v17, vcc
    v_add_u32_e32 v22, s46, v28
    ds_read2_b64 v[18:21], v22 offset0:0 offset1:2
    v_and_b32_e32 v4, s64, v0
    v_and_b32_e32 v5, s65, v0
    v_lshrrev_b32_e32 v6, 4, v0
    v_and_b32_e32 v7, s64, v6
    v_and_b32_e32 v6, s65, v6
    v_mov_b32_e32 v25, s67
    v_perm_b32 v22, s66, v25, v4
    v_lshl_or_b32 v22, v5, 4, v22
    v_perm_b32 v5, s66, v25, v7
    v_lshl_or_b32 v5, v6, 4, v5
    v_mov_b32_e32 v25, s69
    v_perm_b32 v23, s68, v25, v4
    v_perm_b32 v6, s68, v25, v7
    v_perm_b32 v25, v5, v22, s70
    v_perm_b32 v7, v6, v23, s70
    v_perm_b32 v22, v5, v22, s71
    v_perm_b32 v23, v6, v23, s71
    v_perm_b32 v4, v25, v7, s70
    v_perm_b32 v5, v25, v7, s71
    v_perm_b32 v6, v22, v23, s70
    v_perm_b32 v7, v22, v23, s71
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[4:5], 0
    s_nop 2
    v_pk_fma_f32 v[80:81], v[24:25], v[112:113], v[80:81] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[82:83], v[24:25], v[114:115], v[82:83] op_sel_hi:[0,1,1]
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[18:19], v22 offset:32
    v_and_b32_e32 v8, s64, v1
    v_and_b32_e32 v9, s65, v1
    v_lshrrev_b32_e32 v10, 4, v1
    v_and_b32_e32 v11, s64, v10
    v_and_b32_e32 v10, s65, v10
    v_mov_b32_e32 v25, s67
    v_perm_b32 v22, s66, v25, v8
    v_lshl_or_b32 v22, v9, 4, v22
    v_perm_b32 v9, s66, v25, v11
    v_lshl_or_b32 v9, v10, 4, v9
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[6:7], v[96:111]
    v_pk_fma_f32 v[84:85], v[24:25], v[116:117], v[84:85] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[86:87], v[24:25], v[118:119], v[86:87] op_sel_hi:[0,1,1]
    v_mov_b32_e32 v25, s69
    v_perm_b32 v23, s68, v25, v8
    v_perm_b32 v10, s68, v25, v11
    v_perm_b32 v25, v9, v22, s70
    v_perm_b32 v11, v10, v23, s70
    v_perm_b32 v22, v9, v22, s71
    v_perm_b32 v23, v10, v23, s71
    v_perm_b32 v8, v25, v11, s70
    v_perm_b32 v9, v25, v11, s71
    v_perm_b32 v10, v22, v23, s70
    v_perm_b32 v11, v22, v23, s71
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[20:21], v22 offset:48
    s_waitcnt lgkmcnt(1)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[8:9], v[96:111]
    v_pk_fma_f32 v[88:89], v[24:25], v[120:121], v[88:89] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[90:91], v[24:25], v[122:123], v[90:91] op_sel_hi:[0,1,1]
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[10:11], v[96:111]
    v_pk_fma_f32 v[92:93], v[24:25], v[124:125], v[92:93] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[94:95], v[24:25], v[126:127], v[94:95] op_sel_hi:[0,1,1]
    v_lshlrev_b32_e32 v24, 23, v30
    v_add_u32_e32 v22, s46, v28
    v_add_u32_e32 v22, 2304, v22
    ds_read2_b64 v[18:21], v22 offset0:0 offset1:2
    v_add_u32_e32 v22, 512, v26
    global_load_dwordx2 v[0:1], v22, s[40:41]
    v_add_u32_e32 v23, 32, v27
    global_load_ubyte v30, v23, s[42:43]
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[18:19], v[4:5], 0
    s_nop 2
    v_pk_fma_f32 v[32:33], v[24:25], v[96:97], v[32:33] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[34:35], v[24:25], v[98:99], v[34:35] op_sel_hi:[0,1,1]
    v_add_u32_e32 v22, s46, v28
    v_add_u32_e32 v22, 2304, v22
    ds_read_b64 v[18:19], v22 offset:32
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[20:21], v[6:7], v[112:127]
    v_pk_fma_f32 v[36:37], v[24:25], v[100:101], v[36:37] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[38:39], v[24:25], v[102:103], v[38:39] op_sel_hi:[0,1,1]
    v_add_u32_e32 v22, s46, v28
    v_add_u32_e32 v22, 2304, v22
    ds_read_b64 v[20:21], v22 offset:48
    s_waitcnt lgkmcnt(1)
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[18:19], v[8:9], v[112:127]
    v_pk_fma_f32 v[40:41], v[24:25], v[104:105], v[40:41] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[42:43], v[24:25], v[106:107], v[42:43] op_sel_hi:[0,1,1]
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[20:21], v[10:11], v[112:127]
    v_pk_fma_f32 v[44:45], v[24:25], v[108:109], v[44:45] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[46:47], v[24:25], v[110:111], v[46:47] op_sel_hi:[0,1,1]
    s_waitcnt vmcnt(2)
    v_add_u32_e32 v22, s46, v28
    ds_read2_b64 v[18:21], v22 offset0:0 offset1:2
    v_and_b32_e32 v4, s64, v2
    v_and_b32_e32 v5, s65, v2
    v_lshrrev_b32_e32 v6, 4, v2
    v_and_b32_e32 v7, s64, v6
    v_and_b32_e32 v6, s65, v6
    v_mov_b32_e32 v25, s67
    v_perm_b32 v22, s66, v25, v4
    v_lshl_or_b32 v22, v5, 4, v22
    v_perm_b32 v5, s66, v25, v7
    v_lshl_or_b32 v5, v6, 4, v5
    v_mov_b32_e32 v25, s69
    v_perm_b32 v23, s68, v25, v4
    v_perm_b32 v6, s68, v25, v7
    v_perm_b32 v25, v5, v22, s70
    v_perm_b32 v7, v6, v23, s70
    v_perm_b32 v22, v5, v22, s71
    v_perm_b32 v23, v6, v23, s71
    v_perm_b32 v4, v25, v7, s70
    v_perm_b32 v5, v25, v7, s71
    v_perm_b32 v6, v22, v23, s70
    v_perm_b32 v7, v22, v23, s71
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[4:5], 0
    s_nop 2
    v_pk_fma_f32 v[48:49], v[24:25], v[112:113], v[48:49] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[50:51], v[24:25], v[114:115], v[50:51] op_sel_hi:[0,1,1]
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[18:19], v22 offset:32
    v_and_b32_e32 v8, s64, v3
    v_and_b32_e32 v9, s65, v3
    v_lshrrev_b32_e32 v10, 4, v3
    v_and_b32_e32 v11, s64, v10
    v_and_b32_e32 v10, s65, v10
    v_mov_b32_e32 v25, s67
    v_perm_b32 v22, s66, v25, v8
    v_lshl_or_b32 v22, v9, 4, v22
    v_perm_b32 v9, s66, v25, v11
    v_lshl_or_b32 v9, v10, 4, v9
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[6:7], v[96:111]
    v_pk_fma_f32 v[52:53], v[24:25], v[116:117], v[52:53] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[54:55], v[24:25], v[118:119], v[54:55] op_sel_hi:[0,1,1]
    v_mov_b32_e32 v25, s69
    v_perm_b32 v23, s68, v25, v8
    v_perm_b32 v10, s68, v25, v11
    v_perm_b32 v25, v9, v22, s70
    v_perm_b32 v11, v10, v23, s70
    v_perm_b32 v22, v9, v22, s71
    v_perm_b32 v23, v10, v23, s71
    v_perm_b32 v8, v25, v11, s70
    v_perm_b32 v9, v25, v11, s71
    v_perm_b32 v10, v22, v23, s70
    v_perm_b32 v11, v22, v23, s71
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[20:21], v22 offset:48
    s_waitcnt lgkmcnt(1)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[8:9], v[96:111]
    v_pk_fma_f32 v[56:57], v[24:25], v[120:121], v[56:57] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[58:59], v[24:25], v[122:123], v[58:59] op_sel_hi:[0,1,1]
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[10:11], v[96:111]
    v_pk_fma_f32 v[60:61], v[24:25], v[124:125], v[60:61] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[62:63], v[24:25], v[126:127], v[62:63] op_sel_hi:[0,1,1]
    v_lshlrev_b32_e32 v24, 23, v31
    v_add_u32_e32 v22, s46, v28
    v_add_u32_e32 v22, 2304, v22
    ds_read2_b64 v[18:21], v22 offset0:0 offset1:2
    v_add_u32_e32 v22, 5120, v26
    global_load_dwordx2 v[2:3], v22, s[40:41]
    v_add_u32_e32 v23, 320, v27
    global_load_ubyte v31, v23, s[42:43]
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[18:19], v[4:5], 0
    s_nop 2
    v_pk_fma_f32 v[64:65], v[24:25], v[96:97], v[64:65] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[66:67], v[24:25], v[98:99], v[66:67] op_sel_hi:[0,1,1]
    v_add_u32_e32 v22, s46, v28
    v_add_u32_e32 v22, 2304, v22
    ds_read_b64 v[18:19], v22 offset:32
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[20:21], v[6:7], v[112:127]
    v_pk_fma_f32 v[68:69], v[24:25], v[100:101], v[68:69] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[70:71], v[24:25], v[102:103], v[70:71] op_sel_hi:[0,1,1]
    v_add_u32_e32 v22, s46, v28
    v_add_u32_e32 v22, 2304, v22
    ds_read_b64 v[20:21], v22 offset:48
    s_waitcnt lgkmcnt(1)
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[18:19], v[8:9], v[112:127]
    v_pk_fma_f32 v[72:73], v[24:25], v[104:105], v[72:73] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[74:75], v[24:25], v[106:107], v[74:75] op_sel_hi:[0,1,1]
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[20:21], v[10:11], v[112:127]
    v_pk_fma_f32 v[76:77], v[24:25], v[108:109], v[76:77] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[78:79], v[24:25], v[110:111], v[78:79] op_sel_hi:[0,1,1]
    s_add_u32 s40, s40, 512
    s_addc_u32 s41, s41, 0
    s_add_u32 s42, s42, 32
    s_addc_u32 s43, s43, 0
    s_xor_b32 s46, s46, 4608
    s_and_saveexec_b64 s[34:35], s[50:51]
    v_add_u32_e32 v22, s46, v29
    ds_write_b128 v22, v[12:15]
    s_mov_b64 exec, s[34:35]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_sub_u32 s45, s45, 1
    s_cmp_gt_u32 s45, 0
    s_cbranch_scc1 .Lk_loop
    s_waitcnt vmcnt(2)
    v_add_u32_e32 v22, s46, v28
    ds_read2_b64 v[18:21], v22 offset0:0 offset1:2
    v_and_b32_e32 v4, s64, v0
    v_and_b32_e32 v5, s65, v0
    v_lshrrev_b32_e32 v6, 4, v0
    v_and_b32_e32 v7, s64, v6
    v_and_b32_e32 v6, s65, v6
    v_mov_b32_e32 v25, s67
    v_perm_b32 v22, s66, v25, v4
    v_lshl_or_b32 v22, v5, 4, v22
    v_perm_b32 v5, s66, v25, v7
    v_lshl_or_b32 v5, v6, 4, v5
    v_mov_b32_e32 v25, s69
    v_perm_b32 v23, s68, v25, v4
    v_perm_b32 v6, s68, v25, v7
    v_perm_b32 v25, v5, v22, s70
    v_perm_b32 v7, v6, v23, s70
    v_perm_b32 v22, v5, v22, s71
    v_perm_b32 v23, v6, v23, s71
    v_perm_b32 v4, v25, v7, s70
    v_perm_b32 v5, v25, v7, s71
    v_perm_b32 v6, v22, v23, s70
    v_perm_b32 v7, v22, v23, s71
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[4:5], 0
    s_nop 2
    v_pk_fma_f32 v[80:81], v[24:25], v[112:113], v[80:81] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[82:83], v[24:25], v[114:115], v[82:83] op_sel_hi:[0,1,1]
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[18:19], v22 offset:32
    v_and_b32_e32 v8, s64, v1
    v_and_b32_e32 v9, s65, v1
    v_lshrrev_b32_e32 v10, 4, v1
    v_and_b32_e32 v11, s64, v10
    v_and_b32_e32 v10, s65, v10
    v_mov_b32_e32 v25, s67
    v_perm_b32 v22, s66, v25, v8
    v_lshl_or_b32 v22, v9, 4, v22
    v_perm_b32 v9, s66, v25, v11
    v_lshl_or_b32 v9, v10, 4, v9
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[6:7], v[96:111]
    v_pk_fma_f32 v[84:85], v[24:25], v[116:117], v[84:85] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[86:87], v[24:25], v[118:119], v[86:87] op_sel_hi:[0,1,1]
    v_mov_b32_e32 v25, s69
    v_perm_b32 v23, s68, v25, v8
    v_perm_b32 v10, s68, v25, v11
    v_perm_b32 v25, v9, v22, s70
    v_perm_b32 v11, v10, v23, s70
    v_perm_b32 v22, v9, v22, s71
    v_perm_b32 v23, v10, v23, s71
    v_perm_b32 v8, v25, v11, s70
    v_perm_b32 v9, v25, v11, s71
    v_perm_b32 v10, v22, v23, s70
    v_perm_b32 v11, v22, v23, s71
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[20:21], v22 offset:48
    s_waitcnt lgkmcnt(1)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[8:9], v[96:111]
    v_pk_fma_f32 v[88:89], v[24:25], v[120:121], v[88:89] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[90:91], v[24:25], v[122:123], v[90:91] op_sel_hi:[0,1,1]
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[10:11], v[96:111]
    v_pk_fma_f32 v[92:93], v[24:25], v[124:125], v[92:93] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[94:95], v[24:25], v[126:127], v[94:95] op_sel_hi:[0,1,1]
    v_lshlrev_b32_e32 v24, 23, v30
    v_add_u32_e32 v22, s46, v28
    v_add_u32_e32 v22, 2304, v22
    ds_read2_b64 v[18:21], v22 offset0:0 offset1:2
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[18:19], v[4:5], 0
    s_nop 2
    v_pk_fma_f32 v[32:33], v[24:25], v[96:97], v[32:33] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[34:35], v[24:25], v[98:99], v[34:35] op_sel_hi:[0,1,1]
    v_add_u32_e32 v22, s46, v28
    v_add_u32_e32 v22, 2304, v22
    ds_read_b64 v[18:19], v22 offset:32
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[20:21], v[6:7], v[112:127]
    v_pk_fma_f32 v[36:37], v[24:25], v[100:101], v[36:37] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[38:39], v[24:25], v[102:103], v[38:39] op_sel_hi:[0,1,1]
    v_add_u32_e32 v22, s46, v28
    v_add_u32_e32 v22, 2304, v22
    ds_read_b64 v[20:21], v22 offset:48
    s_waitcnt lgkmcnt(1)
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[18:19], v[8:9], v[112:127]
    v_pk_fma_f32 v[40:41], v[24:25], v[104:105], v[40:41] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[42:43], v[24:25], v[106:107], v[42:43] op_sel_hi:[0,1,1]
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[20:21], v[10:11], v[112:127]
    v_pk_fma_f32 v[44:45], v[24:25], v[108:109], v[44:45] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[46:47], v[24:25], v[110:111], v[46:47] op_sel_hi:[0,1,1]
    s_waitcnt vmcnt(0)
    v_add_u32_e32 v22, s46, v28
    ds_read2_b64 v[18:21], v22 offset0:0 offset1:2
    v_and_b32_e32 v4, s64, v2
    v_and_b32_e32 v5, s65, v2
    v_lshrrev_b32_e32 v6, 4, v2
    v_and_b32_e32 v7, s64, v6
    v_and_b32_e32 v6, s65, v6
    v_mov_b32_e32 v25, s67
    v_perm_b32 v22, s66, v25, v4
    v_lshl_or_b32 v22, v5, 4, v22
    v_perm_b32 v5, s66, v25, v7
    v_lshl_or_b32 v5, v6, 4, v5
    v_mov_b32_e32 v25, s69
    v_perm_b32 v23, s68, v25, v4
    v_perm_b32 v6, s68, v25, v7
    v_perm_b32 v25, v5, v22, s70
    v_perm_b32 v7, v6, v23, s70
    v_perm_b32 v22, v5, v22, s71
    v_perm_b32 v23, v6, v23, s71
    v_perm_b32 v4, v25, v7, s70
    v_perm_b32 v5, v25, v7, s71
    v_perm_b32 v6, v22, v23, s70
    v_perm_b32 v7, v22, v23, s71
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[4:5], 0
    s_nop 2
    v_pk_fma_f32 v[48:49], v[24:25], v[112:113], v[48:49] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[50:51], v[24:25], v[114:115], v[50:51] op_sel_hi:[0,1,1]
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[18:19], v22 offset:32
    v_and_b32_e32 v8, s64, v3
    v_and_b32_e32 v9, s65, v3
    v_lshrrev_b32_e32 v10, 4, v3
    v_and_b32_e32 v11, s64, v10
    v_and_b32_e32 v10, s65, v10
    v_mov_b32_e32 v25, s67
    v_perm_b32 v22, s66, v25, v8
    v_lshl_or_b32 v22, v9, 4, v22
    v_perm_b32 v9, s66, v25, v11
    v_lshl_or_b32 v9, v10, 4, v9
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[6:7], v[96:111]
    v_pk_fma_f32 v[52:53], v[24:25], v[116:117], v[52:53] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[54:55], v[24:25], v[118:119], v[54:55] op_sel_hi:[0,1,1]
    v_mov_b32_e32 v25, s69
    v_perm_b32 v23, s68, v25, v8
    v_perm_b32 v10, s68, v25, v11
    v_perm_b32 v25, v9, v22, s70
    v_perm_b32 v11, v10, v23, s70
    v_perm_b32 v22, v9, v22, s71
    v_perm_b32 v23, v10, v23, s71
    v_perm_b32 v8, v25, v11, s70
    v_perm_b32 v9, v25, v11, s71
    v_perm_b32 v10, v22, v23, s70
    v_perm_b32 v11, v22, v23, s71
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[20:21], v22 offset:48
    s_waitcnt lgkmcnt(1)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[8:9], v[96:111]
    v_pk_fma_f32 v[56:57], v[24:25], v[120:121], v[56:57] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[58:59], v[24:25], v[122:123], v[58:59] op_sel_hi:[0,1,1]
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[10:11], v[96:111]
    v_pk_fma_f32 v[60:61], v[24:25], v[124:125], v[60:61] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[62:63], v[24:25], v[126:127], v[62:63] op_sel_hi:[0,1,1]
    v_lshlrev_b32_e32 v24, 23, v31
    v_add_u32_e32 v22, s46, v28
    v_add_u32_e32 v22, 2304, v22
    ds_read2_b64 v[18:21], v22 offset0:0 offset1:2
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[18:19], v[4:5], 0
    s_nop 2
    v_pk_fma_f32 v[64:65], v[24:25], v[96:97], v[64:65] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[66:67], v[24:25], v[98:99], v[66:67] op_sel_hi:[0,1,1]
    v_add_u32_e32 v22, s46, v28
    v_add_u32_e32 v22, 2304, v22
    ds_read_b64 v[18:19], v22 offset:32
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[20:21], v[6:7], v[112:127]
    v_pk_fma_f32 v[68:69], v[24:25], v[100:101], v[68:69] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[70:71], v[24:25], v[102:103], v[70:71] op_sel_hi:[0,1,1]
    v_add_u32_e32 v22, s46, v28
    v_add_u32_e32 v22, 2304, v22
    ds_read_b64 v[20:21], v22 offset:48
    s_waitcnt lgkmcnt(1)
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[18:19], v[8:9], v[112:127]
    v_pk_fma_f32 v[72:73], v[24:25], v[104:105], v[72:73] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[74:75], v[24:25], v[106:107], v[74:75] op_sel_hi:[0,1,1]
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_32x32x8bf16_1k v[112:127], v[20:21], v[10:11], v[112:127]
    v_pk_fma_f32 v[76:77], v[24:25], v[108:109], v[76:77] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[78:79], v[24:25], v[110:111], v[78:79] op_sel_hi:[0,1,1]
    s_nop 15
    s_nop 2
    v_pk_fma_f32 v[80:81], v[24:25], v[112:113], v[80:81] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[82:83], v[24:25], v[114:115], v[82:83] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[84:85], v[24:25], v[116:117], v[84:85] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[86:87], v[24:25], v[118:119], v[86:87] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[88:89], v[24:25], v[120:121], v[88:89] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[90:91], v[24:25], v[122:123], v[90:91] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[92:93], v[24:25], v[124:125], v[92:93] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[94:95], v[24:25], v[126:127], v[94:95] op_sel_hi:[0,1,1]
    v_lshrrev_b32_e32 v25, 8, v26
    v_lshlrev_b32_e32 v25, 2, v25
    s_lshl_b32 s50, s44, 5
    v_add_u32_e32 v28, s50, v27
    v_lshlrev_b32_e32 v28, 1, v28
    s_mov_b32 s49, 0x7fff
    v_mov_b32_e32 v2, 10240
    s_cmp_eq_u32 s30, 64
    s_cbranch_scc1 .Lepi_full
    v_add_u32_e32 v0, 0, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[32:33],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[34:35],   v[18:19]
    v_pk_mul_f32 v[10:11], v[64:65],     v[16:17]
    v_pk_mul_f32 v[20:21], v[66:67],   v[18:19]
    v_add_u32_e32 v1, 0, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c0
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
.Lskip_p_m0_c0:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 1, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c1
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
.Lskip_p_m0_c1:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 2, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c2
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
.Lskip_p_m0_c2:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 3, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c3
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
.Lskip_p_m0_c3:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 8, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[36:37],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[38:39],   v[18:19]
    v_pk_mul_f32 v[10:11], v[68:69],     v[16:17]
    v_pk_mul_f32 v[20:21], v[70:71],   v[18:19]
    v_add_u32_e32 v1, 0, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c4
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
.Lskip_p_m0_c4:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 1, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c5
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
.Lskip_p_m0_c5:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 2, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c6
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
.Lskip_p_m0_c6:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 3, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c7
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
.Lskip_p_m0_c7:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 16, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[40:41],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[42:43],   v[18:19]
    v_pk_mul_f32 v[10:11], v[72:73],     v[16:17]
    v_pk_mul_f32 v[20:21], v[74:75],   v[18:19]
    v_add_u32_e32 v1, 0, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c8
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
.Lskip_p_m0_c8:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 1, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c9
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
.Lskip_p_m0_c9:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 2, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c10
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
.Lskip_p_m0_c10:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 3, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c11
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
.Lskip_p_m0_c11:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 24, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[44:45],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[46:47],   v[18:19]
    v_pk_mul_f32 v[10:11], v[76:77],     v[16:17]
    v_pk_mul_f32 v[20:21], v[78:79],   v[18:19]
    v_add_u32_e32 v1, 0, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c12
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
.Lskip_p_m0_c12:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 1, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c13
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
.Lskip_p_m0_c13:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 2, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c14
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
.Lskip_p_m0_c14:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 3, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c15
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
.Lskip_p_m0_c15:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 32, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[48:49],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[50:51],   v[18:19]
    v_pk_mul_f32 v[10:11], v[80:81],     v[16:17]
    v_pk_mul_f32 v[20:21], v[82:83],   v[18:19]
    v_add_u32_e32 v1, 0, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c0
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
.Lskip_p_m1_c0:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 1, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c1
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
.Lskip_p_m1_c1:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 2, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c2
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
.Lskip_p_m1_c2:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 3, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c3
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
.Lskip_p_m1_c3:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 40, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[52:53],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[54:55],   v[18:19]
    v_pk_mul_f32 v[10:11], v[84:85],     v[16:17]
    v_pk_mul_f32 v[20:21], v[86:87],   v[18:19]
    v_add_u32_e32 v1, 0, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c4
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
.Lskip_p_m1_c4:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 1, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c5
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
.Lskip_p_m1_c5:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 2, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c6
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
.Lskip_p_m1_c6:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 3, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c7
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
.Lskip_p_m1_c7:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 48, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[56:57],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[58:59],   v[18:19]
    v_pk_mul_f32 v[10:11], v[88:89],     v[16:17]
    v_pk_mul_f32 v[20:21], v[90:91],   v[18:19]
    v_add_u32_e32 v1, 0, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c8
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
.Lskip_p_m1_c8:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 1, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c9
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
.Lskip_p_m1_c9:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 2, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c10
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
.Lskip_p_m1_c10:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 3, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c11
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
.Lskip_p_m1_c11:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 56, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[60:61],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[62:63],   v[18:19]
    v_pk_mul_f32 v[10:11], v[92:93],     v[16:17]
    v_pk_mul_f32 v[20:21], v[94:95],   v[18:19]
    v_add_u32_e32 v1, 0, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c12
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
.Lskip_p_m1_c12:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 1, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c13
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
.Lskip_p_m1_c13:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 2, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c14
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
.Lskip_p_m1_c14:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v1, 3, v0
    v_cmp_gt_u32_e32 vcc, s30, v1
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c15
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
.Lskip_p_m1_c15:
    s_mov_b64 exec, s[52:53]
    s_branch .Lexit
.Lepi_full:
    v_add_u32_e32 v0, 0, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[32:33],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[34:35],   v[18:19]
    v_pk_mul_f32 v[10:11], v[64:65],     v[16:17]
    v_pk_mul_f32 v[20:21], v[66:67],   v[18:19]
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
    v_add_u32_e32 v0, 8, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[36:37],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[38:39],   v[18:19]
    v_pk_mul_f32 v[10:11], v[68:69],     v[16:17]
    v_pk_mul_f32 v[20:21], v[70:71],   v[18:19]
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
    v_add_u32_e32 v0, 16, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[40:41],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[42:43],   v[18:19]
    v_pk_mul_f32 v[10:11], v[72:73],     v[16:17]
    v_pk_mul_f32 v[20:21], v[74:75],   v[18:19]
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
    v_add_u32_e32 v0, 24, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[44:45],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[46:47],   v[18:19]
    v_pk_mul_f32 v[10:11], v[76:77],     v[16:17]
    v_pk_mul_f32 v[20:21], v[78:79],   v[18:19]
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
    v_add_u32_e32 v0, 32, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[48:49],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[50:51],   v[18:19]
    v_pk_mul_f32 v[10:11], v[80:81],     v[16:17]
    v_pk_mul_f32 v[20:21], v[82:83],   v[18:19]
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
    v_add_u32_e32 v0, 40, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[52:53],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[54:55],   v[18:19]
    v_pk_mul_f32 v[10:11], v[84:85],     v[16:17]
    v_pk_mul_f32 v[20:21], v[86:87],   v[18:19]
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
    v_add_u32_e32 v0, 48, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[56:57],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[58:59],   v[18:19]
    v_pk_mul_f32 v[10:11], v[88:89],     v[16:17]
    v_pk_mul_f32 v[20:21], v[90:91],   v[18:19]
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
    v_add_u32_e32 v0, 56, v25
    v_lshlrev_b32_e32 v1, 2, v0
    ds_read_b128 v[12:15], v1 offset:0
    ds_read_b128 v[16:19], v1 offset:256
    s_waitcnt lgkmcnt(0)
    v_pk_mul_f32 v[6:7],   v[60:61],     v[16:17]
    v_pk_mul_f32 v[8:9],   v[62:63],   v[18:19]
    v_pk_mul_f32 v[10:11], v[92:93],     v[16:17]
    v_pk_mul_f32 v[20:21], v[94:95],   v[18:19]
    v_mad_u64_u32 v[4:5], s[54:55], v12, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v6, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v6, v6, v22
    v_lshrrev_b32_e32 v6, 16, v6
    global_store_short v[4:5], v6, off
    v_bfe_u32 v22, v10, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v10, v10, v22
    v_lshrrev_b32_e32 v10, 16, v10
    global_store_short v[4:5], v10, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v13, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v7, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v7, v7, v22
    v_lshrrev_b32_e32 v7, 16, v7
    global_store_short v[4:5], v7, off
    v_bfe_u32 v22, v11, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v11, v11, v22
    v_lshrrev_b32_e32 v11, 16, v11
    global_store_short v[4:5], v11, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v14, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v8, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v8, v8, v22
    v_lshrrev_b32_e32 v8, 16, v8
    global_store_short v[4:5], v8, off
    v_bfe_u32 v22, v20, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v20, v20, v22
    v_lshrrev_b32_e32 v20, 16, v20
    global_store_short v[4:5], v20, off offset:64
    v_mad_u64_u32 v[4:5], s[54:55], v15, v2, s[24:25]
    v_add_co_u32_e32 v4, vcc, v4, v28
    v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
    v_bfe_u32 v22, v9, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v9, v9, v22
    v_lshrrev_b32_e32 v9, 16, v9
    global_store_short v[4:5], v9, off
    v_bfe_u32 v22, v21, 16, 1
    v_add_u32_e32 v22, s49, v22
    v_add_u32_e32 v21, v21, v22
    v_lshrrev_b32_e32 v21, 16, v21
    global_store_short v[4:5], v21, off offset:64
.Lexit:
    s_endpgm
.Lfunc_end_mxfp4_g2_w8_l2swiz_k3:
    .size mxfp4_g2_w8_l2swiz_k3, .Lfunc_end_mxfp4_g2_w8_l2swiz_k3-mxfp4_g2_w8_l2swiz_k3

.rodata
.p2align 6
.amdhsa_kernel mxfp4_g2_w8_l2swiz_k3
    .amdhsa_group_segment_fixed_size 11264
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 80
    .amdhsa_user_sgpr_count 6
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 1
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 128
    .amdhsa_next_free_sgpr 80
    .amdhsa_accum_offset 128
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
    .group_segment_fixed_size: 11264
    .kernarg_segment_align: 8
    .kernarg_segment_size: 80
    .max_flat_workgroup_size: 512
    .name: mxfp4_g2_w8_l2swiz_k3
    .private_segment_fixed_size: 0
    .sgpr_count: 80
    .symbol: mxfp4_g2_w8_l2swiz_k3.kd
    .vgpr_count: 128
    .agpr_count: 0
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
