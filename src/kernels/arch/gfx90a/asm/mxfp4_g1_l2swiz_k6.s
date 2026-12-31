.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.globl mxfp4_g1_l2swiz_k6
.p2align 8
.type mxfp4_g1_l2swiz_k6,@function
mxfp4_g1_l2swiz_k6:
    s_load_dwordx4 s[8:11],  s[4:5], 0x00
    s_load_dwordx4 s[12:15], s[4:5], 0x10
    s_load_dwordx4 s[16:19], s[4:5], 0x20
    s_load_dwordx4 s[20:23], s[4:5], 0x30
    s_load_dwordx2 s[24:25], s[4:5], 0x40
    s_load_dword   s26,      s[4:5], 0x48
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s27, s7, 2
    s_load_dword s28, s[14:15], s27
    s_load_dword s29, s[16:17], s27
    s_load_dword s30, s[18:19], s27
    s_waitcnt lgkmcnt(0)
    s_cmp_lt_i32 s28, 0
    s_cbranch_scc1 .Lexit
    v_mov_b32_e32 v18, v0
    v_and_b32_e32 v19, 63, v18
    v_lshlrev_b32_e32 v26, 3, v19
    v_and_b32_e32 v27, 31, v19
    v_lshrrev_b32_e32 v1, 6, v18
    v_readfirstlane_b32 s33, v1
    v_lshlrev_b32_e32 v1, 2, v18
    global_load_dword v2, v1, s[24:25]
    v_cmp_gt_u32_e32 vcc, 64, v18
    s_and_saveexec_b64 s[34:35], vcc
    v_add_u32_e32 v3, 192, v18
    v_lshlrev_b32_e32 v3, 2, v3
    global_load_dword v4, v3, s[24:25]
    s_waitcnt vmcnt(0)
    ds_write_b32 v3, v4 offset:256
    s_mov_b64 exec, s[34:35]
    s_waitcnt vmcnt(0)
    ds_write_b32 v1, v2 offset:256
    v_cmp_gt_u32_e32 vcc, 64, v18
    s_and_saveexec_b64 s[34:35], vcc
    v_mov_b32_e32 v2, -1
    v_cmp_gt_u32_e32 vcc, s30, v18
    s_and_saveexec_b64 s[36:37], vcc
    v_add_u32_e32 v3, s29, v18
    v_lshlrev_b32_e32 v3, 2, v3
    global_load_dword v2, v3, s[20:21]
    s_waitcnt vmcnt(0)
    s_mov_b32 s38, 0x2aaaaaab
    v_mul_hi_u32 v2, v2, s38
    s_mov_b64 exec, s[36:37]
    v_lshlrev_b32_e32 v1, 2, v18
    ds_write_b32 v1, v2 offset:0
    s_mov_b64 exec, s[34:35]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_mov_b32 s56, 72
    v_lshrrev_b32_e32 v1, 2, v18
    v_and_b32_e32 v2, 3, v18
    v_lshlrev_b32_e32 v3, 2, v1
    ds_read_b32 v20, v3 offset:0
    v_mul_lo_u32 v3, v1, s56
    v_lshl_add_u32 v29, v2, 4, v3
    s_waitcnt lgkmcnt(0)
    v_cmp_ge_i32_e64 s[48:49], v20, 0
    v_mov_b32_e32 v16, 0
    v_mov_b32_e32 v17, 0
    s_and_saveexec_b64 s[34:35], s[48:49]
    v_mov_b32_e32 v4, 10240
    v_mad_u64_u32 v[16:17], s[38:39], v20, v4, s[8:9]
    v_lshlrev_b32_e32 v3, 4, v2
    v_add_co_u32_e32 v16, vcc, v16, v3
    v_addc_co_u32_e32 v17, vcc, 0, v17, vcc
    s_mov_b64 exec, s[34:35]
    v_mov_b32_e32 v21, -1
    v_cmp_gt_u32_e32 vcc, 64, v18
    s_and_saveexec_b64 s[34:35], vcc
    v_add_u32_e32 v1, 48, v1
    v_lshlrev_b32_e32 v3, 2, v1
    ds_read_b32 v21, v3 offset:0
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v22, 0
    v_mov_b32_e32 v23, 0
    v_cmp_le_i32_e32 vcc, 0, v21
    s_and_saveexec_b64 s[36:37], vcc
    v_mov_b32_e32 v4, 10240
    v_mad_u64_u32 v[22:23], s[38:39], v21, v4, s[8:9]
    v_lshlrev_b32_e32 v3, 4, v2
    v_add_co_u32_e32 v22, vcc, v22, v3
    v_addc_co_u32_e32 v23, vcc, 0, v23, vcc
    s_mov_b64 exec, s[36:37]
    ds_write_b64 v26, v[22:23] offset:1280
    s_waitcnt lgkmcnt(0)
    s_mov_b64 exec, s[34:35]
    s_mov_b32 s57, 64
    v_cmp_gt_u32_e64 s[52:53], s57, v18
    v_cmp_ge_i32_e64 s[50:51], v21, 0
    s_and_b64 s[50:51], s[50:51], s[52:53]
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_and_saveexec_b64 s[34:35], s[48:49]
    global_load_dwordx4 v[12:15], v[16:17], off
    s_waitcnt vmcnt(0)
    s_mov_b64 exec, s[34:35]
    v_add_u32_e32 v3, 2048, v29
    ds_write_b128 v3, v[12:15]
    s_and_saveexec_b64 s[34:35], s[52:53]
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_and_saveexec_b64 s[36:37], s[50:51]
    global_load_dwordx4 v[12:15], v[22:23], off
    s_waitcnt vmcnt(0)
    s_mov_b64 exec, s[36:37]
    v_add_u32_e32 v3, 5504, v29
    ds_write_b128 v3, v[12:15]
    s_mov_b64 exec, s[34:35]
    v_add_co_u32_e32 v16, vcc, 64, v16
    v_addc_co_u32_e32 v17, vcc, 0, v17, vcc
    s_mov_b32 s47, 64
    v_lshrrev_b32_e32 v1, 5, v19
    v_mul_lo_u32 v2, v27, s56
    v_lshl_add_u32 v28, v1, 3, v2
    s_mul_i32 s34, s6, 3
    s_add_u32 s34, s34, s33
    s_mov_b32 s44, s34
    s_mul_i32 s35, s28, 18
    s_add_u32 s35, s35, s34
    s_mul_i32 s36, s35, 81920
    s_mul_hi_u32 s37, s35, 81920
    s_add_u32 s40, s10, s36
    s_addc_u32 s41, s11, s37
    s_mul_i32 s36, s35, 5120
    s_mul_hi_u32 s37, s35, 5120
    s_add_u32 s42, s12, s36
    s_addc_u32 s43, s13, s37
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 2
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
    v_add_u32_e32 v22, 737280, v26
    global_load_dwordx2 v[2:3], v22, s[40:41]
    v_add_u32_e32 v23, 46080, v27
    global_load_ubyte v31, v23, s[42:43]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_mov_b32 s45, 159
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
    v_lshlrev_b32_sdwa v22, v25, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_0
    v_lshlrev_b32_sdwa v23, v25, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_1
    ds_read_b32 v4,   v22 offset:256
    ds_read_b32 v5, v23 offset:256
    v_lshlrev_b32_sdwa v22, v25, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_2
    v_lshlrev_b32_sdwa v23, v25, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_3
    ds_read_b32 v6,   v22 offset:256
    ds_read_b32 v7, v23 offset:256
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[4:5], 0
    s_nop 2
    v_pk_fma_f32 v[80:81], v[24:25], v[112:113], v[80:81] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[82:83], v[24:25], v[114:115], v[82:83] op_sel_hi:[0,1,1]
    v_lshlrev_b32_sdwa v22, v25, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_0
    v_lshlrev_b32_sdwa v23, v25, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_1
    ds_read_b32 v8,   v22 offset:256
    ds_read_b32 v9, v23 offset:256
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[18:19], v22 offset:32
    s_waitcnt lgkmcnt(3)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[6:7], v[96:111]
    v_pk_fma_f32 v[84:85], v[24:25], v[116:117], v[84:85] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[86:87], v[24:25], v[118:119], v[86:87] op_sel_hi:[0,1,1]
    v_lshlrev_b32_sdwa v22, v25, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_2
    v_lshlrev_b32_sdwa v23, v25, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_3
    ds_read_b32 v10,   v22 offset:256
    ds_read_b32 v11, v23 offset:256
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[20:21], v22 offset:48
    s_waitcnt lgkmcnt(3)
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
    s_xor_b32 s58, s46, 4608
    v_add_u32_e32 v22, s58, v29
    ds_write_b128 v22, v[12:15]
    s_and_saveexec_b64 s[34:35], s[52:53]
    v_mov_b32_e32 v12, 0
    v_mov_b32_e32 v13, 0
    v_mov_b32_e32 v14, 0
    v_mov_b32_e32 v15, 0
    s_and_saveexec_b64 s[36:37], s[50:51]
    ds_read_b64 v[22:23], v26 offset:1280
    s_waitcnt lgkmcnt(0)
    v_add_co_u32_e32 v22, vcc, s47, v22
    v_addc_co_u32_e32 v23, vcc, 0, v23, vcc
    global_load_dwordx4 v[12:15], v[22:23], off
    s_mov_b64 exec, s[36:37]
    s_mov_b64 exec, s[34:35]
    s_add_u32 s47, s47, 64
    v_add_u32_e32 v22, s46, v28
    ds_read2_b64 v[18:21], v22 offset0:0 offset1:2
    v_lshlrev_b32_sdwa v22, v25, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_0
    v_lshlrev_b32_sdwa v23, v25, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_1
    ds_read_b32 v4,   v22 offset:256
    ds_read_b32 v5, v23 offset:256
    v_lshlrev_b32_sdwa v22, v25, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_2
    v_lshlrev_b32_sdwa v23, v25, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_3
    ds_read_b32 v6,   v22 offset:256
    ds_read_b32 v7, v23 offset:256
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[4:5], 0
    s_nop 2
    v_pk_fma_f32 v[48:49], v[24:25], v[112:113], v[48:49] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[50:51], v[24:25], v[114:115], v[50:51] op_sel_hi:[0,1,1]
    v_lshlrev_b32_sdwa v22, v25, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_0
    v_lshlrev_b32_sdwa v23, v25, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_1
    ds_read_b32 v8,   v22 offset:256
    ds_read_b32 v9, v23 offset:256
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[18:19], v22 offset:32
    s_waitcnt lgkmcnt(3)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[6:7], v[96:111]
    v_pk_fma_f32 v[52:53], v[24:25], v[116:117], v[52:53] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[54:55], v[24:25], v[118:119], v[54:55] op_sel_hi:[0,1,1]
    v_lshlrev_b32_sdwa v22, v25, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_2
    v_lshlrev_b32_sdwa v23, v25, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_3
    ds_read_b32 v10,   v22 offset:256
    ds_read_b32 v11, v23 offset:256
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[20:21], v22 offset:48
    s_waitcnt lgkmcnt(3)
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
    v_add_u32_e32 v22, 737792, v26
    global_load_dwordx2 v[2:3], v22, s[40:41]
    v_add_u32_e32 v23, 46112, v27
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
    s_waitcnt vmcnt(2)
    s_and_saveexec_b64 s[34:35], s[52:53]
    v_add_u32_e32 v22, s46, v29
    v_add_u32_e32 v22, 3456, v22
    ds_write_b128 v22, v[12:15]
    s_mov_b64 exec, s[34:35]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_sub_u32 s45, s45, 1
    s_cmp_gt_u32 s45, 0
    s_cbranch_scc1 .Lk_loop
    v_add_u32_e32 v22, s46, v28
    ds_read2_b64 v[18:21], v22 offset0:0 offset1:2
    v_lshlrev_b32_sdwa v22, v25, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_0
    v_lshlrev_b32_sdwa v23, v25, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_1
    ds_read_b32 v4,   v22 offset:256
    ds_read_b32 v5, v23 offset:256
    v_lshlrev_b32_sdwa v22, v25, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_2
    v_lshlrev_b32_sdwa v23, v25, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_3
    ds_read_b32 v6,   v22 offset:256
    ds_read_b32 v7, v23 offset:256
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[4:5], 0
    s_nop 2
    v_pk_fma_f32 v[80:81], v[24:25], v[112:113], v[80:81] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[82:83], v[24:25], v[114:115], v[82:83] op_sel_hi:[0,1,1]
    v_lshlrev_b32_sdwa v22, v25, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_0
    v_lshlrev_b32_sdwa v23, v25, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_1
    ds_read_b32 v8,   v22 offset:256
    ds_read_b32 v9, v23 offset:256
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[18:19], v22 offset:32
    s_waitcnt lgkmcnt(3)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[6:7], v[96:111]
    v_pk_fma_f32 v[84:85], v[24:25], v[116:117], v[84:85] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[86:87], v[24:25], v[118:119], v[86:87] op_sel_hi:[0,1,1]
    v_lshlrev_b32_sdwa v22, v25, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_2
    v_lshlrev_b32_sdwa v23, v25, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_3
    ds_read_b32 v10,   v22 offset:256
    ds_read_b32 v11, v23 offset:256
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[20:21], v22 offset:48
    s_waitcnt lgkmcnt(3)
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
    v_lshlrev_b32_sdwa v22, v25, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_0
    v_lshlrev_b32_sdwa v23, v25, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_1
    ds_read_b32 v4,   v22 offset:256
    ds_read_b32 v5, v23 offset:256
    v_lshlrev_b32_sdwa v22, v25, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_2
    v_lshlrev_b32_sdwa v23, v25, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_3
    ds_read_b32 v6,   v22 offset:256
    ds_read_b32 v7, v23 offset:256
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[18:19], v[4:5], 0
    s_nop 2
    v_pk_fma_f32 v[48:49], v[24:25], v[112:113], v[48:49] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[50:51], v[24:25], v[114:115], v[50:51] op_sel_hi:[0,1,1]
    v_lshlrev_b32_sdwa v22, v25, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_0
    v_lshlrev_b32_sdwa v23, v25, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_1
    ds_read_b32 v8,   v22 offset:256
    ds_read_b32 v9, v23 offset:256
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[18:19], v22 offset:32
    s_waitcnt lgkmcnt(3)
    v_mfma_f32_32x32x8bf16_1k v[96:111], v[20:21], v[6:7], v[96:111]
    v_pk_fma_f32 v[52:53], v[24:25], v[116:117], v[52:53] op_sel_hi:[0,1,1]
    v_pk_fma_f32 v[54:55], v[24:25], v[118:119], v[54:55] op_sel_hi:[0,1,1]
    v_lshlrev_b32_sdwa v22, v25, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_2
    v_lshlrev_b32_sdwa v23, v25, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_3
    ds_read_b32 v10,   v22 offset:256
    ds_read_b32 v11, v23 offset:256
    v_add_u32_e32 v22, s46, v28
    ds_read_b64 v[20:21], v22 offset:48
    s_waitcnt lgkmcnt(3)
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
    s_xor_b32 s47, s26, 0x80000000
    s_mov_b32 s48, 0xbfb8aa3b
    s_mov_b32 s49, 0x7fff
    v_lshrrev_b32_e32 v25, 8, v26
    v_lshlrev_b32_e32 v25, 2, v25
    s_lshl_b32 s50, s44, 5
    v_add_u32_e32 v28, s50, v27
    v_lshlrev_b32_e32 v28, 1, v28
    v_mov_b32_e32 v1, 576
    s_cmp_eq_u32 s30, 64
    s_cbranch_scc1 .Lepi_full
    v_add_u32_e32 v0, 0, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c0
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v32
    v_min_f32_e32 v5, s26, v64
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c0:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 1, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c1
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v33
    v_min_f32_e32 v5, s26, v65
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c1:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 2, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c2
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v34
    v_min_f32_e32 v5, s26, v66
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c2:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 3, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c3
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v35
    v_min_f32_e32 v5, s26, v67
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c3:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 8, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c4
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v36
    v_min_f32_e32 v5, s26, v68
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c4:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 9, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c5
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v37
    v_min_f32_e32 v5, s26, v69
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c5:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 10, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c6
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v38
    v_min_f32_e32 v5, s26, v70
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c6:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 11, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c7
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v39
    v_min_f32_e32 v5, s26, v71
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c7:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 16, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c8
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v40
    v_min_f32_e32 v5, s26, v72
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c8:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 17, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c9
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v41
    v_min_f32_e32 v5, s26, v73
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c9:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 18, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c10
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v42
    v_min_f32_e32 v5, s26, v74
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c10:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 19, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c11
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v43
    v_min_f32_e32 v5, s26, v75
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c11:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 24, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c12
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v44
    v_min_f32_e32 v5, s26, v76
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c12:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 25, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c13
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v45
    v_min_f32_e32 v5, s26, v77
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c13:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 26, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c14
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v46
    v_min_f32_e32 v5, s26, v78
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c14:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 27, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m0_c15
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v47
    v_min_f32_e32 v5, s26, v79
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m0_c15:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 32, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c0
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v48
    v_min_f32_e32 v5, s26, v80
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c0:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 33, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c1
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v49
    v_min_f32_e32 v5, s26, v81
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c1:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 34, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c2
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v50
    v_min_f32_e32 v5, s26, v82
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c2:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 35, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c3
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v51
    v_min_f32_e32 v5, s26, v83
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c3:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 40, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c4
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v52
    v_min_f32_e32 v5, s26, v84
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c4:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 41, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c5
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v53
    v_min_f32_e32 v5, s26, v85
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c5:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 42, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c6
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v54
    v_min_f32_e32 v5, s26, v86
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c6:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 43, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c7
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v55
    v_min_f32_e32 v5, s26, v87
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c7:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 48, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c8
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v56
    v_min_f32_e32 v5, s26, v88
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c8:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 49, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c9
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v57
    v_min_f32_e32 v5, s26, v89
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c9:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 50, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c10
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v58
    v_min_f32_e32 v5, s26, v90
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c10:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 51, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c11
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v59
    v_min_f32_e32 v5, s26, v91
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c11:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 56, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c12
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v60
    v_min_f32_e32 v5, s26, v92
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c12:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 57, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c13
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v61
    v_min_f32_e32 v5, s26, v93
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c13:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 58, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c14
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v62
    v_min_f32_e32 v5, s26, v94
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c14:
    s_mov_b64 exec, s[52:53]
    v_add_u32_e32 v0, 59, v25
    v_cmp_gt_u32_e32 vcc, s30, v0
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz .Lskip_p_m1_c15
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v63
    v_min_f32_e32 v5, s26, v95
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lskip_p_m1_c15:
    s_mov_b64 exec, s[52:53]
    s_branch .Lexit
.Lepi_full:
    v_add_u32_e32 v0, 0, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v32
    v_min_f32_e32 v5, s26, v64
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 1, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v33
    v_min_f32_e32 v5, s26, v65
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 2, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v34
    v_min_f32_e32 v5, s26, v66
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 3, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v35
    v_min_f32_e32 v5, s26, v67
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 8, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v36
    v_min_f32_e32 v5, s26, v68
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 9, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v37
    v_min_f32_e32 v5, s26, v69
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 10, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v38
    v_min_f32_e32 v5, s26, v70
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 11, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v39
    v_min_f32_e32 v5, s26, v71
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 16, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v40
    v_min_f32_e32 v5, s26, v72
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 17, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v41
    v_min_f32_e32 v5, s26, v73
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 18, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v42
    v_min_f32_e32 v5, s26, v74
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 19, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v43
    v_min_f32_e32 v5, s26, v75
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 24, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v44
    v_min_f32_e32 v5, s26, v76
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 25, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v45
    v_min_f32_e32 v5, s26, v77
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 26, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v46
    v_min_f32_e32 v5, s26, v78
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 27, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v47
    v_min_f32_e32 v5, s26, v79
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 32, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v48
    v_min_f32_e32 v5, s26, v80
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 33, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v49
    v_min_f32_e32 v5, s26, v81
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 34, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v50
    v_min_f32_e32 v5, s26, v82
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 35, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v51
    v_min_f32_e32 v5, s26, v83
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 40, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v52
    v_min_f32_e32 v5, s26, v84
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 41, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v53
    v_min_f32_e32 v5, s26, v85
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 42, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v54
    v_min_f32_e32 v5, s26, v86
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 43, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v55
    v_min_f32_e32 v5, s26, v87
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 48, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v56
    v_min_f32_e32 v5, s26, v88
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 49, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v57
    v_min_f32_e32 v5, s26, v89
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 50, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v58
    v_min_f32_e32 v5, s26, v90
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 51, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v59
    v_min_f32_e32 v5, s26, v91
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 56, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v60
    v_min_f32_e32 v5, s26, v92
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 57, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v61
    v_min_f32_e32 v5, s26, v93
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 58, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v62
    v_min_f32_e32 v5, s26, v94
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
    v_add_u32_e32 v0, 59, v25
    v_add_u32_e32 v0, s29, v0
    v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]
    v_add_co_u32_e32 v2, vcc, v2, v28
    v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
    v_min_f32_e32 v4, s26, v63
    v_min_f32_e32 v5, s26, v95
    v_max_f32_e32 v5, s47, v5
    v_mul_f32_e32 v6, s48, v4
    v_exp_f32_e32 v6, v6
    v_add_f32_e32 v6, 1.0, v6
    v_rcp_f32_e32 v6, v6
    v_mul_f32_e32 v4, v4, v6
    v_mul_f32_e32 v4, v4, v5
    v_bfe_u32 v6, v4, 16, 1
    v_add_u32_e32 v6, s49, v6
    v_add_u32_e32 v4, v4, v6
    v_lshrrev_b32_e32 v4, 16, v4
    global_store_short v[2:3], v4, off
.Lexit:
    s_endpgm
.Lfunc_end_mxfp4_g1_l2swiz_k6:
    .size mxfp4_g1_l2swiz_k6, .Lfunc_end_mxfp4_g1_l2swiz_k6-mxfp4_g1_l2swiz_k6

.rodata
.p2align 6
.amdhsa_kernel mxfp4_g1_l2swiz_k6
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
    .amdhsa_next_free_sgpr 64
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
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 11264
    .kernarg_segment_align: 8
    .kernarg_segment_size: 80
    .max_flat_workgroup_size: 192
    .name: mxfp4_g1_l2swiz_k6
    .private_segment_fixed_size: 0
    .sgpr_count: 64
    .symbol: mxfp4_g1_l2swiz_k6.kd
    .vgpr_count: 128
    .agpr_count: 0
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
