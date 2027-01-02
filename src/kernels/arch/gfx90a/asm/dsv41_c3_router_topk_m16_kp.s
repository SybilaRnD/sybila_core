.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl dsv41_c3_router_topk_m16_kp
.p2align 8
.type dsv41_c3_router_topk_m16_kp,@function
dsv41_c3_router_topk_m16_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_mov_b64 s[24:25], s[4:5]
    s_mov_b32 s32, s16
    s_mov_b32 s33, s17
    s_mov_b32 s18, s14
    s_mov_b32 s19, s15
    s_mov_b64 s[16:17], s[12:13]
    s_mov_b64 s[12:13], s[10:11]
    s_mov_b64 s[10:11], s[8:9]
    s_mov_b64 s[8:9],   s[6:7]
    s_cmp_eq_u32 s18, 0
    s_cbranch_scc1 .Lexit
    v_and_b32_e32 v32, 63, v0
    v_lshrrev_b32_e32 v33, 6, v0
    v_and_b32_e32 v34, 15, v32
    v_lshrrev_b32_e32 v35, 4, v32
    v_lshrrev_b32_e32 v1, 3, v32
    v_and_b32_e32 v2, 7, v32
    v_readfirstlane_b32 s34, v33
    s_lshl_b32 s35, s33, 1
    s_add_u32 s35, s35, s34
    s_mul_i32 s36, s35, 640
    s_mul_i32 s30, s32, 163840
    s_add_u32 s30, s30, s36
    s_add_u32 s40, s10, s30
    s_addc_u32 s41, s11, 0
    s_add_u32 s42, s40, 81920
    s_addc_u32 s43, s41, 0
    v_mov_b32_e32 v3, 10240
    v_mad_u32_u24 v36, v1, v3, 0
    v_lshl_add_u32 v36, v2, 4, v36
    s_add_u32 s44, s8, s36
    s_addc_u32 s45, s9, 0
    v_cmp_gt_u32_e64 s[60:61], s18, v1
    v_add_u32_e32 v5, 8, v1
    v_cmp_gt_u32_e64 s[64:65], s18, v5
    s_add_u32 s46, s44, 81920
    s_addc_u32 s47, s45, 0
    s_cmp_gt_u32 s18, 8
    s_cselect_b64 s[46:47], s[46:47], s[44:45]
    s_cselect_b64 s[64:65], s[64:65], s[60:61]
    v_mov_b32_e32 v3, 144
    s_mul_i32 s48, s34, 4608
    v_mad_u32_u24 v38, v1, v3, s48
    v_lshl_add_u32 v38, v2, 4, v38
    v_add_u32_e32 v39, 2304, v38
    v_mad_u32_u24 v40, v34, v3, s48
    v_lshl_add_u32 v40, v35, 3, v40
    v_add_u32_e32 v41, 2304, v40
    v_mov_b32_e32 v16, 0
    v_mov_b32_e32 v17, 0
    v_mov_b32_e32 v18, 0
    v_mov_b32_e32 v19, 0
    v_mov_b32_e32 v20, 0
    v_mov_b32_e32 v21, 0
    v_mov_b32_e32 v22, 0
    v_mov_b32_e32 v23, 0
    v_mov_b32_e32 v44, 0
    v_mov_b32_e32 v45, 0
    v_mov_b32_e32 v46, 0
    v_mov_b32_e32 v47, 0
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_mov_b32_e32 v50, 0
    v_mov_b32_e32 v51, 0
    v_accvgpr_write_b32 a0, v16
    v_accvgpr_write_b32 a1, v16
    v_accvgpr_write_b32 a2, v16
    v_accvgpr_write_b32 a3, v16
    global_load_dwordx4 v[0:3], v36, s[40:41] offset:0 slc
    global_load_dwordx4 v[4:7], v36, s[42:43] offset:0 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[16:19], v36, s[44:45] offset:0
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx4 v[44:47], v36, s[46:47] offset:0
    s_mov_b64 exec, s[62:63]
    global_load_dwordx4 v[8:11], v36, s[40:41] offset:128 slc
    global_load_dwordx4 v[12:15], v36, s[42:43] offset:128 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[20:23], v36, s[44:45] offset:128
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx4 v[48:51], v36, s[46:47] offset:128
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_write_b128 v38, v[0:3] offset:0
    ds_write_b128 v38, v[4:7] offset:1152
    ds_write_b128 v39, v[16:19] offset:0
    ds_write_b128 v39, v[44:47] offset:1152
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v41 offset:0
    ds_read_b64 v[26:27], v40 offset:0
    ds_read_b64 v[28:29], v41 offset:32
    ds_read_b64 v[30:31], v40 offset:32
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    ds_read_b64 v[24:25], v41 offset:64
    ds_read_b64 v[26:27], v40 offset:64
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_nop 3
    ds_read_b64 v[28:29], v41 offset:96
    ds_read_b64 v[30:31], v40 offset:96
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    global_load_dwordx4 v[0:3], v36, s[40:41] offset:256 slc
    global_load_dwordx4 v[4:7], v36, s[42:43] offset:256 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[16:19], v36, s[44:45] offset:256
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx4 v[44:47], v36, s[46:47] offset:256
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_write_b128 v38, v[8:11] offset:0
    ds_write_b128 v38, v[12:15] offset:1152
    ds_write_b128 v39, v[20:23] offset:0
    ds_write_b128 v39, v[48:51] offset:1152
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v41 offset:0
    ds_read_b64 v[26:27], v40 offset:0
    ds_read_b64 v[28:29], v41 offset:32
    ds_read_b64 v[30:31], v40 offset:32
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    ds_read_b64 v[24:25], v41 offset:64
    ds_read_b64 v[26:27], v40 offset:64
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_nop 3
    ds_read_b64 v[28:29], v41 offset:96
    ds_read_b64 v[30:31], v40 offset:96
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    global_load_dwordx4 v[8:11], v36, s[40:41] offset:384 slc
    global_load_dwordx4 v[12:15], v36, s[42:43] offset:384 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[20:23], v36, s[44:45] offset:384
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx4 v[48:51], v36, s[46:47] offset:384
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_write_b128 v38, v[0:3] offset:0
    ds_write_b128 v38, v[4:7] offset:1152
    ds_write_b128 v39, v[16:19] offset:0
    ds_write_b128 v39, v[44:47] offset:1152
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v41 offset:0
    ds_read_b64 v[26:27], v40 offset:0
    ds_read_b64 v[28:29], v41 offset:32
    ds_read_b64 v[30:31], v40 offset:32
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    ds_read_b64 v[24:25], v41 offset:64
    ds_read_b64 v[26:27], v40 offset:64
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_nop 3
    ds_read_b64 v[28:29], v41 offset:96
    ds_read_b64 v[30:31], v40 offset:96
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    global_load_dwordx4 v[0:3], v36, s[40:41] offset:512 slc
    global_load_dwordx4 v[4:7], v36, s[42:43] offset:512 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[16:19], v36, s[44:45] offset:512
    s_mov_b64 exec, s[62:63]
    s_and_saveexec_b64 s[62:63], s[64:65]
    global_load_dwordx4 v[44:47], v36, s[46:47] offset:512
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(4)
    ds_write_b128 v38, v[8:11] offset:0
    ds_write_b128 v38, v[12:15] offset:1152
    ds_write_b128 v39, v[20:23] offset:0
    ds_write_b128 v39, v[48:51] offset:1152
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v41 offset:0
    ds_read_b64 v[26:27], v40 offset:0
    ds_read_b64 v[28:29], v41 offset:32
    ds_read_b64 v[30:31], v40 offset:32
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    ds_read_b64 v[24:25], v41 offset:64
    ds_read_b64 v[26:27], v40 offset:64
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_nop 3
    ds_read_b64 v[28:29], v41 offset:96
    ds_read_b64 v[30:31], v40 offset:96
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_waitcnt vmcnt(0)
    ds_write_b128 v38, v[0:3] offset:0
    ds_write_b128 v38, v[4:7] offset:1152
    ds_write_b128 v39, v[16:19] offset:0
    ds_write_b128 v39, v[44:47] offset:1152
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v41 offset:0
    ds_read_b64 v[26:27], v40 offset:0
    ds_read_b64 v[28:29], v41 offset:32
    ds_read_b64 v[30:31], v40 offset:32
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    ds_read_b64 v[24:25], v41 offset:64
    ds_read_b64 v[26:27], v40 offset:64
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_nop 3
    ds_read_b64 v[28:29], v41 offset:96
    ds_read_b64 v[30:31], v40 offset:96
    s_waitcnt lgkmcnt(2)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_nop 3
    s_waitcnt lgkmcnt(0)
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_nop 15
    s_nop 3
    v_accvgpr_read_b32 v20, a0
    v_accvgpr_read_b32 v21, a1
    v_accvgpr_read_b32 v22, a2
    v_accvgpr_read_b32 v23, a3
    s_barrier
    s_cmp_eq_u32 s34, 1
    s_cbranch_scc0 .Lred_w0_wait
    v_lshlrev_b32_e32 v1, 2, v32
    ds_write_b32 v1, v20 offset:0
    ds_write_b32 v1, v21 offset:256
    ds_write_b32 v1, v22 offset:512
    ds_write_b32 v1, v23 offset:768
    s_waitcnt lgkmcnt(0)
.Lred_w0_wait:
    s_barrier
    s_mul_i32 s45, s18, 1536
    s_cmp_eq_u32 s34, 0
    s_cbranch_scc0 .Lstore_sync
    v_lshlrev_b32_e32 v1, 2, v32
    ds_read_b32 v12, v1 offset:0
    ds_read_b32 v13, v1 offset:256
    ds_read_b32 v14, v1 offset:512
    ds_read_b32 v15, v1 offset:768
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v20, v20, v12
    v_add_f32_e32 v21, v21, v13
    v_add_f32_e32 v22, v22, v14
    v_add_f32_e32 v23, v23, v15
    s_mul_i32 s39, s45, s33
    s_lshl_b32 s38, s32, 6
    s_add_u32 s39, s39, s38
    s_add_u32 s40, s12, s39
    s_addc_u32 s41, s13, 0
    v_lshlrev_b32_e32 v3, 2, v34
    v_lshlrev_b32_e32 v2, 2, v35
    v_mov_b32_e32 v7, 1536
    v_mov_b32_e32 v4, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mad_u32_u24 v6, v4, v7, v3
    global_store_dword v6, v20, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 1, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mad_u32_u24 v6, v4, v7, v3
    global_store_dword v6, v21, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 2, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mad_u32_u24 v6, v4, v7, v3
    global_store_dword v6, v22, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 3, v2
    v_cmp_gt_u32_e32 vcc, s18, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mad_u32_u24 v6, v4, v7, v3
    global_store_dword v6, v23, s[40:41]
    s_mov_b64 exec, s[62:63]
.Lstore_sync:
    s_waitcnt vmcnt(0)
    s_barrier
    s_cmp_eq_u32 s34, 0
    s_cbranch_scc0 .Lwait_is_last
    v_cmp_eq_u32_e32 vcc, 0, v32
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v0, 0
    v_mov_b32_e32 v1, 1
    global_atomic_add v2, v0, v1, s[16:17] glc
    s_waitcnt vmcnt(0)
    v_cmp_eq_u32_e32 vcc, 191, v2
    v_cndmask_b32_e32 v3, 0, v1, vcc
    ds_write_b32 v0, v3 offset:0
    s_mov_b64 exec, s[62:63]
    s_waitcnt lgkmcnt(0)
.Lwait_is_last:
    s_barrier
    v_mov_b32_e32 v0, 0
    ds_read_b32 v1, v0 offset:0
    s_waitcnt lgkmcnt(0)
    v_readfirstlane_b32 s39, v1
    s_cmp_eq_u32 s39, 1
    s_cbranch_scc0 .Lexit
    buffer_wbinvl1_vol
    s_load_dwordx4 s[28:31], s[24:25], 0x28
    s_load_dwordx4 s[36:39], s[24:25], 0x38
    s_load_dwordx2 s[40:41], s[24:25], 0x48
    s_mov_b32 s60, 0x7FFFFFFF
    s_mov_b32 s61, 0xBFB8AA3B
    s_mov_b32 s62, 0x3F317218
    s_mov_b32 s63, 0x41A00000
    s_mov_b32 s64, 0x7F800000
    s_mov_b32 s65, 0xF149F2CA
    s_mov_b32 s66, 0x80000000
    v_mov_b32_e32 v43, s65
    v_mov_b32_e32 v44, 0
    s_waitcnt lgkmcnt(0)
    s_mov_b32 s46, s34
.Ltok_loop:
    s_cmp_lt_u32 s46, s18
    s_cbranch_scc0 .Ltok_done
    s_mov_b64 s[48:49], s[28:29]
    s_or_b32 s50, s36, s37
    s_cmp_eq_u32 s50, 0
    s_cbranch_scc1 .Lbias_ready
    s_or_b32 s50, s30, s31
    s_cmp_eq_u32 s50, 0
    s_cbranch_scc1 .Lbias_ready
    s_lshl_b32 s50, s46, 2
    s_load_dword s51, s[36:37], s50
    s_waitcnt lgkmcnt(0)
    s_cmp_lt_i32 s51, 0
    s_cbranch_scc1 .Lbias_ready
    s_mov_b64 s[48:49], s[30:31]
.Lbias_ready:
    s_or_b32 s52, s48, s49
    s_mul_i32 s50, s46, 1536
    s_add_u32 s42, s12, s50
    s_addc_u32 s43, s13, 0
    v_lshlrev_b32_e32 v33, 2, v32
    v_mov_b32_e32 v34, v33
    global_load_dword v24, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v25, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v26, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v27, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v28, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v29, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v30, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v31, v34, s[42:43] glc
    v_mov_b32_e32 v35, 0
    s_cmp_eq_u32 s52, 0
    s_cbranch_scc1 .Lno_bias_0
    global_load_dword v35, v33, s[48:49]
.Lno_bias_0:
    s_waitcnt vmcnt(0)
    v_add_f32_e32 v24, v24, v25
    v_add_f32_e32 v24, v24, v26
    v_add_f32_e32 v24, v24, v27
    v_add_f32_e32 v24, v24, v28
    v_add_f32_e32 v24, v24, v29
    v_add_f32_e32 v24, v24, v30
    v_add_f32_e32 v24, v24, v31
    v_and_b32_e32 v25, s60, v24
    v_cmp_gt_u32_e64 s[68:69], v25, s64
    v_mul_f32_e32 v26, s61, v25
    v_exp_f32_e32 v26, v26
    v_add_f32_e32 v26, 1.0, v26
    v_log_f32_e32 v26, v26
    v_max_f32_e32 v27, 0, v24
    v_fma_f32 v26, v26, s62, v27
    v_cmp_lt_f32_e32 vcc, s63, v24
    v_cndmask_b32_e32 v26, v26, v24, vcc
    v_sqrt_f32_e32 v26, v26
    v_and_b32_e32 v27, s60, v26
    v_cmp_gt_u32_e64 s[70:71], s64, v27
    s_andn2_b64 vcc, s[70:71], s[68:69]
    v_cndmask_b32_e32 v0, 0, v26, vcc
    v_add_f32_e32 v28, v0, v35
    v_and_b32_e32 v27, s60, v28
    v_cmp_gt_u32_e64 s[70:71], s64, v27
    s_andn2_b64 vcc, s[70:71], s[68:69]
    v_cndmask_b32_e32 v28, v43, v28, vcc
    v_add_f32_e32 v28, 0, v28
    v_xor_b32_e32 v29, -1, v28
    v_xor_b32_e32 v30, s66, v28
    v_cmp_le_u32_e32 vcc, s66, v28
    v_cndmask_b32_e32 v7, v30, v29, vcc
    v_max_u32_e32 v7, 1, v7
    v_sub_u32_e32 v6, s60, v32
    v_add_u32_e32 v33, 256, v33
    v_mov_b32_e32 v34, v33
    global_load_dword v24, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v25, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v26, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v27, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v28, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v29, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v30, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v31, v34, s[42:43] glc
    v_mov_b32_e32 v35, 0
    s_cmp_eq_u32 s52, 0
    s_cbranch_scc1 .Lno_bias_1
    global_load_dword v35, v33, s[48:49]
.Lno_bias_1:
    s_waitcnt vmcnt(0)
    v_add_f32_e32 v24, v24, v25
    v_add_f32_e32 v24, v24, v26
    v_add_f32_e32 v24, v24, v27
    v_add_f32_e32 v24, v24, v28
    v_add_f32_e32 v24, v24, v29
    v_add_f32_e32 v24, v24, v30
    v_add_f32_e32 v24, v24, v31
    v_and_b32_e32 v25, s60, v24
    v_cmp_gt_u32_e64 s[68:69], v25, s64
    v_mul_f32_e32 v26, s61, v25
    v_exp_f32_e32 v26, v26
    v_add_f32_e32 v26, 1.0, v26
    v_log_f32_e32 v26, v26
    v_max_f32_e32 v27, 0, v24
    v_fma_f32 v26, v26, s62, v27
    v_cmp_lt_f32_e32 vcc, s63, v24
    v_cndmask_b32_e32 v26, v26, v24, vcc
    v_sqrt_f32_e32 v26, v26
    v_and_b32_e32 v27, s60, v26
    v_cmp_gt_u32_e64 s[70:71], s64, v27
    s_andn2_b64 vcc, s[70:71], s[68:69]
    v_cndmask_b32_e32 v1, 0, v26, vcc
    v_add_f32_e32 v28, v1, v35
    v_and_b32_e32 v27, s60, v28
    v_cmp_gt_u32_e64 s[70:71], s64, v27
    s_andn2_b64 vcc, s[70:71], s[68:69]
    v_cndmask_b32_e32 v28, v43, v28, vcc
    v_add_f32_e32 v28, 0, v28
    v_xor_b32_e32 v29, -1, v28
    v_xor_b32_e32 v30, s66, v28
    v_cmp_le_u32_e32 vcc, s66, v28
    v_cndmask_b32_e32 v9, v30, v29, vcc
    v_max_u32_e32 v9, 1, v9
    v_add_u32_e32 v30, 64, v32
    v_sub_u32_e32 v8, s60, v30
    v_add_u32_e32 v33, 256, v33
    v_mov_b32_e32 v34, v33
    global_load_dword v24, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v25, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v26, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v27, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v28, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v29, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v30, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v31, v34, s[42:43] glc
    v_mov_b32_e32 v35, 0
    s_cmp_eq_u32 s52, 0
    s_cbranch_scc1 .Lno_bias_2
    global_load_dword v35, v33, s[48:49]
.Lno_bias_2:
    s_waitcnt vmcnt(0)
    v_add_f32_e32 v24, v24, v25
    v_add_f32_e32 v24, v24, v26
    v_add_f32_e32 v24, v24, v27
    v_add_f32_e32 v24, v24, v28
    v_add_f32_e32 v24, v24, v29
    v_add_f32_e32 v24, v24, v30
    v_add_f32_e32 v24, v24, v31
    v_and_b32_e32 v25, s60, v24
    v_cmp_gt_u32_e64 s[68:69], v25, s64
    v_mul_f32_e32 v26, s61, v25
    v_exp_f32_e32 v26, v26
    v_add_f32_e32 v26, 1.0, v26
    v_log_f32_e32 v26, v26
    v_max_f32_e32 v27, 0, v24
    v_fma_f32 v26, v26, s62, v27
    v_cmp_lt_f32_e32 vcc, s63, v24
    v_cndmask_b32_e32 v26, v26, v24, vcc
    v_sqrt_f32_e32 v26, v26
    v_and_b32_e32 v27, s60, v26
    v_cmp_gt_u32_e64 s[70:71], s64, v27
    s_andn2_b64 vcc, s[70:71], s[68:69]
    v_cndmask_b32_e32 v2, 0, v26, vcc
    v_add_f32_e32 v28, v2, v35
    v_and_b32_e32 v27, s60, v28
    v_cmp_gt_u32_e64 s[70:71], s64, v27
    s_andn2_b64 vcc, s[70:71], s[68:69]
    v_cndmask_b32_e32 v28, v43, v28, vcc
    v_add_f32_e32 v28, 0, v28
    v_xor_b32_e32 v29, -1, v28
    v_xor_b32_e32 v30, s66, v28
    v_cmp_le_u32_e32 vcc, s66, v28
    v_cndmask_b32_e32 v11, v30, v29, vcc
    v_max_u32_e32 v11, 1, v11
    v_add_u32_e32 v30, 128, v32
    v_sub_u32_e32 v10, s60, v30
    v_add_u32_e32 v33, 256, v33
    v_mov_b32_e32 v34, v33
    global_load_dword v24, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v25, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v26, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v27, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v28, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v29, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v30, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v31, v34, s[42:43] glc
    v_mov_b32_e32 v35, 0
    s_cmp_eq_u32 s52, 0
    s_cbranch_scc1 .Lno_bias_3
    global_load_dword v35, v33, s[48:49]
.Lno_bias_3:
    s_waitcnt vmcnt(0)
    v_add_f32_e32 v24, v24, v25
    v_add_f32_e32 v24, v24, v26
    v_add_f32_e32 v24, v24, v27
    v_add_f32_e32 v24, v24, v28
    v_add_f32_e32 v24, v24, v29
    v_add_f32_e32 v24, v24, v30
    v_add_f32_e32 v24, v24, v31
    v_and_b32_e32 v25, s60, v24
    v_cmp_gt_u32_e64 s[68:69], v25, s64
    v_mul_f32_e32 v26, s61, v25
    v_exp_f32_e32 v26, v26
    v_add_f32_e32 v26, 1.0, v26
    v_log_f32_e32 v26, v26
    v_max_f32_e32 v27, 0, v24
    v_fma_f32 v26, v26, s62, v27
    v_cmp_lt_f32_e32 vcc, s63, v24
    v_cndmask_b32_e32 v26, v26, v24, vcc
    v_sqrt_f32_e32 v26, v26
    v_and_b32_e32 v27, s60, v26
    v_cmp_gt_u32_e64 s[70:71], s64, v27
    s_andn2_b64 vcc, s[70:71], s[68:69]
    v_cndmask_b32_e32 v3, 0, v26, vcc
    v_add_f32_e32 v28, v3, v35
    v_and_b32_e32 v27, s60, v28
    v_cmp_gt_u32_e64 s[70:71], s64, v27
    s_andn2_b64 vcc, s[70:71], s[68:69]
    v_cndmask_b32_e32 v28, v43, v28, vcc
    v_add_f32_e32 v28, 0, v28
    v_xor_b32_e32 v29, -1, v28
    v_xor_b32_e32 v30, s66, v28
    v_cmp_le_u32_e32 vcc, s66, v28
    v_cndmask_b32_e32 v13, v30, v29, vcc
    v_max_u32_e32 v13, 1, v13
    v_add_u32_e32 v30, 192, v32
    v_sub_u32_e32 v12, s60, v30
    v_add_u32_e32 v33, 256, v33
    v_mov_b32_e32 v34, v33
    global_load_dword v24, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v25, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v26, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v27, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v28, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v29, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v30, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v31, v34, s[42:43] glc
    v_mov_b32_e32 v35, 0
    s_cmp_eq_u32 s52, 0
    s_cbranch_scc1 .Lno_bias_4
    global_load_dword v35, v33, s[48:49]
.Lno_bias_4:
    s_waitcnt vmcnt(0)
    v_add_f32_e32 v24, v24, v25
    v_add_f32_e32 v24, v24, v26
    v_add_f32_e32 v24, v24, v27
    v_add_f32_e32 v24, v24, v28
    v_add_f32_e32 v24, v24, v29
    v_add_f32_e32 v24, v24, v30
    v_add_f32_e32 v24, v24, v31
    v_and_b32_e32 v25, s60, v24
    v_cmp_gt_u32_e64 s[68:69], v25, s64
    v_mul_f32_e32 v26, s61, v25
    v_exp_f32_e32 v26, v26
    v_add_f32_e32 v26, 1.0, v26
    v_log_f32_e32 v26, v26
    v_max_f32_e32 v27, 0, v24
    v_fma_f32 v26, v26, s62, v27
    v_cmp_lt_f32_e32 vcc, s63, v24
    v_cndmask_b32_e32 v26, v26, v24, vcc
    v_sqrt_f32_e32 v26, v26
    v_and_b32_e32 v27, s60, v26
    v_cmp_gt_u32_e64 s[70:71], s64, v27
    s_andn2_b64 vcc, s[70:71], s[68:69]
    v_cndmask_b32_e32 v4, 0, v26, vcc
    v_add_f32_e32 v28, v4, v35
    v_and_b32_e32 v27, s60, v28
    v_cmp_gt_u32_e64 s[70:71], s64, v27
    s_andn2_b64 vcc, s[70:71], s[68:69]
    v_cndmask_b32_e32 v28, v43, v28, vcc
    v_add_f32_e32 v28, 0, v28
    v_xor_b32_e32 v29, -1, v28
    v_xor_b32_e32 v30, s66, v28
    v_cmp_le_u32_e32 vcc, s66, v28
    v_cndmask_b32_e32 v15, v30, v29, vcc
    v_max_u32_e32 v15, 1, v15
    v_add_u32_e32 v30, 256, v32
    v_sub_u32_e32 v14, s60, v30
    v_add_u32_e32 v33, 256, v33
    v_mov_b32_e32 v34, v33
    global_load_dword v24, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v25, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v26, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v27, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v28, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v29, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v30, v34, s[42:43] glc
    v_add_u32_e32 v34, s45, v34
    global_load_dword v31, v34, s[42:43] glc
    v_mov_b32_e32 v35, 0
    s_cmp_eq_u32 s52, 0
    s_cbranch_scc1 .Lno_bias_5
    global_load_dword v35, v33, s[48:49]
.Lno_bias_5:
    s_waitcnt vmcnt(0)
    v_add_f32_e32 v24, v24, v25
    v_add_f32_e32 v24, v24, v26
    v_add_f32_e32 v24, v24, v27
    v_add_f32_e32 v24, v24, v28
    v_add_f32_e32 v24, v24, v29
    v_add_f32_e32 v24, v24, v30
    v_add_f32_e32 v24, v24, v31
    v_and_b32_e32 v25, s60, v24
    v_cmp_gt_u32_e64 s[68:69], v25, s64
    v_mul_f32_e32 v26, s61, v25
    v_exp_f32_e32 v26, v26
    v_add_f32_e32 v26, 1.0, v26
    v_log_f32_e32 v26, v26
    v_max_f32_e32 v27, 0, v24
    v_fma_f32 v26, v26, s62, v27
    v_cmp_lt_f32_e32 vcc, s63, v24
    v_cndmask_b32_e32 v26, v26, v24, vcc
    v_sqrt_f32_e32 v26, v26
    v_and_b32_e32 v27, s60, v26
    v_cmp_gt_u32_e64 s[70:71], s64, v27
    s_andn2_b64 vcc, s[70:71], s[68:69]
    v_cndmask_b32_e32 v5, 0, v26, vcc
    v_add_f32_e32 v28, v5, v35
    v_and_b32_e32 v27, s60, v28
    v_cmp_gt_u32_e64 s[70:71], s64, v27
    s_andn2_b64 vcc, s[70:71], s[68:69]
    v_cndmask_b32_e32 v28, v43, v28, vcc
    v_add_f32_e32 v28, 0, v28
    v_xor_b32_e32 v29, -1, v28
    v_xor_b32_e32 v30, s66, v28
    v_cmp_le_u32_e32 vcc, s66, v28
    v_cndmask_b32_e32 v17, v30, v29, vcc
    v_max_u32_e32 v17, 1, v17
    v_add_u32_e32 v30, 320, v32
    v_sub_u32_e32 v16, s60, v30
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v24, v6
    v_mov_b32_e32 v25, v7
    v_cmp_gt_u64_e32 vcc, v[8:9], v[24:25]
    v_cndmask_b32_e32 v24, v24, v8, vcc
    v_cndmask_b32_e32 v25, v25, v9, vcc
    v_cmp_gt_u64_e32 vcc, v[10:11], v[24:25]
    v_cndmask_b32_e32 v24, v24, v10, vcc
    v_cndmask_b32_e32 v25, v25, v11, vcc
    v_cmp_gt_u64_e32 vcc, v[12:13], v[24:25]
    v_cndmask_b32_e32 v24, v24, v12, vcc
    v_cndmask_b32_e32 v25, v25, v13, vcc
    v_cmp_gt_u64_e32 vcc, v[14:15], v[24:25]
    v_cndmask_b32_e32 v24, v24, v14, vcc
    v_cndmask_b32_e32 v25, v25, v15, vcc
    v_cmp_gt_u64_e32 vcc, v[16:17], v[24:25]
    v_cndmask_b32_e32 v24, v24, v16, vcc
    v_cndmask_b32_e32 v25, v25, v17, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 row_half_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 row_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 0
    v_readlane_b32 s54, v24, 0
    v_readlane_b32 s55, v25, 0
    v_readlane_b32 s56, v24, 16
    v_readlane_b32 s57, v25, 16
    v_readlane_b32 s68, v24, 32
    v_readlane_b32 s69, v25, 32
    v_readlane_b32 s70, v24, 48
    v_readlane_b32 s71, v25, 48
    v_mov_b32_e32 v24, s54
    v_mov_b32_e32 v25, s55
    v_mov_b32_e32 v26, s56
    v_mov_b32_e32 v27, s57
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    v_mov_b32_e32 v26, s68
    v_mov_b32_e32 v27, s69
    v_mov_b32_e32 v28, s70
    v_mov_b32_e32 v29, s71
    v_cmp_gt_u64_e32 vcc, v[28:29], v[26:27]
    v_cndmask_b32_e32 v26, v26, v28, vcc
    v_cndmask_b32_e32 v27, v27, v29, vcc
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 0
    v_readlane_b32 s54, v24, 0
    v_readlane_b32 s55, v25, 0
    s_or_b32 s56, s54, s55
    s_sub_u32 s57, s60, s54
    s_cmp_eq_u32 s56, 0
    s_cselect_b32 s57, 0, s57
    s_and_b32 s58, s57, 63
    v_mov_b32_e32 v28, 0
    v_cmp_eq_u64_e32 vcc, v[6:7], v[24:25]
    v_cndmask_b32_e32 v28, v28, v0, vcc
    v_cndmask_b32_e32 v6, v6, v44, vcc
    v_cndmask_b32_e32 v7, v7, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[8:9], v[24:25]
    v_cndmask_b32_e32 v28, v28, v1, vcc
    v_cndmask_b32_e32 v8, v8, v44, vcc
    v_cndmask_b32_e32 v9, v9, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[10:11], v[24:25]
    v_cndmask_b32_e32 v28, v28, v2, vcc
    v_cndmask_b32_e32 v10, v10, v44, vcc
    v_cndmask_b32_e32 v11, v11, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[12:13], v[24:25]
    v_cndmask_b32_e32 v28, v28, v3, vcc
    v_cndmask_b32_e32 v12, v12, v44, vcc
    v_cndmask_b32_e32 v13, v13, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[14:15], v[24:25]
    v_cndmask_b32_e32 v28, v28, v4, vcc
    v_cndmask_b32_e32 v14, v14, v44, vcc
    v_cndmask_b32_e32 v15, v15, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[16:17], v[24:25]
    v_cndmask_b32_e32 v28, v28, v5, vcc
    v_cndmask_b32_e32 v16, v16, v44, vcc
    v_cndmask_b32_e32 v17, v17, v44, vcc
    s_nop 0
    v_readlane_b32 s59, v28, s58
    s_cmp_eq_u32 s56, 0
    s_cselect_b32 s59, 0, s59
    v_cmp_eq_u32_e32 vcc, 0, v32
    v_mov_b32_e32 v29, s57
    v_cndmask_b32_e32 v38, v38, v29, vcc
    v_mov_b32_e32 v30, s59
    v_cndmask_b32_e32 v39, v39, v30, vcc
    v_add_f32_e32 v40, s59, v40
    v_mov_b32_e32 v24, v6
    v_mov_b32_e32 v25, v7
    v_cmp_gt_u64_e32 vcc, v[8:9], v[24:25]
    v_cndmask_b32_e32 v24, v24, v8, vcc
    v_cndmask_b32_e32 v25, v25, v9, vcc
    v_cmp_gt_u64_e32 vcc, v[10:11], v[24:25]
    v_cndmask_b32_e32 v24, v24, v10, vcc
    v_cndmask_b32_e32 v25, v25, v11, vcc
    v_cmp_gt_u64_e32 vcc, v[12:13], v[24:25]
    v_cndmask_b32_e32 v24, v24, v12, vcc
    v_cndmask_b32_e32 v25, v25, v13, vcc
    v_cmp_gt_u64_e32 vcc, v[14:15], v[24:25]
    v_cndmask_b32_e32 v24, v24, v14, vcc
    v_cndmask_b32_e32 v25, v25, v15, vcc
    v_cmp_gt_u64_e32 vcc, v[16:17], v[24:25]
    v_cndmask_b32_e32 v24, v24, v16, vcc
    v_cndmask_b32_e32 v25, v25, v17, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 row_half_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 row_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 0
    v_readlane_b32 s54, v24, 0
    v_readlane_b32 s55, v25, 0
    v_readlane_b32 s56, v24, 16
    v_readlane_b32 s57, v25, 16
    v_readlane_b32 s68, v24, 32
    v_readlane_b32 s69, v25, 32
    v_readlane_b32 s70, v24, 48
    v_readlane_b32 s71, v25, 48
    v_mov_b32_e32 v24, s54
    v_mov_b32_e32 v25, s55
    v_mov_b32_e32 v26, s56
    v_mov_b32_e32 v27, s57
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    v_mov_b32_e32 v26, s68
    v_mov_b32_e32 v27, s69
    v_mov_b32_e32 v28, s70
    v_mov_b32_e32 v29, s71
    v_cmp_gt_u64_e32 vcc, v[28:29], v[26:27]
    v_cndmask_b32_e32 v26, v26, v28, vcc
    v_cndmask_b32_e32 v27, v27, v29, vcc
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 0
    v_readlane_b32 s54, v24, 0
    v_readlane_b32 s55, v25, 0
    s_or_b32 s56, s54, s55
    s_sub_u32 s57, s60, s54
    s_cmp_eq_u32 s56, 0
    s_cselect_b32 s57, 0, s57
    s_and_b32 s58, s57, 63
    v_mov_b32_e32 v28, 0
    v_cmp_eq_u64_e32 vcc, v[6:7], v[24:25]
    v_cndmask_b32_e32 v28, v28, v0, vcc
    v_cndmask_b32_e32 v6, v6, v44, vcc
    v_cndmask_b32_e32 v7, v7, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[8:9], v[24:25]
    v_cndmask_b32_e32 v28, v28, v1, vcc
    v_cndmask_b32_e32 v8, v8, v44, vcc
    v_cndmask_b32_e32 v9, v9, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[10:11], v[24:25]
    v_cndmask_b32_e32 v28, v28, v2, vcc
    v_cndmask_b32_e32 v10, v10, v44, vcc
    v_cndmask_b32_e32 v11, v11, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[12:13], v[24:25]
    v_cndmask_b32_e32 v28, v28, v3, vcc
    v_cndmask_b32_e32 v12, v12, v44, vcc
    v_cndmask_b32_e32 v13, v13, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[14:15], v[24:25]
    v_cndmask_b32_e32 v28, v28, v4, vcc
    v_cndmask_b32_e32 v14, v14, v44, vcc
    v_cndmask_b32_e32 v15, v15, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[16:17], v[24:25]
    v_cndmask_b32_e32 v28, v28, v5, vcc
    v_cndmask_b32_e32 v16, v16, v44, vcc
    v_cndmask_b32_e32 v17, v17, v44, vcc
    s_nop 0
    v_readlane_b32 s59, v28, s58
    s_cmp_eq_u32 s56, 0
    s_cselect_b32 s59, 0, s59
    v_cmp_eq_u32_e32 vcc, 1, v32
    v_mov_b32_e32 v29, s57
    v_cndmask_b32_e32 v38, v38, v29, vcc
    v_mov_b32_e32 v30, s59
    v_cndmask_b32_e32 v39, v39, v30, vcc
    v_add_f32_e32 v40, s59, v40
    v_mov_b32_e32 v24, v6
    v_mov_b32_e32 v25, v7
    v_cmp_gt_u64_e32 vcc, v[8:9], v[24:25]
    v_cndmask_b32_e32 v24, v24, v8, vcc
    v_cndmask_b32_e32 v25, v25, v9, vcc
    v_cmp_gt_u64_e32 vcc, v[10:11], v[24:25]
    v_cndmask_b32_e32 v24, v24, v10, vcc
    v_cndmask_b32_e32 v25, v25, v11, vcc
    v_cmp_gt_u64_e32 vcc, v[12:13], v[24:25]
    v_cndmask_b32_e32 v24, v24, v12, vcc
    v_cndmask_b32_e32 v25, v25, v13, vcc
    v_cmp_gt_u64_e32 vcc, v[14:15], v[24:25]
    v_cndmask_b32_e32 v24, v24, v14, vcc
    v_cndmask_b32_e32 v25, v25, v15, vcc
    v_cmp_gt_u64_e32 vcc, v[16:17], v[24:25]
    v_cndmask_b32_e32 v24, v24, v16, vcc
    v_cndmask_b32_e32 v25, v25, v17, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 row_half_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 row_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 0
    v_readlane_b32 s54, v24, 0
    v_readlane_b32 s55, v25, 0
    v_readlane_b32 s56, v24, 16
    v_readlane_b32 s57, v25, 16
    v_readlane_b32 s68, v24, 32
    v_readlane_b32 s69, v25, 32
    v_readlane_b32 s70, v24, 48
    v_readlane_b32 s71, v25, 48
    v_mov_b32_e32 v24, s54
    v_mov_b32_e32 v25, s55
    v_mov_b32_e32 v26, s56
    v_mov_b32_e32 v27, s57
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    v_mov_b32_e32 v26, s68
    v_mov_b32_e32 v27, s69
    v_mov_b32_e32 v28, s70
    v_mov_b32_e32 v29, s71
    v_cmp_gt_u64_e32 vcc, v[28:29], v[26:27]
    v_cndmask_b32_e32 v26, v26, v28, vcc
    v_cndmask_b32_e32 v27, v27, v29, vcc
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 0
    v_readlane_b32 s54, v24, 0
    v_readlane_b32 s55, v25, 0
    s_or_b32 s56, s54, s55
    s_sub_u32 s57, s60, s54
    s_cmp_eq_u32 s56, 0
    s_cselect_b32 s57, 0, s57
    s_and_b32 s58, s57, 63
    v_mov_b32_e32 v28, 0
    v_cmp_eq_u64_e32 vcc, v[6:7], v[24:25]
    v_cndmask_b32_e32 v28, v28, v0, vcc
    v_cndmask_b32_e32 v6, v6, v44, vcc
    v_cndmask_b32_e32 v7, v7, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[8:9], v[24:25]
    v_cndmask_b32_e32 v28, v28, v1, vcc
    v_cndmask_b32_e32 v8, v8, v44, vcc
    v_cndmask_b32_e32 v9, v9, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[10:11], v[24:25]
    v_cndmask_b32_e32 v28, v28, v2, vcc
    v_cndmask_b32_e32 v10, v10, v44, vcc
    v_cndmask_b32_e32 v11, v11, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[12:13], v[24:25]
    v_cndmask_b32_e32 v28, v28, v3, vcc
    v_cndmask_b32_e32 v12, v12, v44, vcc
    v_cndmask_b32_e32 v13, v13, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[14:15], v[24:25]
    v_cndmask_b32_e32 v28, v28, v4, vcc
    v_cndmask_b32_e32 v14, v14, v44, vcc
    v_cndmask_b32_e32 v15, v15, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[16:17], v[24:25]
    v_cndmask_b32_e32 v28, v28, v5, vcc
    v_cndmask_b32_e32 v16, v16, v44, vcc
    v_cndmask_b32_e32 v17, v17, v44, vcc
    s_nop 0
    v_readlane_b32 s59, v28, s58
    s_cmp_eq_u32 s56, 0
    s_cselect_b32 s59, 0, s59
    v_cmp_eq_u32_e32 vcc, 2, v32
    v_mov_b32_e32 v29, s57
    v_cndmask_b32_e32 v38, v38, v29, vcc
    v_mov_b32_e32 v30, s59
    v_cndmask_b32_e32 v39, v39, v30, vcc
    v_add_f32_e32 v40, s59, v40
    v_mov_b32_e32 v24, v6
    v_mov_b32_e32 v25, v7
    v_cmp_gt_u64_e32 vcc, v[8:9], v[24:25]
    v_cndmask_b32_e32 v24, v24, v8, vcc
    v_cndmask_b32_e32 v25, v25, v9, vcc
    v_cmp_gt_u64_e32 vcc, v[10:11], v[24:25]
    v_cndmask_b32_e32 v24, v24, v10, vcc
    v_cndmask_b32_e32 v25, v25, v11, vcc
    v_cmp_gt_u64_e32 vcc, v[12:13], v[24:25]
    v_cndmask_b32_e32 v24, v24, v12, vcc
    v_cndmask_b32_e32 v25, v25, v13, vcc
    v_cmp_gt_u64_e32 vcc, v[14:15], v[24:25]
    v_cndmask_b32_e32 v24, v24, v14, vcc
    v_cndmask_b32_e32 v25, v25, v15, vcc
    v_cmp_gt_u64_e32 vcc, v[16:17], v[24:25]
    v_cndmask_b32_e32 v24, v24, v16, vcc
    v_cndmask_b32_e32 v25, v25, v17, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 row_half_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 row_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 0
    v_readlane_b32 s54, v24, 0
    v_readlane_b32 s55, v25, 0
    v_readlane_b32 s56, v24, 16
    v_readlane_b32 s57, v25, 16
    v_readlane_b32 s68, v24, 32
    v_readlane_b32 s69, v25, 32
    v_readlane_b32 s70, v24, 48
    v_readlane_b32 s71, v25, 48
    v_mov_b32_e32 v24, s54
    v_mov_b32_e32 v25, s55
    v_mov_b32_e32 v26, s56
    v_mov_b32_e32 v27, s57
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    v_mov_b32_e32 v26, s68
    v_mov_b32_e32 v27, s69
    v_mov_b32_e32 v28, s70
    v_mov_b32_e32 v29, s71
    v_cmp_gt_u64_e32 vcc, v[28:29], v[26:27]
    v_cndmask_b32_e32 v26, v26, v28, vcc
    v_cndmask_b32_e32 v27, v27, v29, vcc
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 0
    v_readlane_b32 s54, v24, 0
    v_readlane_b32 s55, v25, 0
    s_or_b32 s56, s54, s55
    s_sub_u32 s57, s60, s54
    s_cmp_eq_u32 s56, 0
    s_cselect_b32 s57, 0, s57
    s_and_b32 s58, s57, 63
    v_mov_b32_e32 v28, 0
    v_cmp_eq_u64_e32 vcc, v[6:7], v[24:25]
    v_cndmask_b32_e32 v28, v28, v0, vcc
    v_cndmask_b32_e32 v6, v6, v44, vcc
    v_cndmask_b32_e32 v7, v7, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[8:9], v[24:25]
    v_cndmask_b32_e32 v28, v28, v1, vcc
    v_cndmask_b32_e32 v8, v8, v44, vcc
    v_cndmask_b32_e32 v9, v9, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[10:11], v[24:25]
    v_cndmask_b32_e32 v28, v28, v2, vcc
    v_cndmask_b32_e32 v10, v10, v44, vcc
    v_cndmask_b32_e32 v11, v11, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[12:13], v[24:25]
    v_cndmask_b32_e32 v28, v28, v3, vcc
    v_cndmask_b32_e32 v12, v12, v44, vcc
    v_cndmask_b32_e32 v13, v13, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[14:15], v[24:25]
    v_cndmask_b32_e32 v28, v28, v4, vcc
    v_cndmask_b32_e32 v14, v14, v44, vcc
    v_cndmask_b32_e32 v15, v15, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[16:17], v[24:25]
    v_cndmask_b32_e32 v28, v28, v5, vcc
    v_cndmask_b32_e32 v16, v16, v44, vcc
    v_cndmask_b32_e32 v17, v17, v44, vcc
    s_nop 0
    v_readlane_b32 s59, v28, s58
    s_cmp_eq_u32 s56, 0
    s_cselect_b32 s59, 0, s59
    v_cmp_eq_u32_e32 vcc, 3, v32
    v_mov_b32_e32 v29, s57
    v_cndmask_b32_e32 v38, v38, v29, vcc
    v_mov_b32_e32 v30, s59
    v_cndmask_b32_e32 v39, v39, v30, vcc
    v_add_f32_e32 v40, s59, v40
    v_mov_b32_e32 v24, v6
    v_mov_b32_e32 v25, v7
    v_cmp_gt_u64_e32 vcc, v[8:9], v[24:25]
    v_cndmask_b32_e32 v24, v24, v8, vcc
    v_cndmask_b32_e32 v25, v25, v9, vcc
    v_cmp_gt_u64_e32 vcc, v[10:11], v[24:25]
    v_cndmask_b32_e32 v24, v24, v10, vcc
    v_cndmask_b32_e32 v25, v25, v11, vcc
    v_cmp_gt_u64_e32 vcc, v[12:13], v[24:25]
    v_cndmask_b32_e32 v24, v24, v12, vcc
    v_cndmask_b32_e32 v25, v25, v13, vcc
    v_cmp_gt_u64_e32 vcc, v[14:15], v[24:25]
    v_cndmask_b32_e32 v24, v24, v14, vcc
    v_cndmask_b32_e32 v25, v25, v15, vcc
    v_cmp_gt_u64_e32 vcc, v[16:17], v[24:25]
    v_cndmask_b32_e32 v24, v24, v16, vcc
    v_cndmask_b32_e32 v25, v25, v17, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 row_half_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 row_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 0
    v_readlane_b32 s54, v24, 0
    v_readlane_b32 s55, v25, 0
    v_readlane_b32 s56, v24, 16
    v_readlane_b32 s57, v25, 16
    v_readlane_b32 s68, v24, 32
    v_readlane_b32 s69, v25, 32
    v_readlane_b32 s70, v24, 48
    v_readlane_b32 s71, v25, 48
    v_mov_b32_e32 v24, s54
    v_mov_b32_e32 v25, s55
    v_mov_b32_e32 v26, s56
    v_mov_b32_e32 v27, s57
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    v_mov_b32_e32 v26, s68
    v_mov_b32_e32 v27, s69
    v_mov_b32_e32 v28, s70
    v_mov_b32_e32 v29, s71
    v_cmp_gt_u64_e32 vcc, v[28:29], v[26:27]
    v_cndmask_b32_e32 v26, v26, v28, vcc
    v_cndmask_b32_e32 v27, v27, v29, vcc
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 0
    v_readlane_b32 s54, v24, 0
    v_readlane_b32 s55, v25, 0
    s_or_b32 s56, s54, s55
    s_sub_u32 s57, s60, s54
    s_cmp_eq_u32 s56, 0
    s_cselect_b32 s57, 0, s57
    s_and_b32 s58, s57, 63
    v_mov_b32_e32 v28, 0
    v_cmp_eq_u64_e32 vcc, v[6:7], v[24:25]
    v_cndmask_b32_e32 v28, v28, v0, vcc
    v_cndmask_b32_e32 v6, v6, v44, vcc
    v_cndmask_b32_e32 v7, v7, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[8:9], v[24:25]
    v_cndmask_b32_e32 v28, v28, v1, vcc
    v_cndmask_b32_e32 v8, v8, v44, vcc
    v_cndmask_b32_e32 v9, v9, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[10:11], v[24:25]
    v_cndmask_b32_e32 v28, v28, v2, vcc
    v_cndmask_b32_e32 v10, v10, v44, vcc
    v_cndmask_b32_e32 v11, v11, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[12:13], v[24:25]
    v_cndmask_b32_e32 v28, v28, v3, vcc
    v_cndmask_b32_e32 v12, v12, v44, vcc
    v_cndmask_b32_e32 v13, v13, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[14:15], v[24:25]
    v_cndmask_b32_e32 v28, v28, v4, vcc
    v_cndmask_b32_e32 v14, v14, v44, vcc
    v_cndmask_b32_e32 v15, v15, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[16:17], v[24:25]
    v_cndmask_b32_e32 v28, v28, v5, vcc
    v_cndmask_b32_e32 v16, v16, v44, vcc
    v_cndmask_b32_e32 v17, v17, v44, vcc
    s_nop 0
    v_readlane_b32 s59, v28, s58
    s_cmp_eq_u32 s56, 0
    s_cselect_b32 s59, 0, s59
    v_cmp_eq_u32_e32 vcc, 4, v32
    v_mov_b32_e32 v29, s57
    v_cndmask_b32_e32 v38, v38, v29, vcc
    v_mov_b32_e32 v30, s59
    v_cndmask_b32_e32 v39, v39, v30, vcc
    v_add_f32_e32 v40, s59, v40
    v_mov_b32_e32 v24, v6
    v_mov_b32_e32 v25, v7
    v_cmp_gt_u64_e32 vcc, v[8:9], v[24:25]
    v_cndmask_b32_e32 v24, v24, v8, vcc
    v_cndmask_b32_e32 v25, v25, v9, vcc
    v_cmp_gt_u64_e32 vcc, v[10:11], v[24:25]
    v_cndmask_b32_e32 v24, v24, v10, vcc
    v_cndmask_b32_e32 v25, v25, v11, vcc
    v_cmp_gt_u64_e32 vcc, v[12:13], v[24:25]
    v_cndmask_b32_e32 v24, v24, v12, vcc
    v_cndmask_b32_e32 v25, v25, v13, vcc
    v_cmp_gt_u64_e32 vcc, v[14:15], v[24:25]
    v_cndmask_b32_e32 v24, v24, v14, vcc
    v_cndmask_b32_e32 v25, v25, v15, vcc
    v_cmp_gt_u64_e32 vcc, v[16:17], v[24:25]
    v_cndmask_b32_e32 v24, v24, v16, vcc
    v_cndmask_b32_e32 v25, v25, v17, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 row_half_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 1
    v_mov_b32_dpp v26, v24 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v25 row_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 0
    v_readlane_b32 s54, v24, 0
    v_readlane_b32 s55, v25, 0
    v_readlane_b32 s56, v24, 16
    v_readlane_b32 s57, v25, 16
    v_readlane_b32 s68, v24, 32
    v_readlane_b32 s69, v25, 32
    v_readlane_b32 s70, v24, 48
    v_readlane_b32 s71, v25, 48
    v_mov_b32_e32 v24, s54
    v_mov_b32_e32 v25, s55
    v_mov_b32_e32 v26, s56
    v_mov_b32_e32 v27, s57
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    v_mov_b32_e32 v26, s68
    v_mov_b32_e32 v27, s69
    v_mov_b32_e32 v28, s70
    v_mov_b32_e32 v29, s71
    v_cmp_gt_u64_e32 vcc, v[28:29], v[26:27]
    v_cndmask_b32_e32 v26, v26, v28, vcc
    v_cndmask_b32_e32 v27, v27, v29, vcc
    v_cmp_gt_u64_e32 vcc, v[26:27], v[24:25]
    v_cndmask_b32_e32 v24, v24, v26, vcc
    v_cndmask_b32_e32 v25, v25, v27, vcc
    s_nop 0
    v_readlane_b32 s54, v24, 0
    v_readlane_b32 s55, v25, 0
    s_or_b32 s56, s54, s55
    s_sub_u32 s57, s60, s54
    s_cmp_eq_u32 s56, 0
    s_cselect_b32 s57, 0, s57
    s_and_b32 s58, s57, 63
    v_mov_b32_e32 v28, 0
    v_cmp_eq_u64_e32 vcc, v[6:7], v[24:25]
    v_cndmask_b32_e32 v28, v28, v0, vcc
    v_cndmask_b32_e32 v6, v6, v44, vcc
    v_cndmask_b32_e32 v7, v7, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[8:9], v[24:25]
    v_cndmask_b32_e32 v28, v28, v1, vcc
    v_cndmask_b32_e32 v8, v8, v44, vcc
    v_cndmask_b32_e32 v9, v9, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[10:11], v[24:25]
    v_cndmask_b32_e32 v28, v28, v2, vcc
    v_cndmask_b32_e32 v10, v10, v44, vcc
    v_cndmask_b32_e32 v11, v11, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[12:13], v[24:25]
    v_cndmask_b32_e32 v28, v28, v3, vcc
    v_cndmask_b32_e32 v12, v12, v44, vcc
    v_cndmask_b32_e32 v13, v13, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[14:15], v[24:25]
    v_cndmask_b32_e32 v28, v28, v4, vcc
    v_cndmask_b32_e32 v14, v14, v44, vcc
    v_cndmask_b32_e32 v15, v15, v44, vcc
    v_cmp_eq_u64_e32 vcc, v[16:17], v[24:25]
    v_cndmask_b32_e32 v28, v28, v5, vcc
    v_cndmask_b32_e32 v16, v16, v44, vcc
    v_cndmask_b32_e32 v17, v17, v44, vcc
    s_nop 0
    v_readlane_b32 s59, v28, s58
    s_cmp_eq_u32 s56, 0
    s_cselect_b32 s59, 0, s59
    v_cmp_eq_u32_e32 vcc, 5, v32
    v_mov_b32_e32 v29, s57
    v_cndmask_b32_e32 v38, v38, v29, vcc
    v_mov_b32_e32 v30, s59
    v_cndmask_b32_e32 v39, v39, v30, vcc
    v_add_f32_e32 v40, s59, v40
    v_cmp_gt_u32_e32 vcc, 6, v32
    s_and_saveexec_b64 s[74:75], vcc
    v_rcp_f32_e32 v26, v40
    v_xor_b32_e32 v27, s66, v40
    v_fma_f32 v27, v27, v26, 2.0
    v_mul_f32_e32 v26, v26, v27
    v_cmp_lt_f32_e64 s[68:69], 0, v40
    v_and_b32_e32 v27, s60, v40
    v_cmp_gt_u32_e64 s[70:71], s64, v27
    s_and_b64 vcc, s[68:69], s[70:71]
    v_cndmask_b32_e32 v29, 0, v26, vcc
    v_mul_f32_e32 v29, s19, v29
    v_mul_f32_e32 v39, v39, v29
    v_and_b32_e32 v30, s60, v39
    v_cmp_gt_u32_e32 vcc, s64, v30
    v_cndmask_b32_e32 v39, 0, v39, vcc
    s_mul_i32 s54, s46, 24
    s_add_u32 s56, s38, s54
    s_addc_u32 s57, s39, 0
    s_add_u32 s58, s40, s54
    s_addc_u32 s59, s41, 0
    v_lshlrev_b32_e32 v30, 2, v32
    global_store_dword v30, v38, s[56:57]
    global_store_dword v30, v39, s[58:59]
    s_mov_b64 exec, s[74:75]
    s_add_u32 s46, s46, 2
    s_branch .Ltok_loop
.Ltok_done:
    s_waitcnt vmcnt(0)
    s_barrier
    s_cmp_eq_u32 s34, 0
    s_cbranch_scc0 .Lexit
    v_cmp_eq_u32_e32 vcc, 0, v32
    s_and_saveexec_b64 s[74:75], vcc
    v_mov_b32_e32 v0, 0
    global_store_dword v0, v0, s[16:17] glc
    s_waitcnt vmcnt(0)
    s_mov_b64 exec, s[74:75]
.Lexit:
    s_endpgm
.Lfunc_end_dsv41_c3_router_topk_m16_kp:
    .size dsv41_c3_router_topk_m16_kp, .Lfunc_end_dsv41_c3_router_topk_m16_kp-dsv41_c3_router_topk_m16_kp

.rodata
.p2align 6
.amdhsa_kernel dsv41_c3_router_topk_m16_kp
    .amdhsa_group_segment_fixed_size 9216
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
    .amdhsa_next_free_vgpr 56
    .amdhsa_next_free_sgpr 80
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
    .group_segment_fixed_size: 9216
    .kernarg_segment_align: 8
    .kernarg_segment_size: 80
    .max_flat_workgroup_size: 128
    .name: dsv41_c3_router_topk_m16_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 80
    .symbol: dsv41_c3_router_topk_m16_kp.kd
    .vgpr_count: 56
    .agpr_count: 4
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
