.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl bf16_nt1_1024x5120_wk8_wn1_g1_m8_f_kp
.p2align 8
.type bf16_nt1_1024x5120_wk8_wn1_g1_m8_f_kp,@function
bf16_nt1_1024x5120_wk8_wn1_g1_m8_f_kp:
    s_load_dwordx2 s[6:7],  s[4:5], 0x00
    s_load_dwordx4 s[8:11], s[4:5], 0x08
    s_load_dword   s12,     s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_mov_b32 s32, s13
    s_mov_b32 s33, 0
    s_mov_b32 s14, s12
    s_mov_b64 s[12:13], s[10:11]
    s_mov_b64 s[10:11], s[8:9]
    s_mov_b64 s[8:9],   s[6:7]
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lexit
    v_and_b32_e32 v32, 63, v0
    v_lshrrev_b32_e32 v33, 6, v0
    v_readfirstlane_b32 s34, v33
    v_and_b32_e32 v34, 15, v32
    v_lshrrev_b32_e32 v35, 4, v32
    s_lshr_b32 s35, s34, 3
    s_and_b32 s36, s34, 7
    s_mul_i32 s37, s32, 1
    s_add_u32 s37, s37, s35
    s_lshl_b32 s38, s37, 4
    s_mul_i32 s39, s33, 8
    s_add_u32 s39, s39, s36
    s_mul_i32 s40, s39, 1280
    v_lshrrev_b32_e32 v1, 3, v32
    v_and_b32_e32 v2, 7, v32
    s_mul_i32 s42, s38, 10240
    s_add_u32 s42, s42, s40
    s_add_u32 s44, s10, s42
    s_addc_u32 s45, s11, 0
    v_mov_b32_e32 v3, 10240
    v_mad_u32_u24 v4, v1, v3, 0
    v_lshl_add_u32 v4, v2, 4, v4
    v_mov_b32_e32 v37, s45
    v_add_co_u32_e32 v36, vcc, s44, v4
    v_addc_co_u32_e32 v37, vcc, 0, v37, vcc
    v_add_co_u32_e32 v38, vcc, 81920, v36
    v_addc_co_u32_e32 v39, vcc, 0, v37, vcc
    s_add_u32 s44, s8, s40
    s_addc_u32 s45, s9, 0
    v_mov_b32_e32 v41, s45
    v_add_co_u32_e32 v40, vcc, s44, v4
    v_addc_co_u32_e32 v41, vcc, 0, v41, vcc
    v_cmp_gt_u32_e64 s[60:61], s14, v1
    s_mul_i32 s46, s34, 3456
    v_mov_b32_e32 v3, 144
    v_mad_u32_u24 v42, v1, v3, s46
    v_lshl_add_u32 v42, v2, 4, v42
    v_add_u32_e32 v43, 2304, v42
    v_mad_u32_u24 v44, v34, v3, s46
    v_lshl_add_u32 v44, v35, 3, v44
    v_and_b32_e32 v5, 7, v34
    v_mad_u32_u24 v45, v5, v3, s46
    v_add_u32_e32 v45, 2304, v45
    v_lshl_add_u32 v45, v35, 3, v45
    v_cmp_gt_u32_e64 s[56:57], s14, v34
    v_mov_b32_e32 v16, 0
    v_mov_b32_e32 v17, 0
    v_mov_b32_e32 v18, 0
    v_mov_b32_e32 v19, 0
    v_mov_b32_e32 v20, 0
    v_mov_b32_e32 v21, 0
    v_mov_b32_e32 v22, 0
    v_mov_b32_e32 v23, 0
    v_accvgpr_write_b32 a0, v16
    v_accvgpr_write_b32 a1, v16
    v_accvgpr_write_b32 a2, v16
    v_accvgpr_write_b32 a3, v16
    global_load_dwordx4 v[0:3], v[36:37], off slc
    global_load_dwordx4 v[4:7], v[38:39], off slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[16:19], v[40:41], off offset:0
    s_mov_b64 exec, s[62:63]
    global_load_dwordx4 v[8:11], v[36:37], off offset:128 slc
    global_load_dwordx4 v[12:15], v[38:39], off offset:128 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[20:23], v[40:41], off offset:128
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(3)
    ds_write_b128 v42, v[0:3] offset:0
    ds_write_b128 v42, v[4:7] offset:1152
    ds_write_b128 v43, v[16:19] offset:0
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v45 offset:0
    ds_read_b64 v[26:27], v44 offset:0
    ds_read_b64 v[28:29], v45 offset:32
    ds_read_b64 v[30:31], v44 offset:32
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    ds_read_b64 v[24:25], v45 offset:64
    ds_read_b64 v[26:27], v44 offset:64
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    ds_read_b64 v[28:29], v45 offset:96
    ds_read_b64 v[30:31], v44 offset:96
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    global_load_dwordx4 v[0:3], v[36:37], off offset:256 slc
    global_load_dwordx4 v[4:7], v[38:39], off offset:256 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[16:19], v[40:41], off offset:256
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(3)
    ds_write_b128 v42, v[8:11] offset:0
    ds_write_b128 v42, v[12:15] offset:1152
    ds_write_b128 v43, v[20:23] offset:0
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v45 offset:0
    ds_read_b64 v[26:27], v44 offset:0
    ds_read_b64 v[28:29], v45 offset:32
    ds_read_b64 v[30:31], v44 offset:32
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    ds_read_b64 v[24:25], v45 offset:64
    ds_read_b64 v[26:27], v44 offset:64
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    ds_read_b64 v[28:29], v45 offset:96
    ds_read_b64 v[30:31], v44 offset:96
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    global_load_dwordx4 v[8:11], v[36:37], off offset:384 slc
    global_load_dwordx4 v[12:15], v[38:39], off offset:384 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[20:23], v[40:41], off offset:384
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(3)
    ds_write_b128 v42, v[0:3] offset:0
    ds_write_b128 v42, v[4:7] offset:1152
    ds_write_b128 v43, v[16:19] offset:0
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v45 offset:0
    ds_read_b64 v[26:27], v44 offset:0
    ds_read_b64 v[28:29], v45 offset:32
    ds_read_b64 v[30:31], v44 offset:32
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    ds_read_b64 v[24:25], v45 offset:64
    ds_read_b64 v[26:27], v44 offset:64
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    ds_read_b64 v[28:29], v45 offset:96
    ds_read_b64 v[30:31], v44 offset:96
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    global_load_dwordx4 v[0:3], v[36:37], off offset:512 slc
    global_load_dwordx4 v[4:7], v[38:39], off offset:512 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[16:19], v[40:41], off offset:512
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(3)
    ds_write_b128 v42, v[8:11] offset:0
    ds_write_b128 v42, v[12:15] offset:1152
    ds_write_b128 v43, v[20:23] offset:0
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v45 offset:0
    ds_read_b64 v[26:27], v44 offset:0
    ds_read_b64 v[28:29], v45 offset:32
    ds_read_b64 v[30:31], v44 offset:32
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    ds_read_b64 v[24:25], v45 offset:64
    ds_read_b64 v[26:27], v44 offset:64
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    ds_read_b64 v[28:29], v45 offset:96
    ds_read_b64 v[30:31], v44 offset:96
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    global_load_dwordx4 v[8:11], v[36:37], off offset:640 slc
    global_load_dwordx4 v[12:15], v[38:39], off offset:640 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[20:23], v[40:41], off offset:640
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(3)
    ds_write_b128 v42, v[0:3] offset:0
    ds_write_b128 v42, v[4:7] offset:1152
    ds_write_b128 v43, v[16:19] offset:0
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v45 offset:0
    ds_read_b64 v[26:27], v44 offset:0
    ds_read_b64 v[28:29], v45 offset:32
    ds_read_b64 v[30:31], v44 offset:32
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    ds_read_b64 v[24:25], v45 offset:64
    ds_read_b64 v[26:27], v44 offset:64
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    ds_read_b64 v[28:29], v45 offset:96
    ds_read_b64 v[30:31], v44 offset:96
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    global_load_dwordx4 v[0:3], v[36:37], off offset:768 slc
    global_load_dwordx4 v[4:7], v[38:39], off offset:768 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[16:19], v[40:41], off offset:768
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(3)
    ds_write_b128 v42, v[8:11] offset:0
    ds_write_b128 v42, v[12:15] offset:1152
    ds_write_b128 v43, v[20:23] offset:0
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v45 offset:0
    ds_read_b64 v[26:27], v44 offset:0
    ds_read_b64 v[28:29], v45 offset:32
    ds_read_b64 v[30:31], v44 offset:32
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    ds_read_b64 v[24:25], v45 offset:64
    ds_read_b64 v[26:27], v44 offset:64
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    ds_read_b64 v[28:29], v45 offset:96
    ds_read_b64 v[30:31], v44 offset:96
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    global_load_dwordx4 v[8:11], v[36:37], off offset:896 slc
    global_load_dwordx4 v[12:15], v[38:39], off offset:896 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[20:23], v[40:41], off offset:896
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(3)
    ds_write_b128 v42, v[0:3] offset:0
    ds_write_b128 v42, v[4:7] offset:1152
    ds_write_b128 v43, v[16:19] offset:0
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v45 offset:0
    ds_read_b64 v[26:27], v44 offset:0
    ds_read_b64 v[28:29], v45 offset:32
    ds_read_b64 v[30:31], v44 offset:32
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    ds_read_b64 v[24:25], v45 offset:64
    ds_read_b64 v[26:27], v44 offset:64
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    ds_read_b64 v[28:29], v45 offset:96
    ds_read_b64 v[30:31], v44 offset:96
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    global_load_dwordx4 v[0:3], v[36:37], off offset:1024 slc
    global_load_dwordx4 v[4:7], v[38:39], off offset:1024 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[16:19], v[40:41], off offset:1024
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(3)
    ds_write_b128 v42, v[8:11] offset:0
    ds_write_b128 v42, v[12:15] offset:1152
    ds_write_b128 v43, v[20:23] offset:0
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v45 offset:0
    ds_read_b64 v[26:27], v44 offset:0
    ds_read_b64 v[28:29], v45 offset:32
    ds_read_b64 v[30:31], v44 offset:32
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    ds_read_b64 v[24:25], v45 offset:64
    ds_read_b64 v[26:27], v44 offset:64
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    ds_read_b64 v[28:29], v45 offset:96
    ds_read_b64 v[30:31], v44 offset:96
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    global_load_dwordx4 v[8:11], v[36:37], off offset:1152 slc
    global_load_dwordx4 v[12:15], v[38:39], off offset:1152 slc
    s_and_saveexec_b64 s[62:63], s[60:61]
    global_load_dwordx4 v[20:23], v[40:41], off offset:1152
    s_mov_b64 exec, s[62:63]
    s_waitcnt vmcnt(3)
    ds_write_b128 v42, v[0:3] offset:0
    ds_write_b128 v42, v[4:7] offset:1152
    ds_write_b128 v43, v[16:19] offset:0
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v45 offset:0
    ds_read_b64 v[26:27], v44 offset:0
    ds_read_b64 v[28:29], v45 offset:32
    ds_read_b64 v[30:31], v44 offset:32
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    ds_read_b64 v[24:25], v45 offset:64
    ds_read_b64 v[26:27], v44 offset:64
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    ds_read_b64 v[28:29], v45 offset:96
    ds_read_b64 v[30:31], v44 offset:96
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_waitcnt vmcnt(0)
    ds_write_b128 v42, v[8:11] offset:0
    ds_write_b128 v42, v[12:15] offset:1152
    ds_write_b128 v43, v[20:23] offset:0
    s_waitcnt lgkmcnt(0)
    ds_read_b64 v[24:25], v45 offset:0
    ds_read_b64 v[26:27], v44 offset:0
    ds_read_b64 v[28:29], v45 offset:32
    ds_read_b64 v[30:31], v44 offset:32
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    ds_read_b64 v[24:25], v45 offset:64
    ds_read_b64 v[26:27], v44 offset:64
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    ds_read_b64 v[28:29], v45 offset:96
    ds_read_b64 v[30:31], v44 offset:96
    s_waitcnt lgkmcnt(2)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[24:25], v[26:27], a[0:3]
    s_waitcnt lgkmcnt(0)
    s_andn2_b64 s[68:69], exec, s[56:57]
    s_and_saveexec_b64 s[62:63], s[68:69]
    v_mov_b32_e32 v28, 0
    v_mov_b32_e32 v29, 0
    s_mov_b64 exec, s[62:63]
    s_nop 1
    v_mfma_f32_16x16x16bf16_1k a[0:3], v[28:29], v[30:31], a[0:3]
    s_nop 15
    s_nop 3
    v_accvgpr_read_b32 v20, a0
    v_accvgpr_read_b32 v21, a1
    v_accvgpr_read_b32 v22, a2
    v_accvgpr_read_b32 v23, a3
    s_barrier
    v_lshlrev_b32_e32 v1, 10, v33
    v_lshl_add_u32 v1, v32, 2, v1
    ds_write_b32 v1, v20 offset:0
    ds_write_b32 v1, v21 offset:256
    ds_write_b32 v1, v22 offset:512
    ds_write_b32 v1, v23 offset:768
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s36, 0
    s_cbranch_scc0 .Lexit
    s_mul_i32 s46, s35, 8192
    v_lshl_add_u32 v1, v32, 2, s46
    ds_read_b32 v12, v1 offset:1024
    ds_read_b32 v13, v1 offset:2048
    ds_read_b32 v14, v1 offset:3072
    ds_read_b32 v15, v1 offset:4096
    ds_read_b32 v16, v1 offset:5120
    ds_read_b32 v17, v1 offset:6144
    ds_read_b32 v18, v1 offset:7168
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v20, v20, v12
    v_add_f32_e32 v20, v20, v13
    v_add_f32_e32 v20, v20, v14
    v_add_f32_e32 v20, v20, v15
    v_add_f32_e32 v20, v20, v16
    v_add_f32_e32 v20, v20, v17
    v_add_f32_e32 v20, v20, v18
    ds_read_b32 v12, v1 offset:1280
    ds_read_b32 v13, v1 offset:2304
    ds_read_b32 v14, v1 offset:3328
    ds_read_b32 v15, v1 offset:4352
    ds_read_b32 v16, v1 offset:5376
    ds_read_b32 v17, v1 offset:6400
    ds_read_b32 v18, v1 offset:7424
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v21, v21, v12
    v_add_f32_e32 v21, v21, v13
    v_add_f32_e32 v21, v21, v14
    v_add_f32_e32 v21, v21, v15
    v_add_f32_e32 v21, v21, v16
    v_add_f32_e32 v21, v21, v17
    v_add_f32_e32 v21, v21, v18
    ds_read_b32 v12, v1 offset:1536
    ds_read_b32 v13, v1 offset:2560
    ds_read_b32 v14, v1 offset:3584
    ds_read_b32 v15, v1 offset:4608
    ds_read_b32 v16, v1 offset:5632
    ds_read_b32 v17, v1 offset:6656
    ds_read_b32 v18, v1 offset:7680
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v22, v22, v12
    v_add_f32_e32 v22, v22, v13
    v_add_f32_e32 v22, v22, v14
    v_add_f32_e32 v22, v22, v15
    v_add_f32_e32 v22, v22, v16
    v_add_f32_e32 v22, v22, v17
    v_add_f32_e32 v22, v22, v18
    ds_read_b32 v12, v1 offset:1792
    ds_read_b32 v13, v1 offset:2816
    ds_read_b32 v14, v1 offset:3840
    ds_read_b32 v15, v1 offset:4864
    ds_read_b32 v16, v1 offset:5888
    ds_read_b32 v17, v1 offset:6912
    ds_read_b32 v18, v1 offset:7936
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32 v23, v23, v12
    v_add_f32_e32 v23, v23, v13
    v_add_f32_e32 v23, v23, v14
    v_add_f32_e32 v23, v23, v15
    v_add_f32_e32 v23, v23, v16
    v_add_f32_e32 v23, v23, v17
    v_add_f32_e32 v23, v23, v18
    v_lshlrev_b32_e32 v2, 2, v35
    s_mul_i32 s39, s14, 1024
    s_mul_i32 s39, s39, s33
    s_add_u32 s39, s39, s38
    s_lshl_b32 s39, s39, 2
    s_add_u32 s40, s12, s39
    s_addc_u32 s41, s13, 0
    v_lshlrev_b32_e32 v3, 2, v34
    v_mov_b32_e32 v4, v2
    v_cmp_gt_u32_e32 vcc, s14, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 4096
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_dword v6, v20, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 1, v2
    v_cmp_gt_u32_e32 vcc, s14, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 4096
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_dword v6, v21, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 2, v2
    v_cmp_gt_u32_e32 vcc, s14, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 4096
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_dword v6, v22, s[40:41]
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v4, 3, v2
    v_cmp_gt_u32_e32 vcc, s14, v4
    s_and_saveexec_b64 s[62:63], vcc
    v_mov_b32_e32 v6, 4096
    v_mad_u32_u24 v6, v4, v6, v3
    global_store_dword v6, v23, s[40:41]
    s_mov_b64 exec, s[62:63]
.Lexit:
    s_endpgm
.Lfunc_end_bf16_nt1_1024x5120_wk8_wn1_g1_m8_f_kp:
    .size bf16_nt1_1024x5120_wk8_wn1_g1_m8_f_kp, .Lfunc_end_bf16_nt1_1024x5120_wk8_wn1_g1_m8_f_kp-bf16_nt1_1024x5120_wk8_wn1_g1_m8_f_kp

.rodata
.p2align 6
.amdhsa_kernel bf16_nt1_1024x5120_wk8_wn1_g1_m8_f_kp
    .amdhsa_group_segment_fixed_size 27648
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 32
    .amdhsa_user_sgpr_count 13
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_kernarg_preload_length 7
    .amdhsa_user_sgpr_kernarg_preload_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 0
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 52
    .amdhsa_next_free_sgpr 72
    .amdhsa_accum_offset 48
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
    .group_segment_fixed_size: 27648
    .kernarg_segment_align: 8
    .kernarg_segment_size: 32
    .max_flat_workgroup_size: 512
    .name: bf16_nt1_1024x5120_wk8_wn1_g1_m8_f_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 72
    .symbol: bf16_nt1_1024x5120_wk8_wn1_g1_m8_f_kp.kd
    .vgpr_count: 52
    .agpr_count: 4
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
