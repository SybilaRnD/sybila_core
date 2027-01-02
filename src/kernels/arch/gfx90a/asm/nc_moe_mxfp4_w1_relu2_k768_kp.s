.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl nc_moe_mxfp4_w1_relu2_k768_kp
.p2align 8
.type nc_moe_mxfp4_w1_relu2_k768_kp,@function
nc_moe_mxfp4_w1_relu2_k768_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_mov_b32 s28, s16
    s_mov_b32 s29, s17
    s_mov_b32 s30, s18
    s_load_dwordx2 s[20:21], s[4:5], 0x28
    s_load_dwordx4 s[24:27], s[4:5], 0x30
    v_mov_b32_e32 v32, v0
    v_and_b32_e32 v33, 63, v32
    v_and_b32_e32 v34, 7, v33
    v_lshrrev_b32_e32 v35, 3, v32
    s_lshl_b32 s31, s28, 5
    v_add_u32_e32 v35, s31, v35
    s_waitcnt lgkmcnt(0)
    s_mul_i32 s32, s30, s25
    s_add_u32 s32, s32, s29
    s_lshl_b32 s34, s32, 2
    s_load_dword s33, s[12:13], s34
    s_waitcnt lgkmcnt(0)
    s_cmp_lt_i32 s33, 0
    s_cbranch_scc0 .Leid_valid
    v_cmp_eq_u32_e32 vcc, 0, v34
    s_and_saveexec_b64 s[56:57], vcc
    v_cmp_gt_u32_e32 vcc, s24, v35
    s_and_saveexec_b64 s[58:59], vcc
    s_mul_i32 s36, s32, s24
    s_mul_hi_u32 s37, s32, s24
    s_lshl_b64 s[36:37], s[36:37], 1
    s_add_u32 s36, s14, s36
    s_addc_u32 s37, s15, s37
    v_lshlrev_b32_e32 v16, 1, v35
    v_mov_b32_e32 v17, 0
    global_store_short v16, v17, s[36:37]
    s_mov_b64 exec, s[58:59]
    s_mov_b64 exec, s[56:57]
    s_branch .Lexit
.Leid_valid:
    v_lshlrev_b32_e32 v26, 2, v32
    global_load_dword v16, v26, s[20:21]
    s_mov_b32 s36, 1536
    s_mul_i32 s34, s30, s36
    s_mul_hi_u32 s35, s30, s36
    s_add_u32 s34, s6, s34
    s_addc_u32 s35, s7, s35
    v_cmp_gt_u32_e32 vcc, 96, v32
    s_and_saveexec_b64 s[56:57], vcc
    v_lshlrev_b32_e32 v27, 4, v32
    global_load_dwordx4 v[18:21], v27, s[34:35]
    s_mov_b64 exec, s[56:57]
    s_mul_i32 s36, s33, s24
    v_add_u32_e32 v28, s36, v35
    v_mov_b32_e32 v29, 384
    v_mad_u64_u32 v[38:39], s[58:59], v28, v29, s[8:9]
    v_lshlrev_b32_e32 v29, 4, v34
    v_add_co_u32_e32 v38, vcc, v38, v29
    v_addc_co_u32_e32 v39, vcc, 0, v39, vcc
    v_mov_b32_e32 v29, 24
    v_mad_u64_u32 v[40:41], s[58:59], v28, v29, s[10:11]
    v_add_co_u32_e32 v40, vcc, v40, v34
    v_addc_co_u32_e32 v41, vcc, 0, v41, vcc
    v_mov_b32_e32 v29, 144
    v_mad_u32_u24 v36, v34, v29, 0
    s_mov_b32 s44, 0xFFFF0000
    s_mov_b32 s45, 0x000007F8
    s_mov_b32 s46, 255
    v_mov_b32_e32 v30, 0x00400000
    v_mov_b32_e32 v31, 0x7FC00000
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v22, 16, v16
    v_and_b32_e32 v23, s44, v16
    v_lshlrev_b32_e32 v26, 3, v32
    ds_write_b64 v26, v[22:23] offset:0
    v_cmp_gt_u32_e32 vcc, 96, v32
    s_and_saveexec_b64 s[56:57], vcc
    v_lshlrev_b32_e32 v24, 16, v18
    v_and_b32_e32 v25, s44, v18
    v_lshlrev_b32_e32 v26, 16, v19
    v_and_b32_e32 v27, s44, v19
    v_lshlrev_b32_e32 v42, 16, v20
    v_and_b32_e32 v43, s44, v20
    v_lshlrev_b32_e32 v44, 16, v21
    v_and_b32_e32 v45, s44, v21
    v_lshrrev_b32_e32 v28, 2, v32
    v_and_b32_e32 v29, 3, v32
    v_mov_b32_e32 v46, 144
    v_mad_u32_u24 v28, v28, v46, 0
    v_lshl_add_u32 v28, v29, 5, v28
    ds_write_b128 v28, v[24:27] offset:2048
    ds_write_b128 v28, v[42:45] offset:2064
    s_mov_b64 exec, s[56:57]
    global_load_dwordx4 v[0:3],   v[38:39], off offset:0   slc
    global_load_ubyte   v12,      v[40:41], off offset:0   slc
    global_load_dwordx4 v[4:7],   v[38:39], off offset:128 slc
    global_load_ubyte   v13,      v[40:41], off offset:8   slc
    global_load_dwordx4 v[8:11],  v[38:39], off offset:256 slc
    global_load_ubyte   v14,      v[40:41], off offset:16  slc
    v_mov_b32_e32 v15, 0
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_waitcnt vmcnt(4)
    v_mov_b32_e32 v16, 0
    v_mov_b32_e32 v17, 0
    v_lshlrev_b32_e32 v26, 3, v0
    v_and_b32_e32 v26, s45, v26
    v_lshrrev_b32_e32 v27, 5, v0
    v_and_b32_e32 v27, s45, v27
    v_lshrrev_b32_e32 v28, 13, v0
    v_and_b32_e32 v28, s45, v28
    v_lshrrev_b32_e32 v29, 21, v0
    v_and_b32_e32 v29, s45, v29
    ds_read_b128 v[18:21], v36 offset:2048
    ds_read_b64  v[22:23], v26 offset:0
    ds_read_b64  v[24:25], v27 offset:0
    ds_read_b128 v[42:45], v36 offset:2064
    ds_read_b64  v[46:47], v28 offset:0
    ds_read_b64  v[48:49], v29 offset:0
    s_waitcnt lgkmcnt(3)
    v_pk_fma_f32 v[16:17], v[18:19], v[22:23], v[16:17]
    v_pk_fma_f32 v[16:17], v[20:21], v[24:25], v[16:17]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[16:17], v[42:43], v[46:47], v[16:17]
    v_pk_fma_f32 v[16:17], v[44:45], v[48:49], v[16:17]
    v_lshlrev_b32_e32 v26, 3, v1
    v_and_b32_e32 v26, s45, v26
    v_lshrrev_b32_e32 v27, 5, v1
    v_and_b32_e32 v27, s45, v27
    v_lshrrev_b32_e32 v28, 13, v1
    v_and_b32_e32 v28, s45, v28
    v_lshrrev_b32_e32 v29, 21, v1
    v_and_b32_e32 v29, s45, v29
    ds_read_b128 v[18:21], v36 offset:2080
    ds_read_b64  v[22:23], v26 offset:0
    ds_read_b64  v[24:25], v27 offset:0
    ds_read_b128 v[42:45], v36 offset:2096
    ds_read_b64  v[46:47], v28 offset:0
    ds_read_b64  v[48:49], v29 offset:0
    s_waitcnt lgkmcnt(3)
    v_pk_fma_f32 v[16:17], v[18:19], v[22:23], v[16:17]
    v_pk_fma_f32 v[16:17], v[20:21], v[24:25], v[16:17]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[16:17], v[42:43], v[46:47], v[16:17]
    v_pk_fma_f32 v[16:17], v[44:45], v[48:49], v[16:17]
    v_lshlrev_b32_e32 v26, 3, v2
    v_and_b32_e32 v26, s45, v26
    v_lshrrev_b32_e32 v27, 5, v2
    v_and_b32_e32 v27, s45, v27
    v_lshrrev_b32_e32 v28, 13, v2
    v_and_b32_e32 v28, s45, v28
    v_lshrrev_b32_e32 v29, 21, v2
    v_and_b32_e32 v29, s45, v29
    ds_read_b128 v[18:21], v36 offset:2112
    ds_read_b64  v[22:23], v26 offset:0
    ds_read_b64  v[24:25], v27 offset:0
    ds_read_b128 v[42:45], v36 offset:2128
    ds_read_b64  v[46:47], v28 offset:0
    ds_read_b64  v[48:49], v29 offset:0
    s_waitcnt lgkmcnt(3)
    v_pk_fma_f32 v[16:17], v[18:19], v[22:23], v[16:17]
    v_pk_fma_f32 v[16:17], v[20:21], v[24:25], v[16:17]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[16:17], v[42:43], v[46:47], v[16:17]
    v_pk_fma_f32 v[16:17], v[44:45], v[48:49], v[16:17]
    v_lshlrev_b32_e32 v26, 3, v3
    v_and_b32_e32 v26, s45, v26
    v_lshrrev_b32_e32 v27, 5, v3
    v_and_b32_e32 v27, s45, v27
    v_lshrrev_b32_e32 v28, 13, v3
    v_and_b32_e32 v28, s45, v28
    v_lshrrev_b32_e32 v29, 21, v3
    v_and_b32_e32 v29, s45, v29
    ds_read_b128 v[18:21], v36 offset:2144
    ds_read_b64  v[22:23], v26 offset:0
    ds_read_b64  v[24:25], v27 offset:0
    ds_read_b128 v[42:45], v36 offset:2160
    ds_read_b64  v[46:47], v28 offset:0
    ds_read_b64  v[48:49], v29 offset:0
    s_waitcnt lgkmcnt(3)
    v_pk_fma_f32 v[16:17], v[18:19], v[22:23], v[16:17]
    v_pk_fma_f32 v[16:17], v[20:21], v[24:25], v[16:17]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[16:17], v[42:43], v[46:47], v[16:17]
    v_pk_fma_f32 v[16:17], v[44:45], v[48:49], v[16:17]
    v_add_f32_e32 v16, v16, v17
    v_lshlrev_b32_e32 v37, 23, v12
    v_cmp_eq_u32_e32 vcc, 0, v12
    v_cndmask_b32_e32 v37, v37, v30, vcc
    v_cmp_eq_u32_e32 vcc, s46, v12
    v_cndmask_b32_e32 v37, v37, v31, vcc
    v_fma_f32 v15, v16, v37, v15
    s_waitcnt vmcnt(2)
    v_mov_b32_e32 v16, 0
    v_mov_b32_e32 v17, 0
    v_lshlrev_b32_e32 v26, 3, v4
    v_and_b32_e32 v26, s45, v26
    v_lshrrev_b32_e32 v27, 5, v4
    v_and_b32_e32 v27, s45, v27
    v_lshrrev_b32_e32 v28, 13, v4
    v_and_b32_e32 v28, s45, v28
    v_lshrrev_b32_e32 v29, 21, v4
    v_and_b32_e32 v29, s45, v29
    ds_read_b128 v[18:21], v36 offset:3200
    ds_read_b64  v[22:23], v26 offset:0
    ds_read_b64  v[24:25], v27 offset:0
    ds_read_b128 v[42:45], v36 offset:3216
    ds_read_b64  v[46:47], v28 offset:0
    ds_read_b64  v[48:49], v29 offset:0
    s_waitcnt lgkmcnt(3)
    v_pk_fma_f32 v[16:17], v[18:19], v[22:23], v[16:17]
    v_pk_fma_f32 v[16:17], v[20:21], v[24:25], v[16:17]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[16:17], v[42:43], v[46:47], v[16:17]
    v_pk_fma_f32 v[16:17], v[44:45], v[48:49], v[16:17]
    v_lshlrev_b32_e32 v26, 3, v5
    v_and_b32_e32 v26, s45, v26
    v_lshrrev_b32_e32 v27, 5, v5
    v_and_b32_e32 v27, s45, v27
    v_lshrrev_b32_e32 v28, 13, v5
    v_and_b32_e32 v28, s45, v28
    v_lshrrev_b32_e32 v29, 21, v5
    v_and_b32_e32 v29, s45, v29
    ds_read_b128 v[18:21], v36 offset:3232
    ds_read_b64  v[22:23], v26 offset:0
    ds_read_b64  v[24:25], v27 offset:0
    ds_read_b128 v[42:45], v36 offset:3248
    ds_read_b64  v[46:47], v28 offset:0
    ds_read_b64  v[48:49], v29 offset:0
    s_waitcnt lgkmcnt(3)
    v_pk_fma_f32 v[16:17], v[18:19], v[22:23], v[16:17]
    v_pk_fma_f32 v[16:17], v[20:21], v[24:25], v[16:17]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[16:17], v[42:43], v[46:47], v[16:17]
    v_pk_fma_f32 v[16:17], v[44:45], v[48:49], v[16:17]
    v_lshlrev_b32_e32 v26, 3, v6
    v_and_b32_e32 v26, s45, v26
    v_lshrrev_b32_e32 v27, 5, v6
    v_and_b32_e32 v27, s45, v27
    v_lshrrev_b32_e32 v28, 13, v6
    v_and_b32_e32 v28, s45, v28
    v_lshrrev_b32_e32 v29, 21, v6
    v_and_b32_e32 v29, s45, v29
    ds_read_b128 v[18:21], v36 offset:3264
    ds_read_b64  v[22:23], v26 offset:0
    ds_read_b64  v[24:25], v27 offset:0
    ds_read_b128 v[42:45], v36 offset:3280
    ds_read_b64  v[46:47], v28 offset:0
    ds_read_b64  v[48:49], v29 offset:0
    s_waitcnt lgkmcnt(3)
    v_pk_fma_f32 v[16:17], v[18:19], v[22:23], v[16:17]
    v_pk_fma_f32 v[16:17], v[20:21], v[24:25], v[16:17]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[16:17], v[42:43], v[46:47], v[16:17]
    v_pk_fma_f32 v[16:17], v[44:45], v[48:49], v[16:17]
    v_lshlrev_b32_e32 v26, 3, v7
    v_and_b32_e32 v26, s45, v26
    v_lshrrev_b32_e32 v27, 5, v7
    v_and_b32_e32 v27, s45, v27
    v_lshrrev_b32_e32 v28, 13, v7
    v_and_b32_e32 v28, s45, v28
    v_lshrrev_b32_e32 v29, 21, v7
    v_and_b32_e32 v29, s45, v29
    ds_read_b128 v[18:21], v36 offset:3296
    ds_read_b64  v[22:23], v26 offset:0
    ds_read_b64  v[24:25], v27 offset:0
    ds_read_b128 v[42:45], v36 offset:3312
    ds_read_b64  v[46:47], v28 offset:0
    ds_read_b64  v[48:49], v29 offset:0
    s_waitcnt lgkmcnt(3)
    v_pk_fma_f32 v[16:17], v[18:19], v[22:23], v[16:17]
    v_pk_fma_f32 v[16:17], v[20:21], v[24:25], v[16:17]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[16:17], v[42:43], v[46:47], v[16:17]
    v_pk_fma_f32 v[16:17], v[44:45], v[48:49], v[16:17]
    v_add_f32_e32 v16, v16, v17
    v_lshlrev_b32_e32 v37, 23, v13
    v_cmp_eq_u32_e32 vcc, 0, v13
    v_cndmask_b32_e32 v37, v37, v30, vcc
    v_cmp_eq_u32_e32 vcc, s46, v13
    v_cndmask_b32_e32 v37, v37, v31, vcc
    v_fma_f32 v15, v16, v37, v15
    s_waitcnt vmcnt(0)
    v_mov_b32_e32 v16, 0
    v_mov_b32_e32 v17, 0
    v_lshlrev_b32_e32 v26, 3, v8
    v_and_b32_e32 v26, s45, v26
    v_lshrrev_b32_e32 v27, 5, v8
    v_and_b32_e32 v27, s45, v27
    v_lshrrev_b32_e32 v28, 13, v8
    v_and_b32_e32 v28, s45, v28
    v_lshrrev_b32_e32 v29, 21, v8
    v_and_b32_e32 v29, s45, v29
    ds_read_b128 v[18:21], v36 offset:4352
    ds_read_b64  v[22:23], v26 offset:0
    ds_read_b64  v[24:25], v27 offset:0
    ds_read_b128 v[42:45], v36 offset:4368
    ds_read_b64  v[46:47], v28 offset:0
    ds_read_b64  v[48:49], v29 offset:0
    s_waitcnt lgkmcnt(3)
    v_pk_fma_f32 v[16:17], v[18:19], v[22:23], v[16:17]
    v_pk_fma_f32 v[16:17], v[20:21], v[24:25], v[16:17]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[16:17], v[42:43], v[46:47], v[16:17]
    v_pk_fma_f32 v[16:17], v[44:45], v[48:49], v[16:17]
    v_lshlrev_b32_e32 v26, 3, v9
    v_and_b32_e32 v26, s45, v26
    v_lshrrev_b32_e32 v27, 5, v9
    v_and_b32_e32 v27, s45, v27
    v_lshrrev_b32_e32 v28, 13, v9
    v_and_b32_e32 v28, s45, v28
    v_lshrrev_b32_e32 v29, 21, v9
    v_and_b32_e32 v29, s45, v29
    ds_read_b128 v[18:21], v36 offset:4384
    ds_read_b64  v[22:23], v26 offset:0
    ds_read_b64  v[24:25], v27 offset:0
    ds_read_b128 v[42:45], v36 offset:4400
    ds_read_b64  v[46:47], v28 offset:0
    ds_read_b64  v[48:49], v29 offset:0
    s_waitcnt lgkmcnt(3)
    v_pk_fma_f32 v[16:17], v[18:19], v[22:23], v[16:17]
    v_pk_fma_f32 v[16:17], v[20:21], v[24:25], v[16:17]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[16:17], v[42:43], v[46:47], v[16:17]
    v_pk_fma_f32 v[16:17], v[44:45], v[48:49], v[16:17]
    v_lshlrev_b32_e32 v26, 3, v10
    v_and_b32_e32 v26, s45, v26
    v_lshrrev_b32_e32 v27, 5, v10
    v_and_b32_e32 v27, s45, v27
    v_lshrrev_b32_e32 v28, 13, v10
    v_and_b32_e32 v28, s45, v28
    v_lshrrev_b32_e32 v29, 21, v10
    v_and_b32_e32 v29, s45, v29
    ds_read_b128 v[18:21], v36 offset:4416
    ds_read_b64  v[22:23], v26 offset:0
    ds_read_b64  v[24:25], v27 offset:0
    ds_read_b128 v[42:45], v36 offset:4432
    ds_read_b64  v[46:47], v28 offset:0
    ds_read_b64  v[48:49], v29 offset:0
    s_waitcnt lgkmcnt(3)
    v_pk_fma_f32 v[16:17], v[18:19], v[22:23], v[16:17]
    v_pk_fma_f32 v[16:17], v[20:21], v[24:25], v[16:17]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[16:17], v[42:43], v[46:47], v[16:17]
    v_pk_fma_f32 v[16:17], v[44:45], v[48:49], v[16:17]
    v_lshlrev_b32_e32 v26, 3, v11
    v_and_b32_e32 v26, s45, v26
    v_lshrrev_b32_e32 v27, 5, v11
    v_and_b32_e32 v27, s45, v27
    v_lshrrev_b32_e32 v28, 13, v11
    v_and_b32_e32 v28, s45, v28
    v_lshrrev_b32_e32 v29, 21, v11
    v_and_b32_e32 v29, s45, v29
    ds_read_b128 v[18:21], v36 offset:4448
    ds_read_b64  v[22:23], v26 offset:0
    ds_read_b64  v[24:25], v27 offset:0
    ds_read_b128 v[42:45], v36 offset:4464
    ds_read_b64  v[46:47], v28 offset:0
    ds_read_b64  v[48:49], v29 offset:0
    s_waitcnt lgkmcnt(3)
    v_pk_fma_f32 v[16:17], v[18:19], v[22:23], v[16:17]
    v_pk_fma_f32 v[16:17], v[20:21], v[24:25], v[16:17]
    s_waitcnt lgkmcnt(0)
    v_pk_fma_f32 v[16:17], v[42:43], v[46:47], v[16:17]
    v_pk_fma_f32 v[16:17], v[44:45], v[48:49], v[16:17]
    v_add_f32_e32 v16, v16, v17
    v_lshlrev_b32_e32 v37, 23, v14
    v_cmp_eq_u32_e32 vcc, 0, v14
    v_cndmask_b32_e32 v37, v37, v30, vcc
    v_cmp_eq_u32_e32 vcc, s46, v14
    v_cndmask_b32_e32 v37, v37, v31, vcc
    v_fma_f32 v15, v16, v37, v15
    s_nop 1
    v_mov_b32_dpp v16, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v15, v15, v16
    s_nop 1
    v_mov_b32_dpp v16, v15 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v15, v15, v16
    s_nop 1
    v_mov_b32_dpp v16, v15 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v15, v15, v16
    v_cmp_eq_u32_e32 vcc, 0, v34
    s_and_saveexec_b64 s[56:57], vcc
    v_cmp_gt_u32_e32 vcc, s24, v35
    s_and_saveexec_b64 s[58:59], vcc
    s_mov_b32 s47, 0x00007FFF
    s_mov_b32 s48, 0x7FFFFFFF
    s_mov_b32 s49, 0x7F800000
    s_mov_b32 s50, 0xBEAAAAAB
    s_mov_b32 s51, 0xC038AA3B
    s_mov_b32 s52, 0x3E000000
    v_mov_b32_e32 v46, 0x3E088889
    v_mov_b32_e32 v47, 0x00007FC0
    v_bfe_u32 v18, v15, 16, 1
    v_add_u32_e32 v18, s47, v18
    v_add_u32_e32 v18, v15, v18
    v_lshrrev_b32_e32 v18, 16, v18
    v_lshrrev_b32_e32 v19, 16, v15
    v_or_b32_e32 v19, 64, v19
    v_and_b32_e32 v16, s48, v15
    v_cmp_lt_u32_e32 vcc, s49, v16
    v_cndmask_b32_e32 v16, v18, v19, vcc
    v_lshlrev_b32_e32 v16, 16, v16
    v_mul_f32_e32 v17, s27, v16
    v_mul_f32_e32 v18, v17, v17
    v_mul_f32_e32 v19, v18, v17
    v_fma_f32 v20, v18, v46, s50
    v_fma_f32 v20, v19, v20, v17
    v_mul_f32_e32 v21, s51, v17
    v_exp_f32_e32 v21, v21
    v_sub_f32_e32 v22, 1.0, v21
    v_add_f32_e32 v23, 1.0, v21
    v_rcp_f32_e32 v23, v23
    v_mul_f32_e32 v21, v22, v23
    v_cmp_gt_f32_e32 vcc, s52, v17
    v_cndmask_b32_e32 v20, v21, v20, vcc
    v_mul_f32_e32 v20, s26, v20
    v_bfe_u32 v18, v20, 16, 1
    v_add_u32_e32 v18, s47, v18
    v_add_u32_e32 v18, v20, v18
    v_lshrrev_b32_e32 v18, 16, v18
    v_lshrrev_b32_e32 v19, 16, v20
    v_or_b32_e32 v19, 64, v19
    v_and_b32_e32 v20, s48, v20
    v_cmp_lt_u32_e32 vcc, s49, v20
    v_cndmask_b32_e32 v20, v18, v19, vcc
    v_lshlrev_b32_e32 v20, 16, v20
    v_max_f32_e32 v20, 0, v20
    v_mul_f32_e32 v20, v20, v20
    v_bfe_u32 v18, v20, 16, 1
    v_add_u32_e32 v18, s47, v18
    v_add_u32_e32 v18, v20, v18
    v_lshrrev_b32_e32 v18, 16, v18
    v_lshrrev_b32_e32 v19, 16, v20
    v_or_b32_e32 v19, 64, v19
    v_and_b32_e32 v20, s48, v20
    v_cmp_lt_u32_e32 vcc, s49, v20
    v_cndmask_b32_e32 v20, v18, v19, vcc
    v_cmp_lt_f32_e32 vcc, 0, v15
    v_cndmask_b32_e32 v20, 0, v20, vcc
    v_and_b32_e32 v18, s48, v15
    v_cmp_lt_u32_e32 vcc, s49, v18
    v_cndmask_b32_e32 v20, v20, v47, vcc
    s_mul_i32 s36, s32, s24
    s_mul_hi_u32 s37, s32, s24
    s_lshl_b64 s[36:37], s[36:37], 1
    s_add_u32 s36, s14, s36
    s_addc_u32 s37, s15, s37
    v_lshlrev_b32_e32 v18, 1, v35
    global_store_short v18, v20, s[36:37]
    s_mov_b64 exec, s[58:59]
    s_mov_b64 exec, s[56:57]
.Lexit:
    s_endpgm
.Lfunc_end_nc_moe_mxfp4_w1_relu2_k768_kp:
    .size nc_moe_mxfp4_w1_relu2_k768_kp, .Lfunc_end_nc_moe_mxfp4_w1_relu2_k768_kp-nc_moe_mxfp4_w1_relu2_k768_kp

.rodata
.p2align 6
.amdhsa_kernel nc_moe_mxfp4_w1_relu2_k768_kp
    .amdhsa_group_segment_fixed_size 5504
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 64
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
        .size: 8
        .value_kind: global_buffer
        .address_space: global
      - .offset: 48
        .size: 4
        .value_kind: by_value
      - .offset: 52
        .size: 4
        .value_kind: by_value
      - .offset: 56
        .size: 4
        .value_kind: by_value
      - .offset: 60
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 5504
    .kernarg_segment_align: 8
    .kernarg_segment_size: 64
    .max_flat_workgroup_size: 256
    .name: nc_moe_mxfp4_w1_relu2_k768_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 64
    .symbol: nc_moe_mxfp4_w1_relu2_k768_kp.kd
    .vgpr_count: 52
    .agpr_count: 0
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
