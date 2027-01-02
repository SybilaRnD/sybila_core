.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl dsv41_c4_mla_idx_logits_t1_kp
.p2align 8
.type dsv41_c4_mla_idx_logits_t1_kp,@function
dsv41_c4_mla_idx_logits_t1_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_load_dword   s18,      s[14:15], 0x00
    s_load_dwordx4 s[20:23], s[4:5],   0x28
    s_load_dwordx2 s[24:25], s[4:5],   0x38
    s_load_dwordx4 s[28:31], s[4:5],   0x40
    v_and_b32_e32     v52, 63, v0
    v_lshrrev_b32_e32 v53, 6, v0
    v_and_b32_e32     v47, 15, v52
    v_lshrrev_b32_e32 v54, 4, v52
    v_readfirstlane_b32 s17, v53
    s_lshl_b32 s26, s16, 2
    s_add_u32  s26, s26, s17
    s_waitcnt lgkmcnt(0)
    s_mov_b32 s27, s28
    s_mov_b32 s28, s29
    s_mov_b32 s29, s30
    s_sub_u32 s30, s28, 1
    s_or_b32  s31, s24, s25
    s_max_i32 s18, s18, 0
    s_min_i32 s18, s18, s27
    s_cmp_le_i32 s18, 0
    s_cbranch_scc1 .Lexit
    s_add_u32  s19, s18, 15
    s_lshr_b32 s19, s19, 4
    s_cmp_lt_u32 s26, s19
    s_cbranch_scc0 .Lexit
    s_mov_b32 s32, 0x80008000
    s_mov_b32 s33, 0x3F803F80
    s_mov_b32 s34, 0x5C005C00
    s_mul_i32 s35, s17, 2176
    s_add_u32 s44, s35, 2048
    s_mov_b32 s36, 0xFFFF
    s_mov_b32 s37, 0
    v_lshlrev_b32_e32 v42, 4, v52
    v_add_u32_e32     v43, s35, v42
    v_lshlrev_b32_e32 v45, 2, v47
    v_lshlrev_b32_e32 v55, 4, v47
    v_lshl_add_u32    v44, v54, 2, v55
    v_add_u32_e32     v44, s35, v44
    v_lshlrev_b32_e32 v46, 4, v54
    v_add_u32_e32     v46, s44, v46
    v_mov_b32_e32     v40, 0
    v_lshlrev_b32_e32 v50, 7, v47
    v_lshl_add_u32    v50, v54, 2, v50
    v_cmp_gt_u32_e32  vcc, 32, v52
    s_and_saveexec_b64 s[38:39], vcc
    v_lshlrev_b32_e32 v48, 2, v52
    global_load_dword v49, v48, s[12:13]
    s_waitcnt vmcnt(0)
    v_add_u32_e32     v48, s44, v48
    ds_write_b32 v48, v49 offset:0
    s_mov_b64 exec, s[38:39]
    global_load_dword v52, v50, s[6:7] offset:0
    global_load_dword v53, v50, s[6:7] offset:16
    global_load_dword v54, v50, s[6:7] offset:32
    global_load_dword v55, v50, s[6:7] offset:48
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v48, 8, v52
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v52
    v_and_or_b32      v0, v49, s33, v48
    v_pk_mul_f16      v0, v0, s34
    v_and_b32_e32     v48, s32, v52
    v_lshrrev_b32_e32 v49, 1, v52
    v_and_or_b32      v1, v49, s33, v48
    v_pk_mul_f16      v1, v1, s34
    v_lshlrev_b32_e32 v48, 8, v53
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v53
    v_and_or_b32      v2, v49, s33, v48
    v_pk_mul_f16      v2, v2, s34
    v_and_b32_e32     v48, s32, v53
    v_lshrrev_b32_e32 v49, 1, v53
    v_and_or_b32      v3, v49, s33, v48
    v_pk_mul_f16      v3, v3, s34
    v_lshlrev_b32_e32 v48, 8, v54
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v54
    v_and_or_b32      v4, v49, s33, v48
    v_pk_mul_f16      v4, v4, s34
    v_and_b32_e32     v48, s32, v54
    v_lshrrev_b32_e32 v49, 1, v54
    v_and_or_b32      v5, v49, s33, v48
    v_pk_mul_f16      v5, v5, s34
    v_lshlrev_b32_e32 v48, 8, v55
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v55
    v_and_or_b32      v6, v49, s33, v48
    v_pk_mul_f16      v6, v6, s34
    v_and_b32_e32     v48, s32, v55
    v_lshrrev_b32_e32 v49, 1, v55
    v_and_or_b32      v7, v49, s33, v48
    v_pk_mul_f16      v7, v7, s34
    global_load_dword v52, v50, s[6:7] offset:64
    global_load_dword v53, v50, s[6:7] offset:80
    global_load_dword v54, v50, s[6:7] offset:96
    global_load_dword v55, v50, s[6:7] offset:112
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v48, 8, v52
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v52
    v_and_or_b32      v8, v49, s33, v48
    v_pk_mul_f16      v8, v8, s34
    v_and_b32_e32     v48, s32, v52
    v_lshrrev_b32_e32 v49, 1, v52
    v_and_or_b32      v9, v49, s33, v48
    v_pk_mul_f16      v9, v9, s34
    v_lshlrev_b32_e32 v48, 8, v53
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v53
    v_and_or_b32      v10, v49, s33, v48
    v_pk_mul_f16      v10, v10, s34
    v_and_b32_e32     v48, s32, v53
    v_lshrrev_b32_e32 v49, 1, v53
    v_and_or_b32      v11, v49, s33, v48
    v_pk_mul_f16      v11, v11, s34
    v_lshlrev_b32_e32 v48, 8, v54
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v54
    v_and_or_b32      v12, v49, s33, v48
    v_pk_mul_f16      v12, v12, s34
    v_and_b32_e32     v48, s32, v54
    v_lshrrev_b32_e32 v49, 1, v54
    v_and_or_b32      v13, v49, s33, v48
    v_pk_mul_f16      v13, v13, s34
    v_lshlrev_b32_e32 v48, 8, v55
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v55
    v_and_or_b32      v14, v49, s33, v48
    v_pk_mul_f16      v14, v14, s34
    v_and_b32_e32     v48, s32, v55
    v_lshrrev_b32_e32 v49, 1, v55
    v_and_or_b32      v15, v49, s33, v48
    v_pk_mul_f16      v15, v15, s34
    global_load_dword v52, v50, s[6:7] offset:2048
    global_load_dword v53, v50, s[6:7] offset:2064
    global_load_dword v54, v50, s[6:7] offset:2080
    global_load_dword v55, v50, s[6:7] offset:2096
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v48, 8, v52
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v52
    v_and_or_b32      v16, v49, s33, v48
    v_pk_mul_f16      v16, v16, s34
    v_and_b32_e32     v48, s32, v52
    v_lshrrev_b32_e32 v49, 1, v52
    v_and_or_b32      v17, v49, s33, v48
    v_pk_mul_f16      v17, v17, s34
    v_lshlrev_b32_e32 v48, 8, v53
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v53
    v_and_or_b32      v18, v49, s33, v48
    v_pk_mul_f16      v18, v18, s34
    v_and_b32_e32     v48, s32, v53
    v_lshrrev_b32_e32 v49, 1, v53
    v_and_or_b32      v19, v49, s33, v48
    v_pk_mul_f16      v19, v19, s34
    v_lshlrev_b32_e32 v48, 8, v54
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v54
    v_and_or_b32      v20, v49, s33, v48
    v_pk_mul_f16      v20, v20, s34
    v_and_b32_e32     v48, s32, v54
    v_lshrrev_b32_e32 v49, 1, v54
    v_and_or_b32      v21, v49, s33, v48
    v_pk_mul_f16      v21, v21, s34
    v_lshlrev_b32_e32 v48, 8, v55
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v55
    v_and_or_b32      v22, v49, s33, v48
    v_pk_mul_f16      v22, v22, s34
    v_and_b32_e32     v48, s32, v55
    v_lshrrev_b32_e32 v49, 1, v55
    v_and_or_b32      v23, v49, s33, v48
    v_pk_mul_f16      v23, v23, s34
    global_load_dword v52, v50, s[6:7] offset:2112
    global_load_dword v53, v50, s[6:7] offset:2128
    global_load_dword v54, v50, s[6:7] offset:2144
    global_load_dword v55, v50, s[6:7] offset:2160
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v48, 8, v52
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v52
    v_and_or_b32      v24, v49, s33, v48
    v_pk_mul_f16      v24, v24, s34
    v_and_b32_e32     v48, s32, v52
    v_lshrrev_b32_e32 v49, 1, v52
    v_and_or_b32      v25, v49, s33, v48
    v_pk_mul_f16      v25, v25, s34
    v_lshlrev_b32_e32 v48, 8, v53
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v53
    v_and_or_b32      v26, v49, s33, v48
    v_pk_mul_f16      v26, v26, s34
    v_and_b32_e32     v48, s32, v53
    v_lshrrev_b32_e32 v49, 1, v53
    v_and_or_b32      v27, v49, s33, v48
    v_pk_mul_f16      v27, v27, s34
    v_lshlrev_b32_e32 v48, 8, v54
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v54
    v_and_or_b32      v28, v49, s33, v48
    v_pk_mul_f16      v28, v28, s34
    v_and_b32_e32     v48, s32, v54
    v_lshrrev_b32_e32 v49, 1, v54
    v_and_or_b32      v29, v49, s33, v48
    v_pk_mul_f16      v29, v29, s34
    v_lshlrev_b32_e32 v48, 8, v55
    v_and_b32_e32     v48, s32, v48
    v_lshlrev_b32_e32 v49, 7, v55
    v_and_or_b32      v30, v49, s33, v48
    v_pk_mul_f16      v30, v30, s34
    v_and_b32_e32     v48, s32, v55
    v_lshrrev_b32_e32 v49, 1, v55
    v_and_or_b32      v31, v49, s33, v48
    v_pk_mul_f16      v31, v31, s34
    s_waitcnt lgkmcnt(0)
    s_lshr_b32 s44, s26, 1
    s_and_b32  s45, s26, 1
    s_lshl_b32  s46, s44, 2
    s_load_dword s44, s[20:21], s46
    s_waitcnt lgkmcnt(0)
    s_cmp_lt_u32 s44, s28
    s_cbranch_scc1 .Lpg_ok_pro
    s_cmp_lt_i32 s44, 0
    s_cselect_b32 s44, 0, s30
    s_cmp_eq_u32 s31, 0
    s_cbranch_scc1 .Lpg_ok_pro
    v_cmp_eq_u32_e32 vcc, 0, v42
    s_and_saveexec_b64 s[38:39], vcc
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 1
    global_atomic_smax v48, v49, s[24:25]
    s_waitcnt vmcnt(0)
    s_mov_b64 exec, s[38:39]
.Lpg_ok_pro:
    s_lshl_b32 s46, s44, 12
    s_lshr_b32 s47, s44, 20
    s_lshl_b32 s45, s45, 11
    s_or_b32   s46, s46, s45
    s_add_u32  s40, s8, s46
    s_addc_u32 s41, s9, s47
    s_lshl_b32 s46, s44, 7
    s_lshr_b32 s47, s44, 25
    s_lshr_b32 s45, s45, 5
    s_or_b32   s46, s46, s45
    s_add_u32  s42, s10, s46
    s_addc_u32 s43, s11, s47
    global_load_dwordx4 v[32:35], v42, s[40:41] offset:0 slc
    global_load_dwordx4 v[36:39], v42, s[40:41] offset:1024 slc
    s_and_saveexec_b64 s[38:39], s[36:37]
    global_load_dword   v40, v45, s[42:43] slc
    s_mov_b64 exec, s[38:39]
.Lk_loop:
    s_waitcnt vmcnt(0)
    ds_write_b128 v43, v[32:35] offset:0
    ds_write_b128 v43, v[36:39] offset:1024
    v_mov_b32_e32 v41, v40
    s_waitcnt lgkmcnt(0)
    s_add_u32 s27, s26, s29
    s_mov_b32 s50, 0
    s_cmp_lt_u32 s27, s19
    s_cbranch_scc0 .Lno_pref
    s_mov_b32 s50, 1
    s_lshr_b32 s44, s27, 1
    s_and_b32  s45, s27, 1
    s_lshl_b32  s46, s44, 2
    s_load_dword s44, s[20:21], s46
    s_waitcnt lgkmcnt(0)
    s_cmp_lt_u32 s44, s28
    s_cbranch_scc1 .Lpg_ok_nxt
    s_cmp_lt_i32 s44, 0
    s_cselect_b32 s44, 0, s30
    s_cmp_eq_u32 s31, 0
    s_cbranch_scc1 .Lpg_ok_nxt
    v_cmp_eq_u32_e32 vcc, 0, v42
    s_and_saveexec_b64 s[38:39], vcc
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 1
    global_atomic_smax v48, v49, s[24:25]
    s_waitcnt vmcnt(0)
    s_mov_b64 exec, s[38:39]
.Lpg_ok_nxt:
    s_lshl_b32 s46, s44, 12
    s_lshr_b32 s47, s44, 20
    s_lshl_b32 s45, s45, 11
    s_or_b32   s46, s46, s45
    s_add_u32  s40, s8, s46
    s_addc_u32 s41, s9, s47
    s_lshl_b32 s46, s44, 7
    s_lshr_b32 s47, s44, 25
    s_lshr_b32 s45, s45, 5
    s_or_b32   s46, s46, s45
    s_add_u32  s42, s10, s46
    s_addc_u32 s43, s11, s47
    global_load_dwordx4 v[32:35], v42, s[40:41] offset:0 slc
    global_load_dwordx4 v[36:39], v42, s[40:41] offset:1024 slc
    s_and_saveexec_b64 s[38:39], s[36:37]
    global_load_dword   v40, v45, s[42:43] slc
    s_mov_b64 exec, s[38:39]
.Lno_pref:
    ds_read_b32 v52, v44 offset:0
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v53, 8, v52
    v_and_b32_e32     v53, s32, v53
    v_lshlrev_b32_e32 v54, 7, v52
    v_and_or_b32      v48, v54, s33, v53
    v_pk_mul_f16      v48, v48, s34
    v_and_b32_e32     v53, s32, v52
    v_lshrrev_b32_e32 v54, 1, v52
    v_and_or_b32      v49, v54, s33, v53
    v_pk_mul_f16      v49, v49, s34
    ds_read_b32 v52, v44 offset:256
    s_nop 1
    v_mfma_f32_16x16x16f16 a[0:3], v[0:1], v[48:49], 0
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v53, 8, v52
    v_and_b32_e32     v53, s32, v53
    v_lshlrev_b32_e32 v54, 7, v52
    v_and_or_b32      v50, v54, s33, v53
    v_pk_mul_f16      v50, v50, s34
    v_and_b32_e32     v53, s32, v52
    v_lshrrev_b32_e32 v54, 1, v52
    v_and_or_b32      v51, v54, s33, v53
    v_pk_mul_f16      v51, v51, s34
    v_mfma_f32_16x16x16f16 a[4:7], v[16:17], v[48:49], 0
    ds_read_b32 v52, v44 offset:512
    v_mfma_f32_16x16x16f16 a[0:3], v[2:3], v[50:51], a[0:3]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v53, 8, v52
    v_and_b32_e32     v53, s32, v53
    v_lshlrev_b32_e32 v54, 7, v52
    v_and_or_b32      v48, v54, s33, v53
    v_pk_mul_f16      v48, v48, s34
    v_and_b32_e32     v53, s32, v52
    v_lshrrev_b32_e32 v54, 1, v52
    v_and_or_b32      v49, v54, s33, v53
    v_pk_mul_f16      v49, v49, s34
    v_mfma_f32_16x16x16f16 a[4:7], v[18:19], v[50:51], a[4:7]
    ds_read_b32 v52, v44 offset:768
    v_mfma_f32_16x16x16f16 a[0:3], v[4:5], v[48:49], a[0:3]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v53, 8, v52
    v_and_b32_e32     v53, s32, v53
    v_lshlrev_b32_e32 v54, 7, v52
    v_and_or_b32      v50, v54, s33, v53
    v_pk_mul_f16      v50, v50, s34
    v_and_b32_e32     v53, s32, v52
    v_lshrrev_b32_e32 v54, 1, v52
    v_and_or_b32      v51, v54, s33, v53
    v_pk_mul_f16      v51, v51, s34
    v_mfma_f32_16x16x16f16 a[4:7], v[20:21], v[48:49], a[4:7]
    ds_read_b32 v52, v44 offset:1024
    v_mfma_f32_16x16x16f16 a[0:3], v[6:7], v[50:51], a[0:3]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v53, 8, v52
    v_and_b32_e32     v53, s32, v53
    v_lshlrev_b32_e32 v54, 7, v52
    v_and_or_b32      v48, v54, s33, v53
    v_pk_mul_f16      v48, v48, s34
    v_and_b32_e32     v53, s32, v52
    v_lshrrev_b32_e32 v54, 1, v52
    v_and_or_b32      v49, v54, s33, v53
    v_pk_mul_f16      v49, v49, s34
    v_mfma_f32_16x16x16f16 a[4:7], v[22:23], v[50:51], a[4:7]
    ds_read_b32 v52, v44 offset:1280
    v_mfma_f32_16x16x16f16 a[0:3], v[8:9], v[48:49], a[0:3]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v53, 8, v52
    v_and_b32_e32     v53, s32, v53
    v_lshlrev_b32_e32 v54, 7, v52
    v_and_or_b32      v50, v54, s33, v53
    v_pk_mul_f16      v50, v50, s34
    v_and_b32_e32     v53, s32, v52
    v_lshrrev_b32_e32 v54, 1, v52
    v_and_or_b32      v51, v54, s33, v53
    v_pk_mul_f16      v51, v51, s34
    v_mfma_f32_16x16x16f16 a[4:7], v[24:25], v[48:49], a[4:7]
    ds_read_b32 v52, v44 offset:1536
    v_mfma_f32_16x16x16f16 a[0:3], v[10:11], v[50:51], a[0:3]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v53, 8, v52
    v_and_b32_e32     v53, s32, v53
    v_lshlrev_b32_e32 v54, 7, v52
    v_and_or_b32      v48, v54, s33, v53
    v_pk_mul_f16      v48, v48, s34
    v_and_b32_e32     v53, s32, v52
    v_lshrrev_b32_e32 v54, 1, v52
    v_and_or_b32      v49, v54, s33, v53
    v_pk_mul_f16      v49, v49, s34
    v_mfma_f32_16x16x16f16 a[4:7], v[26:27], v[50:51], a[4:7]
    ds_read_b32 v52, v44 offset:1792
    v_mfma_f32_16x16x16f16 a[0:3], v[12:13], v[48:49], a[0:3]
    s_waitcnt lgkmcnt(0)
    v_lshlrev_b32_e32 v53, 8, v52
    v_and_b32_e32     v53, s32, v53
    v_lshlrev_b32_e32 v54, 7, v52
    v_and_or_b32      v50, v54, s33, v53
    v_pk_mul_f16      v50, v50, s34
    v_and_b32_e32     v53, s32, v52
    v_lshrrev_b32_e32 v54, 1, v52
    v_and_or_b32      v51, v54, s33, v53
    v_pk_mul_f16      v51, v51, s34
    v_mfma_f32_16x16x16f16 a[4:7], v[28:29], v[48:49], a[4:7]
    s_nop 0
    v_mfma_f32_16x16x16f16 a[0:3], v[14:15], v[50:51], a[0:3]
    s_nop 1
    v_mfma_f32_16x16x16f16 a[4:7], v[30:31], v[50:51], a[4:7]
    s_nop 15
    s_nop 2
    ds_read_b128 v[48:51], v46 offset:0
    v_accvgpr_read_b32 v52, a0
    v_accvgpr_read_b32 v53, a1
    v_accvgpr_read_b32 v54, a2
    v_accvgpr_read_b32 v55, a3
    v_max_f32_e32 v52, 0, v52
    v_max_f32_e32 v53, 0, v53
    v_max_f32_e32 v54, 0, v54
    v_max_f32_e32 v55, 0, v55
    s_waitcnt lgkmcnt(0)
    v_mul_f32_e32 v52, v52, v48
    v_fma_f32     v52, v53, v49, v52
    v_fma_f32     v52, v54, v50, v52
    v_fma_f32     v52, v55, v51, v52
    ds_read_b128 v[48:51], v46 offset:64
    v_accvgpr_read_b32 v53, a4
    v_accvgpr_read_b32 v54, a5
    v_accvgpr_read_b32 v55, a6
    v_max_f32_e32 v53, 0, v53
    v_max_f32_e32 v54, 0, v54
    v_max_f32_e32 v55, 0, v55
    s_waitcnt lgkmcnt(0)
    v_fma_f32     v52, v53, v48, v52
    v_fma_f32     v52, v54, v49, v52
    v_fma_f32     v52, v55, v50, v52
    v_accvgpr_read_b32 v53, a7
    v_max_f32_e32 v53, 0, v53
    v_fma_f32     v52, v53, v51, v52
    v_add_u32_e32   v48, 64, v45
    v_add_u32_e32   v49, 64, v48
    v_add_u32_e32   v50, 64, v49
    ds_bpermute_b32 v53, v48, v52
    ds_bpermute_b32 v54, v49, v52
    ds_bpermute_b32 v55, v50, v52
    s_waitcnt lgkmcnt(0)
    v_add_f32_e32   v52, v52, v53
    v_add_f32_e32   v54, v54, v55
    v_add_f32_e32   v52, v52, v54
    v_mul_f32_e32   v52, v52, v41
    s_lshl_b32 s44, s26, 4
    s_sub_u32  s45, s18, s44
    s_lshl_b32 s46, s26, 6
    s_lshr_b32 s47, s26, 26
    s_add_u32  s40, s22, s46
    s_addc_u32 s41, s23, s47
    v_cmp_gt_u32_e32 vcc, s45, v47
    s_and_b64 s[48:49], vcc, s[36:37]
    s_and_saveexec_b64 s[38:39], s[48:49]
    global_store_dword v45, v52, s[40:41]
    s_mov_b64 exec, s[38:39]
    s_mov_b32 s26, s27
    s_cmp_eq_u32 s50, 1
    s_cbranch_scc1 .Lk_loop
    s_waitcnt vmcnt(0)
.Lexit:
    s_endpgm
.Lfunc_end_dsv41_c4_mla_idx_logits_t1_kp:
    .size dsv41_c4_mla_idx_logits_t1_kp, .Lfunc_end_dsv41_c4_mla_idx_logits_t1_kp-dsv41_c4_mla_idx_logits_t1_kp

.rodata
.p2align 6
.amdhsa_kernel dsv41_c4_mla_idx_logits_t1_kp
    .amdhsa_group_segment_fixed_size 8704
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 80
    .amdhsa_user_sgpr_count 16
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_kernarg_preload_length 10
    .amdhsa_user_sgpr_kernarg_preload_offset 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 0
    .amdhsa_system_sgpr_workgroup_id_z 0
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 64
    .amdhsa_next_free_sgpr 64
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
        .size: 4
        .value_kind: by_value
      - .offset: 68
        .size: 4
        .value_kind: by_value
      - .offset: 72
        .size: 4
        .value_kind: by_value
      - .offset: 76
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 8704
    .kernarg_segment_align: 8
    .kernarg_segment_size: 80
    .max_flat_workgroup_size: 256
    .name: dsv41_c4_mla_idx_logits_t1_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 64
    .symbol: dsv41_c4_mla_idx_logits_t1_kp.kd
    .vgpr_count: 64
    .agpr_count: 8
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
