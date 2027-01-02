.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl q4nc_c3_lm_head_mxfp8_m1_kp
.p2align 8
.type q4nc_c3_lm_head_mxfp8_m1_kp,@function
q4nc_c3_lm_head_mxfp8_m1_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_load_dwordx4 s[20:23], s[4:5], 0x28
    s_mov_b32 s19, s16
    v_mov_b32_e32     v48, v0
    v_lshrrev_b32_e32 v46, 6, v48
    v_and_b32_e32     v49, 15, v48
    v_lshrrev_b32_e32 v51, 4, v48
    v_lshlrev_b32_e32 v47, 4, v49
    v_mov_b32_e32     v28, 0
    v_mov_b32_e32     v29, 0
    v_readfirstlane_b32 s24, v46
    s_mov_b32 s40, 0x80008000
    s_mov_b32 s41, 0x3F803F80
    s_mov_b32 s42, 0x5C005C00
    s_mov_b32 s43, 0xFFFF0000
    s_mov_b32 s44, 0x00400000
    s_mov_b32 s45, 0x7FC00000
    s_mov_b32 s46, 255
    s_mov_b32 s47, 0x7FFFFFFF
    s_mov_b32 s48, 0x7F800000
    s_mov_b32 s49, 0x80000000
    s_mov_b32 s50, 256
    s_mov_b32 s51, 512
    s_waitcnt lgkmcnt(0)
    s_lshr_b32 s25, s15, 8
    s_lshr_b32 s26, s15, 5
    s_lshl_b32 s28, s19, 4
    v_add_u32_e32 v50, s28, v51
    s_lshl_b32 s27, s22, 4
    s_cmp_le_u32 s15, 5120
    s_cbranch_scc0 .Lnl_path
    s_lshr_b32 s30, s15, 3
    v_mov_b32_e32 v32, v48
    s_mov_b32 s31, 0xFFFFFFE0
.Linit_x_loop:
    v_cmp_lt_u32_e64 s[60:61], v32, s30
    s_and_saveexec_b64 s[62:63], s[60:61]
    s_cbranch_execz .Linit_x_done
    v_lshlrev_b32_e32 v33, 4, v32
    global_load_dwordx4 v[0:3], v33, s[6:7]
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v16, 16, v0
    v_and_b32_e32     v17, s43, v0
    v_lshlrev_b32_e32 v18, 16, v1
    v_and_b32_e32     v19, s43, v1
    v_cvt_pkrtz_f16_f32 v4, v16, v18
    v_cvt_pkrtz_f16_f32 v5, v17, v19
    v_lshlrev_b32_e32 v16, 16, v2
    v_and_b32_e32     v17, s43, v2
    v_lshlrev_b32_e32 v18, 16, v3
    v_and_b32_e32     v19, s43, v3
    v_cvt_pkrtz_f16_f32 v6, v16, v18
    v_cvt_pkrtz_f16_f32 v7, v17, v19
    v_and_b32_e32     v33, s31, v32
    v_and_b32_e32     v34, 1, v32
    v_lshl_or_b32     v33, v34, 4, v33
    v_lshrrev_b32_e32 v34, 1, v32
    v_and_b32_e32     v34, 15, v34
    v_or_b32_e32      v33, v33, v34
    v_lshlrev_b32_e32 v33, 4, v33
    ds_write_b128 v33, v[4:7] offset:0
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v32, s50, v32
    s_branch .Linit_x_loop
.Linit_x_done:
    s_mov_b64 exec, s[62:63]
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_lshrrev_b32_e32 v45, 1, v49
    v_mov_b32_e32     v44, s15
    v_mov_b32_e32     v52, s26
.Llds_row_loop:
    v_cmp_gt_u32_e64 s[58:59], s20, v50
    s_and_saveexec_b64 s[60:61], s[58:59]
    s_cbranch_execz .Llds_rows_done
    v_mad_u64_u32     v[36:37], s[54:55], v50, v44, s[8:9]
    v_add_co_u32_e32  v36, vcc, v47, v36
    v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc
    v_mad_u64_u32     v[38:39], s[54:55], v50, v52, s[10:11]
    v_add_co_u32_e32  v38, vcc, v45, v38
    v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v46, v47
    s_cmp_eq_u32 s25, 1
    s_cbranch_scc0 .Llds_k_ge2
    global_load_dwordx4 v[0:3], v[36:37], off offset:0 slc
    global_load_ubyte   v12,    v[38:39], off offset:0 slc
    s_waitcnt vmcnt(0)
    ds_read_b128 v[16:19], v46 offset:0
    ds_read_b128 v[20:23], v46 offset:256
    v_add_u32_e32 v46, s51, v46
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_lshlrev_b32_e32 v32, 8, v0
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v0
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v0
    v_lshrrev_b32_e32 v33, 1, v0
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v16, v34, v25
    v_lshlrev_b32_e32 v32, 8, v1
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v1
    v_dot2_f32_f16 v26, v17, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v1
    v_lshrrev_b32_e32 v33, 1, v1
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v18, v34, v25
    v_lshlrev_b32_e32 v32, 8, v2
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v2
    v_dot2_f32_f16 v26, v19, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v2
    v_lshrrev_b32_e32 v33, 1, v2
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v20, v34, v25
    v_lshlrev_b32_e32 v32, 8, v3
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v3
    v_dot2_f32_f16 v26, v21, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v3
    v_lshrrev_b32_e32 v33, 1, v3
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v22, v34, v25
    v_lshlrev_b32_e32 v15, 23, v12
    v_mov_b32_e32     v32, s44
    v_cmp_ne_u32_e32  vcc, 0, v12
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_mov_b32_e32     v32, s45
    v_cmp_ne_u32_e32  vcc, s46, v12
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_dot2_f32_f16 v26, v23, v35, v26
    s_nop 3
    v_add_f32_e32 v25, v25, v26
    v_fma_f32 v24, v25, v15, v24
    s_branch .Llds_row_end
.Llds_k_ge2:
    global_load_dwordx4 v[0:3], v[36:37], off offset:0   slc
    global_load_ubyte   v12,    v[38:39], off offset:0   slc
    global_load_dwordx4 v[4:7], v[36:37], off offset:256 slc
    global_load_ubyte   v13,    v[38:39], off offset:8   slc
    v_add_co_u32_e32  v36, vcc, s51, v36
    v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc
    v_add_co_u32_e32  v38, vcc, 16,  v38
    v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc
    s_sub_u32 s32, s25, 2
.Llds_ring_top:
    s_cmp_lt_u32 s32, 3
    s_cbranch_scc1 .Llds_ring_tail
    global_load_dwordx4 v[8:11], v[36:37], off offset:0 slc
    global_load_ubyte   v14,           v[38:39], off offset:0 slc
    v_add_co_u32_e32  v36, vcc, s50, v36
    v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc
    v_add_co_u32_e32  v38, vcc, 8,   v38
    v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc
    s_waitcnt vmcnt(4)
    ds_read_b128 v[16:19], v46 offset:0
    ds_read_b128 v[20:23], v46 offset:256
    v_add_u32_e32 v46, s51, v46
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_lshlrev_b32_e32 v32, 8, v0
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v0
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v0
    v_lshrrev_b32_e32 v33, 1, v0
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v16, v34, v25
    v_lshlrev_b32_e32 v32, 8, v1
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v1
    v_dot2_f32_f16 v26, v17, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v1
    v_lshrrev_b32_e32 v33, 1, v1
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v18, v34, v25
    v_lshlrev_b32_e32 v32, 8, v2
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v2
    v_dot2_f32_f16 v26, v19, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v2
    v_lshrrev_b32_e32 v33, 1, v2
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v20, v34, v25
    v_lshlrev_b32_e32 v32, 8, v3
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v3
    v_dot2_f32_f16 v26, v21, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v3
    v_lshrrev_b32_e32 v33, 1, v3
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v22, v34, v25
    v_lshlrev_b32_e32 v15, 23, v12
    v_mov_b32_e32     v32, s44
    v_cmp_ne_u32_e32  vcc, 0, v12
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_mov_b32_e32     v32, s45
    v_cmp_ne_u32_e32  vcc, s46, v12
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_dot2_f32_f16 v26, v23, v35, v26
    s_nop 3
    v_add_f32_e32 v25, v25, v26
    v_fma_f32 v24, v25, v15, v24
    global_load_dwordx4 v[0:3], v[36:37], off offset:0 slc
    global_load_ubyte   v12,           v[38:39], off offset:0 slc
    v_add_co_u32_e32  v36, vcc, s50, v36
    v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc
    v_add_co_u32_e32  v38, vcc, 8,   v38
    v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc
    s_waitcnt vmcnt(4)
    ds_read_b128 v[16:19], v46 offset:0
    ds_read_b128 v[20:23], v46 offset:256
    v_add_u32_e32 v46, s51, v46
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_lshlrev_b32_e32 v32, 8, v4
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v4
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v4
    v_lshrrev_b32_e32 v33, 1, v4
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v16, v34, v25
    v_lshlrev_b32_e32 v32, 8, v5
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v5
    v_dot2_f32_f16 v26, v17, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v5
    v_lshrrev_b32_e32 v33, 1, v5
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v18, v34, v25
    v_lshlrev_b32_e32 v32, 8, v6
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v6
    v_dot2_f32_f16 v26, v19, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v6
    v_lshrrev_b32_e32 v33, 1, v6
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v20, v34, v25
    v_lshlrev_b32_e32 v32, 8, v7
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v7
    v_dot2_f32_f16 v26, v21, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v7
    v_lshrrev_b32_e32 v33, 1, v7
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v22, v34, v25
    v_lshlrev_b32_e32 v15, 23, v13
    v_mov_b32_e32     v32, s44
    v_cmp_ne_u32_e32  vcc, 0, v13
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_mov_b32_e32     v32, s45
    v_cmp_ne_u32_e32  vcc, s46, v13
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_dot2_f32_f16 v26, v23, v35, v26
    s_nop 3
    v_add_f32_e32 v25, v25, v26
    v_fma_f32 v24, v25, v15, v24
    global_load_dwordx4 v[4:7], v[36:37], off offset:0 slc
    global_load_ubyte   v13,           v[38:39], off offset:0 slc
    v_add_co_u32_e32  v36, vcc, s50, v36
    v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc
    v_add_co_u32_e32  v38, vcc, 8,   v38
    v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc
    s_waitcnt vmcnt(4)
    ds_read_b128 v[16:19], v46 offset:0
    ds_read_b128 v[20:23], v46 offset:256
    v_add_u32_e32 v46, s51, v46
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_lshlrev_b32_e32 v32, 8, v8
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v8
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v8
    v_lshrrev_b32_e32 v33, 1, v8
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v16, v34, v25
    v_lshlrev_b32_e32 v32, 8, v9
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v9
    v_dot2_f32_f16 v26, v17, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v9
    v_lshrrev_b32_e32 v33, 1, v9
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v18, v34, v25
    v_lshlrev_b32_e32 v32, 8, v10
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v10
    v_dot2_f32_f16 v26, v19, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v10
    v_lshrrev_b32_e32 v33, 1, v10
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v20, v34, v25
    v_lshlrev_b32_e32 v32, 8, v11
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v11
    v_dot2_f32_f16 v26, v21, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v11
    v_lshrrev_b32_e32 v33, 1, v11
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v22, v34, v25
    v_lshlrev_b32_e32 v15, 23, v14
    v_mov_b32_e32     v32, s44
    v_cmp_ne_u32_e32  vcc, 0, v14
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_mov_b32_e32     v32, s45
    v_cmp_ne_u32_e32  vcc, s46, v14
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_dot2_f32_f16 v26, v23, v35, v26
    s_nop 3
    v_add_f32_e32 v25, v25, v26
    v_fma_f32 v24, v25, v15, v24
    s_sub_u32 s32, s32, 3
    s_branch .Llds_ring_top
.Llds_ring_tail:
    s_cmp_eq_u32 s32, 0
    s_cbranch_scc1 .Llds_tail0
    s_cmp_eq_u32 s32, 1
    s_cbranch_scc1 .Llds_tail1
    global_load_dwordx4 v[8:11], v[36:37], off offset:0 slc
    global_load_ubyte   v14,           v[38:39], off offset:0 slc
    v_add_co_u32_e32  v36, vcc, s50, v36
    v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc
    v_add_co_u32_e32  v38, vcc, 8,   v38
    v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc
    s_waitcnt vmcnt(4)
    ds_read_b128 v[16:19], v46 offset:0
    ds_read_b128 v[20:23], v46 offset:256
    v_add_u32_e32 v46, s51, v46
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_lshlrev_b32_e32 v32, 8, v0
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v0
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v0
    v_lshrrev_b32_e32 v33, 1, v0
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v16, v34, v25
    v_lshlrev_b32_e32 v32, 8, v1
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v1
    v_dot2_f32_f16 v26, v17, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v1
    v_lshrrev_b32_e32 v33, 1, v1
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v18, v34, v25
    v_lshlrev_b32_e32 v32, 8, v2
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v2
    v_dot2_f32_f16 v26, v19, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v2
    v_lshrrev_b32_e32 v33, 1, v2
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v20, v34, v25
    v_lshlrev_b32_e32 v32, 8, v3
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v3
    v_dot2_f32_f16 v26, v21, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v3
    v_lshrrev_b32_e32 v33, 1, v3
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v22, v34, v25
    v_lshlrev_b32_e32 v15, 23, v12
    v_mov_b32_e32     v32, s44
    v_cmp_ne_u32_e32  vcc, 0, v12
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_mov_b32_e32     v32, s45
    v_cmp_ne_u32_e32  vcc, s46, v12
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_dot2_f32_f16 v26, v23, v35, v26
    s_nop 3
    v_add_f32_e32 v25, v25, v26
    v_fma_f32 v24, v25, v15, v24
    global_load_dwordx4 v[0:3], v[36:37], off offset:0 slc
    global_load_ubyte   v12,           v[38:39], off offset:0 slc
    v_add_co_u32_e32  v36, vcc, s50, v36
    v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc
    v_add_co_u32_e32  v38, vcc, 8,   v38
    v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc
    s_waitcnt vmcnt(4)
    ds_read_b128 v[16:19], v46 offset:0
    ds_read_b128 v[20:23], v46 offset:256
    v_add_u32_e32 v46, s51, v46
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_lshlrev_b32_e32 v32, 8, v4
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v4
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v4
    v_lshrrev_b32_e32 v33, 1, v4
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v16, v34, v25
    v_lshlrev_b32_e32 v32, 8, v5
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v5
    v_dot2_f32_f16 v26, v17, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v5
    v_lshrrev_b32_e32 v33, 1, v5
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v18, v34, v25
    v_lshlrev_b32_e32 v32, 8, v6
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v6
    v_dot2_f32_f16 v26, v19, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v6
    v_lshrrev_b32_e32 v33, 1, v6
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v20, v34, v25
    v_lshlrev_b32_e32 v32, 8, v7
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v7
    v_dot2_f32_f16 v26, v21, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v7
    v_lshrrev_b32_e32 v33, 1, v7
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v22, v34, v25
    v_lshlrev_b32_e32 v15, 23, v13
    v_mov_b32_e32     v32, s44
    v_cmp_ne_u32_e32  vcc, 0, v13
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_mov_b32_e32     v32, s45
    v_cmp_ne_u32_e32  vcc, s46, v13
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_dot2_f32_f16 v26, v23, v35, v26
    s_nop 3
    v_add_f32_e32 v25, v25, v26
    v_fma_f32 v24, v25, v15, v24
    s_waitcnt vmcnt(2)
    ds_read_b128 v[16:19], v46 offset:0
    ds_read_b128 v[20:23], v46 offset:256
    v_add_u32_e32 v46, s51, v46
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_lshlrev_b32_e32 v32, 8, v8
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v8
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v8
    v_lshrrev_b32_e32 v33, 1, v8
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v16, v34, v25
    v_lshlrev_b32_e32 v32, 8, v9
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v9
    v_dot2_f32_f16 v26, v17, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v9
    v_lshrrev_b32_e32 v33, 1, v9
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v18, v34, v25
    v_lshlrev_b32_e32 v32, 8, v10
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v10
    v_dot2_f32_f16 v26, v19, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v10
    v_lshrrev_b32_e32 v33, 1, v10
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v20, v34, v25
    v_lshlrev_b32_e32 v32, 8, v11
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v11
    v_dot2_f32_f16 v26, v21, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v11
    v_lshrrev_b32_e32 v33, 1, v11
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v22, v34, v25
    v_lshlrev_b32_e32 v15, 23, v14
    v_mov_b32_e32     v32, s44
    v_cmp_ne_u32_e32  vcc, 0, v14
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_mov_b32_e32     v32, s45
    v_cmp_ne_u32_e32  vcc, s46, v14
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_dot2_f32_f16 v26, v23, v35, v26
    s_nop 3
    v_add_f32_e32 v25, v25, v26
    v_fma_f32 v24, v25, v15, v24
    s_waitcnt vmcnt(0)
    ds_read_b128 v[16:19], v46 offset:0
    ds_read_b128 v[20:23], v46 offset:256
    v_add_u32_e32 v46, s51, v46
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_lshlrev_b32_e32 v32, 8, v0
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v0
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v0
    v_lshrrev_b32_e32 v33, 1, v0
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v16, v34, v25
    v_lshlrev_b32_e32 v32, 8, v1
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v1
    v_dot2_f32_f16 v26, v17, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v1
    v_lshrrev_b32_e32 v33, 1, v1
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v18, v34, v25
    v_lshlrev_b32_e32 v32, 8, v2
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v2
    v_dot2_f32_f16 v26, v19, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v2
    v_lshrrev_b32_e32 v33, 1, v2
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v20, v34, v25
    v_lshlrev_b32_e32 v32, 8, v3
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v3
    v_dot2_f32_f16 v26, v21, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v3
    v_lshrrev_b32_e32 v33, 1, v3
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v22, v34, v25
    v_lshlrev_b32_e32 v15, 23, v12
    v_mov_b32_e32     v32, s44
    v_cmp_ne_u32_e32  vcc, 0, v12
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_mov_b32_e32     v32, s45
    v_cmp_ne_u32_e32  vcc, s46, v12
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_dot2_f32_f16 v26, v23, v35, v26
    s_nop 3
    v_add_f32_e32 v25, v25, v26
    v_fma_f32 v24, v25, v15, v24
    s_branch .Llds_row_end
.Llds_tail1:
    global_load_dwordx4 v[8:11], v[36:37], off offset:0 slc
    global_load_ubyte   v14,           v[38:39], off offset:0 slc
    v_add_co_u32_e32  v36, vcc, s50, v36
    v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc
    v_add_co_u32_e32  v38, vcc, 8,   v38
    v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc
    s_waitcnt vmcnt(4)
    ds_read_b128 v[16:19], v46 offset:0
    ds_read_b128 v[20:23], v46 offset:256
    v_add_u32_e32 v46, s51, v46
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_lshlrev_b32_e32 v32, 8, v0
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v0
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v0
    v_lshrrev_b32_e32 v33, 1, v0
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v16, v34, v25
    v_lshlrev_b32_e32 v32, 8, v1
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v1
    v_dot2_f32_f16 v26, v17, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v1
    v_lshrrev_b32_e32 v33, 1, v1
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v18, v34, v25
    v_lshlrev_b32_e32 v32, 8, v2
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v2
    v_dot2_f32_f16 v26, v19, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v2
    v_lshrrev_b32_e32 v33, 1, v2
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v20, v34, v25
    v_lshlrev_b32_e32 v32, 8, v3
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v3
    v_dot2_f32_f16 v26, v21, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v3
    v_lshrrev_b32_e32 v33, 1, v3
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v22, v34, v25
    v_lshlrev_b32_e32 v15, 23, v12
    v_mov_b32_e32     v32, s44
    v_cmp_ne_u32_e32  vcc, 0, v12
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_mov_b32_e32     v32, s45
    v_cmp_ne_u32_e32  vcc, s46, v12
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_dot2_f32_f16 v26, v23, v35, v26
    s_nop 3
    v_add_f32_e32 v25, v25, v26
    v_fma_f32 v24, v25, v15, v24
    s_waitcnt vmcnt(2)
    ds_read_b128 v[16:19], v46 offset:0
    ds_read_b128 v[20:23], v46 offset:256
    v_add_u32_e32 v46, s51, v46
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_lshlrev_b32_e32 v32, 8, v4
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v4
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v4
    v_lshrrev_b32_e32 v33, 1, v4
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v16, v34, v25
    v_lshlrev_b32_e32 v32, 8, v5
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v5
    v_dot2_f32_f16 v26, v17, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v5
    v_lshrrev_b32_e32 v33, 1, v5
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v18, v34, v25
    v_lshlrev_b32_e32 v32, 8, v6
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v6
    v_dot2_f32_f16 v26, v19, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v6
    v_lshrrev_b32_e32 v33, 1, v6
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v20, v34, v25
    v_lshlrev_b32_e32 v32, 8, v7
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v7
    v_dot2_f32_f16 v26, v21, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v7
    v_lshrrev_b32_e32 v33, 1, v7
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v22, v34, v25
    v_lshlrev_b32_e32 v15, 23, v13
    v_mov_b32_e32     v32, s44
    v_cmp_ne_u32_e32  vcc, 0, v13
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_mov_b32_e32     v32, s45
    v_cmp_ne_u32_e32  vcc, s46, v13
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_dot2_f32_f16 v26, v23, v35, v26
    s_nop 3
    v_add_f32_e32 v25, v25, v26
    v_fma_f32 v24, v25, v15, v24
    s_waitcnt vmcnt(0)
    ds_read_b128 v[16:19], v46 offset:0
    ds_read_b128 v[20:23], v46 offset:256
    v_add_u32_e32 v46, s51, v46
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_lshlrev_b32_e32 v32, 8, v8
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v8
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v8
    v_lshrrev_b32_e32 v33, 1, v8
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v16, v34, v25
    v_lshlrev_b32_e32 v32, 8, v9
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v9
    v_dot2_f32_f16 v26, v17, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v9
    v_lshrrev_b32_e32 v33, 1, v9
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v18, v34, v25
    v_lshlrev_b32_e32 v32, 8, v10
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v10
    v_dot2_f32_f16 v26, v19, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v10
    v_lshrrev_b32_e32 v33, 1, v10
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v20, v34, v25
    v_lshlrev_b32_e32 v32, 8, v11
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v11
    v_dot2_f32_f16 v26, v21, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v11
    v_lshrrev_b32_e32 v33, 1, v11
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v22, v34, v25
    v_lshlrev_b32_e32 v15, 23, v14
    v_mov_b32_e32     v32, s44
    v_cmp_ne_u32_e32  vcc, 0, v14
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_mov_b32_e32     v32, s45
    v_cmp_ne_u32_e32  vcc, s46, v14
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_dot2_f32_f16 v26, v23, v35, v26
    s_nop 3
    v_add_f32_e32 v25, v25, v26
    v_fma_f32 v24, v25, v15, v24
    s_branch .Llds_row_end
.Llds_tail0:
    s_waitcnt vmcnt(2)
    ds_read_b128 v[16:19], v46 offset:0
    ds_read_b128 v[20:23], v46 offset:256
    v_add_u32_e32 v46, s51, v46
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_lshlrev_b32_e32 v32, 8, v0
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v0
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v0
    v_lshrrev_b32_e32 v33, 1, v0
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v16, v34, v25
    v_lshlrev_b32_e32 v32, 8, v1
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v1
    v_dot2_f32_f16 v26, v17, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v1
    v_lshrrev_b32_e32 v33, 1, v1
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v18, v34, v25
    v_lshlrev_b32_e32 v32, 8, v2
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v2
    v_dot2_f32_f16 v26, v19, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v2
    v_lshrrev_b32_e32 v33, 1, v2
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v20, v34, v25
    v_lshlrev_b32_e32 v32, 8, v3
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v3
    v_dot2_f32_f16 v26, v21, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v3
    v_lshrrev_b32_e32 v33, 1, v3
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v22, v34, v25
    v_lshlrev_b32_e32 v15, 23, v12
    v_mov_b32_e32     v32, s44
    v_cmp_ne_u32_e32  vcc, 0, v12
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_mov_b32_e32     v32, s45
    v_cmp_ne_u32_e32  vcc, s46, v12
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_dot2_f32_f16 v26, v23, v35, v26
    s_nop 3
    v_add_f32_e32 v25, v25, v26
    v_fma_f32 v24, v25, v15, v24
    s_waitcnt vmcnt(0)
    ds_read_b128 v[16:19], v46 offset:0
    ds_read_b128 v[20:23], v46 offset:256
    v_add_u32_e32 v46, s51, v46
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_lshlrev_b32_e32 v32, 8, v4
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v4
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v4
    v_lshrrev_b32_e32 v33, 1, v4
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v16, v34, v25
    v_lshlrev_b32_e32 v32, 8, v5
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v5
    v_dot2_f32_f16 v26, v17, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v5
    v_lshrrev_b32_e32 v33, 1, v5
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v18, v34, v25
    v_lshlrev_b32_e32 v32, 8, v6
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v6
    v_dot2_f32_f16 v26, v19, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v6
    v_lshrrev_b32_e32 v33, 1, v6
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v20, v34, v25
    v_lshlrev_b32_e32 v32, 8, v7
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v7
    v_dot2_f32_f16 v26, v21, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v7
    v_lshrrev_b32_e32 v33, 1, v7
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v22, v34, v25
    v_lshlrev_b32_e32 v15, 23, v13
    v_mov_b32_e32     v32, s44
    v_cmp_ne_u32_e32  vcc, 0, v13
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_mov_b32_e32     v32, s45
    v_cmp_ne_u32_e32  vcc, s46, v13
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_dot2_f32_f16 v26, v23, v35, v26
    s_nop 3
    v_add_f32_e32 v25, v25, v26
    v_fma_f32 v24, v25, v15, v24
.Llds_row_end:
    s_nop 1
    v_mov_b32_dpp v32, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v32
    s_nop 1
    v_mov_b32_dpp v32, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v32
    s_nop 1
    v_mov_b32_dpp v32, v24 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v32
    s_nop 1
    v_mov_b32_dpp v32, v24 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v32
    v_add_u32_e32 v35, s21, v50
    v_and_b32_e32     v32, s47, v24
    v_cmp_ne_u32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v33, 0, v24, vcc
    v_not_b32_e32     v34, v33
    v_xor_b32_e32     v31, s49, v33
    v_cmp_gt_i32_e32  vcc, 0, v33
    v_cndmask_b32_e32 v31, v31, v34, vcc
    v_not_b32_e32     v30, v35
    v_cmp_ge_u32_e32  vcc, s48, v32
    v_cndmask_b32_e32 v31, 0, v31, vcc
    v_cndmask_b32_e32 v30, 0, v30, vcc
    v_cmp_gt_u64_e32  vcc, v[30:31], v[28:29]
    v_cndmask_b32_e32 v28,     v28,     v30,     vcc
    v_cndmask_b32_e32 v29, v29, v31, vcc
    s_mov_b64 exec, s[60:61]
    v_add_u32_e32 v50, s27, v50
    s_branch .Llds_row_loop
.Llds_rows_done:
    s_mov_b64 exec, s[60:61]
    s_branch .Lcta_reduce
.Lnl_path:
    v_lshrrev_b32_e32 v45, 1, v49
    v_mov_b32_e32     v44, s15
    v_mov_b32_e32     v52, s26
    v_lshlrev_b32_e32 v53, 5, v49
.Lnl_row_loop:
    v_cmp_gt_u32_e64 s[58:59], s20, v50
    s_and_saveexec_b64 s[60:61], s[58:59]
    s_cbranch_execz .Lnl_rows_done
    v_mad_u64_u32     v[36:37], s[54:55], v50, v44, s[8:9]
    v_add_co_u32_e32  v36, vcc, v47, v36
    v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc
    v_mad_u64_u32     v[38:39], s[54:55], v50, v52, s[10:11]
    v_add_co_u32_e32  v38, vcc, v45, v38
    v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc
    s_mov_b64 s[34:35], s[6:7]
    v_mov_b32_e32 v24, 0
    s_mov_b32 s32, s25
.Lnl_k_loop:
    global_load_dwordx4 v[0:3],   v[36:37], off offset:0  slc
    global_load_ubyte   v12,      v[38:39], off offset:0  slc
    global_load_dwordx4 v[16:19], v53, s[34:35] offset:0
    global_load_dwordx4 v[20:23], v53, s[34:35] offset:16
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v8, 16, v16
    v_and_b32_e32     v9, s43, v16
    v_lshlrev_b32_e32 v10, 16, v17
    v_and_b32_e32     v11, s43, v17
    v_cvt_pkrtz_f16_f32 v16, v8, v10
    v_cvt_pkrtz_f16_f32 v17, v9, v11
    v_lshlrev_b32_e32 v8, 16, v18
    v_and_b32_e32     v9, s43, v18
    v_lshlrev_b32_e32 v10, 16, v19
    v_and_b32_e32     v11, s43, v19
    v_cvt_pkrtz_f16_f32 v18, v8, v10
    v_cvt_pkrtz_f16_f32 v19, v9, v11
    v_lshlrev_b32_e32 v8, 16, v20
    v_and_b32_e32     v9, s43, v20
    v_lshlrev_b32_e32 v10, 16, v21
    v_and_b32_e32     v11, s43, v21
    v_cvt_pkrtz_f16_f32 v20, v8, v10
    v_cvt_pkrtz_f16_f32 v21, v9, v11
    v_lshlrev_b32_e32 v8, 16, v22
    v_and_b32_e32     v9, s43, v22
    v_lshlrev_b32_e32 v10, 16, v23
    v_and_b32_e32     v11, s43, v23
    v_cvt_pkrtz_f16_f32 v22, v8, v10
    v_cvt_pkrtz_f16_f32 v23, v9, v11
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_lshlrev_b32_e32 v32, 8, v0
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v0
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v0
    v_lshrrev_b32_e32 v33, 1, v0
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v16, v34, v25
    v_lshlrev_b32_e32 v32, 8, v1
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v1
    v_dot2_f32_f16 v26, v17, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v1
    v_lshrrev_b32_e32 v33, 1, v1
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v18, v34, v25
    v_lshlrev_b32_e32 v32, 8, v2
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v2
    v_dot2_f32_f16 v26, v19, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v2
    v_lshrrev_b32_e32 v33, 1, v2
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v20, v34, v25
    v_lshlrev_b32_e32 v32, 8, v3
    v_and_b32_e32     v32, s40, v32
    v_lshlrev_b32_e32 v33, 7, v3
    v_dot2_f32_f16 v26, v21, v35, v26
    v_and_or_b32      v34, v33, s41, v32
    v_pk_mul_f16      v34, v34, s42
    v_and_b32_e32     v32, s40, v3
    v_lshrrev_b32_e32 v33, 1, v3
    v_and_or_b32      v35, v33, s41, v32
    v_pk_mul_f16      v35, v35, s42
    v_dot2_f32_f16 v25, v22, v34, v25
    v_lshlrev_b32_e32 v15, 23, v12
    v_mov_b32_e32     v32, s44
    v_cmp_ne_u32_e32  vcc, 0, v12
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_mov_b32_e32     v32, s45
    v_cmp_ne_u32_e32  vcc, s46, v12
    v_cndmask_b32_e32 v15, v32, v15, vcc
    v_dot2_f32_f16 v26, v23, v35, v26
    s_nop 3
    v_add_f32_e32 v25, v25, v26
    v_fma_f32 v24, v25, v15, v24
    v_add_co_u32_e32  v36, vcc, s50, v36
    v_addc_co_u32_e32 v37, vcc, 0,   v37, vcc
    v_add_co_u32_e32  v38, vcc, 8,   v38
    v_addc_co_u32_e32 v39, vcc, 0,   v39, vcc
    s_add_u32  s34, s34, 512
    s_addc_u32 s35, s35, 0
    s_sub_u32  s32, s32, 1
    s_cmp_gt_u32 s32, 0
    s_cbranch_scc1 .Lnl_k_loop
    s_nop 1
    v_mov_b32_dpp v32, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v32
    s_nop 1
    v_mov_b32_dpp v32, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v32
    s_nop 1
    v_mov_b32_dpp v32, v24 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v32
    s_nop 1
    v_mov_b32_dpp v32, v24 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v24, v24, v32
    v_add_u32_e32 v35, s21, v50
    v_and_b32_e32     v32, s47, v24
    v_cmp_ne_u32_e32  vcc, 0, v32
    v_cndmask_b32_e32 v33, 0, v24, vcc
    v_not_b32_e32     v34, v33
    v_xor_b32_e32     v31, s49, v33
    v_cmp_gt_i32_e32  vcc, 0, v33
    v_cndmask_b32_e32 v31, v31, v34, vcc
    v_not_b32_e32     v30, v35
    v_cmp_ge_u32_e32  vcc, s48, v32
    v_cndmask_b32_e32 v31, 0, v31, vcc
    v_cndmask_b32_e32 v30, 0, v30, vcc
    v_cmp_gt_u64_e32  vcc, v[30:31], v[28:29]
    v_cndmask_b32_e32 v28,     v28,     v30,     vcc
    v_cndmask_b32_e32 v29, v29, v31, vcc
    s_mov_b64 exec, s[60:61]
    v_add_u32_e32 v50, s27, v50
    s_branch .Lnl_row_loop
.Lnl_rows_done:
    s_mov_b64 exec, s[60:61]
.Lcta_reduce:
    s_barrier
    v_cmp_eq_u32_e32 vcc, 0, v49
    s_and_saveexec_b64 s[60:61], vcc
    v_lshlrev_b32_e32 v32, 3, v51
    ds_write_b64 v32, v[28:29] offset:0
    s_mov_b64 exec, s[60:61]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s24, 0
    s_cbranch_scc0 .Lexit
    v_cmp_gt_u32_e32 vcc, 16, v48
    s_and_saveexec_b64 s[60:61], vcc
    v_lshlrev_b32_e32 v32, 3, v48
    ds_read_b64 v[28:29], v32 offset:0
    s_waitcnt lgkmcnt(0)
    s_nop 1
    v_mov_b32_dpp v30,     v28     quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v31, v29 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[30:31], v[28:29]
    v_cndmask_b32_e32 v28,     v28,     v30,     vcc
    v_cndmask_b32_e32 v29, v29, v31, vcc
    s_nop 1
    v_mov_b32_dpp v30,     v28     quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v31, v29 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[30:31], v[28:29]
    v_cndmask_b32_e32 v28,     v28,     v30,     vcc
    v_cndmask_b32_e32 v29, v29, v31, vcc
    s_nop 1
    v_mov_b32_dpp v30,     v28     row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v31, v29 row_half_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[30:31], v[28:29]
    v_cndmask_b32_e32 v28,     v28,     v30,     vcc
    v_cndmask_b32_e32 v29, v29, v31, vcc
    s_nop 1
    v_mov_b32_dpp v30,     v28     row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v31, v29 row_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[30:31], v[28:29]
    v_cndmask_b32_e32 v28,     v28,     v30,     vcc
    v_cndmask_b32_e32 v29, v29, v31, vcc
    v_cmp_eq_u32_e32 vcc, 0, v48
    s_and_saveexec_b64 s[58:59], vcc
    v_mov_b32_e32 v32, 0
    global_load_dwordx2 v[30:31], v32, s[12:13] glc
    s_waitcnt vmcnt(0)
    v_cmp_gt_u64_e32 vcc, v[28:29], v[30:31]
    s_and_saveexec_b64 s[56:57], vcc
    s_cbranch_execz .Lskip_at_fp8m1
    global_atomic_umax_x2 v32, v[28:29], s[12:13]
.Lskip_at_fp8m1:
    s_mov_b64 exec, s[56:57]
    s_mov_b64 exec, s[58:59]
    s_mov_b64 exec, s[60:61]
.Lexit:
    s_endpgm
.Lfunc_end_q4nc_c3_lm_head_mxfp8_m1_kp:
    .size q4nc_c3_lm_head_mxfp8_m1_kp, .Lfunc_end_q4nc_c3_lm_head_mxfp8_m1_kp-q4nc_c3_lm_head_mxfp8_m1_kp

.rodata
.p2align 6
.amdhsa_kernel q4nc_c3_lm_head_mxfp8_m1_kp
    .amdhsa_group_segment_fixed_size 10240
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 56
    .amdhsa_user_sgpr_count 16
    .amdhsa_user_sgpr_private_segment_buffer 1
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_user_sgpr_kernarg_preload_length 10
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
      - .offset: 40
        .size: 4
        .value_kind: by_value
      - .offset: 44
        .size: 4
        .value_kind: by_value
      - .offset: 48
        .size: 4
        .value_kind: by_value
      - .offset: 52
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 10240
    .kernarg_segment_align: 8
    .kernarg_segment_size: 56
    .max_flat_workgroup_size: 256
    .name: q4nc_c3_lm_head_mxfp8_m1_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 72
    .symbol: q4nc_c3_lm_head_mxfp8_m1_kp.kd
    .vgpr_count: 56
    .agpr_count: 0
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
