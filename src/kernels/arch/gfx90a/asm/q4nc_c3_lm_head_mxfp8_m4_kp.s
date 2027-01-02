.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx90a"
.amdhsa_code_object_version 6
.globl q4nc_c3_lm_head_mxfp8_m4_kp
.p2align 8
.type q4nc_c3_lm_head_mxfp8_m4_kp,@function
q4nc_c3_lm_head_mxfp8_m4_kp:
    s_load_dwordx2 s[6:7],   s[4:5], 0x00
    s_load_dwordx4 s[8:11],  s[4:5], 0x08
    s_load_dwordx4 s[12:15], s[4:5], 0x18
    s_waitcnt lgkmcnt(0)
    s_branch .Lkp_entry
    .p2align 8
.Lkp_entry:
    s_load_dwordx4 s[20:23], s[4:5], 0x28
    s_mov_b32 s19, s16
    v_mov_b32_e32     v52, v0
    v_lshrrev_b32_e32 v54, 6, v52
    v_and_b32_e32     v53, 15, v52
    v_lshrrev_b32_e32 v55, 4, v52
    v_mov_b32_e32 v36, 0
    v_mov_b32_e32 v37, 0
    v_mov_b32_e32 v38, 0
    v_mov_b32_e32 v39, 0
    v_mov_b32_e32 v40, 0
    v_mov_b32_e32 v41, 0
    v_mov_b32_e32 v42, 0
    v_mov_b32_e32 v43, 0
    v_readfirstlane_b32 s24, v54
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
    s_lshl_b32 s29, s15, 1
    s_lshl_b32 s28, s19, 6
    v_add_u32_e32 v51, s28, v55
    s_lshl_b32 s27, s22, 6
    s_mul_i32 s30, s14, s29
    s_cmp_le_u32 s30, 40960
    s_cbranch_scc0 .Lnl_path
    s_lshr_b32 s31, s30, 4
    v_mov_b32_e32 v48, v52
    s_mov_b32 s33, 0xFFFFFFE0
    s_mov_b32 s34, 1024
.Linit_x_loop:
    v_cmp_lt_u32_e64 s[60:61], v48, s31
    s_and_saveexec_b64 s[62:63], s[60:61]
    s_cbranch_execz .Linit_x_done
    v_lshlrev_b32_e32 v49, 4, v48
    global_load_dwordx4 v[0:3], v49, s[6:7]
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
    v_and_b32_e32     v49, s33, v48
    v_and_b32_e32     v54, 1, v48
    v_lshl_or_b32     v49, v54, 4, v49
    v_lshrrev_b32_e32 v54, 1, v48
    v_and_b32_e32     v54, 15, v54
    v_or_b32_e32      v49, v49, v54
    v_lshlrev_b32_e32 v49, 4, v49
    ds_write_b128 v49, v[4:7] offset:0
    s_mov_b64 exec, s[62:63]
    v_add_u32_e32 v48, s34, v48
    s_branch .Linit_x_loop
.Linit_x_done:
    s_mov_b64 exec, s[62:63]
    s_waitcnt lgkmcnt(0)
    s_barrier
.Llds_row_loop:
    v_cmp_gt_u32_e64 s[58:59], s20, v51
    s_and_saveexec_b64 s[60:61], s[58:59]
    s_cbranch_execz .Llds_rows_done
    v_mov_b32_e32     v54, s15
    v_mad_u64_u32     v[44:45], s[54:55], v51, v54, s[8:9]
    v_lshlrev_b32_e32 v50, 4, v53
    v_add_co_u32_e32  v44, vcc, v50, v44
    v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc
    v_mov_b32_e32     v54, s26
    v_mad_u64_u32     v[46:47], s[54:55], v51, v54, s[10:11]
    v_lshrrev_b32_e32 v55, 1, v53
    v_add_co_u32_e32  v46, vcc, v55, v46
    v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    s_cmp_eq_u32 s25, 1
    s_cbranch_scc0 .Llds_k_ge2
    global_load_dwordx4 v[0:3], v[44:45], off offset:0 slc
    global_load_ubyte   v12,    v[46:47], off offset:0 slc
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v54, 8, v0
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v0
    v_and_or_b32      v16, v55, s41, v54
    v_pk_mul_f16      v16, v16, s42
    v_and_b32_e32     v54, s40, v0
    v_lshrrev_b32_e32 v55, 1, v0
    v_and_or_b32      v17, v55, s41, v54
    v_pk_mul_f16      v17, v17, s42
    v_lshlrev_b32_e32 v54, 8, v1
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v1
    v_and_or_b32      v18, v55, s41, v54
    v_pk_mul_f16      v18, v18, s42
    v_and_b32_e32     v54, s40, v1
    v_lshrrev_b32_e32 v55, 1, v1
    v_and_or_b32      v19, v55, s41, v54
    v_pk_mul_f16      v19, v19, s42
    v_lshlrev_b32_e32 v54, 8, v2
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v2
    v_and_or_b32      v20, v55, s41, v54
    v_pk_mul_f16      v20, v20, s42
    v_and_b32_e32     v54, s40, v2
    v_lshrrev_b32_e32 v55, 1, v2
    v_and_or_b32      v21, v55, s41, v54
    v_pk_mul_f16      v21, v21, s42
    v_lshlrev_b32_e32 v54, 8, v3
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v3
    v_and_or_b32      v22, v55, s41, v54
    v_pk_mul_f16      v22, v22, s42
    v_and_b32_e32     v54, s40, v3
    v_lshrrev_b32_e32 v55, 1, v3
    v_and_or_b32      v23, v55, s41, v54
    v_pk_mul_f16      v23, v23, s42
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_lshlrev_b32_e32 v15, 23, v12
    v_mov_b32_e32     v55, s44
    v_cmp_ne_u32_e32  vcc, 0, v12
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32     v55, s45
    v_cmp_ne_u32_e32  vcc, s46, v12
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32 v54, v50
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v32, v48, v15, v32
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lm4s_done_0
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v33, v48, v15, v33
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lm4s_done_0
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v34, v48, v15, v34
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lm4s_done_0
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v35, v48, v15, v35
.Lm4s_done_0:
    v_add_u32_e32 v50, s51, v50
    s_branch .Llds_row_end
.Llds_k_ge2:
    global_load_dwordx4 v[0:3], v[44:45], off offset:0   slc
    global_load_ubyte   v12,    v[46:47], off offset:0   slc
    global_load_dwordx4 v[4:7], v[44:45], off offset:256 slc
    global_load_ubyte   v13,    v[46:47], off offset:8   slc
    v_add_co_u32_e32  v44, vcc, s51, v44
    v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc
    v_add_co_u32_e32  v46, vcc, 16,  v46
    v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc
    s_sub_u32 s32, s25, 2
.Llds_ring_top:
    s_cmp_lt_u32 s32, 3
    s_cbranch_scc1 .Llds_ring_tail
    global_load_dwordx4 v[8:11], v[44:45], off offset:0 slc
    global_load_ubyte   v14,           v[46:47], off offset:0 slc
    v_add_co_u32_e32  v44, vcc, s50, v44
    v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc
    v_add_co_u32_e32  v46, vcc, 8,   v46
    v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc
    s_waitcnt vmcnt(4)
    v_lshlrev_b32_e32 v54, 8, v0
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v0
    v_and_or_b32      v16, v55, s41, v54
    v_pk_mul_f16      v16, v16, s42
    v_and_b32_e32     v54, s40, v0
    v_lshrrev_b32_e32 v55, 1, v0
    v_and_or_b32      v17, v55, s41, v54
    v_pk_mul_f16      v17, v17, s42
    v_lshlrev_b32_e32 v54, 8, v1
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v1
    v_and_or_b32      v18, v55, s41, v54
    v_pk_mul_f16      v18, v18, s42
    v_and_b32_e32     v54, s40, v1
    v_lshrrev_b32_e32 v55, 1, v1
    v_and_or_b32      v19, v55, s41, v54
    v_pk_mul_f16      v19, v19, s42
    v_lshlrev_b32_e32 v54, 8, v2
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v2
    v_and_or_b32      v20, v55, s41, v54
    v_pk_mul_f16      v20, v20, s42
    v_and_b32_e32     v54, s40, v2
    v_lshrrev_b32_e32 v55, 1, v2
    v_and_or_b32      v21, v55, s41, v54
    v_pk_mul_f16      v21, v21, s42
    v_lshlrev_b32_e32 v54, 8, v3
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v3
    v_and_or_b32      v22, v55, s41, v54
    v_pk_mul_f16      v22, v22, s42
    v_and_b32_e32     v54, s40, v3
    v_lshrrev_b32_e32 v55, 1, v3
    v_and_or_b32      v23, v55, s41, v54
    v_pk_mul_f16      v23, v23, s42
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_lshlrev_b32_e32 v15, 23, v12
    v_mov_b32_e32     v55, s44
    v_cmp_ne_u32_e32  vcc, 0, v12
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32     v55, s45
    v_cmp_ne_u32_e32  vcc, s46, v12
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32 v54, v50
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v32, v48, v15, v32
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lm4s_done_1
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v33, v48, v15, v33
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lm4s_done_1
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v34, v48, v15, v34
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lm4s_done_1
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v35, v48, v15, v35
.Lm4s_done_1:
    v_add_u32_e32 v50, s51, v50
    global_load_dwordx4 v[0:3], v[44:45], off offset:0 slc
    global_load_ubyte   v12,           v[46:47], off offset:0 slc
    v_add_co_u32_e32  v44, vcc, s50, v44
    v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc
    v_add_co_u32_e32  v46, vcc, 8,   v46
    v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc
    s_waitcnt vmcnt(4)
    v_lshlrev_b32_e32 v54, 8, v4
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v4
    v_and_or_b32      v16, v55, s41, v54
    v_pk_mul_f16      v16, v16, s42
    v_and_b32_e32     v54, s40, v4
    v_lshrrev_b32_e32 v55, 1, v4
    v_and_or_b32      v17, v55, s41, v54
    v_pk_mul_f16      v17, v17, s42
    v_lshlrev_b32_e32 v54, 8, v5
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v5
    v_and_or_b32      v18, v55, s41, v54
    v_pk_mul_f16      v18, v18, s42
    v_and_b32_e32     v54, s40, v5
    v_lshrrev_b32_e32 v55, 1, v5
    v_and_or_b32      v19, v55, s41, v54
    v_pk_mul_f16      v19, v19, s42
    v_lshlrev_b32_e32 v54, 8, v6
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v6
    v_and_or_b32      v20, v55, s41, v54
    v_pk_mul_f16      v20, v20, s42
    v_and_b32_e32     v54, s40, v6
    v_lshrrev_b32_e32 v55, 1, v6
    v_and_or_b32      v21, v55, s41, v54
    v_pk_mul_f16      v21, v21, s42
    v_lshlrev_b32_e32 v54, 8, v7
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v7
    v_and_or_b32      v22, v55, s41, v54
    v_pk_mul_f16      v22, v22, s42
    v_and_b32_e32     v54, s40, v7
    v_lshrrev_b32_e32 v55, 1, v7
    v_and_or_b32      v23, v55, s41, v54
    v_pk_mul_f16      v23, v23, s42
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_lshlrev_b32_e32 v15, 23, v13
    v_mov_b32_e32     v55, s44
    v_cmp_ne_u32_e32  vcc, 0, v13
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32     v55, s45
    v_cmp_ne_u32_e32  vcc, s46, v13
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32 v54, v50
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v32, v48, v15, v32
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lm4s_done_2
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v33, v48, v15, v33
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lm4s_done_2
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v34, v48, v15, v34
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lm4s_done_2
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v35, v48, v15, v35
.Lm4s_done_2:
    v_add_u32_e32 v50, s51, v50
    global_load_dwordx4 v[4:7], v[44:45], off offset:0 slc
    global_load_ubyte   v13,           v[46:47], off offset:0 slc
    v_add_co_u32_e32  v44, vcc, s50, v44
    v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc
    v_add_co_u32_e32  v46, vcc, 8,   v46
    v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc
    s_waitcnt vmcnt(4)
    v_lshlrev_b32_e32 v54, 8, v8
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v8
    v_and_or_b32      v16, v55, s41, v54
    v_pk_mul_f16      v16, v16, s42
    v_and_b32_e32     v54, s40, v8
    v_lshrrev_b32_e32 v55, 1, v8
    v_and_or_b32      v17, v55, s41, v54
    v_pk_mul_f16      v17, v17, s42
    v_lshlrev_b32_e32 v54, 8, v9
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v9
    v_and_or_b32      v18, v55, s41, v54
    v_pk_mul_f16      v18, v18, s42
    v_and_b32_e32     v54, s40, v9
    v_lshrrev_b32_e32 v55, 1, v9
    v_and_or_b32      v19, v55, s41, v54
    v_pk_mul_f16      v19, v19, s42
    v_lshlrev_b32_e32 v54, 8, v10
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v10
    v_and_or_b32      v20, v55, s41, v54
    v_pk_mul_f16      v20, v20, s42
    v_and_b32_e32     v54, s40, v10
    v_lshrrev_b32_e32 v55, 1, v10
    v_and_or_b32      v21, v55, s41, v54
    v_pk_mul_f16      v21, v21, s42
    v_lshlrev_b32_e32 v54, 8, v11
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v11
    v_and_or_b32      v22, v55, s41, v54
    v_pk_mul_f16      v22, v22, s42
    v_and_b32_e32     v54, s40, v11
    v_lshrrev_b32_e32 v55, 1, v11
    v_and_or_b32      v23, v55, s41, v54
    v_pk_mul_f16      v23, v23, s42
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_lshlrev_b32_e32 v15, 23, v14
    v_mov_b32_e32     v55, s44
    v_cmp_ne_u32_e32  vcc, 0, v14
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32     v55, s45
    v_cmp_ne_u32_e32  vcc, s46, v14
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32 v54, v50
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v32, v48, v15, v32
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lm4s_done_3
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v33, v48, v15, v33
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lm4s_done_3
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v34, v48, v15, v34
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lm4s_done_3
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v35, v48, v15, v35
.Lm4s_done_3:
    v_add_u32_e32 v50, s51, v50
    s_sub_u32 s32, s32, 3
    s_branch .Llds_ring_top
.Llds_ring_tail:
    s_cmp_eq_u32 s32, 0
    s_cbranch_scc1 .Llds_tail0
    s_cmp_eq_u32 s32, 1
    s_cbranch_scc1 .Llds_tail1
    global_load_dwordx4 v[8:11], v[44:45], off offset:0 slc
    global_load_ubyte   v14,           v[46:47], off offset:0 slc
    v_add_co_u32_e32  v44, vcc, s50, v44
    v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc
    v_add_co_u32_e32  v46, vcc, 8,   v46
    v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc
    s_waitcnt vmcnt(4)
    v_lshlrev_b32_e32 v54, 8, v0
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v0
    v_and_or_b32      v16, v55, s41, v54
    v_pk_mul_f16      v16, v16, s42
    v_and_b32_e32     v54, s40, v0
    v_lshrrev_b32_e32 v55, 1, v0
    v_and_or_b32      v17, v55, s41, v54
    v_pk_mul_f16      v17, v17, s42
    v_lshlrev_b32_e32 v54, 8, v1
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v1
    v_and_or_b32      v18, v55, s41, v54
    v_pk_mul_f16      v18, v18, s42
    v_and_b32_e32     v54, s40, v1
    v_lshrrev_b32_e32 v55, 1, v1
    v_and_or_b32      v19, v55, s41, v54
    v_pk_mul_f16      v19, v19, s42
    v_lshlrev_b32_e32 v54, 8, v2
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v2
    v_and_or_b32      v20, v55, s41, v54
    v_pk_mul_f16      v20, v20, s42
    v_and_b32_e32     v54, s40, v2
    v_lshrrev_b32_e32 v55, 1, v2
    v_and_or_b32      v21, v55, s41, v54
    v_pk_mul_f16      v21, v21, s42
    v_lshlrev_b32_e32 v54, 8, v3
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v3
    v_and_or_b32      v22, v55, s41, v54
    v_pk_mul_f16      v22, v22, s42
    v_and_b32_e32     v54, s40, v3
    v_lshrrev_b32_e32 v55, 1, v3
    v_and_or_b32      v23, v55, s41, v54
    v_pk_mul_f16      v23, v23, s42
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_lshlrev_b32_e32 v15, 23, v12
    v_mov_b32_e32     v55, s44
    v_cmp_ne_u32_e32  vcc, 0, v12
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32     v55, s45
    v_cmp_ne_u32_e32  vcc, s46, v12
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32 v54, v50
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v32, v48, v15, v32
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lm4s_done_4
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v33, v48, v15, v33
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lm4s_done_4
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v34, v48, v15, v34
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lm4s_done_4
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v35, v48, v15, v35
.Lm4s_done_4:
    v_add_u32_e32 v50, s51, v50
    global_load_dwordx4 v[0:3], v[44:45], off offset:0 slc
    global_load_ubyte   v12,           v[46:47], off offset:0 slc
    v_add_co_u32_e32  v44, vcc, s50, v44
    v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc
    v_add_co_u32_e32  v46, vcc, 8,   v46
    v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc
    s_waitcnt vmcnt(4)
    v_lshlrev_b32_e32 v54, 8, v4
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v4
    v_and_or_b32      v16, v55, s41, v54
    v_pk_mul_f16      v16, v16, s42
    v_and_b32_e32     v54, s40, v4
    v_lshrrev_b32_e32 v55, 1, v4
    v_and_or_b32      v17, v55, s41, v54
    v_pk_mul_f16      v17, v17, s42
    v_lshlrev_b32_e32 v54, 8, v5
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v5
    v_and_or_b32      v18, v55, s41, v54
    v_pk_mul_f16      v18, v18, s42
    v_and_b32_e32     v54, s40, v5
    v_lshrrev_b32_e32 v55, 1, v5
    v_and_or_b32      v19, v55, s41, v54
    v_pk_mul_f16      v19, v19, s42
    v_lshlrev_b32_e32 v54, 8, v6
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v6
    v_and_or_b32      v20, v55, s41, v54
    v_pk_mul_f16      v20, v20, s42
    v_and_b32_e32     v54, s40, v6
    v_lshrrev_b32_e32 v55, 1, v6
    v_and_or_b32      v21, v55, s41, v54
    v_pk_mul_f16      v21, v21, s42
    v_lshlrev_b32_e32 v54, 8, v7
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v7
    v_and_or_b32      v22, v55, s41, v54
    v_pk_mul_f16      v22, v22, s42
    v_and_b32_e32     v54, s40, v7
    v_lshrrev_b32_e32 v55, 1, v7
    v_and_or_b32      v23, v55, s41, v54
    v_pk_mul_f16      v23, v23, s42
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_lshlrev_b32_e32 v15, 23, v13
    v_mov_b32_e32     v55, s44
    v_cmp_ne_u32_e32  vcc, 0, v13
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32     v55, s45
    v_cmp_ne_u32_e32  vcc, s46, v13
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32 v54, v50
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v32, v48, v15, v32
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lm4s_done_5
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v33, v48, v15, v33
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lm4s_done_5
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v34, v48, v15, v34
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lm4s_done_5
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v35, v48, v15, v35
.Lm4s_done_5:
    v_add_u32_e32 v50, s51, v50
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v54, 8, v8
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v8
    v_and_or_b32      v16, v55, s41, v54
    v_pk_mul_f16      v16, v16, s42
    v_and_b32_e32     v54, s40, v8
    v_lshrrev_b32_e32 v55, 1, v8
    v_and_or_b32      v17, v55, s41, v54
    v_pk_mul_f16      v17, v17, s42
    v_lshlrev_b32_e32 v54, 8, v9
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v9
    v_and_or_b32      v18, v55, s41, v54
    v_pk_mul_f16      v18, v18, s42
    v_and_b32_e32     v54, s40, v9
    v_lshrrev_b32_e32 v55, 1, v9
    v_and_or_b32      v19, v55, s41, v54
    v_pk_mul_f16      v19, v19, s42
    v_lshlrev_b32_e32 v54, 8, v10
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v10
    v_and_or_b32      v20, v55, s41, v54
    v_pk_mul_f16      v20, v20, s42
    v_and_b32_e32     v54, s40, v10
    v_lshrrev_b32_e32 v55, 1, v10
    v_and_or_b32      v21, v55, s41, v54
    v_pk_mul_f16      v21, v21, s42
    v_lshlrev_b32_e32 v54, 8, v11
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v11
    v_and_or_b32      v22, v55, s41, v54
    v_pk_mul_f16      v22, v22, s42
    v_and_b32_e32     v54, s40, v11
    v_lshrrev_b32_e32 v55, 1, v11
    v_and_or_b32      v23, v55, s41, v54
    v_pk_mul_f16      v23, v23, s42
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_lshlrev_b32_e32 v15, 23, v14
    v_mov_b32_e32     v55, s44
    v_cmp_ne_u32_e32  vcc, 0, v14
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32     v55, s45
    v_cmp_ne_u32_e32  vcc, s46, v14
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32 v54, v50
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v32, v48, v15, v32
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lm4s_done_6
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v33, v48, v15, v33
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lm4s_done_6
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v34, v48, v15, v34
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lm4s_done_6
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v35, v48, v15, v35
.Lm4s_done_6:
    v_add_u32_e32 v50, s51, v50
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v54, 8, v0
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v0
    v_and_or_b32      v16, v55, s41, v54
    v_pk_mul_f16      v16, v16, s42
    v_and_b32_e32     v54, s40, v0
    v_lshrrev_b32_e32 v55, 1, v0
    v_and_or_b32      v17, v55, s41, v54
    v_pk_mul_f16      v17, v17, s42
    v_lshlrev_b32_e32 v54, 8, v1
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v1
    v_and_or_b32      v18, v55, s41, v54
    v_pk_mul_f16      v18, v18, s42
    v_and_b32_e32     v54, s40, v1
    v_lshrrev_b32_e32 v55, 1, v1
    v_and_or_b32      v19, v55, s41, v54
    v_pk_mul_f16      v19, v19, s42
    v_lshlrev_b32_e32 v54, 8, v2
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v2
    v_and_or_b32      v20, v55, s41, v54
    v_pk_mul_f16      v20, v20, s42
    v_and_b32_e32     v54, s40, v2
    v_lshrrev_b32_e32 v55, 1, v2
    v_and_or_b32      v21, v55, s41, v54
    v_pk_mul_f16      v21, v21, s42
    v_lshlrev_b32_e32 v54, 8, v3
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v3
    v_and_or_b32      v22, v55, s41, v54
    v_pk_mul_f16      v22, v22, s42
    v_and_b32_e32     v54, s40, v3
    v_lshrrev_b32_e32 v55, 1, v3
    v_and_or_b32      v23, v55, s41, v54
    v_pk_mul_f16      v23, v23, s42
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_lshlrev_b32_e32 v15, 23, v12
    v_mov_b32_e32     v55, s44
    v_cmp_ne_u32_e32  vcc, 0, v12
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32     v55, s45
    v_cmp_ne_u32_e32  vcc, s46, v12
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32 v54, v50
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v32, v48, v15, v32
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lm4s_done_7
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v33, v48, v15, v33
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lm4s_done_7
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v34, v48, v15, v34
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lm4s_done_7
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v35, v48, v15, v35
.Lm4s_done_7:
    v_add_u32_e32 v50, s51, v50
    s_branch .Llds_row_end
.Llds_tail1:
    global_load_dwordx4 v[8:11], v[44:45], off offset:0 slc
    global_load_ubyte   v14,           v[46:47], off offset:0 slc
    v_add_co_u32_e32  v44, vcc, s50, v44
    v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc
    v_add_co_u32_e32  v46, vcc, 8,   v46
    v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc
    s_waitcnt vmcnt(4)
    v_lshlrev_b32_e32 v54, 8, v0
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v0
    v_and_or_b32      v16, v55, s41, v54
    v_pk_mul_f16      v16, v16, s42
    v_and_b32_e32     v54, s40, v0
    v_lshrrev_b32_e32 v55, 1, v0
    v_and_or_b32      v17, v55, s41, v54
    v_pk_mul_f16      v17, v17, s42
    v_lshlrev_b32_e32 v54, 8, v1
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v1
    v_and_or_b32      v18, v55, s41, v54
    v_pk_mul_f16      v18, v18, s42
    v_and_b32_e32     v54, s40, v1
    v_lshrrev_b32_e32 v55, 1, v1
    v_and_or_b32      v19, v55, s41, v54
    v_pk_mul_f16      v19, v19, s42
    v_lshlrev_b32_e32 v54, 8, v2
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v2
    v_and_or_b32      v20, v55, s41, v54
    v_pk_mul_f16      v20, v20, s42
    v_and_b32_e32     v54, s40, v2
    v_lshrrev_b32_e32 v55, 1, v2
    v_and_or_b32      v21, v55, s41, v54
    v_pk_mul_f16      v21, v21, s42
    v_lshlrev_b32_e32 v54, 8, v3
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v3
    v_and_or_b32      v22, v55, s41, v54
    v_pk_mul_f16      v22, v22, s42
    v_and_b32_e32     v54, s40, v3
    v_lshrrev_b32_e32 v55, 1, v3
    v_and_or_b32      v23, v55, s41, v54
    v_pk_mul_f16      v23, v23, s42
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_lshlrev_b32_e32 v15, 23, v12
    v_mov_b32_e32     v55, s44
    v_cmp_ne_u32_e32  vcc, 0, v12
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32     v55, s45
    v_cmp_ne_u32_e32  vcc, s46, v12
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32 v54, v50
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v32, v48, v15, v32
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lm4s_done_8
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v33, v48, v15, v33
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lm4s_done_8
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v34, v48, v15, v34
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lm4s_done_8
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v35, v48, v15, v35
.Lm4s_done_8:
    v_add_u32_e32 v50, s51, v50
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v54, 8, v4
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v4
    v_and_or_b32      v16, v55, s41, v54
    v_pk_mul_f16      v16, v16, s42
    v_and_b32_e32     v54, s40, v4
    v_lshrrev_b32_e32 v55, 1, v4
    v_and_or_b32      v17, v55, s41, v54
    v_pk_mul_f16      v17, v17, s42
    v_lshlrev_b32_e32 v54, 8, v5
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v5
    v_and_or_b32      v18, v55, s41, v54
    v_pk_mul_f16      v18, v18, s42
    v_and_b32_e32     v54, s40, v5
    v_lshrrev_b32_e32 v55, 1, v5
    v_and_or_b32      v19, v55, s41, v54
    v_pk_mul_f16      v19, v19, s42
    v_lshlrev_b32_e32 v54, 8, v6
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v6
    v_and_or_b32      v20, v55, s41, v54
    v_pk_mul_f16      v20, v20, s42
    v_and_b32_e32     v54, s40, v6
    v_lshrrev_b32_e32 v55, 1, v6
    v_and_or_b32      v21, v55, s41, v54
    v_pk_mul_f16      v21, v21, s42
    v_lshlrev_b32_e32 v54, 8, v7
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v7
    v_and_or_b32      v22, v55, s41, v54
    v_pk_mul_f16      v22, v22, s42
    v_and_b32_e32     v54, s40, v7
    v_lshrrev_b32_e32 v55, 1, v7
    v_and_or_b32      v23, v55, s41, v54
    v_pk_mul_f16      v23, v23, s42
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_lshlrev_b32_e32 v15, 23, v13
    v_mov_b32_e32     v55, s44
    v_cmp_ne_u32_e32  vcc, 0, v13
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32     v55, s45
    v_cmp_ne_u32_e32  vcc, s46, v13
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32 v54, v50
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v32, v48, v15, v32
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lm4s_done_9
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v33, v48, v15, v33
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lm4s_done_9
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v34, v48, v15, v34
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lm4s_done_9
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v35, v48, v15, v35
.Lm4s_done_9:
    v_add_u32_e32 v50, s51, v50
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v54, 8, v8
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v8
    v_and_or_b32      v16, v55, s41, v54
    v_pk_mul_f16      v16, v16, s42
    v_and_b32_e32     v54, s40, v8
    v_lshrrev_b32_e32 v55, 1, v8
    v_and_or_b32      v17, v55, s41, v54
    v_pk_mul_f16      v17, v17, s42
    v_lshlrev_b32_e32 v54, 8, v9
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v9
    v_and_or_b32      v18, v55, s41, v54
    v_pk_mul_f16      v18, v18, s42
    v_and_b32_e32     v54, s40, v9
    v_lshrrev_b32_e32 v55, 1, v9
    v_and_or_b32      v19, v55, s41, v54
    v_pk_mul_f16      v19, v19, s42
    v_lshlrev_b32_e32 v54, 8, v10
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v10
    v_and_or_b32      v20, v55, s41, v54
    v_pk_mul_f16      v20, v20, s42
    v_and_b32_e32     v54, s40, v10
    v_lshrrev_b32_e32 v55, 1, v10
    v_and_or_b32      v21, v55, s41, v54
    v_pk_mul_f16      v21, v21, s42
    v_lshlrev_b32_e32 v54, 8, v11
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v11
    v_and_or_b32      v22, v55, s41, v54
    v_pk_mul_f16      v22, v22, s42
    v_and_b32_e32     v54, s40, v11
    v_lshrrev_b32_e32 v55, 1, v11
    v_and_or_b32      v23, v55, s41, v54
    v_pk_mul_f16      v23, v23, s42
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_lshlrev_b32_e32 v15, 23, v14
    v_mov_b32_e32     v55, s44
    v_cmp_ne_u32_e32  vcc, 0, v14
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32     v55, s45
    v_cmp_ne_u32_e32  vcc, s46, v14
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32 v54, v50
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v32, v48, v15, v32
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lm4s_done_10
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v33, v48, v15, v33
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lm4s_done_10
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v34, v48, v15, v34
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lm4s_done_10
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v35, v48, v15, v35
.Lm4s_done_10:
    v_add_u32_e32 v50, s51, v50
    s_branch .Llds_row_end
.Llds_tail0:
    s_waitcnt vmcnt(2)
    v_lshlrev_b32_e32 v54, 8, v0
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v0
    v_and_or_b32      v16, v55, s41, v54
    v_pk_mul_f16      v16, v16, s42
    v_and_b32_e32     v54, s40, v0
    v_lshrrev_b32_e32 v55, 1, v0
    v_and_or_b32      v17, v55, s41, v54
    v_pk_mul_f16      v17, v17, s42
    v_lshlrev_b32_e32 v54, 8, v1
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v1
    v_and_or_b32      v18, v55, s41, v54
    v_pk_mul_f16      v18, v18, s42
    v_and_b32_e32     v54, s40, v1
    v_lshrrev_b32_e32 v55, 1, v1
    v_and_or_b32      v19, v55, s41, v54
    v_pk_mul_f16      v19, v19, s42
    v_lshlrev_b32_e32 v54, 8, v2
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v2
    v_and_or_b32      v20, v55, s41, v54
    v_pk_mul_f16      v20, v20, s42
    v_and_b32_e32     v54, s40, v2
    v_lshrrev_b32_e32 v55, 1, v2
    v_and_or_b32      v21, v55, s41, v54
    v_pk_mul_f16      v21, v21, s42
    v_lshlrev_b32_e32 v54, 8, v3
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v3
    v_and_or_b32      v22, v55, s41, v54
    v_pk_mul_f16      v22, v22, s42
    v_and_b32_e32     v54, s40, v3
    v_lshrrev_b32_e32 v55, 1, v3
    v_and_or_b32      v23, v55, s41, v54
    v_pk_mul_f16      v23, v23, s42
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_lshlrev_b32_e32 v15, 23, v12
    v_mov_b32_e32     v55, s44
    v_cmp_ne_u32_e32  vcc, 0, v12
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32     v55, s45
    v_cmp_ne_u32_e32  vcc, s46, v12
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32 v54, v50
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v32, v48, v15, v32
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lm4s_done_11
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v33, v48, v15, v33
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lm4s_done_11
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v34, v48, v15, v34
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lm4s_done_11
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v35, v48, v15, v35
.Lm4s_done_11:
    v_add_u32_e32 v50, s51, v50
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v54, 8, v4
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v4
    v_and_or_b32      v16, v55, s41, v54
    v_pk_mul_f16      v16, v16, s42
    v_and_b32_e32     v54, s40, v4
    v_lshrrev_b32_e32 v55, 1, v4
    v_and_or_b32      v17, v55, s41, v54
    v_pk_mul_f16      v17, v17, s42
    v_lshlrev_b32_e32 v54, 8, v5
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v5
    v_and_or_b32      v18, v55, s41, v54
    v_pk_mul_f16      v18, v18, s42
    v_and_b32_e32     v54, s40, v5
    v_lshrrev_b32_e32 v55, 1, v5
    v_and_or_b32      v19, v55, s41, v54
    v_pk_mul_f16      v19, v19, s42
    v_lshlrev_b32_e32 v54, 8, v6
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v6
    v_and_or_b32      v20, v55, s41, v54
    v_pk_mul_f16      v20, v20, s42
    v_and_b32_e32     v54, s40, v6
    v_lshrrev_b32_e32 v55, 1, v6
    v_and_or_b32      v21, v55, s41, v54
    v_pk_mul_f16      v21, v21, s42
    v_lshlrev_b32_e32 v54, 8, v7
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v7
    v_and_or_b32      v22, v55, s41, v54
    v_pk_mul_f16      v22, v22, s42
    v_and_b32_e32     v54, s40, v7
    v_lshrrev_b32_e32 v55, 1, v7
    v_and_or_b32      v23, v55, s41, v54
    v_pk_mul_f16      v23, v23, s42
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_lshlrev_b32_e32 v15, 23, v13
    v_mov_b32_e32     v55, s44
    v_cmp_ne_u32_e32  vcc, 0, v13
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32     v55, s45
    v_cmp_ne_u32_e32  vcc, s46, v13
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32 v54, v50
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v32, v48, v15, v32
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lm4s_done_12
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v33, v48, v15, v33
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lm4s_done_12
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v34, v48, v15, v34
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lm4s_done_12
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    v_add_u32_e32 v54, s29, v54
    ds_read_b128 v[24:27], v54 offset:0
    ds_read_b128 v[28:31], v54 offset:256
    s_waitcnt lgkmcnt(0)
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v35, v48, v15, v35
.Lm4s_done_12:
    v_add_u32_e32 v50, s51, v50
.Llds_row_end:
    s_nop 1
    v_mov_b32_dpp v24, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v33 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v26, v34 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v35 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v24
    v_add_f32_e32 v33, v33, v25
    v_add_f32_e32 v34, v34, v26
    v_add_f32_e32 v35, v35, v27
    s_nop 1
    v_mov_b32_dpp v24, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v33 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v26, v34 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v35 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v24
    v_add_f32_e32 v33, v33, v25
    v_add_f32_e32 v34, v34, v26
    v_add_f32_e32 v35, v35, v27
    s_nop 1
    v_mov_b32_dpp v24, v32 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v33 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v26, v34 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v35 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v24
    v_add_f32_e32 v33, v33, v25
    v_add_f32_e32 v34, v34, v26
    v_add_f32_e32 v35, v35, v27
    s_nop 1
    v_mov_b32_dpp v24, v32 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v33 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v26, v34 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v35 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v24
    v_add_f32_e32 v33, v33, v25
    v_add_f32_e32 v34, v34, v26
    v_add_f32_e32 v35, v35, v27
    v_add_u32_e32 v54, s21, v51
    v_and_b32_e32     v24, s47, v32
    v_cmp_ne_u32_e32  vcc, 0, v24
    v_cndmask_b32_e32 v25, 0, v32, vcc
    v_not_b32_e32     v26, v25
    v_xor_b32_e32     v49, s49, v25
    v_cmp_gt_i32_e32  vcc, 0, v25
    v_cndmask_b32_e32 v49, v49, v26, vcc
    v_not_b32_e32     v48, v54
    v_cmp_ge_u32_e32  vcc, s48, v24
    v_cndmask_b32_e32 v49, 0, v49, vcc
    v_cndmask_b32_e32 v48, 0, v48, vcc
    v_cmp_gt_u64_e32  vcc, v[48:49], v[36:37]
    v_cndmask_b32_e32 v36,     v36,     v48,     vcc
    v_cndmask_b32_e32 v37, v37, v49, vcc
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Llds_pack_done
    v_and_b32_e32     v24, s47, v33
    v_cmp_ne_u32_e32  vcc, 0, v24
    v_cndmask_b32_e32 v25, 0, v33, vcc
    v_not_b32_e32     v26, v25
    v_xor_b32_e32     v49, s49, v25
    v_cmp_gt_i32_e32  vcc, 0, v25
    v_cndmask_b32_e32 v49, v49, v26, vcc
    v_not_b32_e32     v48, v54
    v_cmp_ge_u32_e32  vcc, s48, v24
    v_cndmask_b32_e32 v49, 0, v49, vcc
    v_cndmask_b32_e32 v48, 0, v48, vcc
    v_cmp_gt_u64_e32  vcc, v[48:49], v[38:39]
    v_cndmask_b32_e32 v38,     v38,     v48,     vcc
    v_cndmask_b32_e32 v39, v39, v49, vcc
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Llds_pack_done
    v_and_b32_e32     v24, s47, v34
    v_cmp_ne_u32_e32  vcc, 0, v24
    v_cndmask_b32_e32 v25, 0, v34, vcc
    v_not_b32_e32     v26, v25
    v_xor_b32_e32     v49, s49, v25
    v_cmp_gt_i32_e32  vcc, 0, v25
    v_cndmask_b32_e32 v49, v49, v26, vcc
    v_not_b32_e32     v48, v54
    v_cmp_ge_u32_e32  vcc, s48, v24
    v_cndmask_b32_e32 v49, 0, v49, vcc
    v_cndmask_b32_e32 v48, 0, v48, vcc
    v_cmp_gt_u64_e32  vcc, v[48:49], v[40:41]
    v_cndmask_b32_e32 v40,     v40,     v48,     vcc
    v_cndmask_b32_e32 v41, v41, v49, vcc
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Llds_pack_done
    v_and_b32_e32     v24, s47, v35
    v_cmp_ne_u32_e32  vcc, 0, v24
    v_cndmask_b32_e32 v25, 0, v35, vcc
    v_not_b32_e32     v26, v25
    v_xor_b32_e32     v49, s49, v25
    v_cmp_gt_i32_e32  vcc, 0, v25
    v_cndmask_b32_e32 v49, v49, v26, vcc
    v_not_b32_e32     v48, v54
    v_cmp_ge_u32_e32  vcc, s48, v24
    v_cndmask_b32_e32 v49, 0, v49, vcc
    v_cndmask_b32_e32 v48, 0, v48, vcc
    v_cmp_gt_u64_e32  vcc, v[48:49], v[42:43]
    v_cndmask_b32_e32 v42,     v42,     v48,     vcc
    v_cndmask_b32_e32 v43, v43, v49, vcc
.Llds_pack_done:
    s_mov_b64 exec, s[60:61]
    v_add_u32_e32 v51, s27, v51
    s_branch .Llds_row_loop
.Llds_rows_done:
    s_mov_b64 exec, s[60:61]
    s_branch .Lcta_reduce
.Lnl_path:
    s_add_u32  s64, s6, s29
    s_addc_u32 s65, s7, 0
    s_add_u32  s66, s64, s29
    s_addc_u32 s67, s65, 0
    s_add_u32  s68, s66, s29
    s_addc_u32 s69, s67, 0
.Lnl_row_loop:
    v_cmp_gt_u32_e64 s[58:59], s20, v51
    s_and_saveexec_b64 s[60:61], s[58:59]
    s_cbranch_execz .Lnl_rows_done
    v_mov_b32_e32     v54, s15
    v_mad_u64_u32     v[44:45], s[54:55], v51, v54, s[8:9]
    v_lshlrev_b32_e32 v55, 4, v53
    v_add_co_u32_e32  v44, vcc, v55, v44
    v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc
    v_mov_b32_e32     v54, s26
    v_mad_u64_u32     v[46:47], s[54:55], v51, v54, s[10:11]
    v_lshrrev_b32_e32 v55, 1, v53
    v_add_co_u32_e32  v46, vcc, v55, v46
    v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc
    v_lshlrev_b32_e32 v50, 5, v53
    v_mov_b32_e32 v32, 0
    v_mov_b32_e32 v33, 0
    v_mov_b32_e32 v34, 0
    v_mov_b32_e32 v35, 0
    s_mov_b32 s34, 0
    s_mov_b32 s35, 0
    s_mov_b32 s32, s25
.Lnl_k_loop:
    global_load_dwordx4 v[0:3], v[44:45], off offset:0 slc
    global_load_ubyte   v12,    v[46:47], off offset:0 slc
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v54, 8, v0
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v0
    v_and_or_b32      v16, v55, s41, v54
    v_pk_mul_f16      v16, v16, s42
    v_and_b32_e32     v54, s40, v0
    v_lshrrev_b32_e32 v55, 1, v0
    v_and_or_b32      v17, v55, s41, v54
    v_pk_mul_f16      v17, v17, s42
    v_lshlrev_b32_e32 v54, 8, v1
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v1
    v_and_or_b32      v18, v55, s41, v54
    v_pk_mul_f16      v18, v18, s42
    v_and_b32_e32     v54, s40, v1
    v_lshrrev_b32_e32 v55, 1, v1
    v_and_or_b32      v19, v55, s41, v54
    v_pk_mul_f16      v19, v19, s42
    v_lshlrev_b32_e32 v54, 8, v2
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v2
    v_and_or_b32      v20, v55, s41, v54
    v_pk_mul_f16      v20, v20, s42
    v_and_b32_e32     v54, s40, v2
    v_lshrrev_b32_e32 v55, 1, v2
    v_and_or_b32      v21, v55, s41, v54
    v_pk_mul_f16      v21, v21, s42
    v_lshlrev_b32_e32 v54, 8, v3
    v_and_b32_e32     v54, s40, v54
    v_lshlrev_b32_e32 v55, 7, v3
    v_and_or_b32      v22, v55, s41, v54
    v_pk_mul_f16      v22, v22, s42
    v_and_b32_e32     v54, s40, v3
    v_lshrrev_b32_e32 v55, 1, v3
    v_and_or_b32      v23, v55, s41, v54
    v_pk_mul_f16      v23, v23, s42
    v_lshlrev_b32_e32 v15, 23, v12
    v_mov_b32_e32     v55, s44
    v_cmp_ne_u32_e32  vcc, 0, v12
    v_cndmask_b32_e32 v15, v55, v15, vcc
    v_mov_b32_e32     v55, s45
    v_cmp_ne_u32_e32  vcc, s46, v12
    v_cndmask_b32_e32 v15, v55, v15, vcc
    s_add_u32  s70, s6, s34
    s_addc_u32 s71, s7, s35
    global_load_dwordx4 v[24:27], v50, s[70:71] offset:0
    global_load_dwordx4 v[28:31], v50, s[70:71] offset:16
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v8, 16, v24
    v_and_b32_e32     v9, s43, v24
    v_lshlrev_b32_e32 v10, 16, v25
    v_and_b32_e32     v11, s43, v25
    v_cvt_pkrtz_f16_f32 v24, v8, v10
    v_cvt_pkrtz_f16_f32 v25, v9, v11
    v_lshlrev_b32_e32 v8, 16, v26
    v_and_b32_e32     v9, s43, v26
    v_lshlrev_b32_e32 v10, 16, v27
    v_and_b32_e32     v11, s43, v27
    v_cvt_pkrtz_f16_f32 v26, v8, v10
    v_cvt_pkrtz_f16_f32 v27, v9, v11
    v_lshlrev_b32_e32 v8, 16, v28
    v_and_b32_e32     v9, s43, v28
    v_lshlrev_b32_e32 v10, 16, v29
    v_and_b32_e32     v11, s43, v29
    v_cvt_pkrtz_f16_f32 v28, v8, v10
    v_cvt_pkrtz_f16_f32 v29, v9, v11
    v_lshlrev_b32_e32 v8, 16, v30
    v_and_b32_e32     v9, s43, v30
    v_lshlrev_b32_e32 v10, 16, v31
    v_and_b32_e32     v11, s43, v31
    v_cvt_pkrtz_f16_f32 v30, v8, v10
    v_cvt_pkrtz_f16_f32 v31, v9, v11
    s_nop 1
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v32, v48, v15, v32
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lnl_t_done
    s_add_u32  s70, s64, s34
    s_addc_u32 s71, s65, s35
    global_load_dwordx4 v[24:27], v50, s[70:71] offset:0
    global_load_dwordx4 v[28:31], v50, s[70:71] offset:16
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v8, 16, v24
    v_and_b32_e32     v9, s43, v24
    v_lshlrev_b32_e32 v10, 16, v25
    v_and_b32_e32     v11, s43, v25
    v_cvt_pkrtz_f16_f32 v24, v8, v10
    v_cvt_pkrtz_f16_f32 v25, v9, v11
    v_lshlrev_b32_e32 v8, 16, v26
    v_and_b32_e32     v9, s43, v26
    v_lshlrev_b32_e32 v10, 16, v27
    v_and_b32_e32     v11, s43, v27
    v_cvt_pkrtz_f16_f32 v26, v8, v10
    v_cvt_pkrtz_f16_f32 v27, v9, v11
    v_lshlrev_b32_e32 v8, 16, v28
    v_and_b32_e32     v9, s43, v28
    v_lshlrev_b32_e32 v10, 16, v29
    v_and_b32_e32     v11, s43, v29
    v_cvt_pkrtz_f16_f32 v28, v8, v10
    v_cvt_pkrtz_f16_f32 v29, v9, v11
    v_lshlrev_b32_e32 v8, 16, v30
    v_and_b32_e32     v9, s43, v30
    v_lshlrev_b32_e32 v10, 16, v31
    v_and_b32_e32     v11, s43, v31
    v_cvt_pkrtz_f16_f32 v30, v8, v10
    v_cvt_pkrtz_f16_f32 v31, v9, v11
    s_nop 1
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v33, v48, v15, v33
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lnl_t_done
    s_add_u32  s70, s66, s34
    s_addc_u32 s71, s67, s35
    global_load_dwordx4 v[24:27], v50, s[70:71] offset:0
    global_load_dwordx4 v[28:31], v50, s[70:71] offset:16
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v8, 16, v24
    v_and_b32_e32     v9, s43, v24
    v_lshlrev_b32_e32 v10, 16, v25
    v_and_b32_e32     v11, s43, v25
    v_cvt_pkrtz_f16_f32 v24, v8, v10
    v_cvt_pkrtz_f16_f32 v25, v9, v11
    v_lshlrev_b32_e32 v8, 16, v26
    v_and_b32_e32     v9, s43, v26
    v_lshlrev_b32_e32 v10, 16, v27
    v_and_b32_e32     v11, s43, v27
    v_cvt_pkrtz_f16_f32 v26, v8, v10
    v_cvt_pkrtz_f16_f32 v27, v9, v11
    v_lshlrev_b32_e32 v8, 16, v28
    v_and_b32_e32     v9, s43, v28
    v_lshlrev_b32_e32 v10, 16, v29
    v_and_b32_e32     v11, s43, v29
    v_cvt_pkrtz_f16_f32 v28, v8, v10
    v_cvt_pkrtz_f16_f32 v29, v9, v11
    v_lshlrev_b32_e32 v8, 16, v30
    v_and_b32_e32     v9, s43, v30
    v_lshlrev_b32_e32 v10, 16, v31
    v_and_b32_e32     v11, s43, v31
    v_cvt_pkrtz_f16_f32 v30, v8, v10
    v_cvt_pkrtz_f16_f32 v31, v9, v11
    s_nop 1
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v34, v48, v15, v34
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lnl_t_done
    s_add_u32  s70, s68, s34
    s_addc_u32 s71, s69, s35
    global_load_dwordx4 v[24:27], v50, s[70:71] offset:0
    global_load_dwordx4 v[28:31], v50, s[70:71] offset:16
    v_mov_b32_e32 v48, 0
    v_mov_b32_e32 v49, 0
    s_waitcnt vmcnt(0)
    v_lshlrev_b32_e32 v8, 16, v24
    v_and_b32_e32     v9, s43, v24
    v_lshlrev_b32_e32 v10, 16, v25
    v_and_b32_e32     v11, s43, v25
    v_cvt_pkrtz_f16_f32 v24, v8, v10
    v_cvt_pkrtz_f16_f32 v25, v9, v11
    v_lshlrev_b32_e32 v8, 16, v26
    v_and_b32_e32     v9, s43, v26
    v_lshlrev_b32_e32 v10, 16, v27
    v_and_b32_e32     v11, s43, v27
    v_cvt_pkrtz_f16_f32 v26, v8, v10
    v_cvt_pkrtz_f16_f32 v27, v9, v11
    v_lshlrev_b32_e32 v8, 16, v28
    v_and_b32_e32     v9, s43, v28
    v_lshlrev_b32_e32 v10, 16, v29
    v_and_b32_e32     v11, s43, v29
    v_cvt_pkrtz_f16_f32 v28, v8, v10
    v_cvt_pkrtz_f16_f32 v29, v9, v11
    v_lshlrev_b32_e32 v8, 16, v30
    v_and_b32_e32     v9, s43, v30
    v_lshlrev_b32_e32 v10, 16, v31
    v_and_b32_e32     v11, s43, v31
    v_cvt_pkrtz_f16_f32 v30, v8, v10
    v_cvt_pkrtz_f16_f32 v31, v9, v11
    s_nop 1
    v_dot2_f32_f16 v48, v24, v16, v48
    v_dot2_f32_f16 v49, v25, v17, v49
    v_dot2_f32_f16 v48, v26, v18, v48
    v_dot2_f32_f16 v49, v27, v19, v49
    v_dot2_f32_f16 v48, v28, v20, v48
    v_dot2_f32_f16 v49, v29, v21, v49
    v_dot2_f32_f16 v48, v30, v22, v48
    v_dot2_f32_f16 v49, v31, v23, v49
    s_nop 3
    v_add_f32_e32 v48, v48, v49
    v_fma_f32 v35, v48, v15, v35
.Lnl_t_done:
    v_add_co_u32_e32  v44, vcc, s50, v44
    v_addc_co_u32_e32 v45, vcc, 0,   v45, vcc
    v_add_co_u32_e32  v46, vcc, 8,   v46
    v_addc_co_u32_e32 v47, vcc, 0,   v47, vcc
    s_add_u32  s34, s34, 512
    s_addc_u32 s35, s35, 0
    s_sub_u32  s32, s32, 1
    s_cmp_gt_u32 s32, 0
    s_cbranch_scc1 .Lnl_k_loop
    s_nop 1
    v_mov_b32_dpp v24, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v33 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v26, v34 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v35 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v24
    v_add_f32_e32 v33, v33, v25
    v_add_f32_e32 v34, v34, v26
    v_add_f32_e32 v35, v35, v27
    s_nop 1
    v_mov_b32_dpp v24, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v33 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v26, v34 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v35 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v24
    v_add_f32_e32 v33, v33, v25
    v_add_f32_e32 v34, v34, v26
    v_add_f32_e32 v35, v35, v27
    s_nop 1
    v_mov_b32_dpp v24, v32 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v33 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v26, v34 row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v35 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v24
    v_add_f32_e32 v33, v33, v25
    v_add_f32_e32 v34, v34, v26
    v_add_f32_e32 v35, v35, v27
    s_nop 1
    v_mov_b32_dpp v24, v32 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v33 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v26, v34 row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v27, v35 row_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_e32 v32, v32, v24
    v_add_f32_e32 v33, v33, v25
    v_add_f32_e32 v34, v34, v26
    v_add_f32_e32 v35, v35, v27
    v_add_u32_e32 v54, s21, v51
    v_and_b32_e32     v24, s47, v32
    v_cmp_ne_u32_e32  vcc, 0, v24
    v_cndmask_b32_e32 v25, 0, v32, vcc
    v_not_b32_e32     v26, v25
    v_xor_b32_e32     v49, s49, v25
    v_cmp_gt_i32_e32  vcc, 0, v25
    v_cndmask_b32_e32 v49, v49, v26, vcc
    v_not_b32_e32     v48, v54
    v_cmp_ge_u32_e32  vcc, s48, v24
    v_cndmask_b32_e32 v49, 0, v49, vcc
    v_cndmask_b32_e32 v48, 0, v48, vcc
    v_cmp_gt_u64_e32  vcc, v[48:49], v[36:37]
    v_cndmask_b32_e32 v36,     v36,     v48,     vcc
    v_cndmask_b32_e32 v37, v37, v49, vcc
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lnl_pack_done
    v_and_b32_e32     v24, s47, v33
    v_cmp_ne_u32_e32  vcc, 0, v24
    v_cndmask_b32_e32 v25, 0, v33, vcc
    v_not_b32_e32     v26, v25
    v_xor_b32_e32     v49, s49, v25
    v_cmp_gt_i32_e32  vcc, 0, v25
    v_cndmask_b32_e32 v49, v49, v26, vcc
    v_not_b32_e32     v48, v54
    v_cmp_ge_u32_e32  vcc, s48, v24
    v_cndmask_b32_e32 v49, 0, v49, vcc
    v_cndmask_b32_e32 v48, 0, v48, vcc
    v_cmp_gt_u64_e32  vcc, v[48:49], v[38:39]
    v_cndmask_b32_e32 v38,     v38,     v48,     vcc
    v_cndmask_b32_e32 v39, v39, v49, vcc
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lnl_pack_done
    v_and_b32_e32     v24, s47, v34
    v_cmp_ne_u32_e32  vcc, 0, v24
    v_cndmask_b32_e32 v25, 0, v34, vcc
    v_not_b32_e32     v26, v25
    v_xor_b32_e32     v49, s49, v25
    v_cmp_gt_i32_e32  vcc, 0, v25
    v_cndmask_b32_e32 v49, v49, v26, vcc
    v_not_b32_e32     v48, v54
    v_cmp_ge_u32_e32  vcc, s48, v24
    v_cndmask_b32_e32 v49, 0, v49, vcc
    v_cndmask_b32_e32 v48, 0, v48, vcc
    v_cmp_gt_u64_e32  vcc, v[48:49], v[40:41]
    v_cndmask_b32_e32 v40,     v40,     v48,     vcc
    v_cndmask_b32_e32 v41, v41, v49, vcc
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lnl_pack_done
    v_and_b32_e32     v24, s47, v35
    v_cmp_ne_u32_e32  vcc, 0, v24
    v_cndmask_b32_e32 v25, 0, v35, vcc
    v_not_b32_e32     v26, v25
    v_xor_b32_e32     v49, s49, v25
    v_cmp_gt_i32_e32  vcc, 0, v25
    v_cndmask_b32_e32 v49, v49, v26, vcc
    v_not_b32_e32     v48, v54
    v_cmp_ge_u32_e32  vcc, s48, v24
    v_cndmask_b32_e32 v49, 0, v49, vcc
    v_cndmask_b32_e32 v48, 0, v48, vcc
    v_cmp_gt_u64_e32  vcc, v[48:49], v[42:43]
    v_cndmask_b32_e32 v42,     v42,     v48,     vcc
    v_cndmask_b32_e32 v43, v43, v49, vcc
.Lnl_pack_done:
    s_mov_b64 exec, s[60:61]
    v_add_u32_e32 v51, s27, v51
    s_branch .Lnl_row_loop
.Lnl_rows_done:
    s_mov_b64 exec, s[60:61]
.Lcta_reduce:
    s_barrier
    v_cmp_eq_u32_e32 vcc, 0, v53
    s_and_saveexec_b64 s[60:61], vcc
    v_lshrrev_b32_e32 v55, 4, v52
    v_lshlrev_b32_e32 v55, 3, v55
    ds_write_b64 v55, v[36:37] offset:0
    ds_write_b64 v55, v[38:39] offset:512
    ds_write_b64 v55, v[40:41] offset:1024
    ds_write_b64 v55, v[42:43] offset:1536
    s_mov_b64 exec, s[60:61]
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_cmp_eq_u32 s24, 0
    s_cbranch_scc0 .Lexit
    v_lshlrev_b32_e32 v55, 3, v52
    ds_read_b64 v[48:49], v55 offset:0
    s_waitcnt lgkmcnt(0)
    s_nop 1
    v_mov_b32_dpp v24,     v48     quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 1
    v_mov_b32_dpp v24,     v48     quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 1
    v_mov_b32_dpp v24,     v48     row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 1
    v_mov_b32_dpp v24,     v48     row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v49, 0
    v_readlane_b32 s66, v48, 16
    v_readlane_b32 s67, v49, 16
    v_readlane_b32 s68, v48, 32
    v_readlane_b32 s69, v49, 32
    v_readlane_b32 s70, v48, 48
    v_readlane_b32 s71, v49, 48
    v_cmp_eq_u32_e32 vcc, 0, v52
    s_and_saveexec_b64 s[60:61], vcc
    v_mov_b32_e32 v48, s64
    v_mov_b32_e32 v49, s65
    v_mov_b32_e32 v24, s66
    v_mov_b32_e32 v25, s67
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    v_mov_b32_e32 v24, s68
    v_mov_b32_e32 v25, s69
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    v_mov_b32_e32 v24, s70
    v_mov_b32_e32 v25, s71
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    v_mov_b32_e32 v54, 0
    global_load_dwordx2 v[24:25], v54, s[12:13] glc
    s_waitcnt vmcnt(0)
    v_cmp_gt_u64_e32 vcc, v[48:49], v[24:25]
    s_and_saveexec_b64 s[56:57], vcc
    s_cbranch_execz .Lskip_at_fp8m4_0
    global_atomic_umax_x2 v54, v[48:49], s[12:13]
.Lskip_at_fp8m4_0:
    s_mov_b64 exec, s[56:57]
    s_mov_b64 exec, s[60:61]
    s_cmp_lt_u32 s14, 2
    s_cbranch_scc1 .Lexit
    ds_read_b64 v[48:49], v55 offset:512
    s_waitcnt lgkmcnt(0)
    s_nop 1
    v_mov_b32_dpp v24,     v48     quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 1
    v_mov_b32_dpp v24,     v48     quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 1
    v_mov_b32_dpp v24,     v48     row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 1
    v_mov_b32_dpp v24,     v48     row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v49, 0
    v_readlane_b32 s66, v48, 16
    v_readlane_b32 s67, v49, 16
    v_readlane_b32 s68, v48, 32
    v_readlane_b32 s69, v49, 32
    v_readlane_b32 s70, v48, 48
    v_readlane_b32 s71, v49, 48
    v_cmp_eq_u32_e32 vcc, 0, v52
    s_and_saveexec_b64 s[60:61], vcc
    v_mov_b32_e32 v48, s64
    v_mov_b32_e32 v49, s65
    v_mov_b32_e32 v24, s66
    v_mov_b32_e32 v25, s67
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    v_mov_b32_e32 v24, s68
    v_mov_b32_e32 v25, s69
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    v_mov_b32_e32 v24, s70
    v_mov_b32_e32 v25, s71
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    v_mov_b32_e32 v54, 8
    global_load_dwordx2 v[24:25], v54, s[12:13] glc
    s_waitcnt vmcnt(0)
    v_cmp_gt_u64_e32 vcc, v[48:49], v[24:25]
    s_and_saveexec_b64 s[56:57], vcc
    s_cbranch_execz .Lskip_at_fp8m4_1
    global_atomic_umax_x2 v54, v[48:49], s[12:13]
.Lskip_at_fp8m4_1:
    s_mov_b64 exec, s[56:57]
    s_mov_b64 exec, s[60:61]
    s_cmp_lt_u32 s14, 3
    s_cbranch_scc1 .Lexit
    ds_read_b64 v[48:49], v55 offset:1024
    s_waitcnt lgkmcnt(0)
    s_nop 1
    v_mov_b32_dpp v24,     v48     quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 1
    v_mov_b32_dpp v24,     v48     quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 1
    v_mov_b32_dpp v24,     v48     row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 1
    v_mov_b32_dpp v24,     v48     row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v49, 0
    v_readlane_b32 s66, v48, 16
    v_readlane_b32 s67, v49, 16
    v_readlane_b32 s68, v48, 32
    v_readlane_b32 s69, v49, 32
    v_readlane_b32 s70, v48, 48
    v_readlane_b32 s71, v49, 48
    v_cmp_eq_u32_e32 vcc, 0, v52
    s_and_saveexec_b64 s[60:61], vcc
    v_mov_b32_e32 v48, s64
    v_mov_b32_e32 v49, s65
    v_mov_b32_e32 v24, s66
    v_mov_b32_e32 v25, s67
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    v_mov_b32_e32 v24, s68
    v_mov_b32_e32 v25, s69
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    v_mov_b32_e32 v24, s70
    v_mov_b32_e32 v25, s71
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    v_mov_b32_e32 v54, 16
    global_load_dwordx2 v[24:25], v54, s[12:13] glc
    s_waitcnt vmcnt(0)
    v_cmp_gt_u64_e32 vcc, v[48:49], v[24:25]
    s_and_saveexec_b64 s[56:57], vcc
    s_cbranch_execz .Lskip_at_fp8m4_2
    global_atomic_umax_x2 v54, v[48:49], s[12:13]
.Lskip_at_fp8m4_2:
    s_mov_b64 exec, s[56:57]
    s_mov_b64 exec, s[60:61]
    s_cmp_lt_u32 s14, 4
    s_cbranch_scc1 .Lexit
    ds_read_b64 v[48:49], v55 offset:1536
    s_waitcnt lgkmcnt(0)
    s_nop 1
    v_mov_b32_dpp v24,     v48     quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 1
    v_mov_b32_dpp v24,     v48     quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 1
    v_mov_b32_dpp v24,     v48     row_half_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 row_half_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 1
    v_mov_b32_dpp v24,     v48     row_mirror row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp v25, v49 row_mirror row_mask:0xf bank_mask:0xf
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    s_nop 0
    v_readlane_b32 s64, v48, 0
    v_readlane_b32 s65, v49, 0
    v_readlane_b32 s66, v48, 16
    v_readlane_b32 s67, v49, 16
    v_readlane_b32 s68, v48, 32
    v_readlane_b32 s69, v49, 32
    v_readlane_b32 s70, v48, 48
    v_readlane_b32 s71, v49, 48
    v_cmp_eq_u32_e32 vcc, 0, v52
    s_and_saveexec_b64 s[60:61], vcc
    v_mov_b32_e32 v48, s64
    v_mov_b32_e32 v49, s65
    v_mov_b32_e32 v24, s66
    v_mov_b32_e32 v25, s67
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    v_mov_b32_e32 v24, s68
    v_mov_b32_e32 v25, s69
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    v_mov_b32_e32 v24, s70
    v_mov_b32_e32 v25, s71
    v_cmp_gt_u64_e32  vcc, v[24:25], v[48:49]
    v_cndmask_b32_e32 v48,     v48,     v24,     vcc
    v_cndmask_b32_e32 v49, v49, v25, vcc
    v_mov_b32_e32 v54, 24
    global_load_dwordx2 v[24:25], v54, s[12:13] glc
    s_waitcnt vmcnt(0)
    v_cmp_gt_u64_e32 vcc, v[48:49], v[24:25]
    s_and_saveexec_b64 s[56:57], vcc
    s_cbranch_execz .Lskip_at_fp8m4_3
    global_atomic_umax_x2 v54, v[48:49], s[12:13]
.Lskip_at_fp8m4_3:
    s_mov_b64 exec, s[56:57]
    s_mov_b64 exec, s[60:61]
.Lexit:
    s_endpgm
.Lfunc_end_q4nc_c3_lm_head_mxfp8_m4_kp:
    .size q4nc_c3_lm_head_mxfp8_m4_kp, .Lfunc_end_q4nc_c3_lm_head_mxfp8_m4_kp-q4nc_c3_lm_head_mxfp8_m4_kp

.rodata
.p2align 6
.amdhsa_kernel q4nc_c3_lm_head_mxfp8_m4_kp
    .amdhsa_group_segment_fixed_size 40960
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
    .amdhsa_next_free_sgpr 80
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
    .group_segment_fixed_size: 40960
    .kernarg_segment_align: 8
    .kernarg_segment_size: 56
    .max_flat_workgroup_size: 1024
    .name: q4nc_c3_lm_head_mxfp8_m4_kp
    .private_segment_fixed_size: 0
    .sgpr_count: 80
    .symbol: q4nc_c3_lm_head_mxfp8_m4_kp.kd
    .vgpr_count: 56
    .agpr_count: 0
    .wavefront_size: 64
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata
