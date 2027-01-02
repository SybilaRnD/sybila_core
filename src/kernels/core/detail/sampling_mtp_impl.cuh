// ============================================================================
// sybila_core: 100% Portable Pure-HIP Generic 32-CTA Split-Vocab Stochastic
// Sampling, Penalties, Lossless Speculative Verification & 64-Bit Ring Publish
//
// Targets: CDNA2 (gfx90a), CDNA3 (gfx942), CDNA4 (gfx950), RDNA3/4 (gfx11/12)
// Wave32 + Wave64 safe, STRICT IEEE-754 RNE (NO -ffast-math, NO FTZ),
// ZERO inline ASM, ZERO MFMA intrinsics, ZERO hardcoded Wave64!
//
// Exports (15 ops in namespace sybila::kernels::generic):
//   - sybila_gather_selected_rows_bf16
//   - sybila_gather_logits_f32
//   - sybila_apply_vocab_bitmask_and_bias
//   - sybila_compute_token_logprobs
//   - sybila_apply_penalties_and_filter_probs
//   - sybila_sample_and_record_tokens
//   - sybila_mtp_speculative_verify_rank0
//   - sybila_mtp_verify_and_commit
//   - sybila_mtp_commit_from_decisions
//   - sybila_mtp_select_extend_seed
//   - sybila_mtp_select_extend_seed_from_step_preds
//   - sybila_mtp_advance_draft_step
//   - sybila_prepare_next_step_and_publish
//   - sybila_advance_rng_steps
//   - sybila_penalty_commit_sampled
// ============================================================================

#ifndef SYBILA_SAMPLING_DETAIL_NS
#error "Define SYBILA_SAMPLING_DETAIL_NS before including sampling_mtp_impl.cuh"
#endif
#ifndef SYBILA_SAMPLING_EXPORT_NS
#error "Define SYBILA_SAMPLING_EXPORT_NS before including sampling_mtp_impl.cuh"
#endif
#ifndef SYBILA_SAMPLING_PUBLISH_FENCE
#error "Define SYBILA_SAMPLING_PUBLISH_FENCE before including sampling_mtp_impl.cuh"
#endif

#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/quant_codecs.cuh"
#if defined(SYBILA_CDNA_SAMPLING)
#include "kernels/core/cdna_intrinsics.cuh"
#endif

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace SYBILA_SAMPLING_DETAIL_NS {

namespace core = sybila::kernels::core;
#if defined(SYBILA_CDNA_SAMPLING)
namespace cdna_core = sybila::kernels::cdna_core;
#endif

// ============================================================================
// Exact IEEE-754 Helpers, Wave32+Wave64 Reductions (CDNA DPP Accelerated)
// & Generalized KV Slot Mapping
// ============================================================================

inline int query_device_cu_count() noexcept {
    static int s_cu_cache[64] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        (void)hipGetLastError();
        return 64;
    }
    const int cached = __atomic_load_n(&s_cu_cache[dev], __ATOMIC_RELAXED);
    if (cached > 0) return cached;
    int cus = 0;
    if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && cus > 0) {
        __atomic_store_n(&s_cu_cache[dev], cus, __ATOMIC_RELAXED);
        return cus;
    }
    (void)hipGetLastError();
    return 64;
}

__device__ __forceinline__ bool is_nan_f32(float x) {
    return (__builtin_bit_cast(uint32_t, x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool is_finite_f32(float x) {
    return (__builtin_bit_cast(uint32_t, x) & 0x7FFFFFFFu) < 0x7F800000u;
}

__device__ __forceinline__ bool is_finite_f64(double x) {
    return (__builtin_bit_cast(uint64_t, x) & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

#if defined(SYBILA_CDNA_SAMPLING)

template <int DppCtrl>
__device__ __forceinline__ uint32_t dpp_mov_u32(uint32_t v) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(v), DppCtrl, 0xF, 0xF, true));
}

__device__ __forceinline__ uint32_t readlane_u32(uint32_t v, int src_lane) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_readlane(static_cast<int>(v), src_lane));
}

template <int DppCtrl>
__device__ __forceinline__ double dpp_mov_f64(double v) {
    const uint64_t u  = __builtin_bit_cast(uint64_t, v);
    const uint32_t lo = dpp_mov_u32<DppCtrl>(static_cast<uint32_t>(u & 0xFFFFFFFFull));
    const uint32_t hi = dpp_mov_u32<DppCtrl>(static_cast<uint32_t>(u >> 32));
    return __builtin_bit_cast(double, (uint64_t(hi) << 32) | uint64_t(lo));
}

__device__ __forceinline__ double readlane_f64(double v, int src_lane) {
    const uint64_t u  = __builtin_bit_cast(uint64_t, v);
    const uint32_t lo = readlane_u32(static_cast<uint32_t>(u & 0xFFFFFFFFull), src_lane);
    const uint32_t hi = readlane_u32(static_cast<uint32_t>(u >> 32), src_lane);
    return __builtin_bit_cast(double, (uint64_t(hi) << 32) | uint64_t(lo));
}

template <int DppCtrl>
__device__ __forceinline__ void dpp_argmax_step(float& val, int32_t& id) {
    const float   ov = cdna_core::dpp_mov_f32<DppCtrl>(val);
    const int32_t oi = static_cast<int32_t>(dpp_mov_u32<DppCtrl>(static_cast<uint32_t>(id)));
    if (ov > val || (ov == val && oi < id)) { val = ov; id = oi; }
}

template <int DppCtrl>
__device__ __forceinline__ void dpp_argmax_idx_step(float& val, int32_t& id, int32_t& idx) {
    const float   ov = cdna_core::dpp_mov_f32<DppCtrl>(val);
    const int32_t oi = static_cast<int32_t>(dpp_mov_u32<DppCtrl>(static_cast<uint32_t>(id)));
    const int32_t ox = static_cast<int32_t>(dpp_mov_u32<DppCtrl>(static_cast<uint32_t>(idx)));
    if (ox >= 0 && (idx < 0 || ov > val || (ov == val && oi < id))) {
        val = ov;
        id  = oi;
        idx = ox;
    }
}

__device__ __forceinline__ double shfl_up1_f64_or_zero(double v, int lane) {
    double prev = dpp_mov_f64<0x111>(v);
    const double r0 = readlane_f64(v, 15);
    const double r1 = readlane_f64(v, 31);
    const double r2 = readlane_f64(v, 47);
    if (lane == 16)      prev = r0;
    else if (lane == 32) prev = r1;
    else if (lane == 48) prev = r2;
    return prev;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    v += dpp_mov_f64<0x0B1>(v);
    v += dpp_mov_f64<0x04E>(v);
    v += dpp_mov_f64<0x141>(v);
    v += dpp_mov_f64<0x140>(v);
    const double r0 = readlane_f64(v, 0);
    const double r1 = readlane_f64(v, 16);
    const double r2 = readlane_f64(v, 32);
    const double r3 = readlane_f64(v, 48);
    return (r0 + r1) + (r2 + r3);
}

__device__ __forceinline__ double warp_inclusive_scan_f64(double v, int lane) {
    v += dpp_mov_f64<0x111>(v);
    v += dpp_mov_f64<0x112>(v);
    v += dpp_mov_f64<0x114>(v);
    v += dpp_mov_f64<0x118>(v);
    const double r0 = readlane_f64(v, 15);
    const double r1 = readlane_f64(v, 31);
    const double r2 = readlane_f64(v, 47);
    const double off = (lane >= 48) ? ((r0 + r1) + r2)
                     : (lane >= 32) ? (r0 + r1)
                     : (lane >= 16) ? r0
                                    : 0.0;
    return v + off;
}

__device__ __forceinline__ uint32_t warp_inclusive_scan_u32(uint32_t v, int lane) {
    v += dpp_mov_u32<0x111>(v);
    v += dpp_mov_u32<0x112>(v);
    v += dpp_mov_u32<0x114>(v);
    v += dpp_mov_u32<0x118>(v);
    const uint32_t r0 = readlane_u32(v, 15);
    const uint32_t r1 = readlane_u32(v, 31);
    const uint32_t r2 = readlane_u32(v, 47);
    const uint32_t off = (lane >= 48) ? (r0 + r1 + r2)
                       : (lane >= 32) ? (r0 + r1)
                       : (lane >= 16) ? r0
                                      : 0u;
    return v + off;
}

__device__ __forceinline__ float warp_max_f32_fast(float v) {
    return cdna_core::wave64_max_dpp(v);
}

__device__ __forceinline__ void warp_argmax_f32(float& val, int32_t& id) {
    dpp_argmax_step<0x0B1>(val, id);
    dpp_argmax_step<0x04E>(val, id);
    dpp_argmax_step<0x141>(val, id);
    dpp_argmax_step<0x140>(val, id);
    float   v0 = cdna_core::readlane_f32(val, 0);
    int32_t i0 = static_cast<int32_t>(readlane_u32(static_cast<uint32_t>(id), 0));
    const float   v1 = cdna_core::readlane_f32(val, 16);
    const int32_t i1 = static_cast<int32_t>(readlane_u32(static_cast<uint32_t>(id), 16));
    if (v1 > v0 || (v1 == v0 && i1 < i0)) { v0 = v1; i0 = i1; }
    const float   v2 = cdna_core::readlane_f32(val, 32);
    const int32_t i2 = static_cast<int32_t>(readlane_u32(static_cast<uint32_t>(id), 32));
    if (v2 > v0 || (v2 == v0 && i2 < i0)) { v0 = v2; i0 = i2; }
    const float   v3 = cdna_core::readlane_f32(val, 48);
    const int32_t i3 = static_cast<int32_t>(readlane_u32(static_cast<uint32_t>(id), 48));
    if (v3 > v0 || (v3 == v0 && i3 < i0)) { v0 = v3; i0 = i3; }
    val = v0;
    id  = i0;
}

__device__ __forceinline__ void warp_argmax_idx_f32(float& val, int32_t& id, int32_t& idx) {
    dpp_argmax_idx_step<0x0B1>(val, id, idx);
    dpp_argmax_idx_step<0x04E>(val, id, idx);
    dpp_argmax_idx_step<0x141>(val, id, idx);
    dpp_argmax_idx_step<0x140>(val, id, idx);
    float   v0 = cdna_core::readlane_f32(val, 0);
    int32_t i0 = static_cast<int32_t>(readlane_u32(static_cast<uint32_t>(id), 0));
    int32_t x0 = static_cast<int32_t>(readlane_u32(static_cast<uint32_t>(idx), 0));
    const float   v1 = cdna_core::readlane_f32(val, 16);
    const int32_t i1 = static_cast<int32_t>(readlane_u32(static_cast<uint32_t>(id), 16));
    const int32_t x1 = static_cast<int32_t>(readlane_u32(static_cast<uint32_t>(idx), 16));
    if (x1 >= 0 && (x0 < 0 || v1 > v0 || (v1 == v0 && i1 < i0))) { v0 = v1; i0 = i1; x0 = x1; }
    const float   v2 = cdna_core::readlane_f32(val, 32);
    const int32_t i2 = static_cast<int32_t>(readlane_u32(static_cast<uint32_t>(id), 32));
    const int32_t x2 = static_cast<int32_t>(readlane_u32(static_cast<uint32_t>(idx), 32));
    if (x2 >= 0 && (x0 < 0 || v2 > v0 || (v2 == v0 && i2 < i0))) { v0 = v2; i0 = i2; x0 = x2; }
    const float   v3 = cdna_core::readlane_f32(val, 48);
    const int32_t i3 = static_cast<int32_t>(readlane_u32(static_cast<uint32_t>(id), 48));
    const int32_t x3 = static_cast<int32_t>(readlane_u32(static_cast<uint32_t>(idx), 48));
    if (x3 >= 0 && (x0 < 0 || v3 > v0 || (v3 == v0 && i3 < i0))) { v0 = v3; i0 = i3; x0 = x3; }
    val = v0;
    id  = i0;
    idx = x0;
}

#else

__device__ __forceinline__ double shfl_xor_f64(double v, int mask) {
    const uint64_t u   = __builtin_bit_cast(uint64_t, v);
    const uint32_t lo  = __shfl_xor(static_cast<uint32_t>(u & 0xFFFFFFFFull), mask, core::kWarpSize);
    const uint32_t hi  = __shfl_xor(static_cast<uint32_t>(u >> 32), mask, core::kWarpSize);
    const uint64_t out = (uint64_t(hi) << 32) | uint64_t(lo);
    return __builtin_bit_cast(double, out);
}

__device__ __forceinline__ double shfl_up_f64(double v, int delta) {
    const uint64_t u   = __builtin_bit_cast(uint64_t, v);
    const uint32_t lo  = __shfl_up(static_cast<uint32_t>(u & 0xFFFFFFFFull), delta, core::kWarpSize);
    const uint32_t hi  = __shfl_up(static_cast<uint32_t>(u >> 32), delta, core::kWarpSize);
    const uint64_t out = (uint64_t(hi) << 32) | uint64_t(lo);
    return __builtin_bit_cast(double, out);
}

__device__ __forceinline__ double shfl_up1_f64_or_zero(double v, int lane) {
    const double prev = shfl_up_f64(v, 1);
    return (lane > 0) ? prev : 0.0;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    #pragma unroll
    for (int off = core::kWarpSize >> 1; off >= 1; off >>= 1) {
        v += shfl_xor_f64(v, off);
    }
    return v;
}

__device__ __forceinline__ double warp_inclusive_scan_f64(double v, int lane) {
    #pragma unroll
    for (int off = 1; off < core::kWarpSize; off <<= 1) {
        const double prev = shfl_up_f64(v, off);
        if (lane >= off) v += prev;
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_inclusive_scan_u32(uint32_t v, int lane) {
    #pragma unroll
    for (int off = 1; off < core::kWarpSize; off <<= 1) {
        const uint32_t prev = __shfl_up(v, off, core::kWarpSize);
        if (lane >= off) v += prev;
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32_fast(float v) {
    return core::warp_max_f32(v);
}

__device__ __forceinline__ void warp_argmax_f32(float& val, int32_t& id) {
    #pragma unroll
    for (int off = core::kWarpSize >> 1; off >= 1; off >>= 1) {
        const float   o_val = __shfl_xor(val, off, core::kWarpSize);
        const int32_t o_id  = __shfl_xor(id, off, core::kWarpSize);
        if (o_val > val || (o_val == val && o_id < id)) {
            val = o_val;
            id  = o_id;
        }
    }
}

__device__ __forceinline__ void warp_argmax_idx_f32(float& val, int32_t& id, int32_t& idx) {
    #pragma unroll
    for (int off = core::kWarpSize >> 1; off >= 1; off >>= 1) {
        const float   o_val = __shfl_xor(val, off, core::kWarpSize);
        const int32_t o_id  = __shfl_xor(id,  off, core::kWarpSize);
        const int32_t o_idx = __shfl_xor(idx, off, core::kWarpSize);
        if (o_idx >= 0 && (idx < 0 || o_val > val || (o_val == val && o_id < id))) {
            val = o_val;
            id  = o_id;
            idx = o_idx;
        }
    }
}

#endif

__device__ __forceinline__ void load_f32x4_checked(
    const float* ptr, int32_t v0, int32_t v_end, bool aligned4,
    float& x0, float& x1, float& x2, float& x3
) {
    if (aligned4 && (v0 + 3 < v_end)) {
        const float4 fv = *reinterpret_cast<const float4*>(ptr + v0);
        x0 = fv.x; x1 = fv.y; x2 = fv.z; x3 = fv.w;
    } else {
        x0 = (v0     < v_end) ? ptr[v0]     : -INFINITY;
        x1 = (v0 + 1 < v_end) ? ptr[v0 + 1] : -INFINITY;
        x2 = (v0 + 2 < v_end) ? ptr[v0 + 2] : -INFINITY;
        x3 = (v0 + 3 < v_end) ? ptr[v0 + 3] : -INFINITY;
    }
}

__device__ __forceinline__ void store_f32x4_checked(
    float* ptr, int32_t v0, int32_t v_end, bool aligned4,
    float x0, float x1, float x2, float x3
) {
    if (aligned4 && (v0 + 3 < v_end)) {
        *reinterpret_cast<float4*>(ptr + v0) = make_float4(x0, x1, x2, x3);
    } else {
        if (v0     < v_end) ptr[v0]     = x0;
        if (v0 + 1 < v_end) ptr[v0 + 1] = x1;
        if (v0 + 2 < v_end) ptr[v0 + 2] = x2;
        if (v0 + 3 < v_end) ptr[v0 + 3] = x3;
    }
}

__device__ __forceinline__ double block_sum_1024_f64(
    double v, double* s_wave_sum, double* s_out_total
) {
    constexpr int kWaves = core::kWavesPerBlock<1024>;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;
    const double wsum = warp_sum_f64(v);
    if (lane == 0) s_wave_sum[wave] = wsum;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) tot += s_wave_sum[w];
        *s_out_total = tot;
    }
    __syncthreads();
    return *s_out_total;
}

__device__ __forceinline__ int64_t calc_kv_slot(
    const int32_t* __restrict__ block_table,
    int32_t req_slot, int32_t bt_stride, int32_t kv_block_size, int64_t pos
) {
    if (block_table == nullptr || req_slot < 0 || pos < 0 || kv_block_size <= 0) return -1LL;
    int64_t blk_idx, blk_off;
    if (kv_block_size == 64) {
        blk_idx = pos / 64;
        blk_off = pos % 64;
    } else if (kv_block_size == 32) {
        blk_idx = pos / 32;
        blk_off = pos % 32;
    } else if (kv_block_size == 16) {
        blk_idx = pos / 16;
        blk_off = pos % 16;
    } else {
        blk_idx = pos / kv_block_size;
        blk_off = pos - blk_idx * kv_block_size;
    }
    if (blk_idx >= int64_t(bt_stride)) return -1LL;
    const int32_t phys_blk = block_table[int64_t(req_slot) * bt_stride + blk_idx];
    if (phys_blk < 0) return -1LL;
    return int64_t(phys_blk) * kv_block_size + blk_off;
}

// Standard Salmon et al. Philox-4x32-10 -> 53-bit midpoint uniform double strictly in (0, 1)
__device__ __forceinline__ double philox_u01(
    uint64_t seed, uint64_t rng_step, uint32_t pos_idx, uint32_t tag
) {
    constexpr uint32_t kMul0  = 0xD2511F53u;
    constexpr uint32_t kMul1  = 0xCD9E8D57u;
    constexpr uint32_t kWeyl0 = 0x9E3779B9u;
    constexpr uint32_t kWeyl1 = 0xBB67AE85u;

    uint32_t c0 = static_cast<uint32_t>(rng_step);
    uint32_t c1 = static_cast<uint32_t>(rng_step >> 32);
    uint32_t c2 = pos_idx;
    uint32_t c3 = tag;

    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0  = uint64_t(c0) * uint64_t(kMul0);
        const uint64_t p1  = uint64_t(c2) * uint64_t(kMul1);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kWeyl0;
        k1 += kWeyl1;
    }

    const uint64_t u53 = (uint64_t(c0) << 21) | (uint64_t(c1) >> 11);
    return (static_cast<double>(u53) + 0.5) * (1.0 / 9007199254740992.0);
}

// ============================================================================
// Block-Wide Deterministic Categorical Sampler (1024 threads, float4 + FP64 scan)
// ============================================================================
struct DirectProbFn {
    const float* p;
    __device__ __forceinline__ bool is_aligned4() const {
        return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
    }
    __device__ __forceinline__ void eval4(
        int v0, int vocab_size, bool aligned4,
        double& p0, double& p1, double& p2, double& p3
    ) const {
        if (aligned4 && (v0 + 3 < vocab_size)) {
            const float4 fv = *reinterpret_cast<const float4*>(p + v0);
            p0 = (fv.x > 0.0f) ? double(fv.x) : 0.0;
            p1 = (fv.y > 0.0f) ? double(fv.y) : 0.0;
            p2 = (fv.z > 0.0f) ? double(fv.z) : 0.0;
            p3 = (fv.w > 0.0f) ? double(fv.w) : 0.0;
        } else {
            const float f0 = (v0     < vocab_size) ? p[v0]     : 0.0f;
            const float f1 = (v0 + 1 < vocab_size) ? p[v0 + 1] : 0.0f;
            const float f2 = (v0 + 2 < vocab_size) ? p[v0 + 2] : 0.0f;
            const float f3 = (v0 + 3 < vocab_size) ? p[v0 + 3] : 0.0f;
            p0 = (f0 > 0.0f) ? double(f0) : 0.0;
            p1 = (f1 > 0.0f) ? double(f1) : 0.0;
            p2 = (f2 > 0.0f) ? double(f2) : 0.0;
            p3 = (f3 > 0.0f) ? double(f3) : 0.0;
        }
    }
};

struct ResidualProbFn {
    const float* p;
    const float* q;
    double       inv_res;
    __device__ __forceinline__ bool is_aligned4() const {
        return ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) &&
               ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u);
    }
    __device__ __forceinline__ void eval4(
        int v0, int vocab_size, bool aligned4,
        double& p0, double& p1, double& p2, double& p3
    ) const {
        if (aligned4 && (v0 + 3 < vocab_size)) {
            const float4 fp = *reinterpret_cast<const float4*>(p + v0);
            const float4 fq = *reinterpret_cast<const float4*>(q + v0);
            const double d0 = double(fp.x) - double(fq.x); p0 = (d0 > 0.0) ? (d0 * inv_res) : 0.0;
            const double d1 = double(fp.y) - double(fq.y); p1 = (d1 > 0.0) ? (d1 * inv_res) : 0.0;
            const double d2 = double(fp.z) - double(fq.z); p2 = (d2 > 0.0) ? (d2 * inv_res) : 0.0;
            const double d3 = double(fp.w) - double(fq.w); p3 = (d3 > 0.0) ? (d3 * inv_res) : 0.0;
        } else {
            const double d0 = (v0     < vocab_size) ? (double(p[v0])     - double(q[v0]))     : 0.0;
            const double d1 = (v0 + 1 < vocab_size) ? (double(p[v0 + 1]) - double(q[v0 + 1])) : 0.0;
            const double d2 = (v0 + 2 < vocab_size) ? (double(p[v0 + 2]) - double(q[v0 + 2])) : 0.0;
            const double d3 = (v0 + 3 < vocab_size) ? (double(p[v0 + 3]) - double(q[v0 + 3])) : 0.0;
            p0 = (d0 > 0.0) ? (d0 * inv_res) : 0.0;
            p1 = (d1 > 0.0) ? (d1 * inv_res) : 0.0;
            p2 = (d2 > 0.0) ? (d2 * inv_res) : 0.0;
            p3 = (d3 > 0.0) ? (d3 * inv_res) : 0.0;
        }
    }
};

struct CategoricalScratch {
    double  wave_sum[core::kWavesPerBlock<1024>];
    double  wave_off[core::kWavesPerBlock<1024>];
    double  next_running_cdf;
    int32_t wave_hit[core::kWavesPerBlock<1024>];
    int32_t wave_last_pos[core::kWavesPerBlock<1024>];
    int32_t hit_tok;
    int32_t last_pos_v;
};

template <typename ProbFn>
__device__ __forceinline__ int32_t block_categorical_sample_1024(
    ProbFn              prob_fn,
    int32_t             vocab_size,
    double              target_u,
    int32_t             fallback_argmax,
    CategoricalScratch& smem
) {
    constexpr int kWaves = core::kWavesPerBlock<1024>;
    const int tid      = int(threadIdx.x);
    const int wave     = tid >> core::kWarpShift;
    const int lane     = tid & core::kWarpMask;
    const bool aligned = prob_fn.is_aligned4();

    if (tid == 0) smem.last_pos_v = -1;
    __syncthreads();

    double running_cdf = 0.0;
    for (int base = 0; base < vocab_size; base += 4096) {
        const int v0 = base + (tid << 2);
        double p0 = 0.0, p1 = 0.0, p2 = 0.0, p3 = 0.0;
        if (v0 < vocab_size) {
            prob_fn.eval4(v0, vocab_size, aligned, p0, p1, p2, p3);
        }

        const double q0 = p0;
        const double q1 = q0 + p1;
        const double q2 = q1 + p2;
        const double q3 = q2 + p3;

        int32_t my_last = -1;
        if (p3 > 0.0)      my_last = v0 + 3;
        else if (p2 > 0.0) my_last = v0 + 2;
        else if (p1 > 0.0) my_last = v0 + 1;
        else if (p0 > 0.0) my_last = v0;

        const uint64_t pos_mask = __ballot(my_last >= 0);
        int32_t wave_last = -1;
        if (pos_mask != 0ULL) {
            const int last_lane = 63 - __builtin_clzll(pos_mask);
            wave_last = __shfl(my_last, last_lane, core::kWarpSize);
        }

        const double my_wave_incl   = warp_inclusive_scan_f64(q3, lane);
        const double prev_wave_incl = shfl_up1_f64_or_zero(my_wave_incl, lane);
        if (lane == core::kWarpMask) smem.wave_sum[wave] = my_wave_incl;
        if (lane == 0)               smem.wave_last_pos[wave] = wave_last;
        __syncthreads();

        if (tid == 0) {
            double run = running_cdf;
            #pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                smem.wave_off[w] = run;
                run += smem.wave_sum[w];
                if (smem.wave_last_pos[w] >= 0) smem.last_pos_v = smem.wave_last_pos[w];
            }
            smem.next_running_cdf = run;
        }
        __syncthreads();

        // Uniform fast-skip across all 1024 threads when chunk cannot contain target_u.
        if (smem.next_running_cdf < target_u - 1e-9) {
            running_cdf = smem.next_running_cdf;
            continue;
        }

        const double base_cdf = smem.wave_off[wave] + prev_wave_incl;
        int32_t my_hit = -1;
        if (p0 > 0.0 && (base_cdf + q0) > target_u)      my_hit = v0;
        else if (p1 > 0.0 && (base_cdf + q1) > target_u) my_hit = v0 + 1;
        else if (p2 > 0.0 && (base_cdf + q2) > target_u) my_hit = v0 + 2;
        else if (p3 > 0.0 && (base_cdf + q3) > target_u) my_hit = v0 + 3;

        const uint64_t hit_mask = __ballot(my_hit >= 0);
        int32_t wh = -1;
        if (hit_mask != 0ULL) {
            const int first_lane = __builtin_ctzll(hit_mask);
            wh = __shfl(my_hit, first_lane, core::kWarpSize);
        }
        if (lane == 0) smem.wave_hit[wave] = wh;
        __syncthreads();

        if (tid == 0) {
            int32_t winner = -1;
            #pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                if (smem.wave_hit[w] >= 0) { winner = smem.wave_hit[w]; break; }
            }
            smem.hit_tok = winner;
        }
        __syncthreads();

        if (smem.hit_tok >= 0) return smem.hit_tok;
        running_cdf = smem.next_running_cdf;
    }
    return (smem.last_pos_v >= 0) ? smem.last_pos_v : fallback_argmax;
}

// ============================================================================
// 1. Gather B Selected BF16 Rows [B*(K+1), row_dim] -> [B, row_dim]
// ============================================================================
__global__ __launch_bounds__(256)
void gather_selected_rows_bf16_kernel(
    const uint16_t* __restrict__ src_bf16,
    const int32_t*  __restrict__ num_accepted,
    uint16_t*       __restrict__ dst_bf16,
    int32_t mtp_k,
    int32_t row_dim
) {
    const int32_t r   = int32_t(blockIdx.x);
    const int32_t tid = int32_t(threadIdx.x);

    int32_t sel = num_accepted[r] - 1;
    if (sel < 0) sel = 0;
    if (sel > mtp_k) sel = mtp_k;

    const int64_t src_row = int64_t(r) * (mtp_k + 1) + sel;
    const uint16_t* sp = src_bf16 + src_row * row_dim;
    uint16_t*       dp = dst_bf16 + int64_t(r) * row_dim;

    const bool vec8 = ((row_dim & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(sp) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(dp) & 15u) == 0u);
    if (vec8) {
        const int32_t u4_n = row_dim >> 3;
        const uint4* sp4 = reinterpret_cast<const uint4*>(sp);
        uint4*       dp4 = reinterpret_cast<uint4*>(dp);
        for (int32_t i = tid; i < u4_n; i += 256) dp4[i] = sp4[i];
    } else {
        for (int32_t i = tid; i < row_dim; i += 256) dp[i] = sp[i];
    }
}

// ============================================================================
// 2. Direct UVA P2P Gather of Sharded FP32 Logits -> Full Logits [M, V]
// ============================================================================
__global__ __launch_bounds__(256)
void gather_logits_f32_vec4_kernel(
    SybilaLogitsPeers peers,
    float* __restrict__ full_logits_f32
) {
    using f32x4 = float __attribute__((ext_vector_type(4)));
    const int32_t vec_cols = peers.vocab_local >> 2;
    const int32_t m        = int32_t(blockIdx.x);
    const int32_t vcol     = int32_t(blockIdx.y) * 256 + int32_t(threadIdx.x);
    const int32_t rank     = int32_t(blockIdx.z);
    if (vcol >= vec_cols) return;

    const int32_t out_col = rank * peers.vocab_local + (vcol << 2);
    if (out_col >= peers.vocab_size) return;

    const float* src_ptr = peers.local_logits[rank];
    if (src_ptr == nullptr) return;

    const f32x4* src4 = reinterpret_cast<const f32x4*>(src_ptr + int64_t(m) * peers.vocab_local);
    f32x4*       dst4 = reinterpret_cast<f32x4*>(
        full_logits_f32 + int64_t(m) * peers.vocab_size + rank * peers.vocab_local);
    dst4[vcol] = __builtin_nontemporal_load(src4 + vcol);
}

__global__ __launch_bounds__(256)
void gather_logits_f32_scalar_kernel(
    SybilaLogitsPeers peers,
    float* __restrict__ full_logits_f32
) {
    const int32_t m    = int32_t(blockIdx.x);
    const int32_t col  = int32_t(blockIdx.y) * 256 + int32_t(threadIdx.x);
    const int32_t rank = int32_t(blockIdx.z);
    if (col >= peers.vocab_local) return;

    const int32_t out_col = rank * peers.vocab_local + col;
    if (out_col >= peers.vocab_size) return;

    const float* src_ptr = peers.local_logits[rank];
    if (src_ptr == nullptr) return;

    full_logits_f32[int64_t(m) * peers.vocab_size + out_col] =
        __builtin_nontemporal_load(src_ptr + int64_t(m) * peers.vocab_local + col);
}

// ============================================================================
// 2B. Vocab Bitmask (Grammar/Structured Decoding) & Sparse Logit Bias
//     - Wave32 + Wave64 portable, 0 spills, 0 B scratch, hipGraph-capturable.
//     - Bitmask runs before bias; unmasked all-1s words skip logit writes.
//     - Sparse bias runs sequentially per row (race-free on duplicate IDs) and
//       skips logits equal to -INFINITY or NaN.
// ============================================================================
__global__ __launch_bounds__(256)
void apply_vocab_bitmask_kernel(
    float*          __restrict__ full_logits_f32,
    const uint32_t* __restrict__ vocab_bitmask_u32,
    int32_t bitmask_words_per_req,
    const int32_t*  __restrict__ req_slots,
    int32_t rows_per_req,
    int32_t vocab_size
) {
    const int32_t row_idx = int32_t(blockIdx.x);
    const int32_t r       = row_idx / rows_per_req;
    const int32_t slot    = (req_slots != nullptr) ? req_slots[r] : r;
    if (slot < 0) return;

    float*          row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const uint32_t* mask_row   = vocab_bitmask_u32 + int64_t(slot) * bitmask_words_per_req;
    const int32_t   stride4    = int32_t(gridDim.y) * 1024;
    const bool      aligned4   = (reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u;
    const float4    ninf4      = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);

    for (int32_t v0 = (int32_t(blockIdx.y) * 256 + int32_t(threadIdx.x)) << 2;
         v0 < vocab_size; v0 += stride4) {
        const int32_t  widx = v0 >> 5;
        const uint32_t word = (widx < bitmask_words_per_req) ? mask_row[widx] : 0u;
        const uint32_t nib  = (word >> (v0 & 31)) & 0xFu;
        if (nib == 0xFu) continue;
        if (nib == 0u && aligned4 && (v0 + 3 < vocab_size)) {
            *reinterpret_cast<float4*>(row_logits + v0) = ninf4;
        } else {
            if ((nib & 1u) == 0u) row_logits[v0] = -INFINITY;
            if ((nib & 2u) == 0u && (v0 + 1 < vocab_size)) row_logits[v0 + 1] = -INFINITY;
            if ((nib & 4u) == 0u && (v0 + 2 < vocab_size)) row_logits[v0 + 2] = -INFINITY;
            if ((nib & 8u) == 0u && (v0 + 3 < vocab_size)) row_logits[v0 + 3] = -INFINITY;
        }
    }
}

__global__ __launch_bounds__(64)
void apply_sparse_logit_bias_kernel(
    float*         __restrict__ full_logits_f32,
    const int32_t* __restrict__ bias_token_ids,
    const float*   __restrict__ bias_values,
    const int32_t* __restrict__ bias_counts,
    int32_t max_bias_per_req,
    const int32_t* __restrict__ req_slots,
    int32_t total_rows,
    int32_t rows_per_req,
    int32_t vocab_size
) {
    const int32_t row_idx = int32_t(blockIdx.x) * 64 + int32_t(threadIdx.x);
    if (row_idx >= total_rows) return;

    const int32_t r    = row_idx / rows_per_req;
    const int32_t slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (slot < 0) return;

    int32_t cnt = bias_counts[slot];
    if (cnt <= 0) return;
    if (cnt > max_bias_per_req) cnt = max_bias_per_req;

    float*         row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const int32_t* ids        = bias_token_ids + int64_t(slot) * max_bias_per_req;
    const float*   vals       = bias_values    + int64_t(slot) * max_bias_per_req;

    for (int32_t i = 0; i < cnt; ++i) {
        const int32_t tok = ids[i];
        if (tok >= 0 && tok < vocab_size) {
            const float cur = row_logits[tok];
            const float bv  = vals[i];
            if (cur != -INFINITY && !is_nan_f32(cur) && !is_nan_f32(bv)) {
                float next = cur + bv;
                if (is_nan_f32(next)) next = -INFINITY;
                row_logits[tok] = next;
            }
        }
    }
}

// ============================================================================
// 2C. Exact FP32 Log-Softmax + Deterministic Top-K Logprobs (top_k <= 20)
//     - Wave32 + Wave64 portable, FP64 sum-exp accumulation (0-ULP parity),
//       ZERO local arrays (0 B private scratch, 0 VGPR/SGPR spills!).
// ============================================================================
__device__ __forceinline__ float block_max_512_f32(
    float v, float* s_wave_max, float* s_out_max
) {
    constexpr int kWaves = core::kWavesPerBlock<512>;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;
    const float wm = warp_max_f32_fast(v);
    if (lane == 0) s_wave_max[wave] = wm;
    __syncthreads();
    if (tid == 0) {
        float m = s_wave_max[0];
        #pragma unroll
        for (int w = 1; w < kWaves; ++w) {
            if (s_wave_max[w] > m) m = s_wave_max[w];
        }
        *s_out_max = m;
    }
    __syncthreads();
    return *s_out_max;
}

__device__ __forceinline__ double block_sum_512_f64(
    double v, double* s_wave_sum, double* s_out_total
) {
    constexpr int kWaves = core::kWavesPerBlock<512>;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;
    const double ws = warp_sum_f64(v);
    if (lane == 0) s_wave_sum[wave] = ws;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) tot += s_wave_sum[w];
        *s_out_total = tot;
    }
    __syncthreads();
    return *s_out_total;
}

__device__ __forceinline__ void block_merge_topk_512(
    float*    s_cand_val,
    int32_t*  s_cand_id,
    uint32_t  n_cand,
    float*    s_top_val,
    int32_t*  s_top_id,
    int32_t   k_eff,
    float*    s_wv,
    int32_t*  s_wi,
    int32_t*  s_wx,
    uint32_t* s_cand_cnt
) {
    constexpr int kWaves = core::kWavesPerBlock<512>;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;

    const uint32_t n_copy = (n_cand <= 2560u) ? n_cand : 2560u;
    if (tid < k_eff) {
        s_cand_val[n_copy + static_cast<uint32_t>(tid)] = s_top_val[tid];
        s_cand_id[n_copy + static_cast<uint32_t>(tid)]  = s_top_id[tid];
    }
    __syncthreads();

    const int32_t total_m = static_cast<int32_t>(n_copy) + k_eff;
    for (int32_t k = 0; k < k_eff; ++k) {
        float   bv   = -INFINITY;
        int32_t bi   = 0x7FFFFFFF;
        int32_t bidx = -1;
        for (int32_t i = tid; i < total_m; i += 512) {
            const int32_t ci = s_cand_id[i];
            if (ci != 0x7FFFFFFF) {
                const float cv = s_cand_val[i];
                if (bidx < 0 || cv > bv || (cv == bv && ci < bi)) {
                    bv   = cv;
                    bi   = ci;
                    bidx = i;
                }
            }
        }
        warp_argmax_idx_f32(bv, bi, bidx);
        if (lane == 0) {
            s_wv[wave] = bv;
            s_wi[wave] = bi;
            s_wx[wave] = bidx;
        }
        __syncthreads();
        if (tid == 0) {
            float   wv   = -INFINITY;
            int32_t wi   = 0x7FFFFFFF;
            int32_t widx = -1;
            #pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                const int32_t cx = s_wx[w];
                if (cx >= 0) {
                    const float   cv = s_wv[w];
                    const int32_t ci = s_wi[w];
                    if (widx < 0 || cv > wv || (cv == wv && ci < wi)) {
                        wv   = cv;
                        wi   = ci;
                        widx = cx;
                    }
                }
            }
            s_top_val[k] = wv;
            s_top_id[k]  = wi;
            if (widx >= 0) {
                s_cand_val[widx] = -INFINITY;
                s_cand_id[widx]  = 0x7FFFFFFF;
            }
            if (k == k_eff - 1) {
                *s_cand_cnt = 0u;
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(512, 2)
void compute_token_logprobs_chosen_only_kernel(
    const float*   __restrict__ full_logits_f32,
    const int32_t* __restrict__ chosen_token_ids,
    float*         __restrict__ out_chosen_logprobs,
    int32_t vocab_size
) {
    constexpr int kWaves  = core::kWavesPerBlock<512>;
    const int     tid     = int(threadIdx.x);
    const int32_t row_idx = int32_t(blockIdx.x);
    const float*  row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const bool    aligned4   = (reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u;

    __shared__ float  s_wv[kWaves];
    __shared__ double s_wave_sum[kWaves];
    __shared__ float  s_row_max;
    __shared__ double s_block_sum_f64;

    float local_max = -INFINITY;
    for (int32_t base = 0; base < vocab_size; base += 2048) {
        const int32_t v0 = base + (tid << 2);
        if (v0 < vocab_size) {
            float x0, x1, x2, x3;
            load_f32x4_checked(row_logits, v0, vocab_size, aligned4, x0, x1, x2, x3);
            if (!is_nan_f32(x0) && x0 > local_max) local_max = x0;
            if ((v0 + 1 < vocab_size) && !is_nan_f32(x1) && x1 > local_max) local_max = x1;
            if ((v0 + 2 < vocab_size) && !is_nan_f32(x2) && x2 > local_max) local_max = x2;
            if ((v0 + 3 < vocab_size) && !is_nan_f32(x3) && x3 > local_max) local_max = x3;
        }
    }
    const float row_max    = block_max_512_f32(local_max, s_wv, &s_row_max);
    const bool  max_finite = is_finite_f32(row_max);
    const bool  max_posinf = (!max_finite && row_max > 0.0f);

    double local_sum = 0.0;
    if (max_finite) {
        for (int32_t base = 0; base < vocab_size; base += 2048) {
            const int32_t v0 = base + (tid << 2);
            if (v0 < vocab_size) {
                float x0, x1, x2, x3;
                load_f32x4_checked(row_logits, v0, vocab_size, aligned4, x0, x1, x2, x3);
                if (is_finite_f32(x0)) local_sum += double(expf(x0 - row_max));
                if ((v0 + 1 < vocab_size) && is_finite_f32(x1)) local_sum += double(expf(x1 - row_max));
                if ((v0 + 2 < vocab_size) && is_finite_f32(x2)) local_sum += double(expf(x2 - row_max));
                if ((v0 + 3 < vocab_size) && is_finite_f32(x3)) local_sum += double(expf(x3 - row_max));
            }
        }
    } else if (max_posinf) {
        for (int32_t base = 0; base < vocab_size; base += 2048) {
            const int32_t v0 = base + (tid << 2);
            if (v0 < vocab_size) {
                float x0, x1, x2, x3;
                load_f32x4_checked(row_logits, v0, vocab_size, aligned4, x0, x1, x2, x3);
                if (!is_nan_f32(x0) && !is_finite_f32(x0) && x0 > 0.0f) local_sum += 1.0;
                if ((v0 + 1 < vocab_size) && !is_nan_f32(x1) && !is_finite_f32(x1) && x1 > 0.0f) local_sum += 1.0;
                if ((v0 + 2 < vocab_size) && !is_nan_f32(x2) && !is_finite_f32(x2) && x2 > 0.0f) local_sum += 1.0;
                if ((v0 + 3 < vocab_size) && !is_nan_f32(x3) && !is_finite_f32(x3) && x3 > 0.0f) local_sum += 1.0;
            }
        }
    }

    const double sum_exp = block_sum_512_f64(local_sum, s_wave_sum, &s_block_sum_f64);
    if (tid == 0) {
        const int32_t ctid = chosen_token_ids[row_idx];
        float lp = -INFINITY;
        if (ctid >= 0 && ctid < vocab_size) {
            const float cx = row_logits[ctid];
            if (!is_nan_f32(cx)) {
                if (max_finite) {
                    if (is_finite_f32(cx)) {
                        const double log_z_d = (sum_exp > 0.0 && is_finite_f64(sum_exp))
                            ? (double(row_max) + log(sum_exp))
                            : double(row_max);
                        lp = static_cast<float>(double(cx) - log_z_d);
                        if (lp > 0.0f) lp = 0.0f;
                    }
                } else if (max_posinf) {
                    if (!is_finite_f32(cx) && cx > 0.0f) {
                        lp = (sum_exp > 1.0) ? static_cast<float>(-log(sum_exp)) : 0.0f;
                    }
                }
            }
        }
        out_chosen_logprobs[row_idx] = lp;
    }
}

__global__ __launch_bounds__(512, 2)
void compute_token_logprobs_topk_kernel(
    const float*   __restrict__ full_logits_f32,
    const int32_t* __restrict__ chosen_token_ids,
    float*         __restrict__ out_chosen_logprobs,
    int32_t*       __restrict__ out_top_ids,
    float*         __restrict__ out_top_logprobs,
    int32_t vocab_size,
    int32_t top_k_clamped
) {
    constexpr int kWaves  = core::kWavesPerBlock<512>;
    const int     tid     = int(threadIdx.x);
    const int     lane    = tid & core::kWarpMask;
    const int32_t row_idx = int32_t(blockIdx.x);
    const float*  row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const bool    aligned4   = (reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u;
    const int32_t k_eff      = (top_k_clamped < vocab_size) ? top_k_clamped : vocab_size;

    // 2560 + 20 = 2580 -> 2584 entries (~20.2 KiB LDS -> keeps 2 CTAs/CU occupancy!)
    __shared__ float    s_cand_val[2584];
    __shared__ int32_t  s_cand_id[2584];
    __shared__ float    s_top_val[20];
    __shared__ int32_t  s_top_id[20];
    __shared__ float    s_wv[kWaves];
    __shared__ int32_t  s_wi[kWaves];
    __shared__ int32_t  s_wx[kWaves];
    __shared__ double   s_wave_sum[kWaves];
    __shared__ float    s_row_max;
    __shared__ double   s_block_sum_f64;
    __shared__ uint32_t s_cand_cnt;

    if (tid < 20) {
        s_top_val[tid] = -INFINITY;
        s_top_id[tid]  = 0x7FFFFFFF;
    }
    if (tid == 0) s_cand_cnt = 0u;

    // Pass 1: exact row max (bit-identical loop to chosen_only_kernel!)
    float local_max = -INFINITY;
    for (int32_t base = 0; base < vocab_size; base += 2048) {
        const int32_t v0 = base + (tid << 2);
        if (v0 < vocab_size) {
            float x0, x1, x2, x3;
            load_f32x4_checked(row_logits, v0, vocab_size, aligned4, x0, x1, x2, x3);
            if (!is_nan_f32(x0) && x0 > local_max) local_max = x0;
            if ((v0 + 1 < vocab_size) && !is_nan_f32(x1) && x1 > local_max) local_max = x1;
            if ((v0 + 2 < vocab_size) && !is_nan_f32(x2) && x2 > local_max) local_max = x2;
            if ((v0 + 3 < vocab_size) && !is_nan_f32(x3) && x3 > local_max) local_max = x3;
        }
    }
    const float row_max    = block_max_512_f32(local_max, s_wv, &s_row_max);
    const bool  max_finite = is_finite_f32(row_max);
    const bool  max_posinf = (!max_finite && row_max > 0.0f);

    // Pass 2: exact FP64-accumulated sum_exp (bit-identical order to chosen_only!) + thresholded top-K
    double  local_sum = 0.0;
    float   thresh_v  = -INFINITY;
    int32_t thresh_id = 0x7FFFFFFF;

    for (int32_t base = 0; base < vocab_size; base += 2048) {
        const int32_t v0 = base + (tid << 2);
        float x0 = -INFINITY, x1 = -INFINITY, x2 = -INFINITY, x3 = -INFINITY;
        bool q0 = false, q1 = false, q2 = false, q3 = false;
        if (v0 < vocab_size) {
            load_f32x4_checked(row_logits, v0, vocab_size, aligned4, x0, x1, x2, x3);
            if (is_nan_f32(x0)) x0 = -INFINITY;
            if (max_finite) {
                if (is_finite_f32(x0)) local_sum += double(expf(x0 - row_max));
            } else if (max_posinf) {
                if (!is_finite_f32(x0) && x0 > 0.0f) local_sum += 1.0;
            }
            q0 = (x0 > thresh_v) || (x0 == thresh_v && v0 < thresh_id);

            if (v0 + 1 < vocab_size) {
                if (is_nan_f32(x1)) x1 = -INFINITY;
                if (max_finite) {
                    if (is_finite_f32(x1)) local_sum += double(expf(x1 - row_max));
                } else if (max_posinf) {
                    if (!is_finite_f32(x1) && x1 > 0.0f) local_sum += 1.0;
                }
                q1 = (x1 > thresh_v) || (x1 == thresh_v && (v0 + 1) < thresh_id);
            }
            if (v0 + 2 < vocab_size) {
                if (is_nan_f32(x2)) x2 = -INFINITY;
                if (max_finite) {
                    if (is_finite_f32(x2)) local_sum += double(expf(x2 - row_max));
                } else if (max_posinf) {
                    if (!is_finite_f32(x2) && x2 > 0.0f) local_sum += 1.0;
                }
                q2 = (x2 > thresh_v) || (x2 == thresh_v && (v0 + 2) < thresh_id);
            }
            if (v0 + 3 < vocab_size) {
                if (is_nan_f32(x3)) x3 = -INFINITY;
                if (max_finite) {
                    if (is_finite_f32(x3)) local_sum += double(expf(x3 - row_max));
                } else if (max_posinf) {
                    if (!is_finite_f32(x3) && x3 > 0.0f) local_sum += 1.0;
                }
                q3 = (x3 > thresh_v) || (x3 == thresh_v && (v0 + 3) < thresh_id);
            }
        }

        const uint32_t my_q = uint32_t(q0) + uint32_t(q1) + uint32_t(q2) + uint32_t(q3);
        if (__ballot(my_q != 0u) != 0ULL) {
            const uint32_t incl = warp_inclusive_scan_u32(my_q, lane);
            const uint32_t wcnt = static_cast<uint32_t>(__shfl(static_cast<int>(incl), core::kWarpMask, core::kWarpSize));
            uint32_t wave_base = 0u;
            if (lane == 0) wave_base = atomicAdd(&s_cand_cnt, wcnt);
            wave_base = static_cast<uint32_t>(__shfl(static_cast<int>(wave_base), 0, core::kWarpSize));
            uint32_t pos = wave_base + (incl - my_q);
            if (q0) { if (pos < 2560u) { s_cand_val[pos] = x0; s_cand_id[pos] = v0;     } ++pos; }
            if (q1) { if (pos < 2560u) { s_cand_val[pos] = x1; s_cand_id[pos] = v0 + 1; } ++pos; }
            if (q2) { if (pos < 2560u) { s_cand_val[pos] = x2; s_cand_id[pos] = v0 + 2; } ++pos; }
            if (q3) { if (pos < 2560u) { s_cand_val[pos] = x3; s_cand_id[pos] = v0 + 3; } }
        }
        __syncthreads();
        const uint32_t cur_cnt = s_cand_cnt;
        const bool need_flush  = (cur_cnt >= 512u) || (base == 0 && cur_cnt > 0u);
        __syncthreads();
        if (need_flush) {
            block_merge_topk_512(
                s_cand_val, s_cand_id, cur_cnt, s_top_val, s_top_id, k_eff,
                s_wv, s_wi, s_wx, &s_cand_cnt);
            thresh_v  = s_top_val[k_eff - 1];
            thresh_id = s_top_id[k_eff - 1];
        }
    }

    const uint32_t rem_cnt = s_cand_cnt;
    if (rem_cnt > 0u) {
        block_merge_topk_512(
            s_cand_val, s_cand_id, rem_cnt, s_top_val, s_top_id, k_eff,
            s_wv, s_wi, s_wx, &s_cand_cnt);
    }

    const double sum_exp = block_sum_512_f64(local_sum, s_wave_sum, &s_block_sum_f64);
    const double log_z_d = (max_finite && sum_exp > 0.0 && is_finite_f64(sum_exp))
        ? (double(row_max) + log(sum_exp))
        : double(row_max);
    const float pos_inf_lp = (max_posinf && sum_exp > 1.0)
        ? static_cast<float>(-log(sum_exp))
        : 0.0f;

    if (tid == 0 && chosen_token_ids != nullptr && out_chosen_logprobs != nullptr) {
        const int32_t ctid = chosen_token_ids[row_idx];
        float lp = -INFINITY;
        if (ctid >= 0 && ctid < vocab_size) {
            const float cx = row_logits[ctid];
            if (!is_nan_f32(cx)) {
                if (max_finite) {
                    if (is_finite_f32(cx)) {
                        lp = static_cast<float>(double(cx) - log_z_d);
                        if (lp > 0.0f) lp = 0.0f;
                    }
                } else if (max_posinf) {
                    if (!is_finite_f32(cx) && cx > 0.0f) lp = pos_inf_lp;
                }
            }
        }
        out_chosen_logprobs[row_idx] = lp;
    }

    if (tid < top_k_clamped) {
        int32_t out_id = -1;
        float   out_lp = -INFINITY;
        if (tid < k_eff) {
            out_id = s_top_id[tid];
            const float tv = s_top_val[tid];
            if (max_finite) {
                if (is_finite_f32(tv)) {
                    out_lp = static_cast<float>(double(tv) - log_z_d);
                    if (out_lp > 0.0f) out_lp = 0.0f;
                }
            } else if (max_posinf) {
                if (!is_finite_f32(tv) && tv > 0.0f) out_lp = pos_inf_lp;
            }
        }
        out_top_ids[int64_t(row_idx) * top_k_clamped + tid]      = out_id;
        out_top_logprobs[int64_t(row_idx) * top_k_clamped + tid] = out_lp;
    }
}

// ============================================================================
// 3. In-Place Penalties + Temperature + Exact Radix Top-K / Min-P / Top-P + Softmax
//    - Shared float4 Penalty/Argmax & 1024-Thread Exact Radix Helpers
//    - 1-CTA Exact Radix Kernel (small V or total_rows > 64)
//    - Dynamic CU-Scaled Split-Vocab 4-Stage Pipeline (inline fallback in S3!)
// ============================================================================
__device__ __forceinline__ float apply_penalty_1(
    float x,
    int32_t gcnt, uint32_t seen_bit, bool has_seen,
    bool use_rp, bool use_pp, bool use_fp,
    float rp, float pp, float fp,
    bool& modified
) {
    if (is_nan_f32(x)) { modified = true; return -INFINITY; }
    if (!is_finite_f32(x)) return x;
    if (use_rp) {
        const bool pseen = (gcnt > 0) || (has_seen && (seen_bit != 0u));
        if (pseen) {
            x = (x > 0.0f) ? (x / rp) : (x * rp);
            modified = true;
        }
    }
    if (gcnt > 0) {
        if (use_fp) { x -= fp * float(gcnt); modified = true; }
        if (use_pp) { x -= pp; modified = true; }
    }
    if (is_nan_f32(x)) { x = -INFINITY; modified = true; }
    return x;
}

__device__ __forceinline__ void apply_penalties_and_argmax_range(
    float*          row_logits,
    int32_t         v_start,      // must be multiple of 4
    int32_t         v_end,
    int32_t         tid,
    int32_t         stride_threads,
    const uint32_t* slot_seen,
    const uint16_t* slot_gen,
    const int32_t*  s_la,
    int             n_la,
    bool            use_rp,
    bool            use_pp,
    bool            use_fp,
    float           rp,
    float           pp,
    float           fp,
    float&          best_val,
    int32_t&        best_id
) {
    const bool has_penalties = use_rp || use_pp || use_fp;
    const bool aligned4      = (reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u;
    const bool gen_aligned2  = (slot_gen != nullptr) &&
                               ((reinterpret_cast<uintptr_t>(slot_gen) & 7u) == 0u);
    const int32_t stride4    = stride_threads << 2;

    if (!has_penalties) {
        for (int32_t v0 = v_start + (tid << 2); v0 < v_end; v0 += stride4) {
            float x0, x1, x2, x3;
            load_f32x4_checked(row_logits, v0, v_end, aligned4, x0, x1, x2, x3);
            bool mod = false;
            if (is_nan_f32(x0)) { x0 = -INFINITY; mod = true; }
            if ((v0 + 1 < v_end) && is_nan_f32(x1)) { x1 = -INFINITY; mod = true; }
            if ((v0 + 2 < v_end) && is_nan_f32(x2)) { x2 = -INFINITY; mod = true; }
            if ((v0 + 3 < v_end) && is_nan_f32(x3)) { x3 = -INFINITY; mod = true; }
            if (mod) {
                store_f32x4_checked(row_logits, v0, v_end, aligned4, x0, x1, x2, x3);
            }
            if (x0 > best_val || (x0 == best_val && v0 < best_id)) { best_val = x0; best_id = v0; }
            if ((v0 + 1 < v_end) && (x1 > best_val || (x1 == best_val && (v0 + 1) < best_id))) { best_val = x1; best_id = v0 + 1; }
            if ((v0 + 2 < v_end) && (x2 > best_val || (x2 == best_val && (v0 + 2) < best_id))) { best_val = x2; best_id = v0 + 2; }
            if ((v0 + 3 < v_end) && (x3 > best_val || (x3 == best_val && (v0 + 3) < best_id))) { best_val = x3; best_id = v0 + 3; }
        }
        return;
    }

    const bool has_seen = (slot_seen != nullptr);
    for (int32_t v0 = v_start + (tid << 2); v0 < v_end; v0 += stride4) {
        float x0, x1, x2, x3;
        load_f32x4_checked(row_logits, v0, v_end, aligned4, x0, x1, x2, x3);

        int32_t g0 = 0, g1 = 0, g2 = 0, g3 = 0;
        if (slot_gen != nullptr) {
            if (gen_aligned2 && (v0 + 3 < v_end)) {
                const uint2 gv = *reinterpret_cast<const uint2*>(slot_gen + v0);
                g0 = static_cast<int32_t>(gv.x & 0xFFFFu);
                g1 = static_cast<int32_t>(gv.x >> 16);
                g2 = static_cast<int32_t>(gv.y & 0xFFFFu);
                g3 = static_cast<int32_t>(gv.y >> 16);
            } else {
                g0 = int32_t(slot_gen[v0]);
                if (v0 + 1 < v_end) g1 = int32_t(slot_gen[v0 + 1]);
                if (v0 + 2 < v_end) g2 = int32_t(slot_gen[v0 + 2]);
                if (v0 + 3 < v_end) g3 = int32_t(slot_gen[v0 + 3]);
            }
        }
        if (n_la > 0) {
            for (int i = 0; i < n_la; ++i) {
                const uint32_t d = static_cast<uint32_t>(s_la[i] - v0);
                if (d < 4u) {
                    if (d == 0u)      ++g0;
                    else if (d == 1u) ++g1;
                    else if (d == 2u) ++g2;
                    else              ++g3;
                }
            }
        }

        // Since v0 is a multiple of 4, [v0..v0+3] never crosses a 32-bit word boundary.
        const uint32_t seen_nib = (use_rp && has_seen)
            ? ((slot_seen[v0 >> 5] >> (v0 & 31)) & 0xFu) : 0u;

        bool mod = false;
        x0 = apply_penalty_1(x0, g0, seen_nib & 1u, has_seen, use_rp, use_pp, use_fp, rp, pp, fp, mod);
        if (v0 + 1 < v_end) {
            x1 = apply_penalty_1(x1, g1, seen_nib & 2u, has_seen, use_rp, use_pp, use_fp, rp, pp, fp, mod);
        }
        if (v0 + 2 < v_end) {
            x2 = apply_penalty_1(x2, g2, seen_nib & 4u, has_seen, use_rp, use_pp, use_fp, rp, pp, fp, mod);
        }
        if (v0 + 3 < v_end) {
            x3 = apply_penalty_1(x3, g3, seen_nib & 8u, has_seen, use_rp, use_pp, use_fp, rp, pp, fp, mod);
        }
        if (mod) {
            store_f32x4_checked(row_logits, v0, v_end, aligned4, x0, x1, x2, x3);
        }

        if (x0 > best_val || (x0 == best_val && v0 < best_id)) { best_val = x0; best_id = v0; }
        if ((v0 + 1 < v_end) && (x1 > best_val || (x1 == best_val && (v0 + 1) < best_id))) { best_val = x1; best_id = v0 + 1; }
        if ((v0 + 2 < v_end) && (x2 > best_val || (x2 == best_val && (v0 + 2) < best_id))) { best_val = x2; best_id = v0 + 2; }
        if ((v0 + 3 < v_end) && (x3 > best_val || (x3 == best_val && (v0 + 3) < best_id))) { best_val = x3; best_id = v0 + 3; }
    }
}

struct RadixFilterScalars {
    double   block_sum_f64;
    uint32_t prefix_val;
    uint32_t prefix_mask;
    uint32_t above_cnt;
    uint32_t chosen_cnt;
    uint64_t cum_w_above_fp;
    uint32_t chunk_ties;
    int32_t  done;
};

__device__ __forceinline__ void block_radix_filter_softmax_1024(
    float*                         row_logits,
    const SybilaSlotSamplingDesc&  desc,
    float                          max_logit,
    int32_t                        argmax_id,
    int32_t                        vocab_size,
    double*                        s_wave_sum,
    uint32_t*                      s_wave_u32,
    uint32_t*                      s_wave_off,
    uint32_t*                      s_hist,
    unsigned long long*            s_wsum_fp,
    RadixFilterScalars&            sc
) {
    constexpr double kFpScale    = 17592186044416.0; // 2^44
    constexpr double kInvFpScale = 1.0 / kFpScale;   // 2^-44 exact
    constexpr int    kWaves      = core::kWavesPerBlock<1024>;

    const int  tid      = int(threadIdx.x);
    const int  wave     = tid >> core::kWarpShift;
    const int  lane     = tid & core::kWarpMask;
    const bool aligned4 = (reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u;

    if (desc.top_k >= 1 && desc.top_k < vocab_size) {
        if (desc.top_k == 1) {
            for (int base = 0; base < vocab_size; base += 4096) {
                const int v0 = base + (tid << 2);
                if (v0 < vocab_size) {
                    store_f32x4_checked(
                        row_logits, v0, vocab_size, aligned4,
                        (v0     == argmax_id) ? 1.0f : 0.0f,
                        (v0 + 1 == argmax_id) ? 1.0f : 0.0f,
                        (v0 + 2 == argmax_id) ? 1.0f : 0.0f,
                        (v0 + 3 == argmax_id) ? 1.0f : 0.0f);
                }
            }
            return;
        }
        const uint32_t target_k = static_cast<uint32_t>(desc.top_k);
        if (tid == 0) { sc.prefix_val = 0u; sc.prefix_mask = 0u; sc.above_cnt = 0u; sc.done = 0; }
        __syncthreads();
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            if (tid < 256) s_hist[tid] = 0u;
            __syncthreads();
            const uint32_t pmask = sc.prefix_mask, pval = sc.prefix_val;
            for (int base = 0; base < vocab_size; base += 4096) {
                const int v0 = base + (tid << 2);
                if (v0 < vocab_size) {
                    float x0, x1, x2, x3;
                    load_f32x4_checked(row_logits, v0, vocab_size, aligned4, x0, x1, x2, x3);
                    const uint32_t k0 = f32_to_ordered_u32(x0);
                    if ((k0 & pmask) == pval) atomicAdd(&s_hist[(k0 >> shift) & 0xFFu], 1u);
                    if (v0 + 1 < vocab_size) {
                        const uint32_t k1 = f32_to_ordered_u32(x1);
                        if ((k1 & pmask) == pval) atomicAdd(&s_hist[(k1 >> shift) & 0xFFu], 1u);
                    }
                    if (v0 + 2 < vocab_size) {
                        const uint32_t k2 = f32_to_ordered_u32(x2);
                        if ((k2 & pmask) == pval) atomicAdd(&s_hist[(k2 >> shift) & 0xFFu], 1u);
                    }
                    if (v0 + 3 < vocab_size) {
                        const uint32_t k3 = f32_to_ordered_u32(x3);
                        if ((k3 & pmask) == pval) atomicAdd(&s_hist[(k3 >> shift) & 0xFFu], 1u);
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = sc.above_cnt, chosen_b = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = s_hist[b];
                    if (acc + c >= target_k) { chosen_b = static_cast<uint32_t>(b); break; }
                    acc += c;
                }
                sc.above_cnt   = acc;
                sc.prefix_val  = pval | (chosen_b << shift);
                sc.prefix_mask = pmask | (0xFFu << shift);
                sc.done        = (s_hist[chosen_b] <= 1u) ? 1 : 0;
            }
            __syncthreads();
            if (sc.done) break;
        }

        const uint32_t final_val    = sc.prefix_val;
        const uint32_t final_mask   = sc.prefix_mask;
        const uint32_t ties_allowed = (target_k > sc.above_cnt) ? (target_k - sc.above_cnt) : 0u;
        uint32_t ties_kept_so_far   = 0u;

        for (int base = 0; base < vocab_size; base += 4096) {
            const int v0 = base + (tid << 2);
            float x0 = -INFINITY, x1 = -INFINITY, x2 = -INFINITY, x3 = -INFINITY;
            bool a0 = false, a1 = false, a2 = false, a3 = false;
            bool t0 = false, t1 = false, t2 = false, t3 = false;
            if (v0 < vocab_size) {
                load_f32x4_checked(row_logits, v0, vocab_size, aligned4, x0, x1, x2, x3);
                const uint32_t m0 = f32_to_ordered_u32(x0) & final_mask;
                a0 = (m0 > final_val); t0 = (m0 == final_val);
                if (v0 + 1 < vocab_size) {
                    const uint32_t m1 = f32_to_ordered_u32(x1) & final_mask;
                    a1 = (m1 > final_val); t1 = (m1 == final_val);
                }
                if (v0 + 2 < vocab_size) {
                    const uint32_t m2 = f32_to_ordered_u32(x2) & final_mask;
                    a2 = (m2 > final_val); t2 = (m2 == final_val);
                }
                if (v0 + 3 < vocab_size) {
                    const uint32_t m3 = f32_to_ordered_u32(x3) & final_mask;
                    a3 = (m3 > final_val); t3 = (m3 == final_val);
                }
            }
            const uint32_t my_ties = uint32_t(t0) + uint32_t(t1) + uint32_t(t2) + uint32_t(t3);
            uint32_t lane_exc = 0u, wave_cnt = 0u;
            if (__ballot(my_ties != 0u) != 0ULL) {
                const uint32_t incl = warp_inclusive_scan_u32(my_ties, lane);
                lane_exc = incl - my_ties;
                wave_cnt = static_cast<uint32_t>(__shfl(static_cast<int>(incl), core::kWarpMask, core::kWarpSize));
            }
            if (lane == 0) s_wave_u32[wave] = wave_cnt;
            __syncthreads();
            if (tid == 0) {
                uint32_t run = 0u;
                #pragma unroll
                for (int w = 0; w < kWaves; ++w) { s_wave_off[w] = run; run += s_wave_u32[w]; }
                sc.chunk_ties = run;
            }
            __syncthreads();
            if (v0 < vocab_size) {
                uint32_t rank = ties_kept_so_far + s_wave_off[wave] + lane_exc;
                bool mod = false;
                if (!(a0 || (t0 && rank < ties_allowed))) { x0 = -INFINITY; mod = true; }
                if (t0) ++rank;
                if (v0 + 1 < vocab_size) {
                    if (!(a1 || (t1 && rank < ties_allowed))) { x1 = -INFINITY; mod = true; }
                    if (t1) ++rank;
                }
                if (v0 + 2 < vocab_size) {
                    if (!(a2 || (t2 && rank < ties_allowed))) { x2 = -INFINITY; mod = true; }
                    if (t2) ++rank;
                }
                if (v0 + 3 < vocab_size) {
                    if (!(a3 || (t3 && rank < ties_allowed))) { x3 = -INFINITY; mod = true; }
                }
                if (mod) {
                    store_f32x4_checked(row_logits, v0, vocab_size, aligned4, x0, x1, x2, x3);
                }
            }
            ties_kept_so_far += sc.chunk_ties;
        }
    }

    const bool  use_min_p     = (is_finite_f32(desc.min_p) && desc.min_p > 0.0f);
    const float min_p_clamped = use_min_p ? fminf(desc.min_p, 1.0f) : 0.0f;
    const float min_p_log_cut = use_min_p ? (logf(min_p_clamped) - 1e-3f) : -INFINITY;
    const float temp          = desc.temperature;

    auto eval_w = [&](float x, int32_t v) -> float {
        if (!is_finite_f32(x)) return 0.0f;
        if (v == argmax_id) return 1.0f;
        const float z = (x - max_logit) / temp;
        if (!use_min_p || z >= min_p_log_cut) {
            const float ew = expf(z);
            if (!use_min_p || ew >= min_p_clamped) return ew;
        }
        return 0.0f;
    };

    double local_sum_w = 0.0;
    for (int base = 0; base < vocab_size; base += 4096) {
        const int v0 = base + (tid << 2);
        if (v0 < vocab_size) {
            float x0, x1, x2, x3;
            load_f32x4_checked(row_logits, v0, vocab_size, aligned4, x0, x1, x2, x3);
            const float w0 = eval_w(x0, v0);
            const float w1 = (v0 + 1 < vocab_size) ? eval_w(x1, v0 + 1) : 0.0f;
            const float w2 = (v0 + 2 < vocab_size) ? eval_w(x2, v0 + 2) : 0.0f;
            const float w3 = (v0 + 3 < vocab_size) ? eval_w(x3, v0 + 3) : 0.0f;
            store_f32x4_checked(row_logits, v0, vocab_size, aligned4, w0, w1, w2, w3);
            local_sum_w += double(w0);
            local_sum_w += double(w1);
            local_sum_w += double(w2);
            local_sum_w += double(w3);
        }
    }
    double sum_w = block_sum_1024_f64(local_sum_w, s_wave_sum, &sc.block_sum_f64);
    if (sum_w <= 0.0 || !is_finite_f64(sum_w)) {
        if (tid == 0) row_logits[argmax_id] = 1.0f;
        sum_w = 1.0;
        __syncthreads();
    }

    if (is_finite_f32(desc.top_p) && desc.top_p > 0.0f && desc.top_p < 1.0f) {
        const double   target_w    = double(desc.top_p) * sum_w;
        const uint64_t target_w_fp = static_cast<uint64_t>(ceil(target_w * kFpScale));

        if (tid == 0) {
            sc.prefix_val = 0u; sc.prefix_mask = 0u; sc.above_cnt = 0u;
            sc.chosen_cnt = 0u; sc.cum_w_above_fp = 0ull; sc.done = 0;
        }
        __syncthreads();

        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            if (tid < 256) { s_hist[tid] = 0u; s_wsum_fp[tid] = 0ull; }
            __syncthreads();
            const uint32_t pmask = sc.prefix_mask, pval = sc.prefix_val;
            auto hist_w = [&](float w) {
                if (w > 0.0f) {
                    const uint32_t wu = __builtin_bit_cast(uint32_t, w);
                    if ((wu & pmask) == pval) {
                        const uint32_t bin = (wu >> shift) & 0xFFu;
                        const unsigned long long w_fp = static_cast<unsigned long long>(double(w) * kFpScale + 0.5);
                        atomicAdd(&s_hist[bin], 1u);
                        if (w_fp != 0ull) atomicAdd(&s_wsum_fp[bin], w_fp);
                    }
                }
            };
            for (int base = 0; base < vocab_size; base += 4096) {
                const int v0 = base + (tid << 2);
                if (v0 < vocab_size) {
                    float w0, w1, w2, w3;
                    load_f32x4_checked(row_logits, v0, vocab_size, aligned4, w0, w1, w2, w3);
                    hist_w(w0);
                    if (v0 + 1 < vocab_size) hist_w(w1);
                    if (v0 + 2 < vocab_size) hist_w(w2);
                    if (v0 + 3 < vocab_size) hist_w(w3);
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint64_t acc_w = sc.cum_w_above_fp, last_acc_w = acc_w;
                uint32_t acc_c = sc.above_cnt,      last_acc_c = acc_c;
                int chosen_b = -1, last_nonempty_b = -1;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = s_hist[b];
                    if (c == 0u) continue;
                    const uint64_t bw = static_cast<uint64_t>(s_wsum_fp[b]);
                    last_nonempty_b = b; last_acc_w = acc_w; last_acc_c = acc_c;
                    if ((acc_w + bw >= target_w_fp) && (acc_c + c >= 1u)) { chosen_b = b; break; }
                    acc_w += bw; acc_c += c;
                }
                if (chosen_b < 0) {
                    chosen_b = (last_nonempty_b >= 0) ? last_nonempty_b : 0;
                    acc_w = last_acc_w; acc_c = last_acc_c;
                }
                sc.cum_w_above_fp = acc_w;
                sc.above_cnt      = acc_c;
                sc.chosen_cnt     = s_hist[chosen_b];
                sc.prefix_val     = pval | (static_cast<uint32_t>(chosen_b) << shift);
                sc.prefix_mask    = pmask | (0xFFu << shift);
                sc.done           = (s_hist[chosen_b] <= 1u) ? 1 : 0;
            }
            __syncthreads();
            if (sc.done) break;
        }

        const uint32_t final_val      = sc.prefix_val;
        const uint32_t final_mask     = sc.prefix_mask;
        const uint32_t cum_cnt_above  = sc.above_cnt;
        const uint32_t chosen_bin_cnt = sc.chosen_cnt;
        const uint64_t cum_w_above_fp = sc.cum_w_above_fp;

        uint32_t ties_needed = 1u;
        if (!sc.done) {
            const double   tau    = double(__builtin_bit_cast(float, final_val));
            const uint64_t tau_fp = static_cast<uint64_t>(tau * kFpScale + 0.5);
            if (cum_cnt_above > 0u && cum_w_above_fp >= target_w_fp) {
                ties_needed = 0u;
            } else {
                const uint64_t rem_fp = (target_w_fp > cum_w_above_fp) ? (target_w_fp - cum_w_above_fp) : 0ull;
                if (tau_fp > 0ull) {
                    const uint64_t need = (rem_fp == 0ull) ? 1ull : ((rem_fp + tau_fp - 1ull) / tau_fp);
                    ties_needed = (need > uint64_t(chosen_bin_cnt)) ? chosen_bin_cnt : static_cast<uint32_t>(need);
                } else {
                    const double cum_w_above = double(cum_w_above_fp) * kInvFpScale;
                    const double rem    = (target_w > cum_w_above) ? (target_w - cum_w_above) : 0.0;
                    const double need_d = (tau > 0.0) ? ceil(rem / tau) : 1.0;
                    ties_needed = (need_d >= double(chosen_bin_cnt)) ? chosen_bin_cnt : static_cast<uint32_t>(need_d);
                }
                if (ties_needed < 1u) ties_needed = 1u;
            }
        }

        uint32_t ties_kept_so_far = 0u;
        double   local_final_sum  = 0.0;
        for (int base = 0; base < vocab_size; base += 4096) {
            const int v0 = base + (tid << 2);
            float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
            bool a0 = false, a1 = false, a2 = false, a3 = false;
            bool t0 = false, t1 = false, t2 = false, t3 = false;
            if (v0 < vocab_size) {
                load_f32x4_checked(row_logits, v0, vocab_size, aligned4, w0, w1, w2, w3);
                if (w0 > 0.0f) { const uint32_t wm = __builtin_bit_cast(uint32_t, w0) & final_mask; a0 = (wm > final_val); t0 = (wm == final_val); }
                if ((v0 + 1 < vocab_size) && w1 > 0.0f) { const uint32_t wm = __builtin_bit_cast(uint32_t, w1) & final_mask; a1 = (wm > final_val); t1 = (wm == final_val); }
                if ((v0 + 2 < vocab_size) && w2 > 0.0f) { const uint32_t wm = __builtin_bit_cast(uint32_t, w2) & final_mask; a2 = (wm > final_val); t2 = (wm == final_val); }
                if ((v0 + 3 < vocab_size) && w3 > 0.0f) { const uint32_t wm = __builtin_bit_cast(uint32_t, w3) & final_mask; a3 = (wm > final_val); t3 = (wm == final_val); }
            }
            const uint32_t my_ties = uint32_t(t0) + uint32_t(t1) + uint32_t(t2) + uint32_t(t3);
            uint32_t lane_exc = 0u, wave_cnt = 0u;
            if (__ballot(my_ties != 0u) != 0ULL) {
                const uint32_t incl = warp_inclusive_scan_u32(my_ties, lane);
                lane_exc = incl - my_ties;
                wave_cnt = static_cast<uint32_t>(__shfl(static_cast<int>(incl), core::kWarpMask, core::kWarpSize));
            }
            if (lane == 0) s_wave_u32[wave] = wave_cnt;
            __syncthreads();
            if (tid == 0) {
                uint32_t run = 0u;
                #pragma unroll
                for (int wi = 0; wi < kWaves; ++wi) { s_wave_off[wi] = run; run += s_wave_u32[wi]; }
                sc.chunk_ties = run;
            }
            __syncthreads();
            if (v0 < vocab_size) {
                uint32_t rank = ties_kept_so_far + s_wave_off[wave] + lane_exc;
                bool mod = false;
                if (a0 || (t0 && rank < ties_needed)) local_final_sum += double(w0);
                else if (w0 > 0.0f) { w0 = 0.0f; mod = true; }
                if (t0) ++rank;

                if (v0 + 1 < vocab_size) {
                    if (a1 || (t1 && rank < ties_needed)) local_final_sum += double(w1);
                    else if (w1 > 0.0f) { w1 = 0.0f; mod = true; }
                    if (t1) ++rank;
                }
                if (v0 + 2 < vocab_size) {
                    if (a2 || (t2 && rank < ties_needed)) local_final_sum += double(w2);
                    else if (w2 > 0.0f) { w2 = 0.0f; mod = true; }
                    if (t2) ++rank;
                }
                if (v0 + 3 < vocab_size) {
                    if (a3 || (t3 && rank < ties_needed)) local_final_sum += double(w3);
                    else if (w3 > 0.0f) { w3 = 0.0f; mod = true; }
                }
                if (mod) {
                    store_f32x4_checked(row_logits, v0, vocab_size, aligned4, w0, w1, w2, w3);
                }
            }
            ties_kept_so_far += sc.chunk_ties;
        }
        double final_sum_w = block_sum_1024_f64(local_final_sum, s_wave_sum, &sc.block_sum_f64);
        if (final_sum_w <= 0.0 || !is_finite_f64(final_sum_w)) {
            if (tid == 0) row_logits[argmax_id] = 1.0f;
            final_sum_w = 1.0;
            __syncthreads();
        }
        sum_w = final_sum_w;
    }

    if (sum_w <= 0.0 || !is_finite_f64(sum_w)) {
        for (int base = 0; base < vocab_size; base += 4096) {
            const int v0 = base + (tid << 2);
            if (v0 < vocab_size) {
                store_f32x4_checked(
                    row_logits, v0, vocab_size, aligned4,
                    (v0     == argmax_id) ? 1.0f : 0.0f,
                    (v0 + 1 == argmax_id) ? 1.0f : 0.0f,
                    (v0 + 2 == argmax_id) ? 1.0f : 0.0f,
                    (v0 + 3 == argmax_id) ? 1.0f : 0.0f);
            }
        }
        return;
    }
    const double inv_sum = 1.0 / sum_w;
    for (int base = 0; base < vocab_size; base += 4096) {
        const int v0 = base + (tid << 2);
        if (v0 < vocab_size) {
            float w0, w1, w2, w3;
            load_f32x4_checked(row_logits, v0, vocab_size, aligned4, w0, w1, w2, w3);
            const float p0 = (w0 > 0.0f) ? static_cast<float>(double(w0) * inv_sum) : 0.0f;
            const float p1 = (w1 > 0.0f) ? static_cast<float>(double(w1) * inv_sum) : 0.0f;
            const float p2 = (w2 > 0.0f) ? static_cast<float>(double(w2) * inv_sum) : 0.0f;
            const float p3 = (w3 > 0.0f) ? static_cast<float>(double(w3) * inv_sum) : 0.0f;
            store_f32x4_checked(row_logits, v0, vocab_size, aligned4, p0, p1, p2, p3);
        }
    }
}

__global__ __launch_bounds__(1024, 1)
void apply_penalties_and_filter_probs_kernel(
    float*                        __restrict__ full_logits_f32,
    int32_t*                      __restrict__ out_argmax,
    const uint32_t*               __restrict__ prompt_seen_bits,
    const uint16_t*               __restrict__ gen_token_counts,
    const SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*                __restrict__ req_slots,
    const int32_t*                __restrict__ lookahead_ids,
    int32_t lookahead_stride,
    int32_t lookahead_offset,
    int32_t fixed_lookahead_n,
    int32_t rows_per_req,
    int32_t vocab_size
) {
    constexpr int kWaves = core::kWavesPerBlock<1024>;

    const int tid     = int(threadIdx.x);
    const int wave    = tid >> core::kWarpShift;
    const int lane    = tid & core::kWarpMask;
    const int row_idx = int(blockIdx.x);
    const int r       = row_idx / rows_per_req;
    const int j       = row_idx - r * rows_per_req;

    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;
    const SybilaSlotSamplingDesc desc = slot_descs[req_slot];

    float* row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const int64_t seen_words = int64_t((vocab_size + 31) >> 5);
    const uint32_t* slot_seen = (prompt_seen_bits != nullptr)
        ? (prompt_seen_bits + int64_t(req_slot) * seen_words) : nullptr;
    const uint16_t* slot_gen  = (gen_token_counts != nullptr)
        ? (gen_token_counts + int64_t(req_slot) * vocab_size) : nullptr;

    __shared__ int32_t            s_la[16];
    __shared__ float              s_wave_val[kWaves];
    __shared__ int32_t            s_wave_id[kWaves];
    __shared__ double             s_wave_sum[kWaves];
    __shared__ uint32_t           s_wave_u32[kWaves];
    __shared__ uint32_t           s_wave_off[kWaves];
    __shared__ uint32_t           s_hist[256];
    __shared__ unsigned long long s_wsum_fp[256];
    __shared__ float              s_max_logit;
    __shared__ int32_t            s_argmax_id;
    __shared__ RadixFilterScalars s_sc;

    int n_la = 0;
    if (lookahead_ids != nullptr) {
        n_la = (fixed_lookahead_n < 0) ? j : fixed_lookahead_n;
        if (n_la < 0)  n_la = 0;
        if (n_la > 16) n_la = 16;
    }
    if (tid < n_la) s_la[tid] = lookahead_ids[int64_t(r) * lookahead_stride + lookahead_offset + tid];
    __syncthreads();

    const float rp = desc.repetition_penalty;
    const float pp = desc.presence_penalty;
    const float fp = desc.frequency_penalty;
    const bool use_rp = (is_finite_f32(rp) && rp > 0.0f && rp != 1.0f);
    const bool use_pp = (is_finite_f32(pp) && pp != 0.0f);
    const bool use_fp = (is_finite_f32(fp) && fp != 0.0f);

    float   best_val = -INFINITY;
    int32_t best_id  = 0x7FFFFFFF;
    apply_penalties_and_argmax_range(
        row_logits, 0, vocab_size, tid, 1024,
        slot_seen, slot_gen, s_la, n_la,
        use_rp, use_pp, use_fp, rp, pp, fp,
        best_val, best_id);

    warp_argmax_f32(best_val, best_id);
    if (lane == 0) { s_wave_val[wave] = best_val; s_wave_id[wave] = best_id; }
    __syncthreads();

    if (tid == 0) {
        float bv = s_wave_val[0]; int32_t bi = s_wave_id[0];
        #pragma unroll
        for (int w = 1; w < kWaves; ++w) {
            if (s_wave_val[w] > bv || (s_wave_val[w] == bv && s_wave_id[w] < bi)) {
                bv = s_wave_val[w]; bi = s_wave_id[w];
            }
        }
        if (bi < 0 || bi >= vocab_size) bi = 0;
        s_max_logit = bv; s_argmax_id = bi;
        if (out_argmax != nullptr) out_argmax[row_idx] = bi;
    }
    __syncthreads();

    const float   max_logit = s_max_logit;
    const int32_t argmax_id = s_argmax_id;

    if (!is_finite_f32(desc.temperature) || desc.temperature <= 0.0f || desc.temperature < 1e-6f) return;

    if (!is_finite_f32(max_logit)) {
        const bool aligned4 = (reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u;
        for (int base = 0; base < vocab_size; base += 4096) {
            const int v0 = base + (tid << 2);
            if (v0 < vocab_size) {
                store_f32x4_checked(
                    row_logits, v0, vocab_size, aligned4,
                    (v0     == argmax_id) ? 1.0f : 0.0f,
                    (v0 + 1 == argmax_id) ? 1.0f : 0.0f,
                    (v0 + 2 == argmax_id) ? 1.0f : 0.0f,
                    (v0 + 3 == argmax_id) ? 1.0f : 0.0f);
            }
        }
        return;
    }

    block_radix_filter_softmax_1024(
        row_logits, desc, max_logit, argmax_id, vocab_size,
        s_wave_sum, s_wave_u32, s_wave_off, s_hist, s_wsum_fp, s_sc);
}

// ---- Dynamic CU-Scaled Split-Vocab 4-Stage Pipeline (Wave32 + Wave64 Safe) ----
constexpr int kMaxSplitCtas = 64;
constexpr int kMaxSplitRows = 64;
constexpr int kMaxCands     = 4096;

__device__ float    g_sp_chunk_max[kMaxSplitRows][kMaxSplitCtas];
__device__ int32_t  g_sp_chunk_argmax[kMaxSplitRows][kMaxSplitCtas];
__device__ double   g_sp_chunk_sum_w[kMaxSplitRows][kMaxSplitCtas];
__device__ double   g_sp_chunk_cand_w[kMaxSplitRows][kMaxSplitCtas];
__device__ float    g_sp_row_max[kMaxSplitRows];
__device__ int32_t  g_sp_row_argmax[kMaxSplitRows];
__device__ double   g_sp_row_inv_sum[kMaxSplitRows];
__device__ uint32_t g_sp_cand_cnt[kMaxSplitRows];
__device__ uint32_t g_sp_cand_overflow[kMaxSplitRows];
__device__ uint32_t g_sp_out_cnt[kMaxSplitRows];
__device__ int32_t  g_sp_row_mode[kMaxSplitRows];
__device__ uint64_t g_sp_cand_keys[kMaxSplitRows][kMaxCands];
__device__ float    g_sp_cand_probs[kMaxSplitRows][kMaxCands];

__device__ __forceinline__ int32_t split_chunk_size(int32_t vocab_size, int32_t split_ctas) {
    const int32_t raw = (vocab_size + split_ctas - 1) / split_ctas;
    return (raw + 3) & ~3; // multiple of 4 floats -> 16B chunk start alignment
}

inline int32_t choose_split_ctas(int32_t total_rows, int32_t vocab_size) {
    const int cus = query_device_cu_count();
    int32_t target = (cus + total_rows - 1) / total_rows;
    if (target < 8) target = 8;
    if (target > kMaxSplitCtas) target = kMaxSplitCtas;
    const int32_t max_by_v = vocab_size / 2048;
    if (max_by_v < target) target = max_by_v;
    if (target < 1) target = 1;
    return target;
}

__global__ __launch_bounds__(256)
void filter_s1_penalties_max_kernel(
    float*                        __restrict__ full_logits_f32,
    const uint32_t*               __restrict__ prompt_seen_bits,
    const uint16_t*               __restrict__ gen_token_counts,
    const SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*                __restrict__ req_slots,
    const int32_t*                __restrict__ lookahead_ids,
    int32_t lookahead_stride, int32_t lookahead_offset, int32_t fixed_lookahead_n,
    int32_t rows_per_req, int32_t vocab_size, int32_t split_ctas
) {
    constexpr int kWaves = core::kWavesPerBlock<256>;
    const int tid     = int(threadIdx.x);
    const int wave    = tid >> core::kWarpShift;
    const int lane    = tid & core::kWarpMask;
    const int row_idx = int(blockIdx.x);
    const int chunk   = int(blockIdx.y);
    const int r       = row_idx / rows_per_req;
    const int j       = row_idx - r * rows_per_req;

    if (chunk == 0 && tid == 0) {
        g_sp_cand_cnt[row_idx]      = 0u;
        g_sp_cand_overflow[row_idx] = 0u;
        g_sp_out_cnt[row_idx]       = 0u;
        g_sp_row_mode[row_idx]      = 0;
    }

    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;
    const SybilaSlotSamplingDesc desc = slot_descs[req_slot];

    float* row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const int64_t seen_words = int64_t((vocab_size + 31) >> 5);
    const uint32_t* slot_seen = (prompt_seen_bits != nullptr)
        ? (prompt_seen_bits + int64_t(req_slot) * seen_words) : nullptr;
    const uint16_t* slot_gen  = (gen_token_counts != nullptr)
        ? (gen_token_counts + int64_t(req_slot) * vocab_size) : nullptr;

    __shared__ int32_t s_la[16];
    __shared__ float   s_wv[kWaves];
    __shared__ int32_t s_wi[kWaves];

    int n_la = 0;
    if (lookahead_ids != nullptr) {
        n_la = (fixed_lookahead_n < 0) ? j : fixed_lookahead_n;
        if (n_la < 0)  n_la = 0;
        if (n_la > 16) n_la = 16;
    }
    if (tid < n_la) s_la[tid] = lookahead_ids[int64_t(r) * lookahead_stride + lookahead_offset + tid];
    __syncthreads();

    const float rp = desc.repetition_penalty;
    const float pp = desc.presence_penalty;
    const float fp = desc.frequency_penalty;
    const bool use_rp = (is_finite_f32(rp) && rp > 0.0f && rp != 1.0f);
    const bool use_pp = (is_finite_f32(pp) && pp != 0.0f);
    const bool use_fp = (is_finite_f32(fp) && fp != 0.0f);

    const int chunk_sz = split_chunk_size(vocab_size, split_ctas);
    const int v0_chunk = chunk * chunk_sz;
    const int v1       = min(vocab_size, v0_chunk + chunk_sz);

    float   best_val = -INFINITY;
    int32_t best_id  = 0x7FFFFFFF;
    if (v0_chunk < v1) {
        apply_penalties_and_argmax_range(
            row_logits, v0_chunk, v1, tid, 256,
            slot_seen, slot_gen, s_la, n_la,
            use_rp, use_pp, use_fp, rp, pp, fp,
            best_val, best_id);
    }

    warp_argmax_f32(best_val, best_id);
    if (lane == 0) { s_wv[wave] = best_val; s_wi[wave] = best_id; }
    __syncthreads();

    if (tid == 0) {
        float bv = s_wv[0]; int32_t bi = s_wi[0];
        #pragma unroll
        for (int w = 1; w < kWaves; ++w) {
            if (s_wv[w] > bv || (s_wv[w] == bv && s_wi[w] < bi)) { bv = s_wv[w]; bi = s_wi[w]; }
        }
        g_sp_chunk_max[row_idx][chunk]    = bv;
        g_sp_chunk_argmax[row_idx][chunk] = bi;
    }
}

__global__ __launch_bounds__(256)
void filter_s2_compact_softmax_kernel(
    float*                        __restrict__ full_logits_f32,
    int32_t*                      __restrict__ out_argmax,
    const SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*                __restrict__ req_slots,
    int32_t rows_per_req, int32_t vocab_size, int32_t split_ctas
) {
    constexpr int kWaves = core::kWavesPerBlock<256>;
    const int tid     = int(threadIdx.x);
    const int wave    = tid >> core::kWarpShift;
    const int lane    = tid & core::kWarpMask;
    const int row_idx = int(blockIdx.x);
    const int chunk   = int(blockIdx.y);
    const int r       = row_idx / rows_per_req;

    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;
    const SybilaSlotSamplingDesc desc = slot_descs[req_slot];

    __shared__ float    s_max;
    __shared__ int32_t  s_argmax;
    __shared__ double   s_wsum[kWaves];
    __shared__ double   s_csum[kWaves];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_w_u32[kWaves];
    __shared__ uint32_t s_w_off[kWaves];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ uint32_t s_above_cnt;
    __shared__ uint32_t s_chunk_ties;
    __shared__ int32_t  s_done;

    // Loop handles both Wave32 (when split_ctas > 32) and Wave64 (1 iter for <= 64).
    if (wave == 0) {
        float   mv = -INFINITY;
        int32_t mi = 0x7FFFFFFF;
        for (int c = lane; c < split_ctas; c += core::kWarpSize) {
            const float   cv = g_sp_chunk_max[row_idx][c];
            const int32_t ci = g_sp_chunk_argmax[row_idx][c];
            if (cv > mv || (cv == mv && ci < mi)) { mv = cv; mi = ci; }
        }
        warp_argmax_f32(mv, mi);
        if (lane == 0) {
            if (mi < 0 || mi >= vocab_size) mi = 0;
            s_max = mv; s_argmax = mi;
            if (chunk == 0) {
                g_sp_row_max[row_idx]    = mv;
                g_sp_row_argmax[row_idx] = mi;
                if (out_argmax != nullptr) out_argmax[row_idx] = mi;
            }
        }
    }
    __syncthreads();

    const float   max_logit = s_max;
    const int32_t argmax_id = s_argmax;
    const float   temp      = desc.temperature;
    if (!is_finite_f32(temp) || temp <= 0.0f || temp < 1e-6f) return;

    float* row_logits   = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const bool aligned4 = (reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u;
    const int chunk_sz  = split_chunk_size(vocab_size, split_ctas);
    const int v0_chunk  = chunk * chunk_sz;
    const int v1        = min(vocab_size, v0_chunk + chunk_sz);

    if (!is_finite_f32(max_logit) || desc.top_k == 1) {
        for (int v0 = v0_chunk + (tid << 2); v0 < v1; v0 += 1024) {
            store_f32x4_checked(
                row_logits, v0, v1, aligned4,
                (v0     == argmax_id) ? 1.0f : 0.0f,
                (v0 + 1 == argmax_id) ? 1.0f : 0.0f,
                (v0 + 2 == argmax_id) ? 1.0f : 0.0f,
                (v0 + 3 == argmax_id) ? 1.0f : 0.0f);
        }
        return;
    }

    const bool  use_top_k     = (desc.top_k >= 1 && desc.top_k < vocab_size);
    const bool  use_min_p     = (is_finite_f32(desc.min_p) && desc.min_p > 0.0f);
    const float min_p_clamped = use_min_p ? fminf(desc.min_p, 1.0f) : 0.0f;
    const float min_p_log_cut = use_min_p ? (logf(min_p_clamped) - 1e-3f) : -INFINITY;
    const bool  use_top_p     = (is_finite_f32(desc.top_p) && desc.top_p > 0.0f && desc.top_p < 1.0f);

    if (!use_top_k && !use_min_p && !use_top_p) {
        double local_sum = 0.0;
        for (int v0 = v0_chunk + (tid << 2); v0 < v1; v0 += 1024) {
            float x0, x1, x2, x3;
            load_f32x4_checked(row_logits, v0, v1, aligned4, x0, x1, x2, x3);
            const float w0 = is_finite_f32(x0) ? ((v0 == argmax_id) ? 1.0f : expf((x0 - max_logit) / temp)) : 0.0f;
            const float w1 = ((v0 + 1 < v1) && is_finite_f32(x1)) ? ((v0 + 1 == argmax_id) ? 1.0f : expf((x1 - max_logit) / temp)) : 0.0f;
            const float w2 = ((v0 + 2 < v1) && is_finite_f32(x2)) ? ((v0 + 2 == argmax_id) ? 1.0f : expf((x2 - max_logit) / temp)) : 0.0f;
            const float w3 = ((v0 + 3 < v1) && is_finite_f32(x3)) ? ((v0 + 3 == argmax_id) ? 1.0f : expf((x3 - max_logit) / temp)) : 0.0f;
            store_f32x4_checked(row_logits, v0, v1, aligned4, w0, w1, w2, w3);
            local_sum += double(w0);
            local_sum += double(w1);
            local_sum += double(w2);
            local_sum += double(w3);
        }
        local_sum = warp_sum_f64(local_sum);
        if (lane == 0) s_wsum[wave] = local_sum;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            #pragma unroll
            for (int w = 0; w < kWaves; ++w) tot += s_wsum[w];
            g_sp_chunk_sum_w[row_idx][chunk] = tot;
            if (chunk == 0) g_sp_row_mode[row_idx] = 2;
        }
        return;
    }

    if (use_top_k && (int64_t(desc.top_k) * int64_t(split_ctas) <= int64_t(kMaxCands))) {
        const int n_elem = max(0, v1 - v0_chunk);
        const uint32_t local_k = static_cast<uint32_t>(min(desc.top_k, n_elem));
        if (local_k > 0u) {
            if (tid == 0) { s_prefix_val = 0u; s_prefix_mask = 0u; s_above_cnt = 0u; s_done = 0; }
            __syncthreads();
            for (int pass = 0; pass < 4; ++pass) {
                const int shift = 24 - pass * 8;
                s_hist[tid] = 0u;
                __syncthreads();
                const uint32_t pmask = s_prefix_mask, pval = s_prefix_val;
                for (int v0 = v0_chunk + (tid << 2); v0 < v1; v0 += 1024) {
                    float x0, x1, x2, x3;
                    load_f32x4_checked(row_logits, v0, v1, aligned4, x0, x1, x2, x3);
                    const uint32_t k0 = f32_to_ordered_u32(x0);
                    if ((k0 & pmask) == pval) atomicAdd(&s_hist[(k0 >> shift) & 0xFFu], 1u);
                    if (v0 + 1 < v1) {
                        const uint32_t k1 = f32_to_ordered_u32(x1);
                        if ((k1 & pmask) == pval) atomicAdd(&s_hist[(k1 >> shift) & 0xFFu], 1u);
                    }
                    if (v0 + 2 < v1) {
                        const uint32_t k2 = f32_to_ordered_u32(x2);
                        if ((k2 & pmask) == pval) atomicAdd(&s_hist[(k2 >> shift) & 0xFFu], 1u);
                    }
                    if (v0 + 3 < v1) {
                        const uint32_t k3 = f32_to_ordered_u32(x3);
                        if ((k3 & pmask) == pval) atomicAdd(&s_hist[(k3 >> shift) & 0xFFu], 1u);
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    uint32_t acc = s_above_cnt, chosen_b = 0u;
                    for (int b = 255; b >= 0; --b) {
                        const uint32_t c = s_hist[b];
                        if (acc + c >= local_k) { chosen_b = static_cast<uint32_t>(b); break; }
                        acc += c;
                    }
                    s_above_cnt   = acc;
                    s_prefix_val  = pval | (chosen_b << shift);
                    s_prefix_mask = pmask | (0xFFu << shift);
                    s_done        = (s_hist[chosen_b] <= 1u) ? 1 : 0;
                }
                __syncthreads();
                if (s_done) break;
            }

            const uint32_t final_val    = s_prefix_val;
            const uint32_t final_mask   = s_prefix_mask;
            const uint32_t ties_allowed = (local_k > s_above_cnt) ? (local_k - s_above_cnt) : 0u;
            uint32_t ties_kept_so_far   = 0u;

            const int n_iter = (n_elem + 1023) & ~1023;
            for (int off = 0; off < n_iter; off += 1024) {
                const int v0 = v0_chunk + off + (tid << 2);
                float x0 = -INFINITY, x1 = -INFINITY, x2 = -INFINITY, x3 = -INFINITY;
                bool a0 = false, a1 = false, a2 = false, a3 = false;
                bool t0 = false, t1 = false, t2 = false, t3 = false;
                if (v0 < v1) {
                    load_f32x4_checked(row_logits, v0, v1, aligned4, x0, x1, x2, x3);
                    const uint32_t m0 = f32_to_ordered_u32(x0) & final_mask;
                    a0 = (m0 > final_val); t0 = (m0 == final_val);
                    if (v0 + 1 < v1) { const uint32_t m1 = f32_to_ordered_u32(x1) & final_mask; a1 = (m1 > final_val); t1 = (m1 == final_val); }
                    if (v0 + 2 < v1) { const uint32_t m2 = f32_to_ordered_u32(x2) & final_mask; a2 = (m2 > final_val); t2 = (m2 == final_val); }
                    if (v0 + 3 < v1) { const uint32_t m3 = f32_to_ordered_u32(x3) & final_mask; a3 = (m3 > final_val); t3 = (m3 == final_val); }
                }
                const uint32_t my_ties = uint32_t(t0) + uint32_t(t1) + uint32_t(t2) + uint32_t(t3);
                uint32_t tie_exc = 0u, tie_wcnt = 0u;
                if (__ballot(my_ties != 0u) != 0ULL) {
                    const uint32_t tincl = warp_inclusive_scan_u32(my_ties, lane);
                    tie_exc  = tincl - my_ties;
                    tie_wcnt = static_cast<uint32_t>(__shfl(static_cast<int>(tincl), core::kWarpMask, core::kWarpSize));
                }
                if (lane == 0) s_w_u32[wave] = tie_wcnt;
                __syncthreads();
                if (tid == 0) {
                    uint32_t run = 0u;
                    #pragma unroll
                    for (int w = 0; w < kWaves; ++w) { s_w_off[w] = run; run += s_w_u32[w]; }
                    s_chunk_ties = run;
                }
                __syncthreads();
                uint32_t rank = ties_kept_so_far + s_w_off[wave] + tie_exc;
                const bool k0 = (v0     < v1) && (a0 || (t0 && rank < ties_allowed)); if (t0) ++rank;
                const bool k1 = (v0 + 1 < v1) && (a1 || (t1 && rank < ties_allowed)); if (t1) ++rank;
                const bool k2 = (v0 + 2 < v1) && (a2 || (t2 && rank < ties_allowed)); if (t2) ++rank;
                const bool k3 = (v0 + 3 < v1) && (a3 || (t3 && rank < ties_allowed));
                const uint32_t my_keep = uint32_t(k0) + uint32_t(k1) + uint32_t(k2) + uint32_t(k3);
                if (__ballot(my_keep != 0u) != 0ULL) {
                    const uint32_t kincl = warp_inclusive_scan_u32(my_keep, lane);
                    const uint32_t kwcnt = static_cast<uint32_t>(__shfl(static_cast<int>(kincl), core::kWarpMask, core::kWarpSize));
                    uint32_t base = 0u;
                    if (lane == 0) base = atomicAdd(&g_sp_cand_cnt[row_idx], kwcnt);
                    base = static_cast<uint32_t>(__shfl(static_cast<int>(base), 0, core::kWarpSize));
                    if (base + kwcnt <= static_cast<uint32_t>(kMaxCands)) {
                        uint32_t pos = base + (kincl - my_keep);
                        if (k0) g_sp_cand_keys[row_idx][pos++] = (uint64_t(f32_to_ordered_u32(x0)) << 32) | uint64_t(0xFFFFFFFFu - static_cast<uint32_t>(v0));
                        if (k1) g_sp_cand_keys[row_idx][pos++] = (uint64_t(f32_to_ordered_u32(x1)) << 32) | uint64_t(0xFFFFFFFFu - static_cast<uint32_t>(v0 + 1));
                        if (k2) g_sp_cand_keys[row_idx][pos++] = (uint64_t(f32_to_ordered_u32(x2)) << 32) | uint64_t(0xFFFFFFFFu - static_cast<uint32_t>(v0 + 2));
                        if (k3) g_sp_cand_keys[row_idx][pos++] = (uint64_t(f32_to_ordered_u32(x3)) << 32) | uint64_t(0xFFFFFFFFu - static_cast<uint32_t>(v0 + 3));
                    } else if (lane == 0) {
                        g_sp_cand_overflow[row_idx] = 1u;
                    }
                }
                ties_kept_so_far += s_chunk_ties;
            }
        }
        if (tid == 0) {
            g_sp_chunk_sum_w[row_idx][chunk]  = 0.0;
            g_sp_chunk_cand_w[row_idx][chunk] = 0.0;
            if (chunk == 0) g_sp_row_mode[row_idx] = 1;
        }
        return;
    }

    constexpr float kFastZCut = -11.512925f;
    constexpr float kFastWCut = 1.0e-5f;
    const float x_cut = max_logit - fmaxf(-kFastZCut * temp, 8.0f);

    double local_sum_w = 0.0, local_cand_w = 0.0;
    const int n_elem = max(0, v1 - v0_chunk);
    const int n_iter = (n_elem + 1023) & ~1023;
    auto eval_cand = [&](float x, int32_t v) -> bool {
        if (!is_finite_f32(x)) return false;
        if (use_top_k) return (v == argmax_id) || (x >= x_cut);
        float w = 0.0f;
        if (v == argmax_id) w = 1.0f;
        else {
            const float z = (x - max_logit) / temp;
            if (!use_min_p || z >= min_p_log_cut) {
                const float ew = expf(z);
                if (!use_min_p || ew >= min_p_clamped) w = ew;
            }
        }
        local_sum_w += double(w);
        const bool c = (v == argmax_id) || (w >= kFastWCut);
        if (c) local_cand_w += double(w);
        return c;
    };

    for (int off = 0; off < n_iter; off += 1024) {
        const int v0 = v0_chunk + off + (tid << 2);
        float x0 = -INFINITY, x1 = -INFINITY, x2 = -INFINITY, x3 = -INFINITY;
        bool c0 = false, c1 = false, c2 = false, c3 = false;
        if (v0 < v1) {
            load_f32x4_checked(row_logits, v0, v1, aligned4, x0, x1, x2, x3);
            c0 = eval_cand(x0, v0);
            if (v0 + 1 < v1) c1 = eval_cand(x1, v0 + 1);
            if (v0 + 2 < v1) c2 = eval_cand(x2, v0 + 2);
            if (v0 + 3 < v1) c3 = eval_cand(x3, v0 + 3);
        }
        const uint32_t my_c = uint32_t(c0) + uint32_t(c1) + uint32_t(c2) + uint32_t(c3);
        if (__ballot(my_c != 0u) != 0ULL) {
            const uint32_t cincl = warp_inclusive_scan_u32(my_c, lane);
            const uint32_t cwcnt = static_cast<uint32_t>(__shfl(static_cast<int>(cincl), core::kWarpMask, core::kWarpSize));
            uint32_t base = 0u;
            if (lane == 0) base = atomicAdd(&g_sp_cand_cnt[row_idx], cwcnt);
            base = static_cast<uint32_t>(__shfl(static_cast<int>(base), 0, core::kWarpSize));
            if (base + cwcnt <= static_cast<uint32_t>(kMaxCands)) {
                uint32_t pos = base + (cincl - my_c);
                if (c0) g_sp_cand_keys[row_idx][pos++] = (uint64_t(f32_to_ordered_u32(x0)) << 32) | uint64_t(0xFFFFFFFFu - static_cast<uint32_t>(v0));
                if (c1) g_sp_cand_keys[row_idx][pos++] = (uint64_t(f32_to_ordered_u32(x1)) << 32) | uint64_t(0xFFFFFFFFu - static_cast<uint32_t>(v0 + 1));
                if (c2) g_sp_cand_keys[row_idx][pos++] = (uint64_t(f32_to_ordered_u32(x2)) << 32) | uint64_t(0xFFFFFFFFu - static_cast<uint32_t>(v0 + 2));
                if (c3) g_sp_cand_keys[row_idx][pos++] = (uint64_t(f32_to_ordered_u32(x3)) << 32) | uint64_t(0xFFFFFFFFu - static_cast<uint32_t>(v0 + 3));
            } else if (lane == 0) {
                g_sp_cand_overflow[row_idx] = 1u;
            }
        }
    }

    local_sum_w  = warp_sum_f64(local_sum_w);
    local_cand_w = warp_sum_f64(local_cand_w);
    if (lane == 0) { s_wsum[wave] = local_sum_w; s_csum[wave] = local_cand_w; }
    __syncthreads();
    if (tid == 0) {
        double tot_w = 0.0, tot_c = 0.0;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) {
            tot_w += s_wsum[w];
            tot_c += s_csum[w];
        }
        g_sp_chunk_sum_w[row_idx][chunk]  = tot_w;
        g_sp_chunk_cand_w[row_idx][chunk] = tot_c;
        if (chunk == 0) g_sp_row_mode[row_idx] = 1;
    }
}

__global__ __launch_bounds__(1024, 1)
void filter_s3_resolve_cands_kernel(
    float*                        __restrict__ full_logits_f32,
    const SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*                __restrict__ req_slots,
    int32_t rows_per_req, int32_t vocab_size, int32_t split_ctas
) {
    constexpr int kWaves = core::kWavesPerBlock<1024>;
    const int tid     = int(threadIdx.x);
    const int row_idx = int(blockIdx.x);
    const int mode    = g_sp_row_mode[row_idx];
    if (mode == 0) return;

    const int r = row_idx / rows_per_req;
    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;
    const SybilaSlotSamplingDesc desc = slot_descs[req_slot];

    // Mutually-exclusive union: fast candidate resolve (48 KiB) vs inline radix fallback (3.3 KiB).
    // Zero extra LDS and eliminates the separate s5_fallback kernel launch on every step!
    union S3Shared {
        struct {
            uint64_t keys[kMaxCands];
            float    w[kMaxCands];
        } fast;
        struct {
            uint32_t           hist[256];
            unsigned long long wsum_fp[256];
            uint32_t           wave_u32[kWaves];
            uint32_t           wave_off[kWaves];
        } fb;
    };
    __shared__ S3Shared           s_u;
    __shared__ double             s_wave_sum[kWaves];
    __shared__ double             s_total_sum_w;
    __shared__ double             s_final_sum_w;
    __shared__ uint32_t           s_keep_n;
    __shared__ int32_t            s_cert_ok;
    __shared__ RadixFilterScalars s_fb_sc;

    if (mode == 2) {
        if (tid == 0) {
            double sw = 0.0;
            for (int c = 0; c < split_ctas; ++c) sw += g_sp_chunk_sum_w[row_idx][c];
            g_sp_row_inv_sum[row_idx] = (sw > 0.0 && is_finite_f64(sw)) ? (1.0 / sw) : 0.0;
        }
        return;
    }

    const bool  use_top_k     = (desc.top_k >= 1 && desc.top_k < vocab_size);
    const bool  use_min_p     = (is_finite_f32(desc.min_p) && desc.min_p > 0.0f);
    const float min_p_clamped = use_min_p ? fminf(desc.min_p, 1.0f) : 0.0f;
    const float min_p_log_cut = use_min_p ? (logf(min_p_clamped) - 1e-3f) : -INFINITY;
    const bool  use_top_p     = (is_finite_f32(desc.top_p) && desc.top_p > 0.0f && desc.top_p < 1.0f);

    if (tid == 0) {
        double sw = 0.0, cw = 0.0;
        for (int c = 0; c < split_ctas; ++c) {
            sw += g_sp_chunk_sum_w[row_idx][c];
            cw += g_sp_chunk_cand_w[row_idx][c];
        }
        s_total_sum_w = sw;
        const uint32_t cnt = g_sp_cand_cnt[row_idx];
        const uint32_t ovf = g_sp_cand_overflow[row_idx];
        bool ok = (ovf == 0u && cnt > 0u && cnt <= static_cast<uint32_t>(kMaxCands));
        if (ok) {
            if (use_top_k)      ok = (cnt >= static_cast<uint32_t>(desc.top_k));
            else if (use_top_p) ok = (sw > 0.0 && cw >= double(desc.top_p) * sw + 1e-9);
            else                ok = (min_p_clamped >= 1.0e-5f);
        }
        s_cert_ok = ok ? 1 : 0;
        if (!ok) g_sp_row_mode[row_idx] = 3;
    }
    __syncthreads();

    // Folded inline fallback: S2 never mutated row_logits in mode==1, and S4 skips mode==3.
    if (s_cert_ok == 0) {
        float* row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
        block_radix_filter_softmax_1024(
            row_logits, desc, g_sp_row_max[row_idx], g_sp_row_argmax[row_idx], vocab_size,
            s_wave_sum, s_u.fb.wave_u32, s_u.fb.wave_off, s_u.fb.hist, s_u.fb.wsum_fp, s_fb_sc);
        return;
    }

    const uint32_t cand_cnt = g_sp_cand_cnt[row_idx];
    uint32_t P = 1u;
    while (P < cand_cnt) P <<= 1;

    for (uint32_t i = tid; i < P; i += 1024u) {
        s_u.fast.keys[i] = (i < cand_cnt) ? g_sp_cand_keys[row_idx][i] : 0ULL;
    }
    __syncthreads();

    const uint32_t half_P = P >> 1;
    for (uint32_t k = 2u; k <= P; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t pair = tid; pair < half_P; pair += 1024u) {
                const uint32_t lo_mask = j - 1u;
                const uint32_t i   = ((pair & ~lo_mask) << 1) | (pair & lo_mask);
                const uint32_t ixj = i | j;
                const uint64_t a = s_u.fast.keys[i], b = s_u.fast.keys[ixj];
                const bool want_desc = ((i & k) == 0u);
                if (want_desc ? (a < b) : (a > b)) { s_u.fast.keys[i] = b; s_u.fast.keys[ixj] = a; }
            }
            __syncthreads();
        }
    }

    const uint32_t n_active  = use_top_k ? min(cand_cnt, static_cast<uint32_t>(desc.top_k)) : cand_cnt;
    const float    max_logit = g_sp_row_max[row_idx];
    const int32_t  argmax_id = g_sp_row_argmax[row_idx];
    const float    temp      = desc.temperature;

    double local_sw = 0.0;
    for (uint32_t i = tid; i < n_active; i += 1024u) {
        const uint64_t key = s_u.fast.keys[i];
        const uint32_t ord = static_cast<uint32_t>(key >> 32);
        const int32_t  v   = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFULL));
        const uint32_t u   = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
        const float    x   = __builtin_bit_cast(float, u);

        float w = 0.0f;
        if (is_finite_f32(x)) {
            if (v == argmax_id) w = 1.0f;
            else {
                const float z = (x - max_logit) / temp;
                if (!use_min_p || z >= min_p_log_cut) {
                    const float ew = expf(z);
                    if (!use_min_p || ew >= min_p_clamped) w = ew;
                }
            }
        }
        s_u.fast.w[i] = w;
        local_sw += double(w);
    }
    __syncthreads();

    const double cand_sum_w = block_sum_1024_f64(local_sw, s_wave_sum, &s_final_sum_w);

    if (tid == 0) {
        const double base_sum = use_top_k ? cand_sum_w : s_total_sum_w;
        uint32_t keep = n_active;
        double fsum = cand_sum_w;
        if (use_top_p && base_sum > 0.0) {
            const double target_w = double(desc.top_p) * base_sum;
            double acc = 0.0;
            keep = 0u;
            for (uint32_t i = 0u; i < n_active; ++i) {
                const double wi = double(s_u.fast.w[i]);
                if (wi <= 0.0) break;
                acc += wi;
                keep = i + 1u;
                if (acc >= target_w) break;
            }
            if (keep < 1u) keep = 1u;
            fsum = acc;
        }
        while (keep > 1u && s_u.fast.w[keep - 1u] <= 0.0f) --keep;
        if (fsum <= 0.0 || !is_finite_f64(fsum)) {
            s_u.fast.keys[0] = (uint64_t(f32_to_ordered_u32(1.0f)) << 32) |
                               uint64_t(0xFFFFFFFFu - static_cast<uint32_t>(argmax_id));
            s_u.fast.w[0] = 1.0f; keep = 1u; fsum = 1.0;
        }
        s_keep_n      = keep;
        s_final_sum_w = fsum;
        g_sp_out_cnt[row_idx] = keep;
    }
    __syncthreads();

    const uint32_t keep_n  = s_keep_n;
    const double   inv_sum = 1.0 / s_final_sum_w;
    for (uint32_t i = tid; i < keep_n; i += 1024u) {
        g_sp_cand_keys[row_idx][i]  = s_u.fast.keys[i];
        g_sp_cand_probs[row_idx][i] = float(double(s_u.fast.w[i]) * inv_sum);
    }
}

__global__ __launch_bounds__(256)
void filter_s4_finalize_kernel(
    float* __restrict__ full_logits_f32,
    int32_t vocab_size, int32_t split_ctas
) {
    const int tid     = int(threadIdx.x);
    const int row_idx = int(blockIdx.x);
    const int chunk   = int(blockIdx.y);
    const int mode    = g_sp_row_mode[row_idx];
    if (mode == 0 || mode == 3) return;

    float* row_logits   = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const bool aligned4 = (reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u;
    const int chunk_sz  = split_chunk_size(vocab_size, split_ctas);
    const int v0_chunk  = chunk * chunk_sz;
    const int v1        = min(vocab_size, v0_chunk + chunk_sz);
    if (v0_chunk >= v1) return;

    if (mode == 2) {
        const double  inv_sum   = g_sp_row_inv_sum[row_idx];
        const int32_t argmax_id = g_sp_row_argmax[row_idx];
        if (inv_sum > 0.0) {
            for (int v0 = v0_chunk + (tid << 2); v0 < v1; v0 += 1024) {
                float w0, w1, w2, w3;
                load_f32x4_checked(row_logits, v0, v1, aligned4, w0, w1, w2, w3);
                store_f32x4_checked(
                    row_logits, v0, v1, aligned4,
                    float(double(w0) * inv_sum),
                    float(double(w1) * inv_sum),
                    float(double(w2) * inv_sum),
                    float(double(w3) * inv_sum));
            }
        } else {
            for (int v0 = v0_chunk + (tid << 2); v0 < v1; v0 += 1024) {
                store_f32x4_checked(
                    row_logits, v0, v1, aligned4,
                    (v0     == argmax_id) ? 1.0f : 0.0f,
                    (v0 + 1 == argmax_id) ? 1.0f : 0.0f,
                    (v0 + 2 == argmax_id) ? 1.0f : 0.0f,
                    (v0 + 3 == argmax_id) ? 1.0f : 0.0f);
            }
        }
        return;
    }

    if (aligned4) {
        float4* dst4 = reinterpret_cast<float4*>(row_logits + v0_chunk);
        const int n4 = (v1 - v0_chunk) >> 2;
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = tid; i < n4; i += 256) dst4[i] = z4;
        const int tail_v = v0_chunk + (n4 << 2) + tid;
        if (tail_v < v1) row_logits[tail_v] = 0.0f;
    } else {
        for (int v = v0_chunk + tid; v < v1; v += 256) row_logits[v] = 0.0f;
    }
    __syncthreads();

    const uint32_t out_cnt = g_sp_out_cnt[row_idx];
    for (uint32_t i = tid; i < out_cnt; i += 256u) {
        const uint64_t key = g_sp_cand_keys[row_idx][i];
        const int32_t  tok = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFULL));
        if (tok >= v0_chunk && tok < v1) row_logits[tok] = g_sp_cand_probs[row_idx][i];
    }
}

// ============================================================================
// 4. Categorical Sampling + Permanent req_slot Draft Archive + Gen Count Update
// ============================================================================
__global__ __launch_bounds__(1024, 1)
void sample_and_record_tokens_kernel(
    const float*                  __restrict__ probs_f32,
    const int32_t*                __restrict__ argmax_ids,
    const SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*                __restrict__ req_slots,
    int32_t*                      __restrict__ out_sampled_ids,
    float*                        __restrict__ dst_draft_probs,
    int32_t draft_step_k, int32_t max_spec_k,
    uint16_t*                     __restrict__ gen_token_counts,
    uint32_t rng_tag, int32_t vocab_size
) {
    const int tid = int(threadIdx.x);
    const int r   = int(blockIdx.x);

    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;
    const SybilaSlotSamplingDesc desc = slot_descs[req_slot];
    const int32_t raw_arg      = (argmax_ids != nullptr) ? argmax_ids[r] : 0;
    const int32_t fallback_arg = (raw_arg >= 0 && raw_arg < vocab_size) ? raw_arg : 0;

    __shared__ CategoricalScratch s_cat;

    int32_t sampled = fallback_arg;
    if (is_finite_f32(desc.temperature) && desc.temperature >= 1e-6f) {
        const float* row_probs = probs_f32 + int64_t(r) * vocab_size;

        if (dst_draft_probs != nullptr && draft_step_k >= 0 && draft_step_k < max_spec_k) {
            float* dst_row = dst_draft_probs + (int64_t(req_slot) * max_spec_k + draft_step_k) * vocab_size;
            const bool vec4_ok = ((vocab_size & 3) == 0) &&
                ((reinterpret_cast<uintptr_t>(row_probs) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);
            if (vec4_ok) {
                const int vec_n = vocab_size >> 2;
                const float4* src4 = reinterpret_cast<const float4*>(row_probs);
                float4*       dst4 = reinterpret_cast<float4*>(dst_row);
                for (int i = tid; i < vec_n; i += 1024) dst4[i] = src4[i];
            } else {
                for (int v = tid; v < vocab_size; v += 1024) dst_row[v] = row_probs[v];
            }
        }

        const double u = philox_u01(desc.seed, desc.rng_step, 0u, rng_tag);
        sampled = block_categorical_sample_1024(DirectProbFn{row_probs}, vocab_size, u, fallback_arg, s_cat);
    }

    if (tid == 0) {
        if (sampled < 0 || sampled >= vocab_size) sampled = 0;
        if (out_sampled_ids != nullptr) out_sampled_ids[r] = sampled;
        if (gen_token_counts != nullptr) {
            uint16_t* cnt_p = &gen_token_counts[int64_t(req_slot) * vocab_size + sampled];
            if (*cnt_p < 65535u) *cnt_p = static_cast<uint16_t>(*cnt_p + 1u);
        }
    }
}

// ============================================================================
// 5. Lossless Speculative Rejection Sampling Verify (Rank 0, Permanent req_slot!)
// ============================================================================
__global__ __launch_bounds__(1024, 1)
void mtp_speculative_verify_rank0_kernel(
    const float*                  __restrict__ target_probs_f32,
    const int32_t*                __restrict__ target_argmax,
    const float*                  __restrict__ draft_probs_f32,
    const int32_t*                __restrict__ step_input_ids,
    const SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*                __restrict__ req_slots,
    uint16_t*                     __restrict__ gen_token_counts,
    int32_t*                      __restrict__ out_emitted_ids,
    int32_t*                      __restrict__ out_num_accepted,
    int32_t mtp_k, int32_t max_spec_k, int32_t vocab_size
) {
    const int tid = int(threadIdx.x);
    const int r   = int(blockIdx.x);

    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;
    const SybilaSlotSamplingDesc desc = slot_descs[req_slot];
    const int32_t qlen     = mtp_k + 1;
    const int64_t row_base = int64_t(r) * qlen;

    __shared__ CategoricalScratch s_cat;
    __shared__ double             s_wave_sum[core::kWavesPerBlock<1024>];
    __shared__ double             s_res_sum;
    __shared__ int32_t            s_reject_j;

    auto clamp_vid = [vocab_size](int32_t t) -> int32_t {
        return (t >= 0 && t < vocab_size) ? t : 0;
    };

    if (!is_finite_f32(desc.temperature) || desc.temperature <= 0.0f || desc.temperature < 1e-6f) {
        if (tid == 0) {
            int32_t n_acc = 1;
            for (int32_t j = 0; j < mtp_k; ++j) {
                const int32_t em = clamp_vid((target_argmax != nullptr) ? target_argmax[row_base + j] : 0);
                out_emitted_ids[row_base + j] = em;
                if (em == step_input_ids[row_base + j + 1]) n_acc = j + 2;
                else break;
            }
            if (n_acc == qlen) {
                out_emitted_ids[row_base + mtp_k] = clamp_vid((target_argmax != nullptr) ? target_argmax[row_base + mtp_k] : 0);
            }
            for (int32_t j = n_acc; j < qlen; ++j) out_emitted_ids[row_base + j] = -1;
            out_num_accepted[r] = n_acc;

            if (gen_token_counts != nullptr) {
                uint16_t* slot_cnt = gen_token_counts + int64_t(req_slot) * vocab_size;
                for (int32_t j = 0; j < n_acc; ++j) {
                    const int32_t tok = out_emitted_ids[row_base + j];
                    if (tok >= 0 && tok < vocab_size && slot_cnt[tok] < 65535u) {
                        slot_cnt[tok] = static_cast<uint16_t>(slot_cnt[tok] + 1u);
                    }
                }
            }
        }
        return;
    }

    if (tid == 0) {
        int32_t rej = mtp_k;
        for (int32_t j = 0; j < mtp_k; ++j) {
            const int32_t d = step_input_ids[row_base + j + 1];
            const float p_d = (d >= 0 && d < vocab_size)
                ? target_probs_f32[(row_base + j) * int64_t(vocab_size) + d] : 0.0f;
            const float q_d = (draft_probs_f32 != nullptr && j < max_spec_k && d >= 0 && d < vocab_size)
                ? draft_probs_f32[(int64_t(req_slot) * max_spec_k + j) * int64_t(vocab_size) + d] : 0.0f;
            const double acc_prob = (!(q_d > 0.0f)) ? 0.0 : ((p_d >= q_d) ? 1.0 : (double(p_d) / double(q_d)));
            const double u_acc = philox_u01(desc.seed, desc.rng_step, static_cast<uint32_t>(j), 1u);
            if (u_acc < acc_prob) {
                out_emitted_ids[row_base + j] = d;
            } else {
                rej = j;
                break;
            }
        }
        s_reject_j = rej;
    }
    __syncthreads();

    const int32_t reject_j     = s_reject_j;
    const float*  p_row        = target_probs_f32 + (row_base + reject_j) * int64_t(vocab_size);
    const int32_t fallback_arg = clamp_vid((target_argmax != nullptr) ? target_argmax[row_base + reject_j] : 0);
    const double  u_res        = philox_u01(desc.seed, desc.rng_step, static_cast<uint32_t>(reject_j), 2u);

    int32_t final_tok = fallback_arg;
    if (reject_j < mtp_k && reject_j < max_spec_k && draft_probs_f32 != nullptr) {
        const float* q_row = draft_probs_f32 + (int64_t(req_slot) * max_spec_k + reject_j) * int64_t(vocab_size);
        const bool pq_aligned4 = ((reinterpret_cast<uintptr_t>(p_row) & 15u) == 0u) &&
                                 ((reinterpret_cast<uintptr_t>(q_row) & 15u) == 0u);
        double local_res = 0.0;
        if (pq_aligned4) {
            const int n4 = vocab_size >> 2;
            const float4* p4 = reinterpret_cast<const float4*>(p_row);
            const float4* q4 = reinterpret_cast<const float4*>(q_row);
            for (int i = tid; i < n4; i += 1024) {
                const float4 pv = p4[i];
                const float4 qv = q4[i];
                const double d0 = double(pv.x) - double(qv.x); if (d0 > 0.0) local_res += d0;
                const double d1 = double(pv.y) - double(qv.y); if (d1 > 0.0) local_res += d1;
                const double d2 = double(pv.z) - double(qv.z); if (d2 > 0.0) local_res += d2;
                const double d3 = double(pv.w) - double(qv.w); if (d3 > 0.0) local_res += d3;
            }
            const int tail_v = (n4 << 2) + tid;
            if (tail_v < vocab_size) {
                const double diff = double(p_row[tail_v]) - double(q_row[tail_v]);
                if (diff > 0.0) local_res += diff;
            }
        } else {
            for (int v = tid; v < vocab_size; v += 1024) {
                const double diff = double(p_row[v]) - double(q_row[v]);
                if (diff > 0.0) local_res += diff;
            }
        }
        const double res_sum = block_sum_1024_f64(local_res, s_wave_sum, &s_res_sum);
        if (res_sum > 1e-12) {
            final_tok = block_categorical_sample_1024(
                ResidualProbFn{p_row, q_row, 1.0 / res_sum}, vocab_size, u_res, fallback_arg, s_cat);
        } else {
            final_tok = block_categorical_sample_1024(DirectProbFn{p_row}, vocab_size, u_res, fallback_arg, s_cat);
        }
    } else {
        final_tok = block_categorical_sample_1024(DirectProbFn{p_row}, vocab_size, u_res, fallback_arg, s_cat);
    }

    if (tid == 0) {
        const int32_t n_acc = reject_j + 1;
        out_emitted_ids[row_base + reject_j] = clamp_vid(final_tok);
        for (int32_t j = n_acc; j < qlen; ++j) out_emitted_ids[row_base + j] = -1;
        out_num_accepted[r] = n_acc;
        if (gen_token_counts != nullptr) {
            uint16_t* slot_cnt = gen_token_counts + int64_t(req_slot) * vocab_size;
            for (int32_t j = 0; j < n_acc; ++j) {
                const int32_t tok = out_emitted_ids[row_base + j];
                if (tok >= 0 && tok < vocab_size && slot_cnt[tok] < 65535u) {
                    slot_cnt[tok] = static_cast<uint16_t>(slot_cnt[tok] + 1u);
                }
            }
        }
    }
}

// ============================================================================
// 6. GPU-Resident MTP Verify, Zero-Copy Commit, Seed Select & 64-Bit Publish
// ============================================================================
template <bool FROM_DECISIONS>
__global__ __launch_bounds__(64)
void mtp_verify_and_commit_kernel(
    const int32_t*              primary_ids,       // target_preds or decided_emitted_ids
    const int32_t*              secondary_in,      // step_input_ids or decided_num_accepted
    const int64_t* __restrict__ step_positions,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ block_table,
    int32_t bt_stride, int32_t kv_block_size, int32_t state_pool_slots,
    int32_t*       __restrict__ committed_slot,
    int32_t*       __restrict__ req_seq_lens,
    int32_t*                    out_emitted_ids,
    int32_t*                    out_num_accepted,
    int32_t*       __restrict__ mtp_ext_ids,
    int64_t*       __restrict__ mtp_ext_pos,
    int64_t*       __restrict__ mtp_ext_kv_slots,
    int32_t*       __restrict__ next_anchor_ids,
    int32_t num_reqs, int32_t mtp_k
) {
    const int32_t r = int32_t(blockIdx.x) * 64 + int32_t(threadIdx.x);
    if (r >= num_reqs) return;

    const int32_t qlen     = mtp_k + 1;
    const int64_t row_base = int64_t(r) * qlen;
    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;

    int32_t n_acc = 1;
    if constexpr (FROM_DECISIONS) {
        n_acc = secondary_in[r];
        if (n_acc < 1) n_acc = 1;
        if (n_acc > qlen) n_acc = qlen;
    } else {
        for (int32_t k = 0; k < mtp_k; ++k) {
            if (primary_ids[row_base + k] == secondary_in[row_base + k + 1]) n_acc = k + 2;
            else break;
        }
    }

    const int64_t c_pos        = step_positions[row_base + 0];
    const int32_t last_emitted = primary_ids[row_base + n_acc - 1];
    if (committed_slot != nullptr && state_pool_slots > 0) {
        committed_slot[req_slot] = (committed_slot[req_slot] + n_acc) % state_pool_slots;
    }
    if (req_seq_lens != nullptr)     req_seq_lens[req_slot] = static_cast<int32_t>(c_pos + int64_t(n_acc));
    if (out_num_accepted != nullptr) out_num_accepted[r]    = n_acc;
    if (next_anchor_ids != nullptr)  next_anchor_ids[r]     = last_emitted;

    for (int32_t j = 0; j < qlen; ++j) {
        const bool    accepted = (j < n_acc);
        const int32_t tok_j    = accepted ? primary_ids[row_base + j] : -1;
        const int64_t pos_j    = c_pos + int64_t(j);

        if (out_emitted_ids != nullptr)  out_emitted_ids[row_base + j]  = accepted ? tok_j : -1;
        if (mtp_ext_ids != nullptr) {
            mtp_ext_ids[row_base + j] = (accepted && (!FROM_DECISIONS || tok_j >= 0)) ? tok_j : 0;
        }
        if (mtp_ext_pos != nullptr)      mtp_ext_pos[row_base + j]      = pos_j;
        if (mtp_ext_kv_slots != nullptr) {
            mtp_ext_kv_slots[row_base + j] = accepted
                ? calc_kv_slot(block_table, req_slot, bt_stride, kv_block_size, pos_j) : -1LL;
        }
    }
}

template <bool FROM_STEP_PREDS>
__global__ __launch_bounds__(256)
void mtp_select_extend_seed_kernel(
    const int32_t*  __restrict__ preds,
    const uint16_t* __restrict__ mtp_ext_h,
    const int32_t*  __restrict__ num_accepted,
    const int32_t*  __restrict__ req_slots,
    const int32_t*  __restrict__ req_seq_lens,
    const int32_t*  __restrict__ block_table,
    int32_t bt_stride, int32_t kv_block_size, int32_t state_dim,
    int32_t*        __restrict__ draft_tokens,
    int32_t*        __restrict__ mtp_cur_ids,
    int64_t*        __restrict__ mtp_cur_pos,
    int64_t*        __restrict__ mtp_cur_kv_slots,
    uint16_t*       __restrict__ mtp_cur_h,
    int32_t mtp_k
) {
    const int32_t r    = int32_t(blockIdx.x);
    const int32_t tid  = int32_t(threadIdx.x);
    const int32_t qlen = mtp_k + 1;

    int32_t sel = num_accepted[r] - 1;
    if (sel < 0) sel = 0;
    if (sel > mtp_k) sel = mtp_k;

    const int64_t src_row = int64_t(r) * qlen + sel;
    if (mtp_ext_h != nullptr && mtp_cur_h != nullptr && state_dim > 0) {
        const uint16_t* sp = mtp_ext_h + src_row * state_dim;
        uint16_t*       dp = mtp_cur_h + int64_t(r) * state_dim;
        const bool vec8 = ((state_dim & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(sp) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(dp) & 15u) == 0u);
        if (vec8) {
            const int32_t u4_n = state_dim >> 3;
            const uint4* sp4 = reinterpret_cast<const uint4*>(sp);
            uint4*       dp4 = reinterpret_cast<uint4*>(dp);
            for (int32_t i = tid; i < u4_n; i += 256) dp4[i] = sp4[i];
        } else {
            for (int32_t i = tid; i < state_dim; i += 256) dp[i] = sp[i];
        }
    }

    if (tid == 0) {
        const int32_t d1       = FROM_STEP_PREDS ? preds[r] : preds[src_row];
        const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
        if (req_slot < 0) return;
        const int64_t pos      = int64_t(req_seq_lens[req_slot]);
        draft_tokens[int64_t(r) * mtp_k + 0] = d1;
        mtp_cur_ids[r]      = d1;
        mtp_cur_pos[r]      = pos;
        mtp_cur_kv_slots[r] = calc_kv_slot(block_table, req_slot, bt_stride, kv_block_size, pos);
    }
}

__global__ __launch_bounds__(64)
void mtp_advance_draft_step_kernel(
    const int32_t* __restrict__ mtp_step_preds,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ block_table,
    int32_t bt_stride, int32_t kv_block_size,
    int32_t*       __restrict__ draft_tokens,
    int32_t*       __restrict__ mtp_cur_ids,
    int64_t*       __restrict__ mtp_cur_pos,
    int64_t*       __restrict__ mtp_cur_kv_slots,
    int32_t draft_step_idx, int32_t num_reqs, int32_t mtp_k
) {
    const int32_t r = int32_t(blockIdx.x) * 64 + int32_t(threadIdx.x);
    if (r >= num_reqs) return;

    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;
    const int32_t pred     = mtp_step_preds[r];
    draft_tokens[int64_t(r) * mtp_k + draft_step_idx] = pred;
    mtp_cur_ids[r]         = pred;
    const int64_t next_pos = mtp_cur_pos[r] + 1LL;
    mtp_cur_pos[r]         = next_pos;
    mtp_cur_kv_slots[r]    = calc_kv_slot(block_table, req_slot, bt_stride, kv_block_size, next_pos);
}

// Audit Q1: 64-bit monotonic seq, portable core::system_fence() BEFORE __syncthreads() ahead of release!
__global__ __launch_bounds__(256)
void prepare_next_step_and_publish_kernel(
    const int32_t* __restrict__ next_anchor_ids,
    const int32_t* __restrict__ draft_tokens,
    const int32_t* __restrict__ emitted_ids,
    const int32_t* __restrict__ num_accepted,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ req_seq_lens,
    const int32_t* __restrict__ block_table,
    int32_t bt_stride, int32_t kv_block_size,
    int32_t*       __restrict__ step_input_ids,
    int64_t*       __restrict__ step_positions,
    int64_t*       __restrict__ step_kv_slots,
    int32_t*       __restrict__ step_tok_req_slot,
    const int32_t* __restrict__ eos_ids,
    int32_t num_eos,
    int32_t*       __restrict__ pinned_ring_toks,
    int32_t*       __restrict__ pinned_ring_nacc,
    uint64_t*      __restrict__ pinned_ring_seq,
    uint32_t*      __restrict__ device_stop_flag,
    uint64_t*      __restrict__ dev_ring_seq,
    int32_t num_reqs, int32_t max_reqs_stride, int32_t max_spec_stride, int32_t mtp_k
) {
    __shared__ uint32_t s_hit_eos;
    __shared__ uint64_t s_seq;

    const int tid = int(threadIdx.x);
    if (tid == 0) {
        s_hit_eos = 0u;
        if (dev_ring_seq != nullptr) {
            const uint64_t next_s =
                __hip_atomic_load(dev_ring_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
            __hip_atomic_store(dev_ring_seq, next_s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_seq = next_s;
        } else {
            s_seq = 1ULL;
        }
    }
    __syncthreads();

    const uint64_t seq_num     = s_seq;
    const int32_t  qlen        = mtp_k + 1;
    const int32_t  req_stride  = (max_reqs_stride > 0) ? max_reqs_stride : num_reqs;
    const int32_t  spec_stride = (max_spec_stride > 0) ? max_spec_stride : qlen;
    const int64_t  ring_slot   = static_cast<int64_t>(seq_num % 64ULL);
    const int64_t  total       = int64_t(num_reqs) * int64_t(qlen);

    uint32_t local_eos = 0u;
    for (int64_t idx = tid; idx < total; idx += 256) {
        const int32_t r        = static_cast<int32_t>(idx / qlen);
        const int32_t j        = static_cast<int32_t>(idx - int64_t(r) * qlen);
        const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
        if (req_slot < 0) continue;
        const int64_t base_pos = int64_t(req_seq_lens[req_slot]);

        const int32_t next_tok = (j == 0)
            ? next_anchor_ids[r]
            : ((draft_tokens != nullptr && mtp_k > 0) ? draft_tokens[int64_t(r) * mtp_k + (j - 1)] : 0);
        const int64_t next_pos = base_pos + int64_t(j);

        if (step_input_ids != nullptr)    step_input_ids[idx]    = next_tok;
        if (step_positions != nullptr)    step_positions[idx]    = next_pos;
        if (step_kv_slots != nullptr)     step_kv_slots[idx]     = calc_kv_slot(block_table, req_slot, bt_stride, kv_block_size, next_pos);
        if (step_tok_req_slot != nullptr) step_tok_req_slot[idx] = req_slot;

        const int32_t n_acc  = (num_accepted != nullptr) ? num_accepted[r] : 1;
        const int32_t em_tok = (j < n_acc && emitted_ids != nullptr) ? emitted_ids[idx] : -1;

        if (pinned_ring_toks != nullptr && r < req_stride && j < spec_stride) {
            const int64_t ring_idx = (ring_slot * int64_t(req_stride) + int64_t(r)) * int64_t(spec_stride) + int64_t(j);
            pinned_ring_toks[ring_idx] = em_tok;
        }
        if (j < n_acc && eos_ids != nullptr && num_eos > 0) {
            for (int32_t e = 0; e < num_eos; ++e) {
                if (em_tok == eos_ids[e]) { local_eos = 1u; break; }
            }
        }
    }

    for (int32_t r = tid; r < num_reqs; r += 256) {
        if (pinned_ring_nacc != nullptr && num_accepted != nullptr && r < req_stride) {
            pinned_ring_nacc[ring_slot * int64_t(req_stride) + int64_t(r)] = num_accepted[r];
        }
    }

    if (local_eos != 0u) atomicOr(&s_hit_eos, 1u);

    // Tier-parameterized pre-publish visibility fence BEFORE __syncthreads() (Audit Q1).
    SYBILA_SAMPLING_PUBLISH_FENCE();
    __syncthreads();

    if (tid == 0) {
        if (s_hit_eos != 0u && device_stop_flag != nullptr) {
            if (pinned_ring_seq != nullptr) {
                __hip_atomic_store(device_stop_flag, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            } else {
                __hip_atomic_store(device_stop_flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
        if (pinned_ring_seq != nullptr) {
            __hip_atomic_store(pinned_ring_seq, seq_num, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__global__ __launch_bounds__(64)
void advance_rng_steps_kernel(
    SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*          __restrict__ req_slots,
    int32_t num_reqs
) {
    const int32_t r = int32_t(blockIdx.x) * 64 + int32_t(threadIdx.x);
    if (r >= num_reqs) return;
    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot >= 0) slot_descs[req_slot].rng_step += 1ULL;
}

__global__ __launch_bounds__(64)
void penalty_commit_sampled_kernel(
    const int32_t* __restrict__ emitted_ids,
    const int32_t* __restrict__ num_accepted,
    const int32_t* __restrict__ req_slots,
    uint16_t*      __restrict__ gen_token_counts,
    int32_t num_reqs, int32_t max_spec_stride, int32_t vocab_size
) {
    const int32_t r = int32_t(blockIdx.x) * 64 + int32_t(threadIdx.x);
    if (r >= num_reqs) return;
    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;
    const int32_t stride = (max_spec_stride > 0) ? max_spec_stride : 1;
    int32_t n_acc = (num_accepted != nullptr) ? num_accepted[r] : 1;
    if (n_acc < 0) n_acc = 0;
    if (n_acc > stride) n_acc = stride;

    uint16_t* slot_cnt = gen_token_counts + int64_t(req_slot) * vocab_size;
    const int32_t* em  = emitted_ids + int64_t(r) * stride;
    for (int32_t j = 0; j < n_acc; ++j) {
        const int32_t tok = em[j];
        if (tok >= 0 && tok < vocab_size && slot_cnt[tok] < 65535u) {
            slot_cnt[tok] = static_cast<uint16_t>(slot_cnt[tok] + 1u);
        }
    }
}

} // namespace SYBILA_SAMPLING_DETAIL_NS

// ============================================================================
// Tier-Instantiated Entry Points (15 ops in namespace sybila::kernels::SYBILA_SAMPLING_EXPORT_NS)
// ============================================================================
namespace sybila::kernels::SYBILA_SAMPLING_EXPORT_NS {

void sybila_gather_selected_rows_bf16(
    const void* src_bf16, const int32_t* num_accepted, void* dst_bf16,
    int32_t num_reqs, int32_t mtp_k, int32_t row_dim, hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k < 0 || row_dim <= 0) return;
    SYBILA_SAMPLING_DETAIL_NS::gather_selected_rows_bf16_kernel<<<static_cast<unsigned int>(num_reqs), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(src_bf16),
        num_accepted,
        reinterpret_cast<uint16_t*>(dst_bf16),
        mtp_k, row_dim);
}

void sybila_gather_logits_f32(
    const SybilaLogitsPeers* peers, float* full_logits_f32,
    int32_t num_tokens, hipStream_t stream
) {
    if (peers == nullptr || full_logits_f32 == nullptr || num_tokens <= 0) return;
    if (peers->tp_size <= 0 || peers->tp_size > 8) return;
    if (peers->vocab_local <= 0 || peers->vocab_size <= 0) return;

    if (peers->tp_size == 1 &&
        peers->local_logits[0] == full_logits_f32 &&
        peers->vocab_local == peers->vocab_size) {
        return;
    }

    bool vec4_ok = ((peers->vocab_local & 3) == 0) &&
                   ((peers->vocab_size & 3) == 0) &&
                   ((reinterpret_cast<uintptr_t>(full_logits_f32) & 15u) == 0u);
    if (vec4_ok) {
        for (int r = 0; r < peers->tp_size; ++r) {
            if (peers->local_logits[r] == nullptr ||
                (reinterpret_cast<uintptr_t>(peers->local_logits[r]) & 15u) != 0u) {
                vec4_ok = false;
                break;
            }
        }
    }

    if (vec4_ok) {
        const int32_t vec_cols = peers->vocab_local >> 2;
        dim3 grid(static_cast<unsigned int>(num_tokens),
                  static_cast<unsigned int>((vec_cols + 255) / 256),
                  static_cast<unsigned int>(peers->tp_size));
        SYBILA_SAMPLING_DETAIL_NS::gather_logits_f32_vec4_kernel<<<grid, 256, 0, stream>>>(*peers, full_logits_f32);
    } else {
        dim3 grid(static_cast<unsigned int>(num_tokens),
                  static_cast<unsigned int>((peers->vocab_local + 255) / 256),
                  static_cast<unsigned int>(peers->tp_size));
        SYBILA_SAMPLING_DETAIL_NS::gather_logits_f32_scalar_kernel<<<grid, 256, 0, stream>>>(*peers, full_logits_f32);
    }
}

void sybila_apply_vocab_bitmask_and_bias(
    float*          full_logits_f32,
    const uint32_t* vocab_bitmask_u32,
    int32_t         bitmask_words_per_req,
    const int32_t*  bias_token_ids,
    const float*    bias_values,
    const int32_t*  bias_counts,
    int32_t         max_bias_per_req,
    const int32_t*  req_slots,
    int32_t         num_reqs,
    int32_t         rows_per_req,
    int32_t         vocab_size,
    hipStream_t     stream
) {
    if (full_logits_f32 == nullptr || num_reqs <= 0 || rows_per_req <= 0 || vocab_size <= 0) return;
    const bool do_mask = (vocab_bitmask_u32 != nullptr && bitmask_words_per_req > 0);
    const bool do_bias = (bias_token_ids != nullptr && bias_values != nullptr &&
                          bias_counts != nullptr && max_bias_per_req > 0);
    if (!do_mask && !do_bias) return;

    const int64_t total_rows_i64 = int64_t(num_reqs) * int64_t(rows_per_req);
    if (total_rows_i64 <= 0 || total_rows_i64 > 0x7FFFFFFFLL) return;
    const int32_t total_rows = static_cast<int32_t>(total_rows_i64);

    if (do_mask) {
        const int32_t v_blocks = (vocab_size + 1023) / 1024;
        const unsigned int gy  = static_cast<unsigned int>((v_blocks < 4096) ? v_blocks : 4096);
        const dim3 grid(static_cast<unsigned int>(total_rows), gy);
        SYBILA_SAMPLING_DETAIL_NS::apply_vocab_bitmask_kernel<<<grid, 256, 0, stream>>>(
            full_logits_f32, vocab_bitmask_u32, bitmask_words_per_req,
            req_slots, rows_per_req, vocab_size);
    }

    if (do_bias) {
        const unsigned int blocks = static_cast<unsigned int>((total_rows + 63) / 64);
        SYBILA_SAMPLING_DETAIL_NS::apply_sparse_logit_bias_kernel<<<blocks, 64, 0, stream>>>(
            full_logits_f32, bias_token_ids, bias_values, bias_counts,
            max_bias_per_req, req_slots, total_rows, rows_per_req, vocab_size);
    }
}

void sybila_compute_token_logprobs(
    const float*   full_logits_f32,
    const int32_t* chosen_token_ids,
    float*         out_chosen_logprobs,
    int32_t*       out_top_ids,
    float*         out_top_logprobs,
    int32_t        num_rows,
    int32_t        vocab_size,
    int32_t        top_k,
    hipStream_t    stream
) {
    if (full_logits_f32 == nullptr || num_rows <= 0 || vocab_size <= 0) return;
    const bool want_chosen = (chosen_token_ids != nullptr && out_chosen_logprobs != nullptr);
    const int32_t k_clamped = (top_k > 0 && out_top_ids != nullptr && out_top_logprobs != nullptr)
        ? ((top_k > 20) ? 20 : top_k) : 0;
    if (!want_chosen && k_clamped <= 0) return;

    if (k_clamped > 0) {
        SYBILA_SAMPLING_DETAIL_NS::compute_token_logprobs_topk_kernel<<<static_cast<unsigned int>(num_rows), 512, 0, stream>>>(
            full_logits_f32, chosen_token_ids, out_chosen_logprobs,
            out_top_ids, out_top_logprobs, vocab_size, k_clamped);
    } else {
        SYBILA_SAMPLING_DETAIL_NS::compute_token_logprobs_chosen_only_kernel<<<static_cast<unsigned int>(num_rows), 512, 0, stream>>>(
            full_logits_f32, chosen_token_ids, out_chosen_logprobs, vocab_size);
    }
}

void sybila_apply_penalties_and_filter_probs(
    float* full_logits_f32, int32_t* out_argmax,
    const uint32_t* prompt_seen_bits, const uint16_t* gen_token_counts,
    const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots,
    const int32_t* lookahead_ids, int32_t lookahead_stride,
    int32_t lookahead_offset, int32_t fixed_lookahead_n,
    int32_t num_reqs, int32_t rows_per_req, int32_t vocab_size, hipStream_t stream
) {
    if (num_reqs <= 0 || rows_per_req <= 0 || vocab_size <= 0) return;
    const int64_t total_rows_i64 = int64_t(num_reqs) * int64_t(rows_per_req);
    if (total_rows_i64 <= 0 || total_rows_i64 > 0x7FFFFFFFLL) return;
    const unsigned int total_rows = static_cast<unsigned int>(total_rows_i64);
    if (total_rows <= static_cast<unsigned int>(SYBILA_SAMPLING_DETAIL_NS::kMaxSplitRows) && vocab_size >= 8192) {
        const int32_t split_ctas = SYBILA_SAMPLING_DETAIL_NS::choose_split_ctas(
            static_cast<int32_t>(total_rows), vocab_size);
        const dim3 split_grid(total_rows, static_cast<unsigned int>(split_ctas));
        SYBILA_SAMPLING_DETAIL_NS::filter_s1_penalties_max_kernel<<<split_grid, 256, 0, stream>>>(
            full_logits_f32, prompt_seen_bits, gen_token_counts,
            slot_descs, req_slots, lookahead_ids, lookahead_stride, lookahead_offset, fixed_lookahead_n,
            rows_per_req, vocab_size, split_ctas);
        SYBILA_SAMPLING_DETAIL_NS::filter_s2_compact_softmax_kernel<<<split_grid, 256, 0, stream>>>(
            full_logits_f32, out_argmax, slot_descs, req_slots, rows_per_req, vocab_size, split_ctas);
        SYBILA_SAMPLING_DETAIL_NS::filter_s3_resolve_cands_kernel<<<total_rows, 1024, 0, stream>>>(
            full_logits_f32, slot_descs, req_slots, rows_per_req, vocab_size, split_ctas);
        SYBILA_SAMPLING_DETAIL_NS::filter_s4_finalize_kernel<<<split_grid, 256, 0, stream>>>(
            full_logits_f32, vocab_size, split_ctas);
    } else {
        SYBILA_SAMPLING_DETAIL_NS::apply_penalties_and_filter_probs_kernel<<<total_rows, 1024, 0, stream>>>(
            full_logits_f32, out_argmax, prompt_seen_bits, gen_token_counts,
            slot_descs, req_slots, lookahead_ids, lookahead_stride, lookahead_offset, fixed_lookahead_n,
            rows_per_req, vocab_size);
    }
}

void sybila_sample_and_record_tokens(
    const float* probs_f32, const int32_t* argmax_ids,
    const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots,
    int32_t* out_sampled_ids, float* dst_draft_probs,
    int32_t draft_step_k, int32_t max_spec_k, uint16_t* gen_token_counts,
    uint32_t rng_tag, int32_t num_reqs, int32_t vocab_size, hipStream_t stream
) {
    if (num_reqs <= 0 || vocab_size <= 0) return;
    SYBILA_SAMPLING_DETAIL_NS::sample_and_record_tokens_kernel<<<static_cast<unsigned int>(num_reqs), 1024, 0, stream>>>(
        probs_f32, argmax_ids, slot_descs, req_slots,
        out_sampled_ids, dst_draft_probs, draft_step_k, max_spec_k,
        gen_token_counts, rng_tag, vocab_size);
}

void sybila_mtp_speculative_verify_rank0(
    const float* target_probs_f32, const int32_t* target_argmax,
    const float* draft_probs_f32, const int32_t* step_input_ids,
    const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots,
    uint16_t* gen_token_counts, int32_t* out_emitted_ids, int32_t* out_num_accepted,
    int32_t num_reqs, int32_t mtp_k, int32_t max_spec_k, int32_t vocab_size, hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k < 0 || vocab_size <= 0) return;
    SYBILA_SAMPLING_DETAIL_NS::mtp_speculative_verify_rank0_kernel<<<static_cast<unsigned int>(num_reqs), 1024, 0, stream>>>(
        target_probs_f32, target_argmax, draft_probs_f32, step_input_ids,
        slot_descs, req_slots, gen_token_counts, out_emitted_ids, out_num_accepted,
        mtp_k, max_spec_k, vocab_size);
}

void sybila_mtp_verify_and_commit(
    const int32_t* target_preds, const int32_t* step_input_ids, const int64_t* step_positions,
    const int32_t* req_slots, const int32_t* block_table,
    int32_t bt_stride, int32_t kv_block_size, int32_t state_pool_slots,
    int32_t* committed_slot, int32_t* req_seq_lens,
    int32_t* out_emitted_ids, int32_t* out_num_accepted,
    int32_t* mtp_ext_ids, int64_t* mtp_ext_pos, int64_t* mtp_ext_kv_slots,
    int32_t* next_anchor_ids, int32_t num_reqs, int32_t mtp_k, hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k < 0) return;
    const unsigned int blocks = static_cast<unsigned int>((num_reqs + 63) / 64);
    SYBILA_SAMPLING_DETAIL_NS::mtp_verify_and_commit_kernel<false><<<blocks, 64, 0, stream>>>(
        target_preds, step_input_ids, step_positions, req_slots, block_table,
        bt_stride, kv_block_size, state_pool_slots, committed_slot, req_seq_lens,
        out_emitted_ids, out_num_accepted, mtp_ext_ids, mtp_ext_pos, mtp_ext_kv_slots,
        next_anchor_ids, num_reqs, mtp_k);
}

void sybila_mtp_commit_from_decisions(
    const int32_t* decided_emitted_ids, const int32_t* decided_num_accepted,
    const int64_t* step_positions, const int32_t* req_slots, const int32_t* block_table,
    int32_t bt_stride, int32_t kv_block_size, int32_t state_pool_slots,
    int32_t* committed_slot, int32_t* req_seq_lens,
    int32_t* out_emitted_ids, int32_t* out_num_accepted,
    int32_t* mtp_ext_ids, int64_t* mtp_ext_pos, int64_t* mtp_ext_kv_slots,
    int32_t* next_anchor_ids, int32_t num_reqs, int32_t mtp_k, hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k < 0) return;
    const unsigned int blocks = static_cast<unsigned int>((num_reqs + 63) / 64);
    SYBILA_SAMPLING_DETAIL_NS::mtp_verify_and_commit_kernel<true><<<blocks, 64, 0, stream>>>(
        decided_emitted_ids, decided_num_accepted, step_positions, req_slots, block_table,
        bt_stride, kv_block_size, state_pool_slots, committed_slot, req_seq_lens,
        out_emitted_ids, out_num_accepted, mtp_ext_ids, mtp_ext_pos, mtp_ext_kv_slots,
        next_anchor_ids, num_reqs, mtp_k);
}

void sybila_mtp_select_extend_seed(
    const int32_t* mtp_ext_preds, const void* mtp_ext_h, const int32_t* num_accepted,
    const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table,
    int32_t bt_stride, int32_t kv_block_size, int32_t state_dim,
    int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots,
    void* mtp_cur_h, int32_t num_reqs, int32_t mtp_k, hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k <= 0) return;
    SYBILA_SAMPLING_DETAIL_NS::mtp_select_extend_seed_kernel<false><<<static_cast<unsigned int>(num_reqs), 256, 0, stream>>>(
        mtp_ext_preds, reinterpret_cast<const uint16_t*>(mtp_ext_h), num_accepted,
        req_slots, req_seq_lens, block_table, bt_stride, kv_block_size, state_dim,
        draft_tokens, mtp_cur_ids, mtp_cur_pos, mtp_cur_kv_slots,
        reinterpret_cast<uint16_t*>(mtp_cur_h), mtp_k);
}

void sybila_mtp_select_extend_seed_from_step_preds(
    const int32_t* mtp_step_preds, const void* mtp_ext_h, const int32_t* num_accepted,
    const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table,
    int32_t bt_stride, int32_t kv_block_size, int32_t state_dim,
    int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots,
    void* mtp_cur_h, int32_t num_reqs, int32_t mtp_k, hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k <= 0) return;
    SYBILA_SAMPLING_DETAIL_NS::mtp_select_extend_seed_kernel<true><<<static_cast<unsigned int>(num_reqs), 256, 0, stream>>>(
        mtp_step_preds, reinterpret_cast<const uint16_t*>(mtp_ext_h), num_accepted,
        req_slots, req_seq_lens, block_table, bt_stride, kv_block_size, state_dim,
        draft_tokens, mtp_cur_ids, mtp_cur_pos, mtp_cur_kv_slots,
        reinterpret_cast<uint16_t*>(mtp_cur_h), mtp_k);
}

void sybila_mtp_advance_draft_step(
    const int32_t* mtp_step_preds, const int32_t* req_slots, const int32_t* block_table,
    int32_t bt_stride, int32_t kv_block_size,
    int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots,
    int32_t draft_step_idx, int32_t num_reqs, int32_t mtp_k, hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k <= 0 || draft_step_idx < 0 || draft_step_idx >= mtp_k) return;
    const unsigned int blocks = static_cast<unsigned int>((num_reqs + 63) / 64);
    SYBILA_SAMPLING_DETAIL_NS::mtp_advance_draft_step_kernel<<<blocks, 64, 0, stream>>>(
        mtp_step_preds, req_slots, block_table, bt_stride, kv_block_size,
        draft_tokens, mtp_cur_ids, mtp_cur_pos, mtp_cur_kv_slots,
        draft_step_idx, num_reqs, mtp_k);
}

void sybila_prepare_next_step_and_publish(
    const int32_t* next_anchor_ids, const int32_t* draft_tokens,
    const int32_t* emitted_ids, const int32_t* num_accepted,
    const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table,
    int32_t bt_stride, int32_t kv_block_size,
    int32_t* step_input_ids, int64_t* step_positions, int64_t* step_kv_slots, int32_t* step_tok_req_slot,
    const int32_t* eos_ids, int32_t num_eos,
    int32_t* pinned_ring_toks, int32_t* pinned_ring_nacc, uint64_t* pinned_ring_seq,
    uint32_t* device_stop_flag, uint64_t* dev_ring_seq,
    int32_t num_reqs, int32_t max_reqs_stride, int32_t max_spec_stride, int32_t mtp_k,
    hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k < 0) return;
    SYBILA_SAMPLING_DETAIL_NS::prepare_next_step_and_publish_kernel<<<1, 256, 0, stream>>>(
        next_anchor_ids, draft_tokens, emitted_ids, num_accepted,
        req_slots, req_seq_lens, block_table, bt_stride, kv_block_size,
        step_input_ids, step_positions, step_kv_slots, step_tok_req_slot,
        eos_ids, num_eos, pinned_ring_toks, pinned_ring_nacc, pinned_ring_seq,
        device_stop_flag, dev_ring_seq, num_reqs, max_reqs_stride, max_spec_stride, mtp_k);
}

void sybila_advance_rng_steps(
    SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots,
    int32_t num_reqs, hipStream_t stream
) {
    if (slot_descs == nullptr || num_reqs <= 0) return;
    const unsigned int blocks = static_cast<unsigned int>((num_reqs + 63) / 64);
    SYBILA_SAMPLING_DETAIL_NS::advance_rng_steps_kernel<<<blocks, 64, 0, stream>>>(slot_descs, req_slots, num_reqs);
}

void sybila_penalty_commit_sampled(
    const int32_t* emitted_ids, const int32_t* num_accepted, const int32_t* req_slots,
    uint16_t* gen_token_counts, int32_t num_reqs, int32_t max_spec_stride,
    int32_t vocab_size, hipStream_t stream
) {
    if (emitted_ids == nullptr || gen_token_counts == nullptr || num_reqs <= 0 || vocab_size <= 0) return;
    const unsigned int blocks = static_cast<unsigned int>((num_reqs + 63) / 64);
    SYBILA_SAMPLING_DETAIL_NS::penalty_commit_sampled_kernel<<<blocks, 64, 0, stream>>>(
        emitted_ids, num_accepted, req_slots, gen_token_counts, num_reqs, max_spec_stride, vocab_size);
}

} // namespace sybila::kernels::SYBILA_SAMPLING_EXPORT_NS
