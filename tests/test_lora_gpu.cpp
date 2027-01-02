// ============================================================================
// sybila_core: 3-Tier GPU Parity Test for Dynamic Multi-LoRA Kernels
// Tests sybila_lora_shrink_bf16, sybila_lora_expand_add_bf16 (BF16 & F32 +
// col_offset for fused QKV), and sybila_lora_merge_bf16 across auto/cdna/generic!
// ============================================================================

#include "sybila/ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) ++g_pass;
    else { ++g_fail; std::fprintf(stderr, "  [FAIL] %s\n", msg); }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float det_val(int seed) {
    uint32_t x = static_cast<uint32_t>(seed) * 2654435761u;
    x ^= x >> 16;
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
}

} // namespace

int main() {
    if (const char* b = std::getenv("SYBILA_KERNEL_BACKEND"); b && b[0]) {
        sybila_kernel_set_backend(b);
    }
    std::printf("test_lora_gpu: backend=%s arch=%s\n",
                sybila_kernel_active_backend(), sybila_kernel_detected_arch());

    const int T         = 6;
    const int in_dim    = 256;
    const int out_dim   = 192;
    const int y_stride  = 384; // simulate fused QKV with col_offset=128
    const int y_col_off = 128;
    const int max_slots = 3;
    const int max_rank  = 32;
    const int ranks[3]  = {8, 24, 16};
    const float scales[3] = {2.0f, 1.5f, 0.5f};
    // Mixed batch: base(-1), slot 0, slot 1, base(-1), slot 2(null ptr!), slot 1
    const int32_t tok_slots[6] = {-1, 0, 1, -1, 2, 1};

    std::vector<uint16_t> h_x(static_cast<size_t>(T * in_dim));
    std::vector<uint16_t> h_y_init(static_cast<size_t>(T * y_stride));
    std::vector<float>    h_yf_init(static_cast<size_t>(T * y_stride));
    for (int i = 0; i < T * in_dim; ++i) h_x[static_cast<size_t>(i)] = f32_to_bf16(det_val(i + 11));
    for (int i = 0; i < T * y_stride; ++i) {
        const float v = det_val(i + 1000);
        h_y_init[static_cast<size_t>(i)]  = f32_to_bf16(v);
        h_yf_init[static_cast<size_t>(i)] = v;
    }

    std::vector<uint16_t> h_a0(static_cast<size_t>(ranks[0] * in_dim));
    std::vector<uint16_t> h_b0(static_cast<size_t>(out_dim * ranks[0]));
    std::vector<uint16_t> h_a1(static_cast<size_t>(ranks[1] * in_dim));
    std::vector<uint16_t> h_b1(static_cast<size_t>(out_dim * ranks[1]));
    for (size_t i = 0; i < h_a0.size(); ++i) h_a0[i] = f32_to_bf16(det_val(int(i) + 2000));
    for (size_t i = 0; i < h_b0.size(); ++i) h_b0[i] = f32_to_bf16(det_val(int(i) + 5000));
    for (size_t i = 0; i < h_a1.size(); ++i) h_a1[i] = f32_to_bf16(det_val(int(i) + 9000));
    for (size_t i = 0; i < h_b1.size(); ++i) h_b1[i] = f32_to_bf16(det_val(int(i) + 19000));

    // CPU FP64 reference
    std::vector<double> ref_bf16(static_cast<size_t>(T * y_stride));
    std::vector<double> ref_f32(static_cast<size_t>(T * y_stride));
    for (int i = 0; i < T * y_stride; ++i) {
        ref_bf16[static_cast<size_t>(i)] = bf16_to_f32(h_y_init[static_cast<size_t>(i)]);
        ref_f32[static_cast<size_t>(i)]  = h_yf_init[static_cast<size_t>(i)];
    }
    for (int t = 0; t < T; ++t) {
        const int s = tok_slots[t];
        if (s != 0 && s != 1) continue;
        const auto& A = (s == 0) ? h_a0 : h_a1;
        const auto& B = (s == 0) ? h_b0 : h_b1;
        const int R = ranks[s];
        const double sc = scales[s];
        std::vector<double> tmp(static_cast<size_t>(R), 0.0);
        for (int r = 0; r < R; ++r) {
            for (int k = 0; k < in_dim; ++k) {
                tmp[static_cast<size_t>(r)] +=
                    double(bf16_to_f32(h_x[static_cast<size_t>(t * in_dim + k)])) *
                    double(bf16_to_f32(A[static_cast<size_t>(r * in_dim + k)]));
            }
            tmp[static_cast<size_t>(r)] *= sc;
        }
        for (int n = 0; n < out_dim; ++n) {
            double acc = 0.0;
            for (int r = 0; r < R; ++r) {
                acc += tmp[static_cast<size_t>(r)] * double(bf16_to_f32(B[static_cast<size_t>(n * R + r)]));
            }
            ref_bf16[static_cast<size_t>(t * y_stride + y_col_off + n)] += acc;
            ref_f32[static_cast<size_t>(t * y_stride + y_col_off + n)]  += acc;
        }
    }

    // Upload to GPU
    uint16_t *d_x, *d_y, *d_a0, *d_b0, *d_a1, *d_b1;
    float *d_yf, *d_tmp, *d_scales;
    int32_t *d_ranks, *d_tslots;
    const void **d_aptrs, **d_bptrs;

    (void)hipMalloc(&d_x, h_x.size() * 2);
    (void)hipMalloc(&d_y, h_y_init.size() * 2);
    (void)hipMalloc(&d_yf, h_yf_init.size() * 4);
    (void)hipMalloc(&d_tmp, static_cast<size_t>(T * max_rank) * 4);
    (void)hipMalloc(&d_a0, h_a0.size() * 2);
    (void)hipMalloc(&d_b0, h_b0.size() * 2);
    (void)hipMalloc(&d_a1, h_a1.size() * 2);
    (void)hipMalloc(&d_b1, h_b1.size() * 2);
    (void)hipMalloc(&d_ranks, sizeof(ranks));
    (void)hipMalloc(&d_scales, sizeof(scales));
    (void)hipMalloc(&d_tslots, sizeof(tok_slots));
    (void)hipMalloc(&d_aptrs, sizeof(void*) * max_slots);
    (void)hipMalloc(&d_bptrs, sizeof(void*) * max_slots);

    const void* h_ap[3] = {d_a0, d_a1, nullptr};
    const void* h_bp[3] = {d_b0, d_b1, nullptr};
    (void)hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_y, h_y_init.data(), h_y_init.size() * 2, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_yf, h_yf_init.data(), h_yf_init.size() * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_a0, h_a0.data(), h_a0.size() * 2, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_b0, h_b0.data(), h_b0.size() * 2, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_a1, h_a1.data(), h_a1.size() * 2, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_b1, h_b1.data(), h_b1.size() * 2, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_ranks, ranks, sizeof(ranks), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_scales, scales, sizeof(scales), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_tslots, tok_slots, sizeof(tok_slots), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_aptrs, h_ap, sizeof(h_ap), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_bptrs, h_bp, sizeof(h_bp), hipMemcpyHostToDevice);

    sybila_lora_shrink_bf16(d_x, in_dim, 0, d_aptrs, d_ranks, d_scales, d_tslots,
                            d_tmp, T, in_dim, max_slots, max_rank, nullptr);
    sybila_lora_expand_add_bf16(d_tmp, d_bptrs, d_ranks, d_tslots,
                                d_y, y_stride, y_col_off, T, out_dim, max_slots, max_rank, 0, nullptr);
    sybila_lora_expand_add_bf16(d_tmp, d_bptrs, d_ranks, d_tslots,
                                d_yf, y_stride, y_col_off, T, out_dim, max_slots, max_rank, 1, nullptr);
    (void)hipDeviceSynchronize();

    std::vector<uint16_t> got_bf16(h_y_init.size());
    std::vector<float>    got_f32(h_yf_init.size());
    (void)hipMemcpy(got_bf16.data(), d_y, got_bf16.size() * 2, hipMemcpyDeviceToHost);
    (void)hipMemcpy(got_f32.data(), d_yf, got_f32.size() * 4, hipMemcpyDeviceToHost);

    double max_rel_bf16 = 0.0, max_err_f32 = 0.0;
    int max_bf16_ulps = 0;
    bool untampered_ok = true;
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < y_stride; ++c) {
            const size_t idx = static_cast<size_t>(t * y_stride + c);
            const bool active_slice = (tok_slots[t] == 0 || tok_slots[t] == 1) &&
                                      (c >= y_col_off && c < y_col_off + out_dim);
            if (!active_slice) {
                if (got_bf16[idx] != h_y_init[idx] || got_f32[idx] != h_yf_init[idx]) {
                    untampered_ok = false;
                }
            }
            const double got_b = double(bf16_to_f32(got_bf16[idx]));
            const double abs_e = std::fabs(got_b - ref_bf16[idx]);
            max_rel_bf16 = std::max(max_rel_bf16, abs_e / std::max(1.0, std::fabs(ref_bf16[idx])));
            const uint16_t ref_u = f32_to_bf16(static_cast<float>(ref_bf16[idx]));
            const int ulp_diff = std::abs(static_cast<int>(got_bf16[idx]) - static_cast<int>(ref_u));
            max_bf16_ulps = std::max(max_bf16_ulps, ulp_diff);
            max_err_f32  = std::max(max_err_f32, std::fabs(double(got_f32[idx]) - ref_f32[idx]));
        }
    }
    check(untampered_ok, "base tokens, null-adapter slot & non-sliced cols untouched bit-for-bit");
    check(max_rel_bf16 < 1.0e-2 && max_bf16_ulps <= 1, "mixed-batch BF16 LoRA shrink+expand parity (<=1 ULP) vs FP64");
    check(max_err_f32  < 1.0e-4, "mixed-batch FP32 LoRA shrink+expand parity vs FP64");

    // Test sybila_lora_merge_bf16
    std::vector<uint16_t> h_w(static_cast<size_t>(out_dim * in_dim));
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = f32_to_bf16(det_val(int(i) + 31000));
    uint16_t* d_w = nullptr;
    (void)hipMalloc(&d_w, h_w.size() * 2);
    (void)hipMemcpy(d_w, h_w.data(), h_w.size() * 2, hipMemcpyHostToDevice);
    sybila_lora_merge_bf16(d_w, d_a0, d_b0, out_dim, in_dim, ranks[0], scales[0], nullptr);
    (void)hipDeviceSynchronize();
    std::vector<uint16_t> got_w(h_w.size());
    (void)hipMemcpy(got_w.data(), d_w, got_w.size() * 2, hipMemcpyDeviceToHost);

    double max_err_merge = 0.0;
    for (int n = 0; n < out_dim; ++n) {
        for (int k = 0; k < in_dim; ++k) {
            double acc = bf16_to_f32(h_w[static_cast<size_t>(n * in_dim + k)]);
            for (int r = 0; r < ranks[0]; ++r) {
                acc += double(scales[0]) *
                       double(bf16_to_f32(h_b0[static_cast<size_t>(n * ranks[0] + r)])) *
                       double(bf16_to_f32(h_a0[static_cast<size_t>(r * in_dim + k)]));
            }
            const double got = bf16_to_f32(got_w[static_cast<size_t>(n * in_dim + k)]);
            max_err_merge = std::max(max_err_merge, std::fabs(got - acc));
        }
    }
    check(max_err_merge < 2.0e-2, "sybila_lora_merge_bf16 parity vs FP64");

    (void)hipFree(d_x); (void)hipFree(d_y); (void)hipFree(d_yf); (void)hipFree(d_tmp);
    (void)hipFree(d_a0); (void)hipFree(d_b0); (void)hipFree(d_a1); (void)hipFree(d_b1);
    (void)hipFree(d_ranks); (void)hipFree(d_scales); (void)hipFree(d_tslots);
    (void)hipFree(d_aptrs); (void)hipFree(d_bptrs); (void)hipFree(d_w);

    std::printf("test_lora_gpu: %d passed, %d failed (rel_bf16=%.4e ulp=%d err_f32=%.4e err_merge=%.4e)\n",
                g_pass, g_fail, max_rel_bf16, max_bf16_ulps, max_err_f32, max_err_merge);
    return (g_fail == 0) ? 0 : 1;
}
