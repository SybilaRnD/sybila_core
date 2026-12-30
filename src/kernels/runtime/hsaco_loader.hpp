#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace sybila::hsaco {

// ============================================================================
// Packed Level-3 AMDGCN .hsaco KernArgs Structs (DSV4.1 v20 / v21 / v22)
// Every struct matches the exact .kernarg_segment_size of the assembled .hsaco.
// ============================================================================

struct __attribute__((packed)) PrefillMxfp4G1Args {
    uint64_t x;        // 0x00: const bf16*  [T, 5120]
    uint64_t w13_p;    // 0x08: const uint2* [E, 18, 160, 64]
    uint64_t s13_p;    // 0x10: const u8*    [E, 18, 160, 32]
    uint64_t tile_exp; // 0x18: const i32*   [max_tiles]
    uint64_t tile_off; // 0x20: const i32*   [max_tiles]
    uint64_t tile_cnt; // 0x28: const i32*   [max_tiles]
    uint64_t order;    // 0x30: const i32*   [T * topk]
    uint64_t inter;    // 0x38: bf16*        [T * topk, 288]
    uint64_t lut_ptr;  // 0x40: const u32*   [256]
    float    limit;    // 0x48: SwiGLU clamp limit
    uint32_t _pad = 0; // 0x4C: pad to 80 B
};
static_assert(sizeof(PrefillMxfp4G1Args) == 80, "PrefillMxfp4G1Args must be 80 bytes");

struct __attribute__((packed)) PrefillMxfp4G2Args {
    uint64_t inter;    // 0x00
    uint64_t w2_p;     // 0x08
    uint64_t s2_p;     // 0x10
    uint64_t tile_exp; // 0x18
    uint64_t tile_off; // 0x20
    uint64_t tile_cnt; // 0x28
    uint64_t order;    // 0x30
    uint64_t slot_w;   // 0x38
    uint64_t out_ptr;  // 0x40
    uint64_t lut_ptr;  // 0x48
};
static_assert(sizeof(PrefillMxfp4G2Args) == 80, "PrefillMxfp4G2Args must be 80 bytes");

struct __attribute__((packed)) DecodeMxfp4G1Args {
    uint64_t x;        // 0x00
    uint64_t w_u;      // 0x08
    uint64_t s_u;      // 0x10
    uint64_t exp_ids;  // 0x18
    uint64_t grp_offs; // 0x20
    uint64_t grp_cnts; // 0x28
    uint64_t order;    // 0x30
    uint64_t out_ptr;  // 0x38
    uint64_t lut_ptr;  // 0x40
    int32_t  TL;       // 0x48
    float    limit;    // 0x4C
};
static_assert(sizeof(DecodeMxfp4G1Args) == 80, "DecodeMxfp4G1Args must be 80 bytes");

struct __attribute__((packed)) DecodeMxfp4G2Args {
    uint64_t inter;    // 0x00
    uint64_t w2_u;     // 0x08
    uint64_t s2_u;     // 0x10
    uint64_t exp_ids;  // 0x18
    uint64_t grp_offs; // 0x20
    uint64_t grp_cnts; // 0x28
    uint64_t order;    // 0x30
    uint64_t slot_w;   // 0x38
    uint64_t out_f32;  // 0x40
    uint64_t lut_ptr;  // 0x48
};
static_assert(sizeof(DecodeMxfp4G2Args) == 80, "DecodeMxfp4G2Args must be 80 bytes");

struct __attribute__((packed)) DecodeMxfp8Args {
    uint64_t x;        // 0x00
    uint64_t w_p;      // 0x08
    uint64_t s_p;      // 0x10
    uint64_t out_ptr;  // 0x18
    int32_t  M;        // 0x20
    uint32_t _pad = 0; // 0x24
};
static_assert(sizeof(DecodeMxfp8Args) == 40, "DecodeMxfp8Args must be 40 bytes");

struct __attribute__((packed)) DecodeMxfp8QropeArgs {
    uint64_t x;          // 0x00
    uint64_t w_p;        // 0x08
    uint64_t s_p;        // 0x10
    uint64_t out_ptr;    // 0x18
    int32_t  M;          // 0x20
    int32_t  cs_stride;  // 0x24
    uint64_t positions;  // 0x28
    uint64_t cos_sin;    // 0x30
};
static_assert(sizeof(DecodeMxfp8QropeArgs) == 56, "DecodeMxfp8QropeArgs must be 56 bytes");

struct __attribute__((packed)) DecodeMxfp8FusedSkArgs {
    uint64_t x;            // 0x00
    uint64_t w_p;          // 0x08
    uint64_t s_p;          // 0x10
    uint64_t out_ptr;      // 0x18
    int32_t  M;            // 0x20
    uint32_t _pad = 0;     // 0x24
    uint64_t partial_ptr;  // 0x28
    uint64_t done_cnt_ptr; // 0x30
};
static_assert(sizeof(DecodeMxfp8FusedSkArgs) == 56, "DecodeMxfp8FusedSkArgs must be 56 bytes");

struct __attribute__((packed)) DecodeMxfp8SigArgs {
    uint64_t x;              // 0x00
    uint64_t w_p;            // 0x08
    uint64_t s_p;            // 0x10
    uint64_t out_ptr;        // 0x18
    int32_t  M;              // 0x20
    uint32_t _pad = 0;       // 0x24
    uint64_t done_cnt_ptr;   // 0x28
    uint64_t aux_flag_ptr;   // 0x30
    uint64_t step_epoch_ptr; // 0x38
};
static_assert(sizeof(DecodeMxfp8SigArgs) == 64, "DecodeMxfp8SigArgs must be 64 bytes");

struct __attribute__((packed)) DecodeBf16Args {
    uint64_t A;        // 0x00
    uint64_t B;        // 0x08
    uint64_t C;        // 0x10
    int32_t  M;        // 0x18
    uint32_t _pad = 0; // 0x1C (required: kernel executes s_load_dwordx4 @ 0x10)
};
static_assert(sizeof(DecodeBf16Args) == 32, "DecodeBf16Args must be 32 bytes");

// ============================================================================
// Self-Contained HSACO Directory Auto-Discovery (Zero --opt-dir Required!)
// Search priority:
//   1. explicit_opt_dir/<arch_name> then explicit_opt_dir (if non-empty)
//   2. $SYBILA_HSACO_DIR/<arch_name> then $SYBILA_HSACO_DIR
//   3. <dir_of_libsybila_core.so>/hsaco/<arch_name>
//   4. <dir_of_executable>/hsaco/<arch_name>
//   5. ./hsaco/<arch_name>
// Returns the first existing directory containing at least one *.hsaco file,
// or empty string if none is found (never fatal).
// ============================================================================
std::string resolve_hsaco_dir(const std::string& arch_name,
                              const std::string& explicit_opt_dir = "");

// ============================================================================
// Per-Device Level-3 .hsaco Module Registry (100% HIPGraph-Safe!)
// ============================================================================

struct LoadedHsaco {
    hipModule_t   module   = nullptr;
    hipFunction_t function = nullptr;
};

class HsacoRegistry {
public:
    HsacoRegistry() = default;
    ~HsacoRegistry();

    HsacoRegistry(const HsacoRegistry&) = delete;
    HsacoRegistry& operator=(const HsacoRegistry&) = delete;

    // Load a single `<dir>/<stem>.hsaco` and resolve kernel symbol `symbol_name` (defaults to `stem`).
    bool load_one(const std::string& dir, const std::string& stem, const std::string& symbol_name = "");

    // Load every `<dir>/<stem>.hsaco` from a list of stems; returns count loaded (non-fatal for missing optional stems).
    size_t load_many(const std::string& dir, const std::vector<std::string>& stems);

    // Discover and load every `*.hsaco` inside `dir` (symbol name = file stem); returns count loaded.
    size_t load_all_in_dir(const std::string& dir);

    // Lookup a loaded kernel function by stem (returns nullptr if not loaded).
    hipFunction_t get(const std::string& stem) const noexcept;
    bool has(const std::string& stem) const noexcept { return get(stem) != nullptr; }
    size_t size() const noexcept { return entries_.size(); }

    // Unload all hipModule_t handles cleanly.
    void unload_all();

    // Launch helper using packed kernargs buffer (HIPGraph-capturable!).
    template <typename ArgsT>
    static hipError_t launch(
        hipFunction_t fn,
        uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
        uint32_t block_x, uint32_t block_y, uint32_t block_z,
        uint32_t shared_mem_bytes,
        hipStream_t stream,
        const ArgsT& args
    ) {
        if (!fn) return hipErrorInvalidDeviceFunction;
        ArgsT local_args = args;
        size_t sz = sizeof(ArgsT);
        void* config[] = {
            HIP_LAUNCH_PARAM_BUFFER_POINTER, &local_args,
            HIP_LAUNCH_PARAM_BUFFER_SIZE,    &sz,
            HIP_LAUNCH_PARAM_END
        };
        return hipModuleLaunchKernel(
            fn,
            grid_x, grid_y, grid_z,
            block_x, block_y, block_z,
            shared_mem_bytes, stream,
            nullptr, config);
    }

private:
    std::unordered_map<std::string, LoadedHsaco> entries_;
};

} // namespace sybila::hsaco
