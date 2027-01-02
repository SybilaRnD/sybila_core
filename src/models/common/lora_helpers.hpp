#pragma once

// ============================================================================
// sybila_core: Shared Static --lora-merge Helpers for Model Weight Loaders
// Ensures identical TP/GQA/MQA K/V sharding across Qwen4, NemoChonk, Generic.
// ============================================================================

#include "sybila/lora.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

#include <hip/hip_runtime.h>

namespace sybila::models_common {

// Merge PEFT Q/K/V/O adapters into a packed BF16 QKV matrix `[q_rows + 2*kv_rows, H]`
// and output projection `[H, o_in_local]` on GPU. Properly handles GQA/MQA replication
// when `num_kv_heads_total < tp_size`!
inline bool merge_packed_qkv_o_lora_bf16(
    const std::string& lora_merge_path,
    int layer_idx,
    int tp_rank, int tp_size,
    int num_kv_heads_total,
    void* qkv_proj_dev, int q_rows, int kv_rows, int hidden_size,
    void* o_proj_dev, int o_in_local,
    hipStream_t st)
{
    if (lora_merge_path.empty() || layer_idx < 0) return true;
    const int kv_tp   = std::max(1, std::min(tp_size, num_kv_heads_total));
    const int kv_rank = (tp_size <= num_kv_heads_total)
        ? tp_rank
        : ((tp_rank * num_kv_heads_total) / std::max(1, tp_size));
    const LoraShardMode kv_mode = (kv_tp == 1) ? LoraShardMode::kReplicated : LoraShardMode::kColParallel;

    bool ok = true;
    if (qkv_proj_dev != nullptr) {
        auto* qkv_bytes = static_cast<uint8_t*>(qkv_proj_dev);
        const size_t q_bytes  = static_cast<size_t>(q_rows) * static_cast<size_t>(hidden_size) * 2ULL;
        const size_t kv_bytes = static_cast<size_t>(kv_rows) * static_cast<size_t>(hidden_size) * 2ULL;
        ok &= (LoraManager::merge_adapter_tensor_into_bf16_gpu(
            lora_merge_path, layer_idx, LoraTarget::kQProj, LoraShardMode::kColParallel,
            tp_rank, tp_size, qkv_bytes, q_rows, hidden_size, st) >= 0);
        ok &= (LoraManager::merge_adapter_tensor_into_bf16_gpu(
            lora_merge_path, layer_idx, LoraTarget::kKProj, kv_mode,
            kv_rank, kv_tp, qkv_bytes + q_bytes, kv_rows, hidden_size, st) >= 0);
        ok &= (LoraManager::merge_adapter_tensor_into_bf16_gpu(
            lora_merge_path, layer_idx, LoraTarget::kVProj, kv_mode,
            kv_rank, kv_tp, qkv_bytes + q_bytes + kv_bytes, kv_rows, hidden_size, st) >= 0);
    }
    if (o_proj_dev != nullptr) {
        ok &= (LoraManager::merge_adapter_tensor_into_bf16_gpu(
            lora_merge_path, layer_idx, LoraTarget::kOProj, LoraShardMode::kRowParallel,
            tp_rank, tp_size, o_proj_dev, hidden_size, o_in_local, st) >= 0);
    }
    return ok;
}

// Merge PEFT gate/up/down adapters into a packed BF16 gate_up `[2*inter_local, H]`
// and down projection `[H, inter_local]` on GPU.
inline bool merge_packed_gate_up_down_lora_bf16(
    const std::string& lora_merge_path,
    int layer_idx,
    int tp_rank, int tp_size,
    void* gate_up_dev, int inter_local, int hidden_size,
    void* down_dev,
    hipStream_t st)
{
    if (lora_merge_path.empty() || layer_idx < 0) return true;
    bool ok = true;
    if (gate_up_dev != nullptr) {
        auto* gu_bytes = static_cast<uint8_t*>(gate_up_dev);
        const size_t half_bytes = static_cast<size_t>(inter_local) * static_cast<size_t>(hidden_size) * 2ULL;
        ok &= (LoraManager::merge_adapter_tensor_into_bf16_gpu(
            lora_merge_path, layer_idx, LoraTarget::kGateProj, LoraShardMode::kColParallel,
            tp_rank, tp_size, gu_bytes, inter_local, hidden_size, st) >= 0);
        ok &= (LoraManager::merge_adapter_tensor_into_bf16_gpu(
            lora_merge_path, layer_idx, LoraTarget::kUpProj, LoraShardMode::kColParallel,
            tp_rank, tp_size, gu_bytes + half_bytes, inter_local, hidden_size, st) >= 0);
    }
    if (down_dev != nullptr) {
        ok &= (LoraManager::merge_adapter_tensor_into_bf16_gpu(
            lora_merge_path, layer_idx, LoraTarget::kDownProj, LoraShardMode::kRowParallel,
            tp_rank, tp_size, down_dev, hidden_size, inter_local, st) >= 0);
    }
    return ok;
}

} // namespace sybila::models_common
