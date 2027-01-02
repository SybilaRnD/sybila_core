# sybila_core

[![Engine License: MIT](https://img.shields.io/badge/Engine%20License-MIT-blue.svg)](LICENSE)
[![Kernels License: AGPL v3](https://img.shields.io/badge/GPU%20Kernels-AGPL--3.0-orange.svg)](src/kernels/LICENSE)
[![Engineering Rules](https://img.shields.io/badge/Rules-Non--Regression-red.svg)](RULES.md)
[![Language: C++20 / HIP / AMDGCN](https://img.shields.io/badge/Stack-C%2B%2B20%20%7C%20HIP%20%7C%20AMDGCN-informational.svg)]()
[![Python: 0%](https://img.shields.io/badge/Python-0%25%20Build%20%26%20Runtime-brightgreen.svg)]()

**sybila_core** is a unified, zero-Python, native **C++20 / HIP / AMDGCN** LLM inference engine engineered from scratch for **AMD Instinct GPUs on ROCm** — targeting extreme single-stream latency, long-context multi-agent throughput, and hardened multi-model serving.

Originally brought up and silicon-verified on **4× AMD Instinct MI250 (`8× gfx90a` GCD, 512 GiB HBM2e, xGMI)**, `sybila_core` separates portable HIP baselines from chip-specific ISA accelerators via a 3-tier runtime `OpTable` so new AMD racks (`gfx942` MI300X, `gfx950` MI350X, RDNA) boot out-of-the-box and accept drop-in per-arch microkernels.

---

## Highlights

- **0% Python, 0% PyTorch:** Pure C++20 + HIP + pre-checked AMDGCN `.s` assembly compiled directly by CMake + ROCm `clang` into self-contained `.hsaco` modules.
- **3-Tier Multi-Rack Kernel Dispatch (`SYBILA_KERNEL_BACKEND=auto|gfx90a|cdna|generic`, 154 ops across 13 domains):**
  - `src/kernels/generic/` — portable Wave32/Wave64 pure-HIP baseline (boots on any AMD GPU).
  - `src/kernels/arch/cdna/` — proto-CDNA Wave64 + MFMA accelerated tier (`gfx90a` / `gfx942` / `gfx950`).
  - `src/kernels/arch/gfx90a/` — 140 hand-tuned AMDGCN `.s` → `.hsaco` microkernels (100% `asm_gen/` byte-exact verified) + runtime-shape BF16/FP8/MXFP4 decode & deduplicated `EP=8` MoE kernels (**0 VGPR/SGPR spills, 0 B scratch**).
- **Strict Numerical Hygiene:** Built without `-ffast-math`, `-fgpu-flush-denormals-to-zero`, or `:xnack-`; exact IEEE-754 RNE and FP32 xGMI AllReduce accumulation across 8 GCDs.
- **Topology-Agnostic Parallelism (`DP × PP × TP × EP`):** Single-process UVA P2P xGMI collectives (`TP=1/2/4/8 × PP=1/2/4/8`, overlapped multi-buffered pipelined RS+AG reaching **132 GB/s uni / 264 GB/s bi** — **1.97×–38.6× faster than RCCL**, plus automatic zero-copy Host-Staged PCIe fallback on non-P2P racks), zero-All-to-All `TP+EP`, plus **wait-free `Attn-DP + MoE-EP` UVA P2P All-to-All** (zero RCCL, 100% `hipGraph`-capturable, portable `dsv41-dp8-ep8` / `dsv41-dp4-tp2-ep8` / `nemochonk-dp4-ep4` profiles), native `EP=8` deduplicated MXFP4 MoE (**1.68×–4.26× faster** on `inter_local=2304`), and VRAM-aware preset auto-adaptation (64 GiB MI250 → 192+ GiB MI300X/MI350X).
- **Unified Multi-Model Engine (`IModelArch`):**
  - **DeepSeek-V4.1-Flash (763B MoE):** MLA-Sparse attention (4 shared KV sources, 1M context), 384 MXFP4 routed experts, 4-stream mHC Sinkhorn residual highway, 3-layer DSpark speculative decoding + Rank-256 Markov head, zero-copy `mmap` Engram host tables.
  - **NemoChonk-Nano-95B-A7B:** Hybrid 3-Householder GDP + DSA NoPE Sparse MQA + 512 MXFP4 MoE, FP8 KV/Indexer, MTP-3, Pixtral vision.
  - **Qwen4-35B-A3B-FP8:** Hybrid GatedDeltaNet + GQA/QSA with 3D M-RoPE, 4-stream HyperConnections, 256 FP8 block-128 MoE, host-mapped PLE N-gram tables, NVFP4 KV cache, MTP-3, Vision.
  - **`GenericTransformerArch` (`ModelFamily::kGeneric`):** Parametric standard Transformer backend for Dense & MoE **Llama 2/3/4, Qwen2/2.5/3, Mistral/Mixtral, Gemma 2/3** (GQA/MHA/MQA, RoPE + YaRN/Llama-3 scaling, SwiGLU/GeGLU, QK-Norm, Gemma softcapping, sliding window, BF16/FP8/MXFP4).
- **Painless Dynamic Multi-LoRA (Zero-Conversion HuggingFace PEFT):**
  - Drop in any standard HF PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`, standard & rsLoRA) via `--lora name=/path`, `--lora-dir /dir`, `--lora-merge /path` (0% runtime overhead), JSON profiles, or zero-downtime hot-load/unload (`POST /admin/lora/{load,unload}`, `GET /admin/lora/list`).
  - Request routing via `"model": "base:adapter"` or bare `"adapter"` across all 4 APIs & `sybila_gateway`, monotonic `lora_uid`-isolated `RadixPrefixCache`/ARC blocks, mixed base+LoRA batches, zero extra xGMI AllReduce, O(1) module shape safety guard, and **0% overhead when inactive**.
- **Native Constrained Decoding, Logprobs & Adaptive Speculation:**
  - Zero-dependency C++20 DFA + compressed byte-trie `VocabIndex` + Jump-Forward + **Speculative Decoding over Constrained Decoding** (`SpecGrammarVerifier` with per-position GPU bitmasks — keeps MTP/DSpark/N-gram active under `json_schema`, `json_object`, `regex`, and forced `tool_choice`).
  - Exact FP32/FP64-accum `logprobs` / `top_logprobs` (0..20) / `prompt_logprobs` and GPU sparse `logit_bias`.
  - Hardware-agnostic `Sliding-K` (online Step-1 silicon calibration), zero-weight Prompt Lookup N-gram speculation, and Sarathi dimensionless TBT-guided mixed prefill+decode chunking, with zero hot-path overhead when inactive (see [`RULES.md`](RULES.md)).
- **Hardened Multi-Protocol Serving (`sybila_gateway` + `sybila_server`):**
  - OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`), Anthropic (`/v1/messages` with `x-api-key`, `thinking`, `tool_use`, `cache_control`), `/tokenize`, `/detokenize`, `usage.prompt_tokens_details.cached_tokens`, and lock-free Prometheus `/metrics`.
  - Prefix-aware Rendezvous Hash routing, Engine Sleep/Wake (`L1`/`L2` + single-flight auto-wake), Priority+Aging + adaptive prefill chunking + KV preemption, Best-of-N (`n=1..8`), isolated `0600` `AF_UNIX` workers, and optional `/dev/shm` ARC KV offload.
  - **Memory-safe image decoding** via official **Google Wuffs v0.4** (`third_party/wuffs-v0.4.c`, PNG/JPEG/GIF/BMP/WebP with compile-time bounds safety and pre-allocation decompression-bomb caps).

---

## Silicon-Verified Benchmarks (`4× AMD Instinct MI250`, 8× `gfx90a` GCD)

### DeepSeek-V4.1-Flash (763B, MXFP4 MoE + MXFP8 Dense, 124 `.hsaco`, FP32 xGMI AR)

| Profile / Topology | HBM KV Capacity | Spec `K` | `B=1` | `B=2` | `B=4` | `B=8` | `B=16` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dsv41-speed`** (`PP=1 × TP=8`, `--no-engram`, `burst=16`) | `12.87M toks` | `K=0` | `112.3 tok/s` (`8.91 ms`) | `192.7 tok/s` | `381.0 tok/s` | `576.7 tok/s` | **`798.6 tok/s`** |
| **`dsv41-speed`** (`PP=1 × TP=8`, `--no-engram`, `burst=16`) | `12.87M toks` | `K=4` | `352.2 tok/s` | `562.8 tok/s` | `388.9 tok/s` | `579.4 tok/s` | **`740.2 tok/s`** |
| **`dsv41-speed`** (`PP=1 × TP=8`, `--no-engram`, `burst=16`) | `12.87M toks` | `K=7` | **`476.9 tok/s`** | **`639.6 tok/s`** | `363.7 tok/s` | `447.6 tok/s` | `463.2 tok/s` |
| **`dsv41-multiagent`** (`PP=4 × TP=2`, `engram=1`, `--chat`) | **`28.49M toks`** | `K=4` | `86.6 tok/s` (`TTFT 88.4 ms`) | — | — | `242.6 tok/s` | `309.5 tok/s` |

### Multi-Model Co-Hosting on One `4× MI250` Node (`sybila_gateway` on `:8000`)

| Worker | Topology | Quant / Spec | HBM KV Capacity | Transport |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** | `TP=2` (GPUs `0–1`) | FP8 MoE, NVFP4 KV, `spec_k=3`, `hipgraph=1` | `8.21M toks` (`29.6 GiB/GPU`) | `0600` `AF_UNIX` |
| **`NemoChonk-95B-A7B`** | `TP=4` (GPUs `2–5`) | MXFP4 MoE, FP8 KV/Idx, `spec_k=3`, `hipgraph=1` | `6.14M toks` (`36.8 GiB/GPU`) | `0600` `AF_UNIX` |

*(GPUs `6–7` remain free on the same node.)*

---

## Repository Layout

```text
sybila_core/
├── include/sybila/          # Public C++20 engine, model, gateway, config & C ABI headers (MIT)
├── src/
│   ├── engine/              # SybilaEngine, continuous scheduler, Unified HIPGraph (MIT)
│   ├── frontend/            # OpenAI HTTP/SSE/UDS server, gateway, presets, BPE/Tekken/Tiktoken (MIT)
│   ├── kv/                  # Paged HBM KV pool + /dev/shm ARC offload (MIT)
│   ├── models/              # Pluggable IModelArch backends: dsv41/, nemochonk/, qwen4/, generic/ (MIT)
│   ├── runtime/             # GpuContext (1-proc UVA P2P), Safetensors mmap, mini_json (MIT)
│   ├── vision/              # Google Wuffs v0.4 memory-safe decoder + vision preprocessing (MIT)
│   └── kernels/             # 3-Tier GPU Kernels & AMDGCN ISA Assembly (GNU AGPL-3.0)
│       ├── api/             # OpTable dispatch (154 ops / 13 domains) & gcnArchName auto-detection
│       ├── core/            # early_rocm_env (.init_array[0]), arch_traits, IEEE-safe math
│       ├── generic/         # Portable Wave32/Wave64 pure-HIP baseline
│       ├── arch/cdna/       # Proto-CDNA Wave64 + MFMA kernels
│       ├── arch/gfx90a/     # MI250 HIP accelerators + 140 .s kernels + offline asm_gen/
│       └── runtime/         # Self-contained .hsaco loader
├── profiles/                # Portable JSON inference, TP+EP, DP+EP & gateway profiles
├── tests/                   # 4,398 CPU checks (10 suites) + 1,562 3-tier GPU checks (6 suites)
├── docs/                    # Architecture notes & ROADMAP_IDEAS.md
├── RULES.md                 # Non-regression, zero-hardcode & numerical hygiene rules
└── third_party/             # Google Wuffs v0.4 single-file C decoder (Apache-2.0 / MIT)
```

---

## Building (ROCm / Linux, 0% Python)

### Prerequisites
- Linux with ROCm (`hipcc`, `rocblas`, `clang` / `lld` in `/opt/rocm`)
- CMake ≥ 3.20, Ninja or Make, C++20 compiler

### Build Commands

```bash
# Auto-detect local GPU architecture via rocminfo (or pass explicit list e.g. "gfx90a;gfx942")
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSYBILA_GPU_ARCHS=native

cmake --build build -j"$(nproc)"
```

All 140 `gfx90a` `.s` assembly kernels are assembled into `build/hsaco/gfx90a/` automatically by CMake without Python.

### Verification Suite

```bash
# 10 CPU, protocol, grammar, LoRA, generic-arch, DP+EP & security test suites (4,398 checks, 0% GPU)
./build/test_sybila_core_cpu
./build/test_frontend_cpu
./build/test_gateway_cpu
./build/test_grammar_cpu
./build/test_protocols_cpu
./build/test_spec_metrics_cpu
./build/test_lora_cpu
./build/test_spec_grammar_mixed_cpu
./build/test_generic_arch_cpu
./build/test_dp_ep_cpu

# 6 3-tier GPU suites (auto / cdna / generic — 1,562 checks total)
for backend in auto cdna generic; do
  SYBILA_KERNEL_BACKEND=$backend ./build/test_common_kernels_gpu
  SYBILA_KERNEL_BACKEND=$backend ./build/test_arch_kernels_gpu
  SYBILA_KERNEL_BACKEND=$backend ./build/test_lora_gpu
  SYBILA_KERNEL_BACKEND=$backend ./build/test_generic_gqa_gpu
  SYBILA_KERNEL_BACKEND=$backend ./build/test_dsv41_ep_dedup_gpu
  SYBILA_KERNEL_BACKEND=$backend ./build/test_dp_ep_gpu
done
```

---

## Quick Start

### Single-Worker Benchmark
```bash
export HIP_ENABLE_DEFERRED_LOADING=0
./build/sybila_bench --preset dsv41-speed --model /path/to/DeepSeek-V4.1-Flash \
  --max-tokens 64 --concurrent-batch 1,8,16 --chat
```

### Hardened Gateway + UDS Workers
```bash
# Edit profiles/rack-gateway-spawn.json to point api_key_file and model paths to your setup
./build/sybila_gateway --config profiles/rack-gateway-spawn.json --spawn
```

### Dynamic Multi-LoRA (Zero-Conversion HF PEFT)
```bash
# Boot with explicit adapters or auto-discover a whole folder, or hot-load live without restart
./build/sybila_server --preset qwen4-live \
  --lora coder=/path/to/peft-coder \
  --lora-dir /path/to/adapters_folder

# Hot-load / unload at runtime (localhost / AF_UNIX admin only)
curl -X POST http://127.0.0.1:8001/admin/lora/load \
  -H 'Content-Type: application/json' \
  -d '{"name":"sql","path":"/path/to/peft-sql"}'

# Call base model, "base:adapter", or bare "adapter"
curl -X POST http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4:sql","messages":[{"role":"user","content":"SELECT ..."}]}'
```

### Override Kernel Backend (Live A/B or Fallback)
```bash
# Compare chip-specific ISA vs proto-CDNA vs portable generic baseline without rebuilding
SYBILA_KERNEL_BACKEND=auto    ./build/sybila_bench ...
SYBILA_KERNEL_BACKEND=cdna    ./build/sybila_bench ...
SYBILA_KERNEL_BACKEND=generic ./build/sybila_bench ...
```

---

## Roadmap

See [`docs/ROADMAP_IDEAS.md`](docs/ROADMAP_IDEAS.md) for remaining future horizons including:
- Native **`gfx942` (MI300X/MI325X FP8 MFMA)** and **`gfx950` (MI350X MXFP4/MXFP8 MFMA)** kernel backends,
- **EAGLE-3** tree-attention speculation for models without built-in MTP/DSpark heads,
- Disaggregated Prefill / Decode and multi-node xGMI/RoCE scaling.

---

## License

`sybila_core` is dual-boundary licensed (see [`LICENSING.md`](LICENSING.md) for full details):
- **Engine, Frontend, Models, KV Cache, Vision, Profiles & Tests:** [**MIT License**](LICENSE)
- **GPU Kernels & AMDGCN Assembly (`src/kernels/**`):** [**GNU AGPL-3.0-only**](src/kernels/LICENSE)
- **Third-Party (`third_party/wuffs-v0.4.c`):** Apache-2.0 OR MIT (Google Wuffs)
