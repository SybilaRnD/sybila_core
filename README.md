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
- **3-Tier Multi-Rack Kernel Dispatch (`SYBILA_KERNEL_BACKEND=auto|gfx90a|cdna|generic`):**
  - `src/kernels/generic/` — portable Wave32/Wave64 pure-HIP baseline (boots on any AMD GPU).
  - `src/kernels/arch/cdna/` — proto-CDNA Wave64 + MFMA accelerated tier (`gfx90a` / `gfx942` / `gfx950`).
  - `src/kernels/arch/gfx90a/` — 124 hand-tuned AMDGCN `.s` → `.hsaco` microkernels + 4-wave split-K MXFP8/MXFP4 kernels (**0 VGPR/SGPR spills, 0 B scratch**).
- **Strict Numerical Hygiene:** Built without `-ffast-math`, `-fgpu-flush-denormals-to-zero`, or `:xnack-`; exact IEEE-754 RNE and FP32 xGMI AllReduce accumulation across 8 GCDs.
- **Topology-Agnostic Parallelism (`PP × TP × EP`):** Single-process UVA P2P xGMI collectives (`TP=1/2/4/8 × PP=1/2/4/8`) plus zero-All-to-All Expert Parallelism (`TP+EP`, `DP=1`) with automatic `.hsaco` dispatch across all topologies (including zero-extra-VRAM 288-sliced MXFP4 MoE) and VRAM-aware preset auto-adaptation (64 GiB MI250 → 192+ GiB MI300X/MI350X).
- **Unified Multi-Model Engine (`IModelArch`):**
  - **DeepSeek-V4.1-Flash (763B MoE):** MLA-Sparse attention (4 shared KV sources, 1M context), 384 MXFP4 routed experts, 4-stream mHC Sinkhorn residual highway, 3-layer DSpark speculative decoding + Rank-256 Markov head, zero-copy `mmap` Engram host tables.
  - **NemoChonk-Nano-95B-A7B:** Hybrid 3-Householder GDP + DSA NoPE Sparse MQA + 512 MXFP4 MoE, FP8 KV/Indexer, MTP-3, Pixtral vision.
  - **Qwen4-35B-A3B-FP8:** Hybrid GatedDeltaNet + GQA/QSA with 3D M-RoPE, 4-stream HyperConnections, 256 FP8 block-128 MoE, host-mapped PLE N-gram tables, NVFP4 KV cache, MTP-3, Vision.
- **Native Constrained Decoding, Logprobs & Adaptive Speculation:**
  - Zero-dependency C++20 DFA + compressed byte-trie `VocabIndex` + Jump-Forward + GPU bitmask for `json_schema`, `json_object`, `regex`, and forced `tool_choice`.
  - Exact FP32/FP64-accum `logprobs` / `top_logprobs` (0..20) / `prompt_logprobs` and GPU sparse `logit_bias`.
  - Hardware-agnostic `Sliding-K` (online Step-1 silicon calibration) and zero-weight Prompt Lookup N-gram speculation, with zero hot-path overhead when inactive (see [`RULES.md`](RULES.md)).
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
│   ├── models/              # Pluggable IModelArch backends: dsv41/, nemochonk/, qwen4/ (MIT)
│   ├── runtime/             # GpuContext (1-proc UVA P2P), Safetensors mmap, mini_json (MIT)
│   ├── vision/              # Google Wuffs v0.4 memory-safe decoder + vision preprocessing (MIT)
│   └── kernels/             # 3-Tier GPU Kernels & AMDGCN ISA Assembly (GNU AGPL-3.0)
│       ├── api/             # OpTable dispatch & gcnArchName runtime auto-detection
│       ├── core/            # early_rocm_env (.init_array[0]), arch_traits, IEEE-safe math
│       ├── generic/         # Portable Wave32/Wave64 pure-HIP baseline
│       ├── arch/cdna/       # Proto-CDNA Wave64 + MFMA kernels
│       ├── arch/gfx90a/     # MI250 HIP accelerators + 124 .s kernels + offline asm_gen/
│       └── runtime/         # Self-contained .hsaco loader
├── profiles/                # Portable JSON inference, TP+EP & gateway profiles
├── tests/                   # 3,206 CPU checks (6 suites) + 483 3-tier GPU checks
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

All 124 `gfx90a` `.s` assembly kernels are assembled into `build/hsaco/gfx90a/` automatically by CMake without Python.

### Verification Suite

```bash
# 6 CPU, protocol, grammar, speculative & security test suites (3,206 checks, 0% GPU)
./build/test_sybila_core_cpu
./build/test_frontend_cpu
./build/test_gateway_cpu
./build/test_grammar_cpu
./build/test_protocols_cpu
./build/test_spec_metrics_cpu

# 3-tier GPU regression on a single GPU (auto / cdna / generic — 483 checks)
for backend in auto cdna generic; do
  SYBILA_KERNEL_BACKEND=$backend ./build/test_common_kernels_gpu
  SYBILA_KERNEL_BACKEND=$backend ./build/test_arch_kernels_gpu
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

### Override Kernel Backend (Live A/B or Fallback)
```bash
# Compare chip-specific ISA vs proto-CDNA vs portable generic baseline without rebuilding
SYBILA_KERNEL_BACKEND=auto    ./build/sybila_bench ...
SYBILA_KERNEL_BACKEND=cdna    ./build/sybila_bench ...
SYBILA_KERNEL_BACKEND=generic ./build/sybila_bench ...
```

---

## Roadmap

See [`docs/ROADMAP_IDEAS.md`](docs/ROADMAP_IDEAS.md) for planned work including:
- **`Attn-DP + MoE-EP`** with device-side UVA P2P All-to-All for ultra-long-context multi-agent fleets,
- Native **`gfx942` (MI300X/MI325X FP8 MFMA)** and **`gfx950` (MI350X MXFP4/MXFP8 MFMA)** kernel backends,
- Disaggregated Prefill / Decode and multi-node xGMI/RoCE scaling.

---

## License

`sybila_core` is dual-boundary licensed (see [`LICENSING.md`](LICENSING.md) for full details):
- **Engine, Frontend, Models, KV Cache, Vision, Profiles & Tests:** [**MIT License**](LICENSE)
- **GPU Kernels & AMDGCN Assembly (`src/kernels/**`):** [**GNU AGPL-3.0-only**](src/kernels/LICENSE)
- **Third-Party (`third_party/wuffs-v0.4.c`):** Apache-2.0 OR MIT (Google Wuffs)
