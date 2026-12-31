# Licensing Overview

`sybila_core` uses a **split dual-boundary license** to keep the runtime, model plumbing, and serving frontend maximally permissive while ensuring improvements to the custom GPU/ISA kernels remain open to the community:

| Scope | License | License File |
| :--- | :--- | :--- |
| **Core Engine, Serving, Frontend, Models, KV Cache, Vision, Tests, Build System**<br>(`include/`, `src/engine/`, `src/frontend/`, `src/kv/`, `src/models/`, `src/runtime/`, `src/vision/`, `src/main_*.cpp`, `profiles/`, `tests/`, `docs/`, `CMakeLists.txt`) | **MIT License** | [`LICENSE`](LICENSE) |
| **GPU Kernels, Device Primitives, ISA Assembly & Kernel Dispatch**<br>(`src/kernels/**`, including `generic/`, `arch/cdna/`, `arch/gfx90a/`, `core/`, `api/`, `runtime/`) | **GNU AGPL-3.0-only** | [`src/kernels/LICENSE`](src/kernels/LICENSE) / [`LICENSE-AGPL-3.0`](LICENSE-AGPL-3.0) |
| **Third-Party: Google Wuffs v0.4**<br>(`third_party/wuffs-v0.4.c`) | **Apache-2.0 OR MIT** | Embedded header in `third_party/wuffs-v0.4.c` |

## Practical Summary

- **Engine & Serving (`MIT`):** You may freely embed, modify, and use the C++20 runtime, OpenAI-compatible HTTP/SSE/UDS gateway, tokenizers, scheduler, KV cache, and model backends in open or proprietary projects.
- **GPU Kernels (`AGPL-3.0-only`):** All HIP/AMDGCN GPU kernels under `src/kernels/` are copyleft under GNU AGPL v3.0. If you modify `src/kernels/` and distribute binaries or expose a service over a network (e.g., an inference API / SaaS) backed by those modified kernels, you must make the corresponding source code of your kernel modifications available under GNU AGPL v3.0.
- For commercial licensing inquiries regarding `src/kernels/`, contact the copyright holder (`SybilaRnD`).
