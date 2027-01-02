# Engineering Rules (`sybila_core`)

These rules are non-negotiable for every commit, feature, kernel change, and production update in `sybila_core`.

---

## 1. Non-Regression & Real Value (Golden Law)

**Every new commit and critical update must be at least as fast as — or faster than — the previous version, and must deliver concrete, needed functionality or fixes.**

- **Zero hot-path tax for optional features:** Features such as constrained decoding (grammar/JSON Schema), `logprobs`, `logit_bias`, N-gram speculative drafting, metrics, preemption, sleep/wake, or additional API protocols must have **zero measurable overhead** when unused (fast-path guards, pre-allocated buffers, lock-free atomics).
- **Mandatory BEFORE / AFTER A/B on real silicon:** Before promoting any critical update to production or tagging a release, benchmark the exact same models, prompts, and concurrency tiers (`B=1` greedy/stochastic decode, long prefill TTFT, `B=4/8/16` concurrent throughput, KV block capacity, and greedy output parity) **BEFORE** and **AFTER** the swap.
- **No downgrades shipped:** If a commit introduces a throughput, latency, KV-capacity, or parity regression, diagnose and fix it — or revert it. Never accept "new features at the cost of slower inference."

---

## 2. Zero Hardcode in C++ (JSON Profiles & Live Silicon Calibration)

- **No cluster or model hardcodes in source:** Never hardcode model paths (e.g. `/data/models/...`), rack-specific presets, GPU slot topologies, or API key locations in C++ code. Built-in presets stay strictly generic and portable (`speed`, `multiagent`, `longctx`, `debug`); all model- and rack-specific configurations live in `profiles/*.json`.
- **No hardware-specific magic timing tables:** Adaptive runtime controllers (such as `Sliding-K`) must start from dimensionless analytical priors and self-calibrate online from live measured step latency — never from hardcoded millisecond tables tuned to one GPU SKU.

---

## 3. Strict Numerical Hygiene

- **Forbidden compiler flags:** Never compile with `-ffast-math`, `-fgpu-flush-denormals-to-zero`, or `:xnack-`.
- **Exact accumulation:** Preserve IEEE-754 RNE semantics, FP32 norm/reduction weights and accumulators, and FP32 xGMI AllReduce accumulation.
- **Parity check:** Any change touching kernels, attention, MoE dispatch, quantization, or sampling must preserve bit-exact / greedy parity on CPU + GPU test suites and live models.

---

## 4. 0% Python, 3-Tier Kernel Portability & Zero Spills

- **Zero Python build & runtime:** The entire engine, frontend, tests, and `.s` → `.hsaco` assembly pipeline must compile and run purely with C++20 / HIP / ROCm `clang` + CMake.
- **3-tier `OpTable` coverage:** Every new kernel op must work across all 3 tiers (`generic` pure-HIP fallback → `cdna` Wave64/MFMA → arch-specific ISA like `gfx90a`) and pass all 3 backend test passes (`auto`, `cdna`, `generic`).
- **Zero register spills:** Hand-written AMDGCN `.s` → `.hsaco` microkernels must assemble cleanly with **0 VGPR/SGPR spills and 0 B scratch**, and C++ targets must build with **0 warnings**.
- **Generator-first `.s` hygiene:** Never hand-edit checked-in `src/kernels/arch/*/asm/*.s` files directly without updating the offline generator in `asm_gen/` and passing `python3 src/kernels/arch/gfx90a/asm_gen/build_mono_hsacos.py --verify-dir src/kernels/arch/gfx90a/asm` (100% byte-for-byte parity, 0 drift).

---

## 5. Security, Hygiene & Licensing

- **Security invariants:** Keep constant-time API-key auth (`Bearer` / `x-api-key`), `0600` `AF_UNIX` worker sockets, request body/rate caps, and memory-safe image decoding (`third_party/wuffs-v0.4.c`) intact.
- **Clean public history:** Never commit secrets, personal names, internal hostnames, or unverified benchmark numbers.
- **Dual-license boundary:** Respect [`LICENSING.md`](LICENSING.md) — `MIT` for the engine/frontend/models/tests and `GNU AGPL-3.0-only` for `src/kernels/**`.
