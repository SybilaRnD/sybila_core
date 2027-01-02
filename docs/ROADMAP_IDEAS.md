# sybila_core — Roadmap & Future Ideas

> Копилка проработанных архитектурных идей на будущее. Каждая идея зафиксирована с честной физикой (плюсы/минусы под `4× MI250` и будущие стойки), точками входа в коде и критериями проверки, чтобы можно было в любой момент вернуться и реализовать без повторной раскурки.

---

## 1. `TP+EP` (без `DP`) — Zero-All-to-All Expert Parallelism по тиру моделей (Phase 1)

**Статус:** ✅ Реализовано и проверено на кремнии (`--ep`, `profiles/{qwen4-ep2,nemochonk-ep2,nemochonk-ep4,dsv41-ep8}.json`, `sybila_moe_plan_groups_ep` в `generic` + `cdna`).  
**Применимо ко всем 3 MoE-архитектурам движка:** `Qwen4-35B-A3B`, `NemoChonk-95B-A7B`, `DeepSeek-V4.1-Flash`.

### Целевая матрица `TP+EP` по тиру моделей (`ep_size == tp_size`, `DP=1`)

| Тир / Модель | GCD | Конфиг (`TP+EP`) | Экспертов / GCD | `topK` | Полный `moe_inter` (vs `TP`-ломтик) | Ожидаемый характер работы |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Малый:** `Qwen4-35B-A3B` | `2` | **`TP=2 + EP=2`** (`qwen4-ep2`) | `128` из `256` | `8` | `512` (vs `256`, 4 FP8-блока вместо 2) | Минимальный дисбаланс даже на `B=1` (`~4 vs 4`), 2× меньше экспертных задач/GCD |
| **Средний:** `NemoChonk-95B-A7B` | `2` | **`TP=2 + EP=2`** (`nemochonk-ep2`) | `256` из `512` | `10` | `4096` (vs `2048`) | 2× длиннее `K` в `W2`, мягкий дисбаланс (`~5 vs 5` на `B=1`) |
| **Средний:** `NemoChonk-95B-A7B` | `4` | **`TP=4 + EP=4`** (`nemochonk-ep4`) | `128` из `512` | `10` | `4096` (vs `1024`) | 4× меньше экспертных задач/GCD, сильный буст префилла и `B=8..32` |
| **Флагман:** `DeepSeek-V4.1-Flash` | `8` | **`TP=8 + EP=8`** (`dsv41-ep8`) | `48` из `384` | `6` | `2304` (vs `288`) | 8× длиннее `K` в `W2`, сильный буст префилла и `B=16..32`; на `B=1` просадка ~1.5–2× из-за дисбаланса `6` по `8` |

### Ключевой инсайт (почему это дёшево реализовать для всех трёх семейств)
В режиме `Attention = TP=N (DP=1)` + `MoE = EP=N`:
1. После Attention AllReduce + FFN prenorm вход `x_norm[T, H]` и выходы роутера `topk_ids[T, K]` / `topk_w[T, K]` **уже идентичны на всех `N` GCD**.
2. Значит, **All-to-All Dispatch перед MoE НЕ нужен!**
3. Каждый GCD `r ∈ [0..N-1]` хранит **`E / N` целых экспертов** (полный `moe_inter` вместо `moe_inter / N`, ровно тот же объём VRAM/GPU), фильтрует только пары `(t, k)` со своими локальными экспертами `eid ∈ [r*(E/N), (r+1)*(E/N))`, считает их в `moe_out_f32[T, H]` (остальные токены дают вклад `0`), и затем делает **уже существующий `xGMI AllReduce`**.
4. **Не нужно трогать** `SybilaEngine`, планировщик, KV-пул, prefix cache, MTP/DSpark, Engram/PLE, `hipGraph` и Attention.

### Честная физика: что даст, а что НЕ даст
- **Что ускорит:**
  - **Prefill (`T = 4096`) и мультиагентные батчи (`B = 8..32`):** в `N×` меньше экспертных задач на GCD и в `N×` длиннее `K`-цикл в `W2` (`512` у Qwen4, `4096` у NemoChonk, `2304` у DSV4.1).
  - **0% пузыря `PP`:** все GCD синхронно работают над одним слоем.
- **Что НЕ изменится:**
  - **Объём KV-кэша останется прежним** (`8.21M` Qwen4 / `6.14M` NemoChonk / `12.87M` DSV4.1) — потому что KV принадлежит Attention (`DP=1`).
- **Где компромисс (`B=1`):**
  - На `TP=2 + EP=2` (`topK=8..10`) дисбаланс на `B=1` минимальный (`Qwen4`/`NemoChonk` могут быть близки к `TP` или даже быстрее на батче `B>=2`).
  - На `TP=8 + EP=8` (`topK=6` по `8` GCD) `B=1` просядет ~в 1.5–2× → поэтому `EP` всегда включается опционально через `ep_size` / профиль (`*-ep*`), не ломая существующие `*-speed`/`*-live`.

### Точки входа в коде
1. `include/sybila/config.hpp` — добавить `int ep_size = 1;` (инвариант: `ep_size == 1 || ep_size == tp_size`).
2. `src/models/qwen4/qwen4_arch.cpp`, `src/models/nemochonk/nemochonk_arch.cpp`, `src/models/dsv41/dsv41_arch.cpp`:
   - Загрузка весов экспертов: при `ep_size > 1` загружать срез `[ep_rank * local_E .. (ep_rank + 1) * local_E)` с полным `moe_inter_l = moe_inter_size`.
   - Построение `moe_exp_counts/offs/sorted`: локальная фильтрация `eid ∈ [exp_start, exp_end)` → `local_eid = eid - exp_start` (+ гарантированное обнуление `moe_out_f32` для токенов с 0 локальных экспертов).
   - **Важно для DSV4.1:** добавить нативный MXFP4 batched-GEMM / `.hsaco` под полный `inter = 2304` (особенно `W2` с `K = 2304`), а не только 8× слайсинг по `288`.

### Критерии приёмки
- Побитовый/числовой паритет `TP+EP` vs `TP` на жадном декоде для всех 3 семейств (`Qwen4`, `NemoChonk`, `DSV4.1`).
- A/B-замер на `rack`: `prefill tok/s`, `B=1`, `B=8`, `B=16`, `B=32` (`TP+EP` vs `TP`).

---

## 2. `Attn-DP + MoE-EP` — Датацентровый мультиагент (`DP=4×TP=2 + EP=8` / `DP=8 + EP=8`, Phase 2)

**Статус:** ✅ Реализовано и проверено на кремнии (`include/sybila/dp_ep.hpp`, `src/engine/dp_ep.cpp`, `src/kernels/{generic/comm,arch/cdna/hip}/xgmi_alltoall.hip`, `--dp`, профили `profiles/{dsv41-dp8-ep8,dsv41-dp4-tp2-ep8,nemochonk-dp4-ep4}.json`; **167/167** CPU + **38/38** GPU-тестов включая live 2-GPU UVA P2P, 8-ранговый `DP=8+EP=8`, 4× `hipGraph` replay, **0 B scratch / 0 spills**, **0-ULP** паритет `generic == cdna`).  
**Применимо к:** `DeepSeek-V4.1-Flash`, `NemoChonk-95B-A7B`.

### Зачем это нужно (главные 3 буста)
1. **Снятие 8× дублирования MLA/DSA KV и Index-K трафика:**
   - В DSV4.1 общий KV-латент (`584 B/tok`) и `idx_k` (`132 B/tok`) едины на все 64 головы. В `TP=8` все 8 GCD читают один и тот же KV 8 раз ради `8` голов каждый.
   - В `Attn-DP=8` каждый GCD обслуживает `B/8` запросов, но прогоняет сразу все 64 MLA-головы и 32 Indexer-головы → **HBM-трафик чтения KV и `idx_k` падает в 8×** (на `B=16 @ 200K+` это мегаватты экономии), и **исчезают все 40 Attention AllReduce**.
2. **Умножение KV-кэша без пузыря `PP`:**
   - Репликация dense/attn весов DSV4.1 стоит всего `~7 GiB/GPU`.
   - **`Attn-DP=8 + MoE-EP=8`** даёт **`~65–72M`** уникальных токенов KV (**5.5×** к `TP=8`, **2.5×** к `PP=4×TP=2`) при **0% пузыря `PP`**.
   - Компромисс **`Attn-DP=4 (TP=2 внутри каждой MI250) + MoE-EP=8`** даёт **`~40–45M`** KV, 0 межкартового Attention AR и мягче на `B=1`.
3. **Device-side `xGMI UVA P2P All-to-All` (мини-DeepEP без RCCL):**
   - Поскольку `sybila_core` работает в **1 процессе с прямым UVA P2P на 8 GCD**, Dispatch/Combine перед/после MoE реализуется одним лёгким кастомным ядром поверх `peer_ptrs[8]` и совместим с `hipGraph`.

### Основные инженерные задачи
- Синхронизация DP-ранков в `src/engine/sybila_engine.cpp` и `src/engine/scheduler.cpp`:
  - Idle DP-ранки обязаны входить в dummy-слой (пропуск Attention, участие в MoE All-to-All для чужих токенов).
  - Согласование chunked-prefill и decode-шагов между DP-ранками, чтобы 7 ранков не стояли в ожидании 1 длинного префилла.
- Prefix-aware маршрутизация запросов между DP-ранками (хэш префикса системного промпта / ветки агента → выбор DP-ранка с максимальным hit-rate).

---

## 3. Непрерывный (Undrained) межшаговый PP-пайплайн и профиль `PP=2 × TP=4`

**Статус:** Идея на случай многонодового деплоя (по сети, где нет xGMI) или моделей с тяжёлым KV.

### Суть
- Текущий `PP=4 × TP=2` осушает пайплайн на каждом шаге декода (`M = 4` микробатча, `4 + 4 - 1 = 7` волн → **43% времени в fill/drain пузыре**).
- **Быстрый вариант:** добавить профиль **`PP=2 × TP=4`** (для DSV4.1 это ~`22M KV`, вдвое выше `B=1` (~`170 tok/s`), пузырь 33% вместо 43%, 2 слайса MoE вместо 4).
- **Глубокий вариант:** непрерывное (undrained) конвейерирование нескольких шагов декода подряд в `scheduler.cpp` (когда Stage 0 начинает шаг `t+1` микробатча `0`, пока Stage 3 завершает шаг `t` микробатча `3`) — убирает fill/drain пузырь до <10% на `B >= 8`.

---

## 4. Prefix-Aware роутинг + Multi-Worker DP в `sybila_gateway` (для Qwen4 и малых моделей)

**Статус:** ✅ Реализовано в `include/sybila/gateway.hpp` и `src/main_gateway.cpp` (zero-DOM Rendezvous Hash + bounded imbalance cap + 152/152 CPU/E2E тестов).

### Суть
- Для `Qwen4` (влезает в 1–2 GCD) EP не нужен: достаточно поднять **4 независимых `TP=2` воркера** (по одной карте MI250 на воркер) за `sybila_gateway` на UDS.
- Добавить в `src/frontend/gateway.cpp` **prefix-aware load balancing** (маршрутизация по хэшу первых `N` токенов / system prompt на тот же воркер при равенстве очереди) → сохраняет высокий prefix-cache hit rate и даёт линейные `4×` агрегатного TPS и `4×` KV без усложнения GPU-кода.

---

## 5. Архитектурные ускорители под будущие стойки (`gfx942` / `gfx950`)

**Статус:** Каркас `OpTable` + `generic/` + `arch/cdna/` + `arch/gfx90a/` уже готов.

### План наполнения при появлении железа
- **`src/kernels/arch/gfx942/` (MI300X / MI325X, CDNA3):**
  - Нативные `v_mfma_f32_16x16x32_fp8_fp8` для FP8/MXFP8 GEMM и Qwen4 MoE.
  - XCD-aware CTA swizzle (8 XCD на чипе, учёт L2-локальности).
- **`src/kernels/arch/gfx950/` (MI350X / MI355X, CDNA4):**
  - Нативные `v_mfma_scale_f32_16x16x128_f8f6f4` для MXFP4/MXFP8 — мгновенное ускорение DSV4.1 и NemoChonk без LUT-распаковки.

---

## 6. Constrained / Structured Decoding (FSM / Grammar Bitmask + Jump-Forward)

**Статус:** ✅ Реализовано и проверено на кремнии (`include/sybila/grammar.hpp`, `include/sybila/spec_grammar.hpp`, `src/frontend/{grammar,spec_grammar}.cpp`, `sybila_apply_vocab_bitmask_and_bias`, Jump-Forward + **Speculative Decoding over Constrained Decoding**; **747/747 + 621/621** CPU-тестов + live silicon E2E на `Qwen4-35B` `--spec-k 3` со строгим JSON Schema: **136/268 драфт-токенов принято, 50.7% accept rate** при 100% валидном JSON).

### Что стоит реализовать
1. **Native C++ Grammar Engine + GPU Bitmask (`XGrammar` / компактный JSON-Schema & Regex DFA):**
   - Подключить C++-ядро компиляции контекстно-свободных грамматик (без Python!) в фоновом потоке CPU, выдающее компактную битовую маску разрешённых токенов `uint32_t mask[(V+31)/32]` (~16 КБ на запрос).
   - На GPU добавить 15-строчное ядро `apply_vocab_bitmask_kernel` перед `sampling_mtp.hip` (обнуление/зануление в `-inf` запрещённых логитов за `<5 мкс`).
   - Обеспечить 100%-строгие `response_format: json_schema`, `regex`, а также жёсткий `tool_choice: "required"` и `{"type":"function","function":{"name":"..."}}`.
2. **Jump-Forward / Fast-Forward Decoding (фишка SGLang):**
   - Когда грамматика в текущем состоянии допускает единственную детерминированную последовательность (например, `{"tool_name": "` или закрывающие скобки), токены вставляются без запуска GPU-шага (через prefill-подхват), ускоряя генерацию жёсткого JSON в **1.5–3×**.
3. **Совместимость со Speculative Decoding (`MTP` / `DSpark`):**
   - При верификации `K` драфт-токенов поочерёдно продвигать DFA-состояние (на CPU это `<20 мкс` на шаг) и отбрасывать хвост с первого невалидного токена, не выключая спекуляцию на structured output.

### Точки входа в коде
- `include/sybila/types.hpp` — опциональный `GrammarSpec` в `SamplingParams` / `AsyncRequest`.
- `src/frontend/chat_tools.cpp` — компиляция `response_format` и `tool_choice` в `GrammarSpec`.
- `src/kernels/{generic,arch/cdna}/hip/sampling_mtp.hip` — `apply_vocab_bitmask_kernel` (и опциональный `logit_bias`).

---

## 7. Протоколы API: `cached_tokens`, Anthropic `/v1/messages`, OpenAI `/v1/responses`, `/tokenize`

**Статус:** ✅ Реализовано и проверено на кремнии (`include/sybila/anthropic_proto.hpp`, `include/sybila/responses_proto.hpp`, `src/main_server.cpp`, `src/main_gateway.cpp`, 576/576 CPU-тестов + live sync/SSE E2E).

### Конкретные пробелы vs vLLM / SGLang
1. **`usage.prompt_tokens_details.cached_tokens` (данные УЖЕ есть в движке!):**
   - `GenerateResult` уже считает `prefix_cache_hit_tokens` и `cpu_arc_hit_tokens`, но `src/main_server.cpp` сейчас отдаёт только `prompt_tokens / completion_tokens / total_tokens`.
   - Прокинуть `prompt_tokens_details: {"cached_tokens": hit_toks}` в non-stream и `stream_options.include_usage` ответы — современные IDE и агентные фреймворки сразу увидят реальный KV-кэш хит.
2. **Нативный Anthropic Messages API (`POST /v1/messages`):**
   - Поддержка `system`, `cache_control: {"type": "ephemeral"}` (прямой маппинг на `sys_anchor_len` в нашем `RadixPrefixCache`!), `thinking` (`budget_tokens` → наш `thinking_budget`), `tools` / `tool_use` / `tool_result`, и SSE-события `message_start / content_block_start / content_block_delta / message_delta`.
   - Открывает прямое подключение Anthropic-совместимых SDK/агентов без внешнего Python-прокси.
3. **OpenAI Responses API (`POST /v1/responses`):**
   - Постепенно вытесняет `/v1/chat/completions` в новых агентных клиентах (единые `reasoning` items + `function_call` + `previous_response_id`).
4. **Утилитарные эндпоинты `POST /tokenize` и `POST /detokenize`:**
   - Стандарт vLLM/SGLang: критично для клиентского подсчёта бюджета контекста (особенно для Tekken v15 и Qwen4 Tiktoken) и отладки чат-шаблонов.

---

## 8. Наблюдаемость и эксплуатация: Prometheus `/metrics`

**Статус:** ✅ Реализовано и проверено на кремнии (`include/sybila/metrics.hpp`, `GET /metrics` в `sybila_server` + агрегация с лейблами `worker="..."` в `sybila_gateway`).

### Что стоит добавить
- Текстовый эндпоинт `GET /metrics` в формате Prometheus/OpenMetrics на `sybila_server` и агрегированный `GET /metrics` (с лейблом `worker="..."`, `model="..."`) на `sybila_gateway`.
- **Ключевые метрики (как в vLLM/SGLang):**
  - Гистограммы: `sybila_time_to_first_token_seconds` (TTFT), `sybila_time_per_output_token_seconds` (TPOT / ITL), `sybila_e2e_request_latency_seconds`, `sybila_request_queue_time_seconds`.
  - Speculative decode: `sybila_spec_accept_rate`, `sybila_spec_mean_accept_tokens`, распределение по позициям `pos=0..K-1`.
  - Память и кэш: `sybila_kv_cache_usage_ratio`, `sybila_prefix_cache_hit_rate` (GPU vs `/dev/shm` ARC), `sybila_vision_cache_hit_rate`.
  - Ошибки и отмены: `sybila_requests_finished_total{reason="stop|length|aborted|error"}`.

---

## 9. `logprobs`, `logit_bias` и параллельный сэмплинг `n > 1` (Best-of-N)

**Статус:** ✅ Реализовано и проверено на кремнии (`sybila_compute_token_logprobs`, `sybila_apply_vocab_bitmask_and_bias`, `prompt_logprobs`, Best-of-N `n=1..8` через `RadixPrefixCache`).

### Зачем это нужно
1. **`logprobs`, `top_logprobs` (до 20), `prompt_logprobs` (`echo`):**
   - Без `logprobs` нельзя прогонять `lm-eval-harness` (MMLU/GPQA/perplexity), оценивать калибровку моделей, строить вероятностные классификаторы и скореры.
   - На GPU считается дёшево: один warp-редукционный `logsumexp` + `top-20` отбор поверх уже посчитанных логитов `lm_head` (включается только когда клиент запросил `logprobs=true`, нулевой оверхед в обычном режиме).
2. **`logit_bias` (`map<token_id, float>`):**
   - Реализуется за <20 строк в `sampling_mtp.hip` (применяется перед `temperature/top_p`). Часто требуется для мягкого запрета/форсинга токенов без полноценной грамматики.
3. **Параллельный сэмплинг `n > 1` (fork 1 prefill → `n` decode-слотов):**
   - Один прогон префилла с общим KV-префиксом (уже поддерживается в `RadixPrefixCache` с refcount!), затем `n` независимых веток декода с разными seed в одном батче — идеально для Best-of-N в кодинге и верификации решений.

---

## 10. Адаптивная спекуляция: `Sliding-K v21`, N-gram Prompt Lookup и `EAGLE-3`

**Статус:** ✅ `Sliding-K v21` (безразмерный hardware-agnostic авто-калибратор, `src/engine/sliding_k.cpp`) и `Prompt Lookup N-gram` (`src/engine/ngram_spec.cpp`) реализованы и проверены на кремнии; `EAGLE-3` / Tree-Verification остаётся на P3.

### Три независимых улучшения
1. **Перенос `Sliding-K v21` (`sliding_k.cpp`) в `sybila_core`:**
   - Сейчас `spec_k` в `sybila_core` статичен на весь запуск. На живой прозе фиксированный `K=7` тратит лишние миллисекунды на отброшенные драфт-шаги.
   - Байесовский контроллер риска + SPRT/CUSUM + онлайн PAVA-калибровка (`<500 нс` на решение) автоматически выбирает `K ∈ {0, 2, 3, 5, 7}` под конкретный запрос (уже доказал `-27.7%` потерь на смешанном тексте в `dsv41-native`).
2. **Prompt Lookup / N-gram Speculative Decoding (0 дополнительных весов!):**
   - Поиск совпадений `n`-грамм (3–5 токенов) в промпте и истории диалога для мгновенного предложения `K` продолжений.
   - На задачах **редактирования файлов, диффов, рефакторинга, RAG и переписывания JSON/кода** даёт **2–4× ускорение** вообще без MTP/DSpark-весов (и отлично комбинируется с MTP как гибридный драфтер).
3. **Универсальный `EAGLE-3` + Tree-Attention Verification (на будущее):**
   - Если в движок добавятся флагманы без встроенных MTP/DSpark голов (Llama / Gemma / Mistral), поддержка лёгкой головы `EAGLE-3` и верификации дерева кандидатов (а не только линейной цепочки) даст стабильные `2.5–3.5×` на декоде.

---

## 11. Отказоустойчивый планировщик: KV Preemption, True Mixed Prefill+Decode и Приоритеты

**Статус:** ✅ Реализовано и проверено на кремнии: KV Preemption (swap/recompute без дубликатов стрима), Priority + Aging (`+1/5s`) + SLA fast-lane, **Sarathi Mixed Batching** (`include/sybila/mixed_batch.hpp`, `src/engine/mixed_batch.cpp` — `MixedBatchPlanner` + `MixedBatchPacking` с безразмерным онлайн TBT-контроллером; 621/621 CPU-тестов, `1.51 мкс/вызов`, 0% оверхеда чистого декода).

### Что стоит доработать в `src/engine/scheduler.cpp`
1. **KV Preemption (Swap в `/dev/shm` или Recomputation):**
   - Если 16 уже принятых запросов одновременно раздули контекст и заняли 100% HBM KV, движок не должен прерывать генерацию ошибкой.
   - Вариант A (быстрый, у нас уже есть `ShmArcOffload`!): временно вытеснить самый молодой/низкоприоритетный запрос в `/dev/shm` (или сбросить его KV и вернуть в `waiting_` на пересчёт, когда освободятся блоки).
2. **True Mixed Prefill + Decode Batching (Sarathi / vLLM V1) или адаптивный `prefill_chunk_size`:**
   - Сейчас чанк префилла 4096 токенов ставит активные decode-запросы на паузу (~150–300 мс скачок TBT/ITL).
   - Быстрый шаг: автоматически уменьшать `prefill_chunk_size` (например, `4096 → 1024/512`), когда в батче есть активные streaming-запросы.
   - Полный шаг: паковать `1` небольшой чанк префилла + текущие decode-токены в единый forward-шаг (гладкий TBT даже под тяжёлым префиллом).
3. **Priority / SLA Scheduling:**
   - Поле приоритета (или авто-приоритет коротких запросов) — интерактивное автодополнение в IDE не ждёт в хвосте за фоновыми 200K-прогонами.

---

## 12. Sleep / Wake Mode (Level 1/2 Offload) и Auto-Sleep в `sybila_gateway`

**Статус:** ✅ Реализовано и проверено на кремнии (`POST /admin/sleep?level=1|2`, `POST /admin/wake_up`, L1/L2 offload во всех 3 моделях, single-flight auto-wake и `idle_sleep_sec` в `sybila_gateway`; живой тест Qwen4-35B: 54.7 → 10.3 GiB, wake за 7.19 с).

### Суть (аналог vLLM `/sleep` & `/wake_up`)
- Сейчас переключение с пары `Qwen4 + NemoChonk` на `DeepSeek-V4.1` (или подгрузка третьей модели) требует остановки воркеров и повторного чтения сотен гигабайт `safetensors` с диска.
- **Level 1 Sleep (`POST /admin/sleep?level=1`):** синхронно освободить KV-пул и скопировать веса модели из HBM2e в pinned/mmap host RAM (либо сбросить маппинг весов на диск для `mmap`), освободив 100% VRAM.
- **Wake (`POST /admin/wake_up`):** вернуть веса в HBM по PCIe Gen4 (~12–20 ГБ/с → **1–3 сек** для 35B/95B вместо 20–60 сек холодного старта + переинициализации).
- **Умный `sybila_gateway`:** опциональный `idle_sleep_sec` — простаивающий воркер сам засыпает и отдаёт GPU другому воркеру, а при новом запросе автоматически просыпается!

---

## 13. Dynamic Multi-LoRA, Универсальный `GenericTransformerArch` и `DSV4.1` EP=8 + Dedup MoE

**Статус:** ✅ Реализовано и проверено на кремнии (все 3 направления, 0 spills, 0% деградации базовой модели по `RULES.md`).

1. **Dynamic Multi-LoRA (S-LoRA / Punica — безболезненный HF PEFT без конвертации):**
   - `include/sybila/lora.hpp`, `src/engine/lora_manager.cpp`, `src/kernels/{generic/lora,arch/cdna/hip}/lora_ops.hip` (`0 ULP` на всех 3 тирах, `err_f32 = 4.86e-6`, 64/64 CPU + 12/12 GPU тестов).
   - 4 способа подключения без конвертации весов: `--lora name=dir`, `--lora-dir dir`, `--lora-merge dir` (0% runtime-оверхеда), JSON-профили (`"loras"` / `"lora_dir"` / `"lora_merge"`) + горячая загрузка/выгрузка без простоя `POST /admin/lora/load`, `POST /admin/lora/unload`, `GET /admin/lora/list`.
   - Адресация `"model": "base:adapter"` и короткая `"adapter"` во всех 4 API и `sybila_gateway`, строгая изоляция `RadixPrefixCache`/ARC по монотонному `lora_uid`, O(1) защита от несовпадения размерностей модулей, live E2E на `Qwen4-35B` (hot-load, изоляция prefix-кэша `0→112`, logprobs, mixed batch, hot-unload).
2. **Универсальный стандартный `IModelArch` (`GenericTransformerArch`, `ModelFamily::kGeneric = 4`):**
   - `include/sybila/generic_transformer.hpp`, `src/models/generic/generic_arch.{hpp,cpp}`, 3-тирные ядра `src/kernels/{generic/attn,arch/cdna/hip}/standard_gqa.hip` (GQA/MHA/MQA, RoPE + YaRN/Llama-3 scaling, SwiGLU/GeGLU, QK-Norm, Gemma2/3 logit softcapping & `+1` RMSNorm, sliding window, Dense + Standard MoE, BF16/FP8/MXFP4, `--lora-merge` + dynamic LoRA).
   - 337/337 CPU + 138/138 GPU тестов + live 3-tier bit-exact E2E (`auto == cdna == generic`, `hipgraph=1`) на Llama-3 чекпоинте.
3. **`DSV4.1` EP=8 (`inter_local=2304`) + Dedup MoE + Fused Router:**
   - `include/sybila/dsv41_ep_dedup.hpp`, `src/kernels/{generic/moe,arch/cdna/hip,arch/gfx90a/hip}/dsv41_ep_dedup.hip` (0 spills, 178/178 GPU-тестов across `auto`/`cdna`/`generic`).
   - На полном `EP=8 (inter_local=2304)` ускорение **1.68×–4.26×** (`T=1`: **1.68× / 913 GB/s**, `T=4`: **2.48×**, `T=8`: **2.26×**, `T=16`: **4.26×**); на `inter_local=288` при `T=16`: **1.40×** с авто-порогом по Правилу #1 (`ep_active && T<=16` или `!ep_active && T>=12 && T<=16`).

---

## 14. Disaggregated Prefill / Decode (PD-Disaggregation, для 2+ нод)

**Статус:** Дальний горизонт (имеет смысл при появлении ≥2 серверов или 8× MI300X).

- Разделение воркеров на **Prefill-пул** (оптимизированный под `TP+EP` и максимальный FLOPS) и **Decode-пул** (оптимизированный под минимальный TBT и `HIPGraph`), с прямой передачей KV-блоков по xGMI/RDMA (аналог SGLang Mooncake / vLLM Nixl). Полностью изолирует интерактивный decode от 100K–1M префиллов.

---

## 15. Anti-Roadmap: что из vLLM / SGLang мы ОСОЗНАННО НЕ тащим

Чтобы `sybila_core` оставался быстрым, читаемым и 100%-нативным, сознательно **не** планируем:
- **Python / Ray / PyTorch-зависимости** — вся ценность движка в чистом C++20/HIP, 1-процессном UVA P2P и нулевом Python-оверхеде.
- **Beam Search** — устаревший режим для современных reasoning/chat моделей, сильно усложняющий управление KV-блоками и спекуляцией.
- **Зоопарк из 20+ legacy-квантизаций** (`BitsAndBytes`, `HQQ`, `SqueezeLLM`, 2/3-bit экзотика) — держим фокус на нативных/быстрых форматах AMD CDNA2/3/4: **BF16, FP8/MXFP8, MXFP4/NVFP4** (максимум **INT4/AWQ** при реальной нужде).
- **Бизнес-слои поверх инференса** (OpenAI Files API, Assistants API, оффлайн Batch-хранилища) — это задача внешних приложений поверх `sybila_gateway`.

---

## 16. Сводная приоритетная матрица (ROI vs сложность)

| Приоритет | Фича | Сложность | Зачем в первую очередь |
| :---: | :--- | :---: | :--- |
| **P0 (часы)** | ✅ `usage.prompt_tokens_details.cached_tokens` + `POST /tokenize` + `logit_bias` | Низкая | Данные уже есть в движке; мгновенная польза для IDE и бенчей |
| **P0 (1–2 дня)** | ✅ Prometheus `GET /metrics` (TTFT/TPOT/accept/KV) + Prefix-Aware роутинг в `sybila_gateway` | Низкая | Полная видимость продакшна + линейный скейл малых моделей |
| **P1 (спринт)** | ✅ **`TP+EP` (без DP)** (`TP2+EP2`, `TP4+EP4`, `TP8+EP8`) + перенос **`Sliding-K v21`** | Средняя | Главный буст префилла, мультиагентов и живой прозы |
| **P1 (спринт)** | ✅ **Constrained Decoding** + **Speculative over Constrained** (JSON Schema / Regex / строгий `tool_choice`) | Средняя | Железобетонные агенты и structured output без сломанного JSON |
| **P1 (спринт)** | ✅ **Anthropic `/v1/messages`** + **`/v1/responses`** + **`logprobs` / `top_logprobs`** | Средняя | Прямая совместимость с агентными SDK и `lm-eval-harness` |
| **P2 (система)** | ✅ **KV Preemption** + **Prompt Lookup (N-gram) Spec** + **Sarathi Mixed Batch** | Средняя | Неубиваемость на `B=16+`, ровный TBT и 2–4× ускорение диффов |
| **P2 (стойка)** | ✅ **Sleep / Wake Mode** (offload весов в RAM) + **`n > 1` parallel sampling** | Средняя | Мгновенная смена моделей на 4× MI250 без холодного рестарта |
| **P3 (масштаб)** | ✅ **`Attn-DP + MoE-EP`**, ✅ **Dynamic Multi-LoRA**, ✅ **`GenericTransformerArch`**, ✅ **`DSV4.1` EP=8 Dedup**; далее: **`gfx942/950`**, **EAGLE-3**, **PD-Disagg** | Высокая | Масштабирование на новые стойки, модели и 65M+ KV |

---

## 17. Предостережение из пройденных экспериментов (не наступать на грабли)

- **НЕ сжимать `xgmi_ar_mhc_decode_5120_kernel` в BF16 на каждом из 3 хопов:** даёт `+15–22%` декода, но вносит 240 лишних BF16-округлений за шаг → на 763B возникает catastrophic cancellation и расхождение `K=0/4/7` (см. откат в коммите `2f3b957`). Если возвращаться к оптимизации AR — только FP32-аккумуляция или блочно-масштабированный формат с обязательной проверкой побитового/логитового паритета на `--chat` промптах.
- **Никогда не включать `-ffast-math`, `-fgpu-flush-denormals-to-zero`, `:xnack-`** — ломает сходимость Sinkhorn/MLA/Softmax на `gfx90a`.
