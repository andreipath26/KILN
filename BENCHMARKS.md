# KILN Live VM Benchmarks & Phase 5 Out-of-RAM Baseline

> [!IMPORTANT]
> **Hardware Scope — Live 2-Core VM vs. Tier 0 Reference Target**
>
> All measurements in this document were captured on a **2-core cloud Linux VM** (`Intel Xeon @ 2.30 GHz`, `7.8 GiB` RAM, `8.0 GiB` swap).
> These figures **do not** represent KILN's **Tier 0 acceptance target**, which is a bare-metal **Dell Latitude 7490** (`Intel i7-8650U`, 4 cores / 8 threads, `16 GiB` DDR4 RAM, local NVMe SSD).
> Instead, this document establishes:
> 1. KILN's parity against raw `llama.cpp` (`llama-bench`) on dense inference, greedy sampling, speculative decoding, and KV-cache reuse.
> 2. A reproducible **out-of-RAM MoE baseline** (`18.56 GiB` model in `7.8 GiB` RAM) proving that `--lazy-moe-experts` avoids OOM kills and bounding the synchronous page-fault floor ahead of Phase 5 `io_uring` + bounded expert-cache acceleration.

---

## 1. Test Environment

| Property | Live Benchmark VM | Tier 0 Reference Target (Comparison Only) |
| --- | --- | --- |
| **Platform** | Cloud Linux VM (2 vCPU) | Dell Latitude 7490 (bare-metal laptop) |
| **CPU** | 2-core Intel Xeon @ 2.30 GHz | Intel Core i7-8650U (4C / 8T) |
| **SIMD / ISA** | `AVX2 + FMA + F16C` (no `AVX-512`, no `AVX2-VNNI`) | `AVX2 + FMA + F16C` (no `AVX-512`, no `AVX2-VNNI`) |
| **Memory** | `7.8 GiB` RAM + `8.0 GiB` swap | `16 GiB` DDR4 RAM |
| **Storage** | Virtualized block storage | Local NVMe SSD |
| **Pinned Runtime** | `kiln-llama` @ `9e8590f19` | `kiln-llama` (Tier 0 acceptance pending) |

---

## 2. Dense Baseline (`Qwen2.5-1.5B-Instruct-Q4_K_M.gguf`)

- **Model:** `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` (`941 MiB`)
- **Workload:** `64` generated tokens, `3` runs per configuration

### 2.1 Raw `llama-bench` Reference & Thread Scaling

| Tool / Command | Threads (`t`) | Prompt Processing (`pp512`) | Token Generation (`tg64`) | Notes |
| --- | --- | --- | --- | --- |
| `llama-bench` | `2` | `37.03 ± 0.07 tok/s` | `12.00 ± 0.45 tok/s` | Optimal core-matched thread count |
| `llama-bench` | `4` | `37.05 ± 0.23 tok/s` | `8.41 ± 0.03 tok/s` | **`-29.9%` `tg64` regression** from thread oversubscription on 2 vCPUs |

### 2.2 `kiln bench` Parity vs. `llama-bench`

| Configuration | Threads (`t`) | Batch (`b`) | Decode Throughput | Prefill Latency | Parity / Comparison |
| --- | --- | --- | --- | --- | --- |
| `kiln bench` | `2` | `2048` | `11.55 tok/s` | `212.0 ms` | **`96.3%`** of raw `llama-bench` `tg64` (`12.00 tok/s`) |
| `kiln bench` | `2` | `1024` | `11.19 tok/s` | `215.2 ms` | **`93.3%`** of raw `llama-bench` `tg64` (`12.00 tok/s`) |
| `kiln bench` | `3` | `512` | `8.58 tok/s` | — | **`-25.7%`** vs `t=2, b=2048` (oversubscription) |
| `kiln bench` | `4` | `1024` | `8.30 tok/s` | — | **`98.7%`** of raw `llama-bench` `t=4` (`8.41 tok/s`) |

**Key takeaway:** On a 2-core VM, matching `threads = 2` is critical—oversubscribing to `t=3` or `t=4` degrades decode throughput by `25.7%–29.9%` in both `llama-bench` and `kiln bench`. At `t=2, b=2048`, `kiln bench` achieves **`96.3%`** of raw `llama-bench` decode speed.

### 2.3 Native Greedy Sampling, Speculative Decoding & KV-Cache Reuse

| Benchmark | Configuration | Measured Result | Impact / Verification |
| --- | --- | --- | --- |
| **Native greedy sampling** (`--native-greedy`) | `t=2` | `11.59 tok/s` | Reduces `sampling_ms` from `17.50 ms` → `0.005 ms` |
| **Speculative decoding** (`kiln bench-spec`) | `d=8, ngram=3, t=2` | `13.28 tok/s` | **`+16.4%`** speedup vs `11.41 tok/s` baseline on repetitive prompt |
| **KV-cache prefix reuse** (`kiln bench-kv`) | `t=2` | `401.9 ms` cached vs `697.3 ms` full reprefill | **`1.74×`** second-turn prefill speedup; `all_argmax_equal: true` |

---

## 3. Out-of-RAM MoE Stress Test (`Qwen3-30B-A3B-Q4_K_M.gguf`)

- **Model:** `Qwen3-30B-A3B-Q4_K_M.gguf` (`18.56 GiB` on disk)
- **Host Constraint:** `7.8 GiB` physical RAM + `8.0 GiB` swap (`15.8 GiB` total virtual memory, smaller than the `18.56 GiB` model)

### 3.1 Standard `mmap` vs. `--lazy-moe-experts`

| Execution Mode | Outcome | Peak RSS | Post-Load RSS | Page Faults (Major / Minor) | Attributed Storage Reads | Throughput / Elapsed |
| --- | --- | --- | --- | --- | --- | --- |
| **Standard `mmap`** (without `--lazy-moe-experts`) | **OOM Kill (exit `137`)** | Exhausted `7.8 GiB RAM + 8.0 GiB Swap` | — | — | — | Failed during load (`CPU_REPACK` repacked all 48 layers into heap/swap) |
| **Lazy MoE** (`--lazy-moe-experts`, `LLAMA_LAZY_MODE_ON`, `8` tokens, `t=2`, `--native-greedy`) | **Completed cleanly** | **`6.17 GiB`** (`6,467,372 KiB`) | `1.36 GiB` | `135,353` major / `436,088` minor | `712.6 MiB` (`747,167,744` bytes) | `0.049 tok/s` (`2:53.18` elapsed) |

### 3.2 Diagnosis & Phase 5 Acceleration Target

1. **Why standard `mmap` fails out-of-RAM:** Without `--lazy-moe-experts`, `CPU_REPACK` eagerly repacks all 48 MoE layers into anonymous heap/swap allocations, exceeding `7.8 GiB RAM + 8.0 GiB Swap` and triggering an OOM kill (`exit 137`).
2. **What `--lazy-moe-experts` proves:** Keeping experts lazy-mapped (`LLAMA_LAZY_MODE_ON`) holds post-load RSS to **`1.36 GiB`** and caps peak RSS at **`6.17 GiB`** (comfortably within `7.8 GiB` physical RAM), completing exact `8`-token generation without swap exhaustion.
3. **Why synchronous page faults are `0.049 tok/s`:** Each uncached expert slice triggers synchronous kernel page faults (`135,353` major faults for `712.6 MiB` of storage reads), stalling the decode thread on every miss.
4. **Phase 5 acceleration target:** This `0.049 tok/s` synchronous page-fault measurement establishes the baseline that Phase 5 **`io_uring` asynchronous prefetching + bounded expert cache** is designed to replace—targeting **`≥3 tok/s`**, **`<15 GiB` peak RAM**, and **`≥85%` expert-cache hit rate** on the Tier 0 **Dell Latitude 7490 NVMe** platform.
