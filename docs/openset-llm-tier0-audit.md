# OpenSet-LLM (`OS-01` / `OS-03` / `OS-06`) Tier 0 AVX2-Only Audit

**Target Hardware:** Dell Latitude 7490 — Intel Core i7-8650U (Kaby Lake-R), 4 physical cores / 8 threads, 16 GB DDR4, **AVX2 + FMA + F16C only** (no AVX-512, no AVX2-VNNI).  
**Upstream Pin (`OS-01`):** `opensetlabs/openset-llm` commit `d47281c2c63a0c95e807def18d93d6279da15aca`.

---

## 1. Licensing & Supply-Chain (`OS-01` / `OS-10`)

- **Kernel & Patch License (`LICENSE`, `NOTICE`):** **MIT License** (`openset-llm`, `ggml / llama.cpp`, `PrismML llama.cpp`).
- **No Elastic 2.0 / GPL / AGPL Constraints in Kernels:** Unlike external context-management candidates (e.g., `mksglu/context-mode` under Elastic 2.0), `openset-llm/kernels/` and `openset-llm/patches/` are MIT-licensed and compatible with KILN's MIT workspace, provided upstream copyright and `NOTICE` attributions are preserved.
- **External Assets:** Model weights (Bonsai / Unsloth MTP) carry Apache-2.0; `bench/` datasets (HumanEval MIT, MBPP CC BY 4.0) are not kernel code.

---

## 2. Kernel ISA & `#ifdef` Audit (`openset-llm/kernels/`)

| Kernel File | Compile-Time `#ifdef` Guards | i7-8650U (AVX2 + FMA + F16C, Non-VNNI) Status |
|---|---|---|
| `ptq1-avx2.inc` | `#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)` (`PTQ1A_OK 1`); sub-guards for `__AVXVNNI__` / `__AVX512VNNI__`, `#else PTQ1A_VNNI 0` | **Genuine non-VNNI AVX2 implementation.** Safe & high-value to port. |
| `ptq1-common.h` | Architecture-neutral C | **Supported.** Shared trit pack/unpack, panel layout, and scalar quantizer. |
| `ptq1-drop.h` | `#if defined(__linux__)` | **Supported.** Linux `madvise(MADV_DONTNEED)` mmap page-drop helper. |
| `ptq1-fast.inc` | `#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)`; `#else #if PTQ1A_OK` | **Dispatches to `ptq1a_mul_mat`** (`ptq1-avx2.inc`) on AVX2-only CPUs. |
| `ptq1-panel.inc` | `#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)` | **AVX-512 VNNI only.** Excluded on i7-8650U. |
| `ptq1-vbmi.inc` | `#if defined(__AVX512VBMI__)` | **AVX-512 VBMI only.** Excluded on i7-8650U. |
| `kvq.h` | None (pure scalar C) | **Scalar only.** Lloyd-Max KV4/KV5/KV6 quantization helpers. |
| `attn-fast.inc` | `#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__F16C__)` (`ATTNF_SIMD 1`, else `0`); `ATTNF_KVQ_SIMD` requires `ATTNF_SIMD && __AVX512VBMI__` | **No AVX2 path.** On i7-8650U: F16 falls back to stock `ggml`; Q8_K (`KV8`) uses a slow scalar loop; **KV4/KV5/KV6 hit `GGML_ABORT`** because `ATTNF_SIMD == 0`. |
| `x1-q4k.inc` | Unconditional AVX-512 VNNI (`__m512`, `_mm512_dpbusd_epi32`) | **AVX-512 VNNI only.** Will not compile or run on AVX2-only hosts. |

---

## 3. Technical Findings

### `OS-03` — `PTQ1_0` Non-VNNI AVX2 Path (`ptq1-avx2.inc`)
- **Trit Decode:** Unpacks 10 trits per 16-bit word (`1.6 bpw`) using pure AVX2 (`_mm256_mulhi_epu16`, `_mm256_mullo_epi16`, `_mm256_packus_epi16`, `_mm256_shuffle_epi8`) without AVX-512 VBMI.
- **Non-VNNI Dot Product (`PTQ1A_VNNI == 0`):** Uses `_mm256_maddubs_epi16` + `_mm256_add_epi16` into `int16` accumulators (bounded below `4064` per 32-k block to prevent overflow), widened once per block via `_mm256_madd_epi16` + `_mm256_add_epi32`, with F16C/FMA float scaling.
- **Shape Coverage:** Includes dedicated `M = 1` (`ptq1a_panels`), `M = 2..8` (`ptq1a_panels_m`, speculative verification), and `M > 8` (`ptq1a_gemm`, prefill) paths.

### `OS-06` — Quantized KV (`KV8` / `KV6` / `KV5` / `KV4`) & Fused Attention (`attn-fast.inc`, `kvq.h`)
- Upstream's fast fused attention and quantized KV decode kernels (`ATTNF_SIMD` / `ATTNF_KVQ_SIMD`) are **exclusively AVX-512 VNNI / AVX-512 VBMI**.
- On AVX2-only Tier 0 hardware:
  - `KV4` / `KV5` / `KV6` cannot be executed via `attn-fast.inc` (`GGML_ABORT` when `ATTNF_SIMD == 0`).
  - `KV8` (`Q8_K`) executes a scalar fallback rather than SIMD.
  - Any Tier 0 adoption of `KV5`/`KV6` or `KV8` in KILN requires writing dedicated AVX2 kernels rather than porting `attn-fast.inc` directly.

---

## 4. Porting Recommendation for `crates/kiln-kernels`

- **Safe to Port (`OS-03`):** `ptq1-avx2.inc`, `ptq1-common.h`, and optionally `ptq1-drop.h`, behind explicit runtime CPU feature detection (`is_x86_feature_detected!("avx2")`, `fma`, `f16c`) with scalar fallback and separate `PTQ1_0` type identity (never aliased to `TQ1_0`).
- **Do Not Port for Tier 0 (`OS-03` / `OS-06`):** `x1-q4k.inc`, `ptq1-panel.inc`, `ptq1-vbmi.inc`, and the SIMD path of `attn-fast.inc` (all require AVX-512).
