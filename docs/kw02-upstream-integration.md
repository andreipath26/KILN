# KW-02 upstream integration audit (January 2027)

Authority: master roadmap Section 16. This is a staged compatibility audit, not a declaration that all of Batch 1 has passed.

## Exact source pins

- KILN base `246da64db2da3d7ad6b81d92a77717aef192076f`.
- Native base `92c91baba439619a37e89a9f93575c89909a2e6b` (Qwen4 chat template).
- Upstream v1.3.0 tag commit `f1abd29bce8675f9c57a8d970e8a520b37f87b2a`.
- Both native LICENSE files are MIT, copyright ggml authors. Retain the upstream notices; no unrelated dependency or licensing change made.
- `git diff --shortstat --no-renames <native> <upstream>`: 5,097 paths, 1,222,363 additions and 365,923 deletions (includes upstream additions and fork-specific changes; not a measure of only KILN custom code).

## Compatibility and adoption decisions

| Upstream component | Disposition and reason |
|---|---|
| `llama_context_params` / batch API | Changed fields, new cache/activation and offload parameters, deprecated batch and removed APIs. KILN C++ shim hides layouts from Rust; rebuilding alone does not establish semantic parity. Preserve pinned seam. |
| Native CPU `MUL_MAT_ID` | Upstream CPU implementation lacks KILN's `KILN_MOE_STREAM_*` code. A full file replacement would lose the selected-expert source reader, slab cache, split index and instrumentation. Preserve. |
| CLAD | Fork exposes `llama_set_clad_attention_capture`, `llama_get_clad_attention_tokens`, `llama_get_clad_attention`; these are absent from upstream v1.3.0 header. Do not lose diffusion or alter graph defaults. |
| State serialization | Session format 10 -> 11, sequence state format 3 -> 4. In-memory and disk prompt cache formats cannot be assumed compatible. Persistent cache requires KW-08 provenance/identity and restore tests. |
| Host expert cache | Upstream `src/llama-moe-cache.*`, context GPU/cache parameters and `docs/moe-cache.md` implement upload cache with LRU host tier, device-dependent auto-fit, optional direct I/O. CPU share still reads mmap; no verified benefit from transplanting GPU host tier into KILN CPU path. Compare CPU-native admission/fitting and warmup in bounded Phase 5 A/B; keep GPU path separate. |
| GGUF split/merge | Source review exposed whole-tensor buffer allocations, silent short reads, missing shard count/identity checks and custom-alignment inconsistency. First selected compatibility port covers these defects; preserve existing native inference code. |
| PTQ1_0 | Upstream GGML ID 143, KILN experimental GGUF ID 134. Both list 128 weights per block, but layout/rounding and decoding need differential testing and explicit versioned migration before aliasing or supporting upstream files. Do not reinterpret ID 134 or silently map 143. KV IDs 139–141 remain policy-controlled. |
| BF16 activations, sparse KV, delta-KL, tokenizer, BitNet, new architectures | Separate opt-in compatibility and matched performance/quality evaluations pending; no blanket support change. |

## First selective port verification

Compile the pinned fork's `llama-gguf-split` using CPU Release configuration with tools/common enabled and server disabled. Run `python3 scripts/test_native_gguf_split.py vendor/llama.cpp/build/bin/llama-gguf-split` (or actual compiled path). Tests synthesize GGUF byte strings including multi-chunk data, custom and default alignments, split/merge parity, truncated bytes, wrong shard identities, duplicate names and inconsistent aggregate metadata. The existing real-model split graph CI test follows this fixture gate. Synthetic file integrity is not model-level numerical or throughput qualification.

## Local evidence (2027-01-02)

- Candidate fork `c55b617dc0ffe64ae6fa692ca8916361085a14c8` was fetched from GitHub and its source tree verified byte-identical to the locally compiled patch. Changes use a 1 MiB tensor copy buffer instead of an entire tensor, preserve output alignment and reject invalid reads/shard metadata. This is a structural correctness and allocation-bound change, not a measured inference gain.
- CMake Release x86 AVX2/FMA, static libraries, native splitter target build passed (GCC, CMake 4.5.2, Ninja). Six compiled-binary fixture tests passed; the standard Python discovery run had 96 passes and six native tests skipped there only, then executed explicitly with the binary path. No hardware/models were qualified and Rust toolchain is absent in this environment. Full CI is required; candidate pin is not automatically production-approved.

## Remaining gate

KW-02b–d: matched CPU inference and cache-fitting/warmup performance, persistent state/quantization/other upstream candidates, full native/Rust/real GGUF/diffusion and release qualification after each candidate. Do not adopt unmeasured performance changes or close Batch 1 on file-format correctness alone.
