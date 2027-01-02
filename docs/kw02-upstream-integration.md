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
- CMake Release x86 AVX2/FMA, static libraries, native splitter target build passed (GCC, CMake 4.5.2, Ninja). Six compiled-binary fixture tests passed; the standard Python discovery run had 96 passes and six native tests skipped there only, then executed explicitly with the binary path. At that first-port checkpoint, no hardware/models were qualified and Rust was not yet installed. Subsequent testing is recorded below. Full CI is required; candidate pin is not automatically production-approved.

## Remaining gate after the first selective port

The next section records the subsequent CPU integration, matched measurements and remaining qualification.

## Second selective integration — candidate `9f0778a91a93be3b44a565af83bbd6a8b22c75a6`

All new native changes are narrow; no upstream ABI, session-format or whole-fork replacement. The parent PR preserves the newer main-branch research addition verbatim.

### Adopted and rejected candidates

| Component | Decision |
|---|---|
| Q2_0 (type 42, block 64/18 bytes) | Same native block definition and ID on both pins. Port upstream x86 unpack/integer dot only; the upstream vector float reduction changed real token sequences. Preserve separate scalar FP32 multiply/add and original block order, retaining the non-AVX2 fallback. No PTQ or TQ alias and no new Rust-side format support claim. |
| Backend greedy after top-k/restricted candidate list | Upstream maps the argmax index back to the original vocabulary ID. Reproduced three failing graph cases and repaired with the six-line port; all four now pass. No changes to the existing Rust/FFI sampler choices. |
| CPU cache fit | Opt-in CLI admission only, not a second cache tier. Bound by validated expert bytes, available host/cgroup headroom, fixed bytes, reserve max(1 GiB, 25% headroom) plus 256 MiB native transient allowance and half residual for OS cache. Keep explicit/default 64 MiB and API's existing admission. No peak-RSS guarantee; no forced warmup. |
| Eager full-layer warmup, host-tier copies, CPU share | Do not transplant the accelerator upload hierarchy; CPU graph already fetches selected slabs on demand, and actual small fixture reached full useful slab residency immediately with 1 MiB. No proof that eager reads improve cold storage-bound inference. Existing demand-based admission and opt-in page advice stay separate; larger cold/long trace experiment belongs to KW-09/Phase 5. |
| Persistent disk prompt cache/shared prefix scheduling | Upstream `tools/server/server-slot-sched.cpp` uses versioned disk headers/checkpoints, compatibility string and shared scheduling. KILN uses a different state version, local runtime/worker API and private session semantics. Do not copy upstream disk cache or cross-session sharing; evaluate via KW-08 identity, privacy, integrity and rollback contract. |
| Sparse KV file offload | New `kv_offload_dir` maps sparse-attention K/V to host-file pages; no general dense or recurrent cache reduction. No compatible sparse long-context checkpoint qualified; leave disabled and evaluate under KW-05. |
| BF16 activations | Upstream `type_act` requests F32/BF16, with architecture/backend-dependent fallback. Dell AVX2 has no native BF16 dot-product instructions. A three-run upstream BF16 request on the dense fixture measured 54.6 prefill / 27.8 decode tok/s under concurrent test load; not a controlled A/B or proof that BF16 was selected. No proven Dell quality/speed gain; keep F32 and current supported quantized paths. |
| Delta-KL calibration | Upstream `tools/imatrix/README.md` and `tools/quantize/README.md` describe per-tensor degrade-one KL probes and measured/estimated target-size allocation. This needs calibration corpus and full-precision checkpoint, not a load-time kernel swap. Retain for KW-04. |
| Tokenizer/new architecture/BitNet | Large vocabulary refactor and changed model graph contracts (BitNet uses metadata-controlled SiLU/ReLU² and removes optional scale tensors). No wholesale adoption: requires per-architecture reference tokenizer/logit tests; no new model support claims. Qwen4 and CLAD custom seams preserved. |
| PTQ1_0 and F8 | Upstream PTQ1_0 ID 143 conflicts semantically with KILN's private ID 134 layout; F8 introduces type 43 not supported by this pin. Do not reinterpret inputs; defer explicit format and quality migration. |

### Matched local CPU baseline

Container on AMD EPYC 9V74, approximately 9.7 GiB MemTotal, not Dell or the active Tier-0 2-vCPU VM. Both static Release builds use AVX2/FMA, no AVX-512, native flag off, 2 threads, F16 KV, flash off, mmap, batch/ubatch 128, warmup and five repetitions; llama-bench synthetic 128-token prefill and 32 generated-token decode. Numbers are means ± sample standard deviation, tokens/s; not real-task throughput. This base comparison was before the Q2/sampler port (Q4 models unaffected by the new Q2 code).

| GGUF | Fork c55b617 prefill/decode | Upstream f1abd29 prefill/decode |
|---|---:|---:|
| SmolLM2-135M-Instruct Q4_K_M | 222.4 ± 37.5 / 70.1 ± 13.8 | 217.6 ± 26.6 / 71.7 ± 18.7 |
| tiny-random-granite-moe Q4_K_M | 17655 ± 904 / 1391 ± 167 | 12218 ± 2725 / 1782 ± 231 |

Hashes: dense `8030f04528538d47bda434f6f0bdf3952c40a58123e4d5e755332f23731a8684`; MoE `5c2f8fedc376e8c92484821e4e2160d5d8b0b685e6491f65e6a0453d889c0580`. Tiny random weights are a graph fixture, not a language-quality benchmark. Neither test represents storage-pressure throughput.

### Actual graph and numerical regressions

- `scripts/test_native_q2_dot.c`: 896 differential cases including arbitrary FP16 scales, odd/even blocks, all packed values and signed int8 extremes. Corrected AVX2 kernel produced equal FP32 results vs the scalar generic path; five alternating microbench speedups 5.31x, 9.22x, 6.98x, 5.34x, 4.62x; median 5.34x. Explicitly rejected original upstream float accumulation after full-model token divergence.
- `scripts/test_native_q2_model.cpp`: Q2_0 fixture generated by requantizing the above Q4 dense GGUF strictly for same-file execution comparison, SHA-256 `80e241b09132e6530f9bde8b040fadeecd4c88ba2bd1b840d77c5d5b05871fe4`. GNU linker wraps the dot symbol to force the old scalar implementation, and confirms millions of calls. Corrected selected kernel produces all 34 exact generated token IDs across three prompts; this does not demonstrate Q2 quantization quality versus Q4 or FP16.
- `scripts/test_native_greedy_candidates.cpp`: three original failures (top-k index, restricted candidate IDs, both); all four pass after port.
- Original and split MoE `stream --cache-fit`: identical eight-token output to fixed 64 MiB and zero cache. For fitted/default, 18 graph projections, 430080 served operand bytes, 53760 pread bytes, 252 hot hits; zero cache 430080 pread bytes, zero hot hits. Pread may hit OS cache. Source identity and index cleanup checked; conflicting cache flags rejected.
- Dense and MoE same-context KV snapshot restores: exact argmax and zero max logit delta, 231265 and 7194 bytes respectively. Tiny MoE draftless spec exact token sequence; dense default spec prompt immediately emitted EOS, so it is not meaningful speed evidence.
- Previously ignored dense append-only KV comparison failed max absolute logit difference 1.007555 (same argmax). Direct native calls reproduced this on the fork and 0.586108 on upstream, isolating the issue from Rust. Disabling flash attention alone yielded zero difference; disabling repack alone did not (0.544621). Select non-flash attention specifically for explicit append-only KV CLI and A/B paths. Preserve existing regular inference settings and the strict test tolerance. Five strict real-model trials pass on the explicit mode. No universal cross-architecture equivalence claim.
- Local six GGUF byte-integrity fixtures pass; Rust workspace ordinary tests passed (370) and all six previously ignored real-model tests passed, including interactive speculative parity and the five-run append-only KV regression. The targeted rerun recorded median 249.6 ms append vs 2033.7 ms replay (shared host; observational only). CI includes kernel differential, greedy graph, real Q2 model scalar parity, fitted stream and append-only KV coverage, alongside the existing native release and integration regressions.

### Gate state

The exact native candidate is pinned, and source/compatibility decisions and small-fixture matched baseline are recorded. Full packaging and remote CI on the integrated commit, LLaDA-8B performance/quality (native synthetic diffusion graph now verified), genuinely out-of-RAM cold/settling/warm graph runs, full-precision quality and actual target hardware evidence remain open. No unmeasured upstream performance path is implicitly enabled. Do not claim Batch 1 or Tier 0 closed merely from these tests.

Usage: `kiln stream /path/to/compatible-moe.gguf --cache-fit` (omit the flag for previous 64 MiB behavior; explicit `--cache-mib N` cannot be combined with fitting). `kiln run /path/to/model.gguf --keep-context` selects non-flash attention for append-only reuse. `kiln bench-kv MODEL --runs 5` uses that same attention setting for both sides of the comparison.

### Follow-up native validation
- CI 53321701400 exposed a compiler-specific FMA contraction in the generic reference. Candidate `9f0778a91a93be3b44a565af83bbd6a8b22c75a6` specifies separate FP32 multiply/add on both paths. Repeated all 896 tests; exact scalar/selected sequences also match the original local pre-port scalar IDs across all three prompts. The scalar rounding contract is now explicit across compilers, rather than claiming identity to every historical FMA-compiled binary.
- On the same requantized Q2_0 GGUF, sequential 5-repetition matched runs from the original native baseline and corrected AVX2 candidate: prefill 15.31 ± 1.47 -> 77.14 ± 10.94 tok/s (5.04x), decode 14.15 ± 1.53 -> 50.72 ± 6.04 tok/s (3.58x). Synthetic llama-bench, shared host, not Dell or quality evidence. Final explicit scalar contract preserves the locally established FP32 result. Post-contract 896-pair dot test median 5.38x over scalar. Portable non-AVX2 release still uses the scalar fallback; this performance result is for the AVX2 build only.
- `scripts/test_native_diffusion_graph.py` creates a deterministic four-layer F32 LLaDA GGUF without downloads/dependencies. Both actual native CLAD and confidence graphs generated eight requested positions, using the native tokenizer, template and mask. Random weights test graph execution only. LLaDA-8B factual quality and target timing are not qualified.
