# Low-memory inference research and KILN implementation plan

**Reviewed:** 2026-12-18  
**Scope:** CPU-first local inference; sparse MoE; systems with constrained RAM and NVMe; KILN's 16 GiB Dell Latitude target and lower-memory VM/edge profiles.

This document separates published results from KILN implementation and KILN measurements. Numbers reported by papers, repositories, or community posts are not KILN results.

## Findings that transfer to KILN

### 1. Resource fitting should be measured and explainable

The latest llama.cpp MoE cache work adds `--moe-cache-fit`: it considers free memory and CPU count when selecting host placement, cache size, load mode, thread counts, and batch sizes. Its companion `moe-cache-tune.py` measures cache/CPU-share combinations, then replays real router traces against alternative configurations. This is close to the right product behavior for KILN: probe the current host, reserve headroom, estimate model/context/scratch costs, and show a reproducible plan with the reason for every setting.

KILN already has a cgroup-aware memory-headroom fix and benchmark provenance in PR [#139](https://github.com/andreipath26/KILN/pull/139). The remaining product gap is turning those measurements into a safe initial profile and a bounded host-specific calibration. Do not copy upstream llama.cpp code wholesale: KILN's fork carries custom MoE-streaming and CLAD APIs.

Sources: [llama.cpp MoE cache documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md), [server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

### 2. Sparse weights should be treated as a hierarchy, not a single cache

The useful hierarchy for KILN is model metadata and routing state, then a bounded hot-expert RAM cache, then asynchronous reads from the model file on cache misses. The paper *LLM in a Flash* gives a general storage principle: reduce bytes transferred and combine reads into larger contiguous chunks. Newer edge MoE papers add trace-guided cache policy and prefetching.

KILN already has lazy expert access, indexed expert offsets, bounded cache policies, routing traces, and an asynchronous Linux I/O path. The current development branch also carries Qwen4 PLE lazy-row support through KILN's fork. Prior work to build on is listed in the [MoE cache guide](moe-tuning-sweep.md) and [Phase 5 measurement protocol](phase35-measurement.md).

Sources: [LLM in a Flash (ACL 2024)](https://aclanthology.org/2024.acl-long.678/), [FlashMoE](https://arxiv.org/abs/2601.17063), [SmallThinker](https://arxiv.org/abs/2507.20984), [Qwen4 Engram architecture](https://arxiv.org/abs/2601.07372).

### 3. Cache policies and expert prefetch must be judged on held-out traces

Expert usage is often skewed, but the hot set can vary by workload. A frequency-aware policy may beat plain LRU/LFU on some traces; that is a hypothesis to test, not a universal result. Cross-layer gate signals can also predict likely next-layer experts. KILN can use predictions to issue low-priority prefetches while leaving the actual model router unchanged. A wrong prediction may waste I/O, but must never change which experts execute.

The measurement contract should report cache hits, reuse distance, missed bytes, prefetch useful/wasted bytes, I/O latency and end-to-end throughput. Split traces chronologically or by prompt/task so calibration and validation do not share the same requests. Keep exact routing and generated-token parity as correctness gates.

Sources: [Fate: cross-layer gate prefetch](https://arxiv.org/abs/2502.12224), [DuoServe-MoE](https://arxiv.org/abs/2509.07379), [FlashMoE](https://arxiv.org/abs/2601.17063), [Cacheable by Design? negative-result study](https://arxiv.org/abs/2608.18261).

### 4. Context memory and model-weight memory need separate budgets

KV cache grows with context and concurrent sequences. KIVI studies asymmetric 2-bit KV quantization; TurboQuant studies low-bit vector quantization with near-optimal distortion; KVSwap studies disk-backed KV for long-context on-device workloads. These are not interchangeable drop-in features. Compression adds compute and format complexity; disk-backed active KV can add per-token latency. KILN should first expose per-model KV estimates and benchmark supported K/V formats. Research-grade formats should enter only with matched quality, memory, and sustained-throughput evidence.

For persistent agent sessions, checkpointing the complete runtime state can avoid repeating prefill. That is different from paging active KV to disk. A checkpoint feature needs model/tokenizer/context identity, format versioning, integrity checks, atomic writes and restoration parity before it can be trusted.

Sources: [KIVI (ICML 2024)](https://proceedings.mlr.press/v235/liu24bz.html), [TurboQuant](https://arxiv.org/abs/2504.19874), [KVSwap](https://arxiv.org/abs/2511.11907).

### 5. Speculation must account for its extra memory traffic

N-gram speculation is attractive because it does not require another full draft model. Model-provided multi-token prediction can also help when the architecture supports it. For MoE, however, verifying several drafted tokens may touch more experts and increase I/O. Measure accepted tokens, net tokens per second, peak memory and bytes read together. Acceptance rate by itself is not a speedup.

Sources: [SP-MoE](https://arxiv.org/abs/2510.10302), [DuoServe-MoE](https://arxiv.org/abs/2509.07379).

### 6. Hardware-specific kernel claims require feature detection

The Intel N100 product specification lists SSE4.1, SSE4.2 and AVX2. KILN should dispatch on detected CPU features; it should not assume an AVX-VNNI path from an N100 community benchmark applies to the N100 or to the Latitude 7490. Likewise, CUDA, Metal, GPU cache, and PCIe results do not predict CPU/NVMe performance.

The source post's `BIAS=0.02` variable is not defined in the excerpt. Do not copy it as a performance setting until its implementation is identified. If it is a logit bias, it changes token selection and cannot be treated as a semantics-preserving speed knob.

Source: [Intel Processor N100 specifications](https://www.intel.com/content/www/us/en/products/sku/231803/intel-processor-n100-6m-cache-up-to-3-40-ghz/specifications.html).

## Implementation order

1. **Host fit planner:** use cgroup-aware free headroom; estimate fixed model tensors, context/KV and scratch; choose conservative cache/context/thread candidates; show the profile and safety margin.
2. **Make the real-MoE measurement gate honest:** require live inference, cache-policy exact parity, memory and storage evidence; accept an explicitly skipped router holdout as a coverage gap, and validate the report when holdout is available.
3. **Bounded calibration:** compare a small, safe candidate set first; then allow a longer repeatable sweep with fixed prompts, warm-up, held-out prompts, and hardware/thermal provenance.
4. **Trace-based cache improvements:** compare LRU, LFU and adaptive recency/frequency policies; separately prototype predicted next-layer prefetch with exact routing.
5. **KV and state experiments:** measure existing KV formats first, then evaluate compression or session snapshots independently.
6. **Optional model-specific speculation:** only enable MTP when the model exposes a compatible head and measurements show a net gain.

## Evidence and acceptance boundaries

- A cache hit ratio, predictor accuracy, or isolated kernel speed is not an end-to-end success metric.
- A matched greedy-token hash proves parity only for that model, prompt, context, sampler and run. It is not a general quality result.
- Report process RSS alongside cgroup memory and host available memory. Model pages in the operating-system page cache can change the memory picture.
- Record cold/warm state, model and binary hashes, CPU feature flags, cgroup limits, storage device, cache policy, context, thread count, thermals and repeated-run spread.
- Keep quality evaluation against a pinned reference separate from exact parity between runtime configurations.
- KILN's currently active acceptance profile is the VM declared in the master roadmap. A result from CI or that VM does not qualify the Dell Latitude 7490; the Dell must be measured directly.

## January 2027 frontier research update

The complete user-approved January 2 assessment is recorded in [master roadmap Section 16](../KILN%20MASTER%20ROADMAP%20AND%20RULES%20SET.md#16-frontier-low-memory-inference-research-and-engineering-programme--2027-01-02). It covers QW4, llama.cpp v1.3.0, MatMoE, BaseQuant, SealKV, GGUFlash and SLMCoach, with KW-01–KW-10 implementation packages, priority/dependency ordering, external evidence, constraints, physical-byte budgets and unchanged acceptance gates. All new implementation/reproduction gates remain open; the roadmap is authoritative.
