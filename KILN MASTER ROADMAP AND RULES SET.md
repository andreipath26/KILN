# KILN MASTER ROADMAP AND RULES SET

**Version:** 11.0 — VM-first qualification; desktop release smoke configured; VM acceptance and release qualification pending
**Last updated:** 2027-01-02
**Status:** Active master roadmap  
**Repository:** https://github.com/andreipath26/KILN  
**Runtime fork:** https://github.com/andreipath26/kiln-llama

> **Authority and preservation rule:** This is the single authoritative KILN roadmap in the repository. Preserve the mission, rules, phase ordering, completed-work history, targets, and research leads. The research integrated here supplements and sharpens execution gates; it does not erase earlier ideas, invalidate phases, or turn external papers' results into KILN results. When a technique is not currently applicable, retain it in the research log with its hardware tier and reason. Update this document append-only where practical and record changes in the session log.

## 1. Mission and acceptance target

KILN is a local inference runtime intended to run models larger than the machine's physical memory by coordinating compute and a unified memory hierarchy. It is not a monolithic inference engine and is not limited to one hardware tier.

**Current qualification profile (effective 2026-11-30):** the available test host is a 2-vCPU cloud Linux VM (Intel Xeon @ 2.30 GHz; AVX2, FMA, F16C; 7.8 GiB RAM; 8.0 GiB swap; virtualized block storage). Pin the VM allocation/provider, guest OS/kernel, cgroup limits, CPU features, storage device, and cache state in every evidence bundle because cloud placement and storage performance can vary. This profile is the active qualification target until a different machine is available. Results qualify only this VM profile, not physical laptops or other VM shapes.

**Deferred reference target:** Dell Latitude 7490 (i7-8650U, 16 GiB RAM, local NVMe) is unavailable. Its earlier thresholds and results remain historical/future comparison goals; they are not prerequisites for a VM-qualified release and must not be reported as passed by VM measurements.

**Core mission target:** run a 70B-class mixture-of-experts (MoE) model with approximately 4B active parameters at **at least 4 tokens/s**, while keeping WikiText-2 accuracy within 1% of the FP16 reference under a pinned, reproducible evaluation protocol.

The 70B/4B target is a mission hypothesis and acceptance goal, not proof that active parameter count alone makes it feasible. Active parameter count estimates part of compute demand; it does not reveal expert bytes fetched, random-read latency, cache reuse, read amplification, synchronization cost, or how much I/O can overlap with compute.

**Product thesis:** “KILN runs models larger than your machine’s memory, at usable speed, on the hardware you already own.”

The VM profile is the current acceptance host, not the product's hardware boundary. Keep the common runtime contract and qualify other VM shapes and physical hardware separately when available.

## 2. Non-negotiable principles and engineering rules

1. **Lowest-spec acceptance first.** Higher-end hardware must not conceal failure on the target.
2. **One binary per platform, one model file, one API.** Preserve the product goal while using internal hardware-aware dispatch.
3. **Per-layer dispatch, not per-machine modes.** Route operations through the dispatcher and make placement decisions at the narrowest useful granularity.
4. **Accuracy preserved.** Every lossy representation or approximation needs a defined error budget and quality evaluation.
5. **Local by default.** Inference must not require cloud connectivity.
6. **Open-core and license discipline.** The repository currently declares MIT. Review dependencies, model licenses, and any proposed licensing change separately; do not assume legal conclusions.
7. **Fail-safe behavior.** Dispatch, memory-placement, or resource-discovery errors must not silently produce invalid results or corrupt state.
8. **The masses come first.** Prioritize useful performance on ordinary hardware, not only datacenter benchmarks.
9. **No commit without measured gain** for performance work. Keep a reproducible baseline and reject changes that show no benefit unless needed for correctness.
10. **Search before building.** Review prior art before inventing a subsystem; document what is borrowed conceptually, what is reimplemented, and why.
11. **Narrow llama.cpp seam.** Keep integration focused and stable; pin the exact upstream revision and maintain the andreipath26/kiln-llama fork/submodule deliberately.
12. **Phase-contained work.** Do not let a future phase silently expand the current phase. Record cross-phase research without changing phase order unless evidence and a logged decision justify it.
13. **All tiers matter.** Preserve relevant techniques even if the original work targets GPUs, datacenters, or another platform. Classify by technique, hardware tier, workload, phase, evidence quality, and reproduction status.
14. **Separate research from claims.** Distinguish published result, KILN hypothesis, implemented technique, and reproduced KILN result.
15. **No component metric substitutes for end-to-end performance.** Cache hit ratio, predictor accuracy, kernel speed, nominal bits/parameter, or a microbenchmark cannot substitute for sustained tokens/s, latency, memory use, and quality.
16. **Do not assume gains compose.** Test optimizations in isolation first; only then test combinations and re-profile the complete runtime.
17. **Preserve history and worktree state.** Before Git repair, branch cleanup, or large changes, inspect and preserve branches, uncommitted work, and backups. Never delete work merely because it looks obsolete.
18. **Append session log and push.** Rule KILN-E34: after each session, update documentation, append the session log to this roadmap, update README, and push to GitHub. The session is not complete until the push succeeds.
19. **Rule KILN-E35 — quantization policy.** Supported formats and quantization decisions are governed by docs/quantization-policy.md; keep it and this roadmap consistent.
20. **Roadmap is the single source of truth.** Update phase status only from verified repository state and reproducible evidence. README is a concise public summary, not a replacement.
21. **No unverified completion claims.** “Built,” “wired,” “tested,” “measured,” and “complete” mean different things. State what has actually been demonstrated.
22. **Licensing work is separate.** Complete licensing review as its own tracked task; do not mix licensing decisions into performance commits.
23. **External code is not automatically vendored.** Prefer extracting/reimplementing relevant techniques behind KILN interfaces; check license, dependency, maintenance, and architecture costs first.
24. **Pin experiments.** Record KILN commit, llama.cpp revision, build flags, compiler, model/tokenizer hashes, hardware, operating conditions, workload, and evaluation settings for every performance claim.

The project’s E36–E51 rule set also establishes operating constraints around dispatcher hot-path behavior, roadmap authority, phase-contained work, measured performance changes, prior-art review, narrow llama.cpp integration, pinned revisions, inclusive research, hardware tiers, and evidence-based handling of user-provided material. Preserve the exact canonical wording of those rules when editing the original rule registry; do not weaken them in implementation notes.

## 3. Architecture and repository map

KILN is a per-layer dispatcher over a unified memory hierarchy. It schedules work across CPU, integrated GPU, discrete GPU, NPU, RAM, NVMe SSD, and optional VRAM as available. Data placement and compute scheduling are coupled but should be profiled separately. The available 2-vCPU VM is the current acceptance path, not the supported-hardware boundary. The Dell Latitude 7490 is deferred until available. Other hardware tiers remain product goals and must be qualified separately.

**Backend and memory contract.** Keep the user-facing model/API path stable while discovering backends through the llama.cpp/ggml registry and device-property interfaces where applicable. KILN owns placement policy and per-layer scheduling; backend libraries own their supported kernels and execution. Distinguish a backend being buildable from KILN actually dispatching work to it. Treat CPU, discrete GPU, and unified-memory APU/iGPU/NPU configurations as different topologies: shared physical memory must be counted once, while bandwidth contention and compute capacity are profiled separately. Some accelerator stacks require generated or compiled target artifacts; investigate derived, keyed caches without changing the one-source-model product goal until an explicit format design review resolves the trade-off.

- **kiln-hal:** backend and registry traits; shared core types.
- **kiln-models:** UMF, synthetic format, GGUF loader, tokenizer support.
- **kiln-mem:** memory hierarchy manager.
- **kiln-io:** I/O abstraction, IoSource, synchronous I/O source.
- **kiln-core:** performance monitor, mode selector, DAG scheduler, pipeline, chat loop.
- **kiln-kernels:** TQ1.0 ternary packing/unpacking and matmul kernels.
- **kiln-api:** Ollama-compatible REST API, default port 11435.
- **kiln-cli:** CLI and user-facing commands.
- **kiln-bench:** benchmark harness.
- **cpp/:** C kernels; **backends/:** hardware backends; **docs/:** design documents; **models/:** curated model catalog; **tests/:** integration, acceptance and performance tests; **scripts/:** build and release scripts.

Maintained documentation is indexed in docs/README.md: docs/architecture.md, docs/quantization-policy.md, docs/phase35-measurement.md, docs/phase5-streaming.md, docs/training-pipeline-design.md, docs/umf-design.md, docs/runtime-loading-design.md, and docs/ui-architecture.md. These documents explain current boundaries and procedures; the roadmap remains the only source for phase status, targets, and research history. Superseded October design drafts and one-off experiment notes were consolidated; their original versions remain available in Git history.

## 4. Current phase ledger

The latest supplied project state records these statuses. Reconfirm against Git, tests, and benchmarks before changing them.

| Phase | Scope | Status recorded | Notes / dependency |
|---|---|---|---|
| 1 | Core foundations | Complete | Preserve tests and history. |
| 1.5 | Foundation follow-up | Complete | Preserve tests and history. |
| 2.0–2.3 | llama.cpp fork/wiring and integration | Complete in supplied status | Keep fork/submodule revision pinned; verify Git state. |
| 3 | Runtime dispatcher | Complete | Protect dispatcher hot path. |
| 3.5 | Dense-path speed run | **In progress — VM qualification** | Matched current-head baseline, profiling, prompt cache, speculation, thread/batch settings and sustained VM measurements. |
| 4 | Ternary weights / TQ1.0 path | Complete in supplied status | Verify effective storage and runtime representation. |
| 4.5 | Sanity and quality guarantees | Complete in supplied status | Keep quality checks for lossy representations. |
| 5 | MoE expert streaming across heterogeneous compute and tiered memory | **Core mission phase; VM end-to-end gates pending** | Sidecar/cache/predictor/I/O components and the experimental native selected-expert graph path are present. The VM is the current CPU-only acceptance profile; Qwen3-30B-A3B speed, RAM, storage traffic and quality must be measured there. |
| 6 | Diffusion | **Software implementation complete; VM acceptance pending** | `kiln diffuse`, paired CLAD/confidence decoding, fixed factual suite and evidence capture are implemented. VM LLaDA-8B speed and same-model factual quality remain unmeasured. |
| 7 | Hardware abstraction | Future / not started | Preserve common runtime contract and hardware-specific options. |
| 8 | Productization | **In progress — local desktop preview and Debian packaging implemented** | Hosted CI installs the built `.deb`, launches its desktop entry, checks the KILN window/API lifecycle, and closes it cleanly. Clean/reprovisioned VM release qualification on the VM's actual guest OS, and VM performance/quality evidence remain open. Do not claim Kali or other distro support unless separately tested. |

Phase 5 remains the central mission. The available VM now replaces the unavailable Dell as the active execution and acceptance host. Phase 3.5, Phase 5, and (if shipped as supported) Phase 6 must be measured on that VM; no result implies bare-metal or cross-VM qualification.

### Phase 3.5 recorded baseline and target

The repository README records a Tier 0 Qwen2.5-1.5B Q4_K comparison on the Dell Latitude 7490 with prompt “hi there”:

| Measurement | Ollama | KILN |
|---|---:|---:|
| Generation rate | 26.86 tok/s | 10.57 tok/s |
| Prompt cache | 30/31 tokens | none |
| Warm total wall clock | 464 ms | 850 ms |

The historical Dell target was about 27 tok/s against a 26.86 tok/s Ollama result. Dell throughput is deferred and is not the VM release gate. For the active VM gate, compare the current KILN dense path with pinned raw `llama.cpp` on the same VM, model, prompt length, threads, batch settings and cache condition; require exact greedy output parity and at least 96% of the raw baseline's median decode throughput over five or more warmed runs, with spread and sustained behavior recorded. The 96% threshold is a VM harness-parity gate, not a claim of laptop performance or user-facing quality.

Planned optimizations to test separately:
1. Append to prompt/cache state rather than resetting and re-prefilling the ChatML wrapper each turn.
2. Test draftless n-gram speculative decoding supported by the pinned llama.cpp revision. README mentions --spec-type ngram-mod; verify flag availability and semantics for the pinned commit.
3. Test thread counts 2, 3, and 4 on the real workload.
4. Tune n_batch (recorded range 256–2048) and n_ubatch (recorded range 128–512).
5. Measure --n-cpu-moe systematically where supported; pin exact flag semantics to the backend revision.

### Other recorded results

- AVX2 pack kernel: 0.61 ns versus scalar 10.79 ns per element, reported 17.70× speedup.
- Unpack table: 2.49 ns versus scalar 2.94 ns per element, reported 1.12× speedup.
- Fused matmul scalar: 2.75 ns per element.
- LUT single-row matmul: 0.04×; LUT 8-row matmul: 0.34×. Recorded conclusion: this LUT approach does not work on Skylake; do not retry without a fundamentally different design.
- Synthetic pipeline (4×1024): load ~69,000 ns; select ~5,500 ns; schedule ~2,500 ns; execute ~13,400 ns; total ~91,000 ns. Output was deterministic at 65060 across 13 runs.
- Edge0 prerouter A/B was recorded as 20.4 versus 19.9 tok/s with/without prerouter. This result applies only to that experiment.
- Phase 5 targets recorded earlier include predictor feasibility ≥80% at k=2, cache hit ≥85%, and Qwen3-30B-A3B at ≥3 tok/s. For the current VM, use <7 GiB process RSS on the 7.8-GiB host and record swap separately. These remain targets until reproduced on the active VM/workload. They are distinct from the top-level 70B-class ≥4 tok/s mission.

## 5. Phase 3.5 — Dense path protocol and exit gate

### Pin the experiment

Record KILN commit/worktree state; llama.cpp revision; compiler/build flags; model/tokenizer hashes; quantization; context and prompt; generation length; sampling/seed; threads; batch settings; OS/kernel; available memory; power/thermal state; cache condition; command; logs; run count; median and spread; output correctness.

Compare KILN and a pinned baseline on the same machine, model, prompt, settings and cache condition. Separate prompt-processing throughput from generation throughput. Warm up, repeat runs, report median and spread, and include sustained results after thermal stabilization. Ollama is a useful user-facing comparison, but is not automatically apples-to-apples unless backend and settings are established.

### Profile before optimizing

Measure time/resource use in dispatcher, sampler, decode, dequantization, matrix kernels, synchronization, KV-cache access, memory copies and I/O. Identify the largest current bottleneck before choosing the next change. Re-profile after a successful optimization because the bottleneck may move.

### Speculative decoding matrix

Compare one at a time: no speculation; supported draftless n-gram variants in the pinned llama.cpp revision; a small draft model if CPU and memory costs permit; other supported methods only where justified by the model and target.

Record accepted draft tokens per verification pass, verification overhead, output equivalence under the specified decoding setup, peak memory, prompt throughput, generation throughput and end-to-end latency. Acceptance rate alone is not a performance result.

### Thread and batch matrix

Run repeatable tests for 2/3/4 threads and the planned batch/micro-batch range. Keep prompt-cache, speculative decoding, threading, batch and --n-cpu-moe experiments separate before testing combinations.

**Phase 3.5 exit gate:** reproducible dense baseline; profile identifying largest costs; controlled comparisons to pinned baseline; measured evidence for each retained optimization. Update README figures only after rerunning the benchmark.

## 6. Phase 4 / 4.5 — Quantization, representation and quality

### TQ1.0 ternary weights

Recorded project state says TQ1.0 is already a 1.6-bit representation and no code change is required solely to make that claim. Verify exact encoding and distinguish nominal code width from effective bytes/parameter. Effective size must account for scales, metadata, padding, residuals and auxiliary buffers where present.

Do not publish “1.6-bit” as equivalent to effective 1.6 bits/parameter unless the complete representation supports it. Storage reduction is not automatically a speed improvement; measure decode/conversion overhead and target-CPU kernel performance.

### Quality gate

WikiText-2 within 1% of FP16 remains one quality gate. Define whether “1%” means relative or absolute change, pin model/tokenizer/evaluation protocol, and retain a stable reference. Add task-appropriate tests for instruction following, reasoning, coding, multilingual behavior and long-context retrieval as appropriate.

Every approximation, quantization, surrogate, pruning method or reduced-precision cache needs a quality test and explicit error budget. Keep published paper results distinct from KILN results.

### Ternary K/V and RSD blocks

Keep ternary K/V and the recorded RSD-block prototype as a separate Phase 4 research item. Measure effective bytes per context token, attention latency, quality/perplexity, long-context retrieval, numerical stability and memory peak. Ternary weight results do not establish ternary KV quality; distributions, access patterns and error propagation differ.

### QTEA and residual compensation

Research lead: QTEA, “Ternary LLMs with Sparse Residual Salient Weight and By-Column Optimization,” arXiv:2609.00224: https://arxiv.org/abs/2609.00224

Evaluate against existing TQ1.0 using the same model, tokenizer, hardware and evaluation suite. Treat reported bit count, quality and speed as paper results until reproduced. Target-CPU kernel performance and complete representation size matter as much as nominal precision.

## 7. Phase 5 — MoE expert streaming across heterogeneous compute and tiered memory

Phase 5 aims to stream MoE experts through the memory hierarchy while retaining a useful hot cache, predicting expert demand, and overlapping data movement with computation. The current CPU-only acceptance route is the documented 2-vCPU VM; other compute and memory tiers remain in scope and must be qualified separately. Verify implementation and model-specific flags against the pinned andreipath26/kiln-llama revision. Preserve exact router execution as the primary correctness path; prediction schedules prefetch unless an explicitly separate approximation mode passes its own quality gate.

**Janas comparison.** Janas (https://github.com/prabanta-dev/janas) is evidence that a practical RAM cache for oversized MoE weights can work as a baseline. The reviewed project does not establish a trained next-layer prerouter or FlashMoE-style ML cache replacement. KILN Phase 5.2's graph-based multi-layer prerouter plus Commit Guard and Phase 5.3's asynchronous I/O plus learned replacement are proposed improvements on top of that baseline, not capabilities to attribute to Janas. Treat all performance/quality benefits as hypotheses until KILN reproduces them.

### Current Phase 5 implementation on main (reconciled 2026-11-06)

- **Phase 5.1:** PRs #41–44 add explicit GGUF tensor-to-expert component maps, a 4 KiB-aligned separate sidecar pack, CRC32 verification, and component readers. The original GGUF remains unchanged. Mapping is explicit; fused expert tensors are not generally decomposed automatically.
- **Phase 5.2/5.3:** PRs #15, #31, #47, #49, #52, #53 and #55 add bounded expert-file reads, byte-bounded cache/admission, authoritative-router Commit Guard behavior, bounded asynchronous prefetch, and a Linux io_uring reader with buffered fallback.
- **Phase 5.4:** PR #56 registers `MoEStreamBackend` (`cpu_moe_streamed`) for token-scoped expert-byte operations. A real-file test covers predictions, misses, router order, and stale epochs.
- **Lazy-mmap baseline:** PR #70 adds an opt-in llama.cpp shared-loader path for standard routed-expert tensor types across supported MoE architectures, with `kiln run`, `kiln chat`, and `kiln bench` entry points. It keeps the original GGUF and uses llama.cpp mmap/page-cache behavior; it does not connect the KILN sidecar, cache, predictor, prefetch, or `cpu_moe_streamed` to model compute, and it is not Gate 5A evidence.
- **Integration boundary (updated after PR #130, 2026-11-30):** The pinned llama.cpp CPU graph has an experimental selected-expert path, and PR #130 bridges io_uring prefetch and the byte-bounded SLRU cache into native MoE forward execution. This is an implementation milestone, not measured end-to-end gain. The active VM still needs real-model throughput, process and host memory, virtualized storage bytes/token, cache/prefetch behavior, correctness and quality evidence.



### Existing design targets (not universal guarantees)

Recorded Phase 5 items: UMF container and bit-slicing; multi-layer prerouter plus commit guard; asynchronous I/O investigation; FlashMoE/RF-cache research; registration of cpu_moe_streamed; predictor feasibility ≥80% at k=2; cache hit ≥85%; Qwen3-30B-A3B at ≥3 tok/s as the current VM pilot. For this VM, process RSS must remain below 7 GiB on the 7.8-GiB host, with swap measured separately. These are VM-profile targets, not universal guarantees. The pilot is not the runtime's architecture limit or sole supported model. These differ from the top-level 70B-class ≥4 tok/s mission. State exactly which model, hardware tier and target each result addresses.

### Gate 5A — Measure storage/RAM/compute ceiling first

Before expanding the complete streaming runtime, benchmark representative expert blocks in the intended on-disk layout/access pattern. Measure sequential and random reads at realistic block sizes; cold-cache versus warm-page-cache behavior; page faults; read amplification; queue depth and latency distribution; useful versus wasted bytes; RAM bandwidth and CPU kernel throughput; storage bytes and total memory bytes per generated token; peak resident memory; thermal stability; synchronization/scheduling cost.

Do not equate advertised NVMe sequential throughput with effective random/block-read throughput. First-order bound:

**storage-limited tokens/s ≤ usable storage bytes/s ÷ storage bytes read per generated token**

This only bounds the storage-served portion; it excludes compute, KV-cache, scheduling and other overhead. Measure the fraction served from cache and the fraction of I/O hidden by overlap. If the measured bound misses the target, assess cache residency, locality, representation size, alternative models and target assumptions before increasing implementation scope. A simplified bandwidth calculation alone neither proves feasibility nor infeasibility.

### Synthetic expert-cache experiment — exploratory, not a hardware result

**Recorded 2026-10-29:** a synthetic trace of 100,000 expert accesses across 128 experts produced these LRU hit rates:

| Cache capacity | Observed synthetic LRU hit rate |
|---:|---:|
| 4 experts | 18.76% |
| 8 experts | 36.84% |
| 16 experts | 68.50% |
| 32 experts | 88.70% |

These figures demonstrate only that cache capacity can materially affect hit rate under the chosen synthetic access pattern. They are **simulation results, not a measurement on a Dell/Latitude system, not a real-model trace, and not evidence of tokens/s or Phase 5 feasibility**. The trace generator/distribution, seed, exact cache semantics and run command must be recorded before treating the result as a reproducible baseline.

**Required follow-up benchmark work (not yet completed):**
1. Implement a byte-bounded cache; expert-count capacity alone is not representative when experts differ in size.
2. Compare LRU, LFU and an adaptive policy on the same pinned traces and memory budget.
3. Add deterministic trace replay and record the trace schema, generator/seed or source hash, cache configuration and results.
4. Measure hit/miss latency, bytes read, read amplification, useful prefetch, memory occupancy and end-to-end throughput where a real model/backend is available.
5. Add unit/property tests and CI coverage for capacity enforcement, eviction correctness, replay determinism and policy comparisons.
6. Keep synthetic results and real hardware/model measurements in separate result categories.

### Gate 5B — Cache, predictor and scheduler ablations

Compare at least: simple LRU or another transparent baseline; frequency/reuse-aware cache; router-aware prefetch; confidence-aware predictive prefetch; no-prefetch and no-prerouter ablations.

Report end-to-end tokens/s and latency, prediction coverage/precision/recall, useful-prefetch ratio, wasted reads, bytes moved/token, page faults, hit/miss latency, cache occupancy, peak memory, CPU utilization and time hidden by prefetch. Hit ratio is diagnostic, not a performance result.

Use a cost-aware scheduler considering confidence, expert size, storage/RAM latency, cache pressure, expected reuse, overlap and miss cost. Compare with simpler policies. Do not assume the prerouter A/B result generalizes.

### Gate 5C — Asynchronous I/O and overlap

Investigate asynchronous I/O, queueing, batching, block alignment and platform mechanisms on every relevant target. Keep a platform-neutral `kiln-io` contract; Linux io_uring/SQPOLL is one implementation to compare with buffered I/O and the target platform's native options. Benchmark syscall/API overhead, throughput, latency tails, CPU use, queue depth, transfer cost, memory contention and overlap. The available VM's CPU-only measurements are the current gate; accelerator-tier tests must include transfer/queue costs and must not assume GPU-serving mechanisms help.

Research block-aligned expert/token sorting: grouping expert requests and aligning block reads may reduce I/O overhead. Treat as a falsifiable hypothesis and measure on the actual model/storage layout.

### Gate 5D — Model correctness and end-to-end acceptance

Validate the exact model/checkpoint, tokenizer and runtime revision. Exact prefetching should not change outputs; approximate expert surrogates can and require quality evaluation. Record model revision, quantization, evaluation data, seeds/settings, output correctness and uncertainty. Measure sustained speed, prompt processing, memory peak, cache behavior, bytes/token, quality and a same-hardware baseline.

**Phase 5 exit gate:** reproducible end-to-end result on the required model/hardware, sustained speed, memory peak, measured data movement, cache/prefetch behavior, quality and fair baseline. A build, microbenchmark or cache-hit result alone does not complete Phase 5.

### Phase 6 — LLaDA diffusion and CLAD implementation track (authorized 2026-11-12)

The current Phase 6 implementation target is a native KILN masked-diffusion path for LLaDA-8B using Cluster-Level Attention-Guided Parallel Decoding (CLAD), exposed as `kiln diffuse`. Measure this feature on the active VM if included as supported; this does not reorder or waive any Phase 3.5/5 gate.

- The llama.cpp fork exports an opt-in query-major attention map averaged over heads and LLaDA's final four layers. Ordinary inference leaves the export disabled.
- KILN formats prompts with the model's GGUF chat template, evaluates a full non-causal masked sequence, and commits confidence-qualified clusters after CLAD attention-conflict filtering. Unsupported models and incomplete masks fail closed.
- The fixed suite is `benchmarks/phase6/factual.jsonl`; `scripts/run_phase6_clad_suite.py` runs it in one loaded model session per repetition and records per-prompt output/rate, model and suite hashes, machine provenance and peak RSS. The paired KILN `confidence` decoder supplies a same-model greedy, blockwise top-confidence baseline; a reference file binds its answer rows to the same checkpoint hash.
- **VM acceptance target:** at least 6 generated tokens/s on the available two-vCPU VM using a pinned LLaDA-8B-Instruct GGUF and fixed factual suite. Record median and spread over repeated runs, excluding model load from the decode interval while retaining whole-process peak RSS.
- The operational quality comparison is factual exact/accepted-answer accuracy on identical prompt IDs against the pinned same-model confidence decoder (CLAD filtering disabled); require no more than a one percentage-point drop and manually review misses. Exact-match scoring is a screening metric, not a semantic judge.
- Code presence, fork CI, or non-Dell performance does not satisfy Phase 6. Do not claim acceptance until the pinned model, VM profile, complete suite, throughput and quality evidence are recorded.


## 8. KV cache and long-context research

Treat KV-cache placement and compression as a distinct memory-hierarchy problem. Weight streaming does not solve unbounded context growth by itself.

FastStrata/Strata-style hierarchical caching and low-bit KV work may inform placement, transfer granularity and scheduling. A reported 8-bit KV fit for 144K context on 6 GB VRAM is GPU-specific, not a CPU-only KILN capacity guarantee. Separate KV capacity from attention compute, bandwidth and quality.

Research lead: 2026 survey of I/O for LLM inference, Artificial Intelligence Review: https://link.springer.com/article/10.1007/s10462-026-11651-1

Use the survey to structure profiling across weight, KV-cache, activation, metadata and intermediate-buffer traffic. Verify publication details and exact claims before citing publicly.

## 9. Speculation and external MoE-serving research

**SPICE:** “Speculative Prefetching with Low-Rank Expert Surrogates and Heterogeneous Orchestration,” arXiv:2608.21240: https://arxiv.org/abs/2608.21240. Investigate confidence-aware expert prefetch and miss handling. Separate scheduler ideas from approximate surrogate execution. Surrogates can affect quality; test against exact execution and define an error budget.

**llama.cpp speculative decoding:** https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md. The master documentation is mutable. Pin the exact revision and verify flags/semantics before experiments.

### Platform and execution-stack landscape

The sources below are design and experiment leads, not implementation commitments. Hardware support is fragmented: an API can expose CPU/GPU/NPU while requiring different model formats, compiled artifacts, operator subsets or vendor runtimes. Keep the KILN model/API boundary stable and test backend parity, dispatch coverage, artifact lifecycle and CPU fallback for each candidate.

| Project / stack | Technology and framework | What KILN should take or test | Limits / status |
|---|---|---|---|
| llama.cpp / ggml backend registry ([backend docs](https://github.com/ggml-org/llama.cpp/tree/master/docs/backend)) | C/C++; runtime backend/device registry, per-backend kernels, dynamic backend loading and device properties across CPU and accelerator backends. | Reuse registry/device discovery and narrow backend integration in `kiln-hal`/the llama shim; retain KILN's placement policy and dispatcher. Verify dynamic loading and multi-backend behavior at the pinned fork revision. | Backend availability does not prove KILN per-layer placement or parity. Upstream docs are mutable; pin revisions. |
| OpenVINO GenAI / llama.cpp OpenVINO ([llama.cpp guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENVINO.md)) | Intel OpenVINO execution for CPU, iGPU, dGPU and selected NPU configurations; GGUF path exists in llama.cpp. | Prototype as an optional Intel backend; record operator/quant coverage, conversion cost, accuracy, device selection and end-to-end decode. | NPU/model coverage and quant support are narrower than the headline device list; treat current support as experimental until verified against pinned versions. |
| AMD Ryzen AI ([Ryzen AI docs](https://ryzenai.docs.amd.com/)) | Vendor stack separates NPU/XDNA flows (commonly ONNX Runtime GenAI/other Ryzen AI software) from llama.cpp's iGPU backend; open IRON explores lower-level NPU development. | Map actual device discovery, supported operators/formats, unified-memory behavior and fallback. Keep AMD NPU and iGPU as distinct backend capabilities. | Do not infer that llama.cpp GGUF support on iGPU implies an NPU GGUF backend. Vendor software/platform support varies. |
| Qualcomm Genie / QAIRT ([Genie](https://github.com/qualcomm/Genie), [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-hexagon)) | Genie offers a C-facing on-device stack; llama.cpp has CPU/Adreno/Hexagon paths, while QAIRT workflows can require precompiled target bundles. | Study device enumeration, one API over CPU/GPU/NPU, compiled-artifact caching and fallback behavior. | Model conversion, quantization and supported SoC constraints can bind the NPU path; not a drop-in universal GGUF backend. |
| ONNX Runtime GenAI execution providers ([docs](https://onnxruntime.ai/docs/genai/)) | C++/Python GenAI wrapper over ONNX Runtime execution providers including CPU, CUDA, OpenVINO, QNN and others depending on platform/package. | Evaluate as an optional accelerator adapter or small draft-model path; learn provider selection and graph partition/fallback behavior. | ONNX conversion and provider-specific compiled graph requirements can duplicate artifacts; it does not replace KILN's GGUF MoE streaming core. |
| MLX ([project](https://github.com/ml-explore/mlx)) | Apple-native array/ML framework designed around Apple unified memory and Metal. | Use as an Apple-tier comparison for shared-memory accounting, placement and memory pressure; compare with KILN's Metal/ggml route. | Separate execution engine and model conversion ecosystem; not a reason to fork the user-facing KILN model contract. |
| IREE ([project](https://github.com/iree-org/iree)), MLC-LLM ([project](https://github.com/mlc-ai/mlc-llm)), ExecuTorch ([project](https://github.com/pytorch/executorch)) | Compiler/runtime stacks spanning CPUs, GPUs and embedded/mobile delegates; commonly compile or package target-specific executable/model artifacts. | Borrow kernel compilation, graph partitioning, delegate fallback, memory planning and deployment-matrix ideas; prototype isolated subgraphs or kernels only when profiling identifies a need. | Full-runtime replacement risks duplicating KILN scheduling and model lifecycle. Target artifacts conflict with transparent one-file delivery unless treated as regenerable keyed caches. |
| MDMA ([project](https://github.com/seuros/MDMA)) and Agave ([project](https://github.com/maci0/agave)) | Small Rust/Zig heterogeneous-runtime experiments reporting multiple CPU/GPU backends and, for MDMA, shared-memory admission concepts. | Inspect memory admission that counts unified physical memory once, explicit fallback and execution-vs-memory planes; compare sparse GEMV/SSD ideas with KILN measurements. | Low maturity and limited independent evidence; verify license, correctness, active maintenance and reproducibility before any dependency or code reuse. |

### MoE streaming, prediction and cache projects

| Project / primary source | Technique and evidence | What KILN should take | Limit / experiment |
|---|---|---|---|
| Janas ([README](https://github.com/prabanta-dev/janas), [hardware notes](https://github.com/prabanta-dev/janas/blob/main/docs/hardware.md), [model format](https://github.com/prabanta-dev/janas/blob/main/docs/models.md)) | Dependency-light C runtime; supports CPU, GPU and Intel Core Ultra NPU configurations, streams experts from NVMe, and retains recurring experts in RAM. The reviewed design sizes its RAM cache from memory available when the model opens and benefits from OS page-cache behavior. It profiles hardware configurations and converts supported GGUF inputs to its `.jns` format. | Treat it as the basic streaming/cache control. Reproduce with the same model, cache budget, cold/warm OS cache and workload; compare KILN's byte admission, explicit I/O/prefetch accounting, backend dispatch, artifact lifecycle and fallback. Learn from its startup hardware calibration without turning per-machine results into fixed modes. | The reviewed version does not establish a trained next-layer expert prerouter or FlashMoE-style ML cache replacement. KILN Phase 5.2/5.3 are intended improvements, not Janas features. Its reported metrics and format conversions require independent checks. Check the repository's GPL-3.0-or-later license before any direct reuse. |
| Edge0 ([paper](https://arxiv.org/abs/2609.18063), [repository](https://github.com/Edge0-AI/Edge0)) | Trained prerouter / expert prediction and Recover-LoRA route recovery; published system results include throughput gains with quality costs that vary by model/setting. | Compare trace prediction and layer-ahead exact prefetch against KILN's Phase 5.0/5.2 gates. Keep router replacement and LoRA recovery in a separate approximate mode. | External metrics do not establish KILN gains. KILN's primary path keeps exact original-router execution; measure predictor runtime, wasted reads and quality against pinned baselines. |
| FlashMoE RF cache ([paper](https://arxiv.org/abs/2601.17063)) | ML cache replacement combines recency and frequency signals for SSD-served MoE experts; paper-reported improvements are not KILN results. | Phase 5.3 comparison against LRU/LFU and other policies on the same byte-bounded real traces. | No reusable public implementation was confirmed in this research pass. A different FlashMoE work describes a GPU serving kernel; do not conflate that paper with the RF-cache replacement work. |
| MoE-Infinity and KTransformers ([MoE-Infinity paper/code](https://github.com/TorchMoE/MoE-Infinity), [KTransformers](https://github.com/kvcache-ai/ktransformers)) | MoE-Infinity uses request-level activation traces, group-activation/locality patterns, prefetch and caching for host-to-GPU offload; KTransformers explores heterogeneous CPU/GPU execution and expert offload. | Extract request/sequence-aware trace schemas, overlap and locality ideas; compare against KILN's per-layer dispatcher and measure transfer/queue costs on each relevant tier. | Published MoE-Infinity results are on accelerator/host-memory serving and do not predict SSD/CPU Tier 0 behavior. Use as architecture and trace-policy comparisons, not KILN performance baselines. |
| FlashInfer, LMCache and Mooncake ([FlashInfer](https://github.com/flashinfer-ai/flashinfer), [LMCache](https://github.com/LMCache/LMCache), [Mooncake](https://github.com/kvcache-ai/Mooncake)) | GPU attention kernels or KV-cache/context reuse and transfer systems, rather than cold MoE expert-weight replacement. | Retain for later accelerator and long-context/KV phases; borrow only mechanisms that match a measured KILN bottleneck. | Not Phase 5 expert-cache substitutes. Evaluate under the correct workload and hardware tier; do not expand the current gate based on adjacent terminology. |

### Research leads to retain

| Lead | Technique to investigate | Potential KILN relevance | Caution / next action |
|---|---|---|---|
| MoE-Infinity (2024) | Expert offload, activation-aware caching, CPU/GPU coordination | Expert locality and offload cost | Accelerator-focused; test CPU/SSD path. |
| FloE (ICML 2025) | On-the-fly expert inference, redundancy and prediction | Prediction and transferred-data reduction | GPU results do not transfer directly. https://proceedings.mlr.press/v267/zhou25j.html |
| MoE-APEX | MoE scheduling/prediction | Scheduler/predictor techniques | Read primary source and record exact method. |
| BigMoeOnEdge | Edge MoE inference | Low-resource deployment | Verify implementation and hardware assumptions. |
| Moraine, Colibri, Edge0, PulsarForge | Routing, caching, edge inference and scheduling leads | Candidate hypotheses for measured bottlenecks | Re-read primary papers/repos; do not infer details from names alone. |
| Run:ai Model Streamer | Model-weight streaming | Streaming and I/O patterns | Datacenter-oriented; evaluate laptop complexity. |
| Workload Map, KAI Scheduler, Grove, GPU Fractioning Operator | Workload placement/resource scheduling | Scheduler design and resource-pressure ideas | Extract mechanism, not system wholesale. |
| Osprey, T-SAR/FairyFuse and related serving/compression work | Preserve previously identified technique/source leads | Possible compression, routing, cache or serving hypotheses | Verify exact source, technique and hardware before phase assignment. |

The research log is inclusive. No lead is removed because it targets another tier. Record technique, original hardware, workload, reported metric/baseline, likely KILN bottleneck, cost, risk, phase and reproduction status. “Not currently applicable” is temporary, not a discard decision.

## 10. Quantitative feasibility and reporting discipline

### Dense-versus-MoE bandwidth sanity check (back-of-envelope only)

For scale, a 70B dense model represented at an idealized 2 bits/parameter has approximately **17.5 GB** of raw weight data in decimal units before scales, metadata, alignment and other overhead. If the full weight set had to be fetched from storage for every generated token, 4 tokens/s would imply roughly **70 GB/s** of weight traffic. This is a deliberately simplified upper-bound-style scenario, not a prediction of actual runtime: caching, quantization layout, reuse, compute and the memory hierarchy change the real result.

For a MoE case with roughly 4B active parameters per token at the same idealized 2 bits/parameter, the active-weight equivalent is approximately **1 GB/token**, or **4 GB/s at 4 tokens/s**, before overhead. This does **not** mean the implementation necessarily reads exactly 1 GB from SSD per token: actual bytes depend on expert routing, shared weights, block granularity, cache residency, prefetch, read amplification and overlap.

Use these calculations to frame measurements, not to declare dense inference impossible or MoE feasibility proven. Replace the assumptions with measured effective bytes/token and usable bandwidth on a pinned model/runtime/hardware setup. Record raw model size, effective representation size, storage bytes read per token, cache-served fraction, overlap, peak RAM, sustained tokens/s and output quality separately.


Distinguish total parameters from active parameters; nominal bit width from effective bytes/parameter; model file size from expert bytes fetched/token; advertised storage bandwidth from measured effective bandwidth; cache hit ratio from useful prefetch ratio; prompt-processing speed from generation speed; microbenchmark speed from sustained end-to-end throughput; and model quality from a single narrow metric.

Measure data movement across SSD, page cache, RAM and CPU caches. Track weight, KV-cache, activation, metadata and intermediate-buffer traffic separately where possible. Re-profile after every successful optimization because the bottleneck may migrate.

Feasibility estimates must use effective bytes/token and measured usable bandwidth. If data is reused or prefetched, quantify cache-served fraction and overlap. Do not infer that the 4 tok/s target is achieved or impossible from a back-of-envelope estimate.

## 11. Research log schema

Append every new finding using this template:

- **Title / primary source / version / date**
- **Hardware tier and target workload**
- **Problem addressed**
- **Specific technique (not just system name)**
- **Reported baseline and metric**
- **Expected KILN bottleneck and falsifiable hypothesis**
- **Likely phase**
- **Quality, memory, portability, license and maintenance risks**
- **Smallest experiment that could falsify the hypothesis**
- **Status:** unread / read / hypothesis / implemented / reproduced / not beneficial under tested conditions
- **Evidence:** artifact, benchmark record and commit

A “not beneficial” result is useful and must remain recorded with tested conditions.

## 12. Open work and immediate execution order

### URGENT P0 — OpenSet-LLM selective integration programme (authorized 2026-11-28)

**Status:** OPEN / urgent engineering and qualification; no implementation or KILN performance claim. **Source:** https://github.com/opensetlabs/openset-llm ; audited revision https://github.com/opensetlabs/openset-llm/commit/d47281c2c63a0c95e807def18d93d6279da15aca . Source-based audit of selected files, not independent execution or exhaustive security certification. Prioritize immediately within existing Phase 3.5/4/5 gates; do not bypass correctness, phase dependencies, or Tier 0 acceptance. Selectively port techniques into kiln-llama and KILN interfaces, not replace the runtime. Maintain dense fallback and one portable binary per platform.

**Evidence and limits.** OpenSet is a PrismML llama.cpp optimization/patch stack. Developer-reported Ice Lake 8-vCPU/8-GB results for ternary Bonsai-2-27B: 19.67 tok/s with speculation, 10.01 plain, ik_llama.cpp 4.58, PrismML 3.16. AVX2-only server tests (AVX-512 disabled) report 6.1–7.7 plain, up to 8.7 speculative, ik_llama.cpp 3.9–5.0, PrismML 2.4–3.0, old OpenSet 1.7–1.9; different bench/server modes must not be conflated. Broader 128-prompt speculative gain reportedly 11% on AVX2, with regressions on some workloads. Model download approximately 7.3 GB; reported process memory 5.9 GiB plain 4K, 6.5 speculative 4K, 6.1 plain 8K; substantial anonymous repacked weights (~6 GB). These are upstream claims to verify against pinned source and artifacts, not Dell or KILN results. i7-8650U has AVX2/FMA/F16C, not AVX-512 or AVX-VNNI. No demonstrated out-of-core expert streaming. Audit-reported quality: GSM8K subset 39/40 vs 39/40, coding pass@1 83.1 vs 83.8% (earlier OpenSet build), WikiText-2 PPL 7.5702 vs 7.5699, AVX2 7.5689 vs AVX-512 7.5702; not FP16 equivalence. Agent replay reportedly 96,386 vs 19,101 reprocessed tokens; narrow workload, not general speedup. Reproduce before accepting.

| ID | Priority | Work package / exit evidence | Status |
|---|---|---|---|
| OS-01 | P0 | Pin upstream, PrismML base, model/tokenizer and MTP source hashes; compare kiln-llama ABI, graph ops, GGML IDs, build flags, notices, baseline and patch applicability. Record dependency/maintenance cost and full patch review. | OPEN |
| OS-02 | P0 | Separate PTQ1_0 from TQ1_0; verify 128-weight block layout, trit order, scales, padding, GGUF metadata and type-ID collisions; add Bonsai-2-27B compatibility and scalar reference; no silent reinterpretation. Keep quantization policy consistent. | OPEN |
| OS-03 | P0 | Extract AVX2/FMA/F16C non-VNNI arithmetic, SIMD register decoding, integer dot products, panel layout, prefetch, row splitting, M=1/small-M/GEMM paths; verify saturation/rounding, odd shapes, tails, alignment and dispatch fallback. Compare AVX-VNNI/AVX-512 VBMI on applicable tiers; evaluate decode-state fusions and Q4_K kernels. | OPEN |
| OS-04 | P0 | Stream-aware per-expert panel preparation and direct consumption; versioned SSD prepacked cache with source identity, format/architecture metadata, atomic publication, checksums and bounded eviction. Never repack entire out-of-core model into RAM; account for scratch, mappings, duplicate buffers, I/O amplification and cache lifetimes. Preserve authoritative router, commit guard and exact expert selection. | OPEN |
| OS-05 | P0 | Native MTP support where model/architecture/tokenizer compatible; audit graft script and sidecar, metadata, tensor alignment/byte order, atomic output, model identity. Unify n-gram, MTP and optional small neural drafter behind dispatcher; adaptive depth including zero using acceptance and wall-time EMA, hysteresis and bounded exploration; test verification, rollback, EOS, sampling parity, prefetch interaction and workload regressions. | OPEN |
| OS-06 | P0 | Fused attention evaluation, graph-local workspace, thread safety, concurrent graph isolation; validate KV8 on AVX2 and evaluate AVX2 KV5/KV6 (upstream fast paths AVX-512 only), retain KV4 research. Check IDs 139–141 against fork; 256-value blocks with f32 scale, KV4/5/6 132/164/196 bytes. Upstream reported relative KV8/6/5 size 57/38/32%; verify quality and integrate SSD-backed KV hierarchy without assuming savings compose. | OPEN |
| OS-07 | P0 | Agent-loop checkpoint/resume beyond append-only cache: divergence detection, tool-turn checkpoints, cost-aware eviction by reuse and avoided tokens, prefix hashing, persistent recurrent/KV/draft state; validate model, adapter, tokenizer, context and session identity, permissions and atomic writes; reject corrupted/incompatible state. Measure rewritten tails, branches, tool calls, restart and multi-user isolation. | OPEN |
| OS-08 | P0 | Evaluate multistream batching and multi-resume independently; upstream disables speculation with multistream (combination untested). Test total vs per-request throughput, tail latency, fairness, memory, cancellation, state isolation and concurrent correctness; defer combined mode until single-stream gates pass. | OPEN |
| OS-09 | P0 | Portable CPU feature dispatch, scalar fallback, one binary per platform (no required per-host build), clean/reprovisioned acceptance on the active VM guest OS; assess ARM/NEON and other tiers separately. Do not claim Kali unless tested there. Keep Ollama API and local-by-default contract. | OPEN |
| OS-10 | P0 | Security and supply chain: no unauthenticated external bind; localhost default, authenticated gateway when exposed; no blind remote scripts or privileged installs; pin and verify source/model/binary hashes, signed provenance (same-release checksums alone insufficient), inspect model graft, GGUF parser, native allocations and checkpoint permissions; sanitizer/fuzz and malformed-input tests; retain upstream notices. | OPEN |
| OS-11 | P0 | Reproduce benchmarks and correctness; implement one-command evidence capture with pinned commits, compiler/flags, CPU features, model/tokenizer hashes, settings, raw outputs and failure statuses; run upstream and KILN regression suites and full native build. Use same model, prompt, sampling, context, threads, and warm/cold conditions; separate microbench, single-stream and aggregate server measurements. | OPEN |
| OS-12 | P0 | VM qualification and integration decision: compare baseline, individual optimizations and combinations; reject regressions, keep fallback, record actual gains, update phase ledger only on measured gates. | OPEN |

**Source inventory / patch mapping:** kernels/ptq1-avx2.inc, ptq1-common.h, ptq1-fast.inc, ptq1-panel.inc, ptq1-vbmi.inc, ptq1-drop.h, attn-fast.inc, kvq.h, x1-q4k.inc (nine files); patches/0001 ternary fast path/rowsplit; 0002 decode-state fusions; 0003 speculation; 0004 multistream; 0005 adaptive speculation; 0006 tool-turn checkpoints; 0007 resume; 0008 attention; 0009 KV types; 0010 multi-resume. Inspect all before porting, avoid wholesale cherry-pick. Relevant KILN seams: crates/kiln-core/src/backends/cpu_ternary.rs, dispatch.rs, kv_cache.rs; crates/kiln-runtime/src/runtime_dispatch.rs, backends/moe_streamed.rs, backends/llama_cpp.rs, speculative.rs, loader.rs; vendor/llama.cpp (kiln-llama). Keep Rust orchestration and native hot paths separate.

**Validation matrix:** active 2-vCPU VM, 7.8 GiB RAM/8 GiB swap, AVX2/FMA/F16C and virtualized block storage; 1/2 threads plus a 4-thread oversubscription control, 2K/4K/8K/16K/32K contexts where supported (record unsupported/OOM), dense/ternary/MoE and FP16/quantized references. Measure sustained decode and prefill tok/s, TTFT, p50/p95 latency, RSS/PSS/peak RAM, SSD bytes/token and read amplification, cache hit/miss, predictor accuracy, acceptance/depth and net speculation gain, energy/token and thermal throttling, startup/repack and checkpoint costs. Cold/warm runs, repeated trials and uncertainty; long sequence/long-running stability, scalar/SIMD parity, routing and generation parity, WikiText-2 FP16-relative quality, coding/math/multilingual/tool-call correctness, concurrency and fault injection. Preserve existing Phase 3.5 baseline and Phase 5 Qwen3-30B-A3B >=3 tok/s, >=85% cache hit, <7 GiB process RSS on the VM with swap measured separately, and mission 70B-class ~4B active >=4 tok/s within 1% FP16 WikiText-2 quality. No upstream metric replaces these gates. Run ASan/UBSan/TSan where applicable; test unsupported ISA, allocation failure, corrupted files, interrupted downloads/cache writes, model swaps, concurrent graphs, draft-depth boundaries, restart, and API parity. Existing upstream tests include scalar reference, AVX2 non-VNNI, codec tables, graft alignment/identity/atomic output, checkpoint model/LoRA identity, attention workspace isolation, CPU detection, installer transaction/download validation and benchmark cleanup; existence does not prove passing status. Inspect CI and reproduce.

**License:** upstream NOTICE declares OpenSet/llama.cpp/PrismML MIT, Bonsai and Unsloth MTP source Apache-2.0, HumanEval MIT, MBPP CC BY 4.0; verify individual source/model/dataset terms and attribution before redistribution, preserve notices, review modified model licensing separately. See https://github.com/opensetlabs/openset-llm/blob/main/NOTICE and SECURITY.md. AIR relevance: competitive conventional neural-weight baseline only, not alternative intelligence representation; Zamolxis/WHAXON agent-loop reuse potential is a downstream research lead, not a mandate to modify those repositories.

**Execution order:** OS-01 and baseline capture first; OS-02/03 then OS-04 as critical path; OS-05/06/07 parallel when interfaces stable; OS-08 after single-stream correctness; OS-09/10/11 throughout; OS-12 gates release. All packages urgent P0 tracking, with dependencies respected. Keep source audit, implementation, CI, independent measurements and release acceptance distinct.


1. **Git state repair:** inspect repo, branches, submodule state, uncommitted changes and backups before cleanup. Preserve all work. Previously recorded last known commit was 0d6cacf, working tree intact, with backup at /home/andreipath/Desktop/KILN-backup-20261005-085331/. This is historical context; verify current state before acting.
2. **Licensing review:** separate task covering repository license, llama.cpp/fork obligations, dependencies, models and any future dual-licensing proposal. Do not assume conclusions.
3. **Phase 3.5:** pin/reproduce dense baseline, profile hot path, run isolated prompt-cache/speculation/thread/batch experiments, and measure --n-cpu-moe where applicable.
4. **Phase 5 Gate 5A:** build representative expert-block I/O feasibility benchmark before expanding streaming runtime.
5. **Phase 5 Gates 5B–5D:** run isolated cache/predictor/prefetch and I/O-overlap ablations, then end-to-end model and quality tests.
6. **Representation validation:** verify TQ1.0 effective size and benchmark ternary K/V/RSD separately; evaluate QTEA as a controlled comparison.
7. **Documentation:** update README claims only after verifying the representation or result. Label external paper results clearly.
8. **Training pipeline design:** write docs/training-pipeline-design.md separately. Keep training out of inference critical path unless measurements justify coupling.
9. **Model lifecycle:** harden the initial GGUF discovery/search/pull workflow. Add model-card/license display, gated-repository handling, hardware-aware size estimates, resumable transfers, and an install flow that asks before choosing or downloading a model. Keep model-format/runtime compatibility checks explicit.
10. **Roadmap-wide UI:** follow docs/ui-architecture.md. Build the Simple/Advanced modes over shared runtime/API state; cover model lifecycle, platform-agnostic capability discovery, per-layer planning, memory hierarchy, inference, quality, diagnostics and future workloads through versioned capability contracts. UI controls must reflect actual runtime support and be expanded phase by phase without rewriting the shell.
11. **Productization:** only after runtime, correctness, performance and quality gates are satisfied.

### Not yet proven by this roadmap

- That 70B-class MoE at ≥4 tok/s is achieved.
- That the Qwen3-30B-A3B phase target has been met.
- That predictor hit ratio predicts end-to-end speed.
- That published GPU/TPU results transfer to a CPU-only laptop.
- That nominal 1.6-bit storage equals 1.6 effective bits/parameter.
- That independently measured optimization gains compose.
- That an external system should be vendored wholesale.

### SLM integration decision — complementary local-inference tier (2026-11-06)

**Decision: Adopt small language models (SLMs) as an evaluated, first-class model-size tier, not as a replacement for KILN's 70B-class MoE mission.** Status: **research/benchmark proposal; no new performance or quality result**. Keep Phase 3.5 as the immediate execution priority and Phase 5 CPU-only expert streaming as the central mission; do not insert a blocking new phase.

**Rationale and scope.** Resident 0.6B–4B quantized models may run without per-token model-weight SSD streaming on Tier 0 (Dell Latitude 7490, i7-8650U, 16 GB RAM, no dGPU), enabling practical low-latency local use while the oversize-model architecture matures. An SLM can serve simple classification, bounded structured-output and tool-selection requests, or be tested as a speculative drafter. It cannot substitute for the ≥4 tok/s 70B-class/~4B-active MoE acceptance demonstration or its quality and memory gates. Nominal Q4 parameter-size arithmetic excludes scales, metadata, embeddings, KV cache, runtime and OS memory; measure actual peak RSS.

**Architectural boundary.** The SLM is a model/runtime client, not a new per-layer backend. Keep deterministic authorization, tool schema validation and existing `RuntimeDispatcher` / backend registry authoritative. Any future task-level policy may choose among a resident small model, a mid-sized local model and a streamed MoE, **above** the per-layer dispatcher. Maintain one API contract; fail safe if the selected model cannot meet policy/quality requirements. Do not put an SLM classifier in the inference hot path without demonstrated benefit. AI-generated tool arguments require independent policy validation, not autonomous permission.

**Candidates (verify exact repository revision, GGUF/tokenizer compatibility, license and model card before testing):**

| Candidate | Proposed use | Required comparison |
| --- | --- | --- |
| Qwen3 0.6B Q4 | Simple classification, structured extraction, optional drafter | Rule-based routing and draftless n-gram speculation |
| Qwen3 1.7B Q4 | Resident lightweight assistant and routing | 0.6B and Qwen2.5-1.5B baseline |
| IBM Granite 4.1 3B Q4 | Structured tool-use/agentic evaluation | Strict schema and task-success tests |
| Qwen3 4B Q4 | Mid-size quality/speed comparison | 1.7B and 3B results |
| IBM Granite 4.1 8B (optional) | Quality-oriented comparison only if memory budget permits | Smaller models on same task suite |

Model versions, availability and architectures require fresh verification; inclusion here is **not** a claim of working KILN compatibility or ranking. For agentic work, require benchmarked tool-call correctness, abstention, hallucination rate, argument safety and fallback behavior; do not infer from generic language benchmarks.

**Phase-contained execution and gates:**

1. **Phase 3.5 / baseline first:** pin KILN and kiln-llama commits, model/tokenizer hashes, quantization, compiler, hardware, power and thermal conditions, prompt lengths, sampling settings and baseline model. Reproduce the existing Qwen2.5-1.5B Q4_K throughput before introducing any SLM model changes.
2. **Resident-SLM comparison:** on Tier 0, benchmark cold/warm load, prefill and decode tok/s, time to first token, peak RSS, CPU and SSD bytes read, and sustained thermal behavior for the candidate small models. Test correctness and task quality on fixed prompts, with repetitions and failure cases. Report absolute metrics and a matched baseline.
3. **Speculative decoding A/B:** test no speculation vs supported pinned-revision draftless n-gram vs a compatible small draft model. Record draft overhead, accepted tokens per verification pass, target-verification latency, output distribution/correctness under pinned decoding, total memory, and **net end-to-end tok/s**. Reject the draft model if it slows Tier 0 or compromises resource/quality limits; acceptance rate alone is not a success criterion.
4. **Non-critical-path task routing (post-feasibility research):** compare deterministic routing alone with deterministic routing plus an optional SLM classifier across fixed simple/complex requests. Measure correct routing, harmful under-escalation, escalation cost, model-switch/loading latency, total time to satisfactory result, and privacy/policy safeguards. No automatic routing rollout before quality thresholds and fail-safe fallback are specified and passed.
5. **Phase 5 predictor research (only after Gate 5A):** an SLM used to predict expert demand must outperform a simple predictor in useful prefetch hit/miss cost, bytes/token, peak memory, and sustained model tok/s. Predictor inference must be early enough to overlap expert I/O. Predictor accuracy alone does not justify integration.

**Decision and exit rules.** Keep small-model support when it delivers a repeatable user-visible capability and does not regress existing runtime behavior. Merge speculative drafting or SLM-based routing/prefetch only with measured end-to-end improvements, defined quality/error budgets, CPU fallback, differential tests, and no unacceptable latency/memory/power cost. Preserve negative results. No standalone SLM training, multi-agent framework or general model-routing subsystem before the existing performance and streaming gates warrant it.

**Prior-art and research references (pin versions for implementation):** llama.cpp speculative decoding documentation https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md ; Qwen3 model family https://huggingface.co/Qwen ; IBM Granite family https://huggingface.co/ibm-granite . External model-card claims are not KILN measurements.

## 13. Session log

### 2026-11-06 — Phase 3.5 speculative decoding and Phase 5.0 predictor evaluation batches

- **PR #36 merged** (commit `ac4c0cd9a1e5505186d0f9ab56a438f538d7bae6`, hosted CI passing): draftless n-gram history proposal, bounded at 16 candidates, real target-model batch verification with greedy per-position logits and rejected-tail KV rollback. New opt-in `kiln bench-spec` requires exact generated-token equality against the greedy baseline. A real-GGUF rejection-parity test exists but is ignored in hosted CI. **No Dell acceleration has been measured.**
- **PR #37 merged** (commit `77dc251a76bcaa98b40119366a7aa20a68b425fb`, hosted CI passing): chronological frozen-training expert transition holdout, accuracy@k and coverage with train-only unigram baseline; exposed through `kiln-bench predictor-holdout`. Added `docs/training-pipeline-design.md` as the Phase 5.0 planning prerequisite.
- **PR #39 merged** (commit `4dc01c1f2faaaa8dd1cf623a3aae59221e2c840e`, hosted CI passing): grouped per-token/per-layer active-expert-set predictor evaluation, correct multi-expert accuracy@k, heldout recall and coverage with no future-label training; exposed through `kiln-bench router-holdout`. Conflicting predecessor PR #38 was closed with its branch preserved.
- The two predictor tools are **exploratory software evaluation**, not model-router trace capture or a trained neural prerouter. Real model logs, calibration, same-model baseline, target-hardware predictor cost and Phase 5.0 k=2 ≥80% acceptance remain **open**.
- Phase 3.5 also remains **open** pending actual Dell throughput ≥27 tok/s, verified speculation speed gain and greedy/output quality parity, a pinned Ollama comparison, and thermally stable measurements. Gate 5A and full MoE streaming remain open, with the 70B-class mission unchanged.


### 2026-11-06 — Phase 3.5 native CPU hot-path batch (merged, CI verified)

- **PR #33** merged `0581efe557e1d2728fe8ac6a0f77c5d9ff58f76d`: the pinned llama.cpp implementation distinguishes decode `n_threads` from batch/prefill `n_threads_batch`. KILN's shim now applies the explicitly selected `--threads` CPU count to both. Previously prefill retained an unrelated default, confounding the prescribed Tier 0 2/3/4 thread A/B.
- **PR #34** merged `25fcf16167a8562ca9bbd50d03c2a46235ec510c`: fix native token-to-piece buffers that previously discarded pieces longer than the initial 256-byte scratch space; bounded retry and propagated decoding errors plus required-size tests.
- **PR #35** merged `21fa7fc94b5355549b87bc1772c5d694c4a1994d`: during prompt prefill exceeding the native batch size, request next-token logits only for the final chunk. Earlier chunks retain KV-position updates but no longer request unused outputs. Includes final-chunk boundary tests and a real-model differential acceptance protocol.
- All three PR heads passed GitHub CI before merge. **These are implementation/correctness milestones, not measured performance gains.** Phase 3.5 remains **open** until Dell Latitude 7490 pinned-model tests prove the ≥27 tok/s threshold, model parity, stable memory/thermals and an equivalent Ollama comparison. Run the existing real-GGUF differential gate for long/short prompts and the dense thread/batch/microbatch matrix; do not infer performance from CI.
- No Phase 5 expert-streaming performance or original 70B-class mission acceptance is claimed. Keep the roadmap's existing phase order and storage-feasibility gates.



### 2026-11-06 — Phase 3.5 native greedy decode fast path (merged)

- **PR #32 merged** (commit `8c19f37607eac558cc6d71afde4d323e352a3dcf`) after the native llama.cpp build and all workspace tests passed in hosted CI. It adds an opt-in `ForwardGreedy` operation which selects the first maximum next-token ID inside the pinned llama.cpp shim instead of copying an entire `n_vocab × f32` logits array across the Rust ABI on every decode step.
- Supports `kiln bench --native-greedy` and `kiln run --native-greedy` as **explicit opt-ins**; default sampler and full-logit behavior remain unchanged. Adds token-sequence fingerprint, EOS status, forward/sampling/token-conversion timing breakdowns and CLI argument opt-in tests.
- Real-GGUF native vs Rust greedy parity test is **ignored in hosted CI** and requires the pinned target model on Dell Tier 0. No tok/s gain, parity acceptance or Phase 3.5 completion is claimed before the model-level A/B is executed.
- Unblocked CI native builds by verifying preinstalled Ubuntu CMake/compiler tools rather than performing redundant network-dependent apt installation.
- Next roadmap gate: run same-model, same-prompt, same-thread/batch native vs Rust A/B; retain native mode only if end-to-end throughput improves with identical output and no memory/quality regression. Continue pinned Ollama comparison and speculative-decoding feasibility. Phase 3.5 remains **IN PROGRESS**.



### 2026-11-06 — Continued roadmap implementation: KV correctness and expert-cache memory path

- **Phase 3.5 — PR #29 merged** (commit `12fbcefd35b2866dcc25d521f54b953e421db019`): fix append-only dialogue continuation so a sampled EOS that was not evaluated into native KV state is never injected into the next prompt. Added EOS/context-budget regression tests. Hosted CI passed.
- **Phase 3.5 — PR #30 merged** (commit `a7503c3d2247e92caaeb891d50a2cc4c53e57ed3`): upgrade the already-existing opt-in real-model KV reuse versus full-prefix replay test to five alternating-order trials, exact token-stream parity checks, and median second-turn prefill timing. Hosted CI compiles the ignored real-model test; it does **not** execute on the Dell. No throughput target is claimed.
- **Phase 5 — PR #31 merged** (commit `725a88cf434a987c5ee7f2ab1306d038b4e94b0b` after hosted CI success): expert blocks may be retained as shared `Arc<[u8]>` handles without full-block copy on warm hits, with backward-compatible owned reads and caller-owned buffer copies. Added concurrent-reader, eviction, indexed-length and fail-before-read tests. External shared handles outliving eviction remain **outside cache-membership byte accounting**, so the 15 GB total peak-memory gate is still open, as are llama.cpp expert-streaming integration and end-to-end speed.
- Phase 3.5 and Phase 5 both remain **open**. Do not confuse merged code, CI, or a synthetic I/O test with verified Dell inference speed, SSD bytes/token, expert routing or accuracy.



### 2026-11-06 — Verified Phase 3.5 / Phase 5A implementation status

The following changes are **merged to the default branch**, with CI successful on their corresponding reviewed heads. Their merge status is a code delivery milestone, **not** evidence of model-performance acceptance:

| PR | Phase | Verified implementation |
| --- | --- | --- |
| #10 | 3.5 | Benchmark distribution statistics and environment metadata |
| #14 | 5A prerequisite | Byte-accounted *logical* memory residency and capacity rejection tests; actual RAM allocations/RSS remain distinct |
| #15 | 5A/5B primitives | Bounded indexed expert blob reads, cache trace replay, prefetch simulations and Dell read-only evidence runner |
| #17 | 5A | Conservative I/O probe artifact summary and conditional traffic-budget sanity check |
| #18 | 3.5 | Linux process RSS and lifetime high-water observations around model runs |
| #20 | 3.5 | Dell CPU thread 2/3/4 × batch 256/512/1024/2048 test matrix |
| #16 | 5A | Linux process-attributed physical-storage read counter (page cache and read-ahead limitations apply) |
| #21 | 3.5 | Separates sampled output rate, actual decode-forward rate, and response rate including prefill |
| #22 | 3.5 | Splits prompt prefill at native llama.cpp logical batch capacity with boundary tests |

**Merged implementation:** PR #24 passed CI and merged as `3a83890002de770736c5643bf21f5e30498ce824`. It wires explicit `n_ubatch` through the C shim/runtime/CLI, preserves bounded prompt prefill and decode-rate statistics, and adds an isolated 128/256/512 microbatch sweep plus opt-in pinned-GGUF chunked-vs-larger-batch logits differential test. The latter is **ignored in hosted CI** and needs Dell execution. Older PR #23 was superseded/closed, preserving branch history. **Phase 3.5 remains open.**

**Still required for Phase 3.5:** pinned and repeated Dell model measurements, matching Ollama baseline, profile of remaining speed gap, model-specific prompt-cache correctness, supported speculation A/B and exit-gate evidence. Historical 10.57/26.86 tok/s remain historical, not current results. No ≥27 tok/s claim.

**Still required for Phase 5A:** real Dell SSD block-read experiments using representative expert sizes and model-routing traces, byte-accurate integrated buffers and observed RSS, physical-versus-cached read separation, evidence-based traffic budget, and end-to-end MoE throughput and quality gates. Synthetic cache wins alone do not complete Phase 5.

The roadmap remains the single phase/status authority. Defer unrelated framework/CI convenience improvements and broad model features until the existing acceptance gates are closed. This note is an implementation ledger, not a phase-completion certificate.



### 2026-10-29 — dense/MoE feasibility and synthetic cache experiment

- Recorded the idealized 70B dense / 2-bit estimate (~17.5 GB raw weights; ~70 GB/s at 4 tokens/s if all weights were fetched each token) and the 4B-active MoE / 2-bit estimate (~1 GB active-weight equivalent per token; ~4 GB/s at 4 tokens/s). These are back-of-envelope calculations, not hardware benchmarks or proof of feasibility/impossibility.
- Recorded a synthetic 100,000-access, 128-expert LRU trace: 18.76%, 36.84%, 68.50% and 88.70% hit rate at 4, 8, 16 and 32 expert cache capacities, respectively. Explicitly classified it as simulation only, not a Dell/Latitude or real-model measurement.
- Follow-up still pending: pin trace generator/distribution and seed; implement byte-bounded cache; compare LRU/LFU/adaptive policies; add deterministic trace replay, tests and CI; then evaluate real model traces and end-to-end behavior separately.

### 2026-10-29 — research integration

- Clarified that active parameter count alone cannot establish MoE speed; expert bytes/token, access pattern, cache residency and overlap must be measured.
- Added Phase 3.5 protocol for pinned dense baselines, profiling, speculative decoding, thread and batch tuning.
- Added Phase 5 gates for expert-block I/O, cache/predictor ablations, asynchronous I/O, model correctness and end-to-end acceptance.
- Kept TQ1.0, ternary K/V/RSD, QTEA, KV offload, speculative decoding, MoE streaming and diffusion as distinct tracks.
- Added I/O survey, SPICE, QTEA, FloE and llama.cpp speculative-decoding references, plus MoE-serving and scheduler research leads.
- Clarified that published research is not a KILN benchmark and cache/predictor metrics cannot substitute for end-to-end speed, memory, quality and baseline evidence.
- Immediate execution order remains Git state verification, separate licensing review, Phase 3.5 baseline/profile, then Phase 5 representative expert-block feasibility benchmark.
- This documentation update does not mark an engineering phase complete and does not claim a new performance result.

### 2026-10-29 — runtime safety merge and API honesty fix

- Merged PR #5 after CI succeeded, including the pinned llama.cpp static-library build and workspace tests. Merge commit: 418df7a21901ee5c512a6e09f9e334dd64282c79.
- Audited the API routes and confirmed that `/api/generate` and `/api/chat` returned hard-coded placeholder text as successful responses, while `/api/tags` returned an empty model list.
- Opened PR #6 to return explicit HTTP 501 JSON errors for generation/chat until real runtime-session wiring exists, and added regression tests for that behavior. CI validation is required before merge.
- Updated README to state the current API limitation accurately. This does not mark API inference or any performance phase complete.

### 2026-11-06 — SLM strategy integrated without changing mission

- Added small-language-model support as a complementary local-inference tier, not a replacement for the 70B-class MoE acceptance goal.
- Defined 0.6B–4B resident models and an optional 8B comparison as unverified test candidates, with deterministic policy boundaries.
- Added Phase 3.5 resident-model benchmark matrix, no-speculation/n-gram/draft-model A/B, and optional later task-routing and Phase 5 predictor experiments.
- Required pinned model/build provenance, Tier 0 measurements, end-to-end improvement and quality/authorization gates; no new phase was declared complete and no performance result was claimed.
- Preserved the immediate Phase 3.5 → Phase 5 feasibility order, backend registry hot path and model-level vs per-layer dispatch separation.

### 2026-11-06 — source-level and frontier/theoretical research audit

- At the pre-PR #14 audit snapshot, `InMemoryManager` counted entries rather than bytes. PR #14 later added byte-accounted logical admission and tier moves; it still does not measure physical RSS or page-cache residency. The audit also identified that stock-GGUF compatibility is unproven if expert bytes are relocated.
- Researched MoE-CORE (2026-10), APEX, BITCOS, Q-Strata (EMNLP 2026-10), ZipMoE (ICML 2026), SSD-LLaMA, OLED-MoE and dynamic speculative drafting; retained earlier Edge0/FlashMoE/SPICE leads without claiming them as new.
- Added Phase 5 byte-budget / weighted-paging and SSD traffic lower-bound gates; separate exact routing from approximation, and separate reported external speedups from KILN measurements.
- Prioritized small, falsifiable Tier 0 experiments, licensing checks, measurable precision/quality gates and compatibility proof, not a wholesale runtime replacement or phase reorder.
- No code feature was implemented or validated by this roadmap research update; Phase 3.5 and Phase 5 remain open.

### 2026-11-06 — Phase 3.5 append-only KV path and native context guard

- PR #25 merged after full CI: optional `kiln run --keep-context` appends only new token segments to the live KV context, retains an emitted-but-not-yet-forwarded token, and resets at the configured context boundary. Existing independent-prompt mode remains default; generic `User:/Assistant:` formatting is not model-specific chat-template support. Unit tests and an **ignored, real-GGUF** incremental-vs-full-prefix logit comparison are included. This is an implementation milestone, not a measured Tier 0 speedup.
- PR #27 merged after full CI: the Rust llama.cpp wrapper rejects a batch whose token positions exceed `n_ctx` before any native decode chunk, preventing partial updates when the requested batch is too long. It does not implement context shifting.
- PR #28 proposes a controlled full-reprefill vs cached-second-turn A/B benchmark through the existing runtime dispatcher. As of this note, the PR is **not merged**; it must pass CI and be validated on the Dell before its timing results are accepted.
- Phase 3.5 remains **IN PROGRESS**. The pinned 27 tok/s Dell comparison, model-specific multi-turn correctness, backend hotspot profiling, and supported speculative decoding matrix are still outstanding. Preserve the 70B-class mission and all Phase 5 gates.

## 14. Acceptance criteria for roadmap changes

- Existing rules, phase ordering, completed history and research leads remain unless an explicit evidence-based decision changes them.
- External techniques remain in the research log even when they target another tier.
- Every performance claim has a pinned environment, baseline, method, repetitions and measured result.
- Every approximation has quality tests and an explicit error budget.
- Every phase has an end-to-end exit gate, not only a component metric.
- Completed status is backed by repository, test or benchmark evidence.
- README, design documents and this roadmap agree.
- Session log is updated and changes are pushed successfully.


### 2026-10-29 — API streaming implementation started

- Began a separate feature branch to implement actual token-by-token streaming for `POST /api/generate` and `POST /api/chat` using newline-delimited JSON chunks.
- Added UTF-8 boundary handling so token byte fragments do not split Unicode characters in emitted chunks.
- Added fail-closed regression tests for streaming requests when no model is configured.
- This work is not merged or CI-verified yet. It does not complete the model registry, pull lifecycle, chat-template handling, or full Ollama compatibility, and it does not mark any roadmap phase complete.

## 15. Research and repository audit — 2026-11-06 (new evidence, no phase reordering)

**Scope and status.** Reviewed the complete tracked KILN Git tree (147 entries), major runtime/CLI/API/quantization/I/O/memory files, the canonical roadmap and relevant designs, plus current primary papers and research artifacts. This is a source-level research audit, **not** a successful Tier 0 hardware benchmark, exhaustive manual review of every source line, or a claim that published results reproduce in KILN. The master roadmap remains authoritative. Preserve all existing phases/rules and the historical 2026-10-29 research addendum.

### 15.1 Current implementation and remaining deployment gaps (reconciled 2026-11-06)

1. **Memory admission is byte-accounted logically, but physical residency is not proven.** PR #14 changed InMemoryManager to require registered allocation sizes, enforce logical byte capacities and move reservations atomically. It does not allocate or free the actual expert tensors, measure process RSS, or account automatically for the OS page cache. PR #31 added shared Arc-backed expert blocks; handles that outlive cache membership remain outside the cache-membership budget. Measure the full live allocation/RSS envelope—including caller-held blocks, KV, activations, I/O buffers, metadata and OS reserve—before claiming the <15 GB Tier 0 limit.

2. **The implemented artifact is a sidecar, not the proposed embedded UMF container.** PRs #41–44 add explicit GGUF tensor maps, aligned expert sidecar packing, per-expert CRC32 checks and verified component readers while leaving the source GGUF intact. Mapping requires an explicit model-aware tensor selection; fused expert tensors are not generally decomposed automatically. CRC32 detects accidental corruption, not authenticity. The embedded KUMF extension and automatic kiln convert workflow described in docs/umf-design.md remain proposals. Runtime materialization of sidecar components into llama.cpp inference is not implemented.

3. **Expert I/O/cache tools and async readers exist; real-machine feasibility is still unverified.** PRs #15–17 provide indexed bounded file reads, cache/prefetch replay and Tier 0 evidence/traffic-budget tooling; PR #16 adds Linux /proc/self/io counters with page-cache/read-ahead limitations. PRs #53 and #55 add a Linux io_uring reader and bounded background prefetch with buffered fallback. These testable components do not establish cold physical NVMe bandwidth, SSD bytes per real-model token, total process RSS, or overlap in inference. Run the pinned Dell workload and record those separately.

4. **The streamed-expert runtime seam exists but is not connected to the MoE compute graph.** PRs #47, #49, #52, #53, #55 and #56 implement guarded source-backed expert bytes, prediction rejection, async coordination and a registered MoEStreamBackend. The resident llama.cpp backend deliberately declines MoE byte operations. The actual model router must still supply authoritative expert IDs, and llama.cpp must consume verified tensor components at the router boundary. Do not call cpu_moe_streamed an end-to-end inference backend until that integration passes model correctness and Tier 0 acceptance.

5. **Per-layer heterogeneous dispatch must be demonstrated, not inferred from registered backends.** The standard inference session still runs through LlamaCppBackend; the separate kiln-core operation dispatcher and the streamed-expert byte-operation registry do not yet prove execution placement across CPU, GPU, NPU, APU/iGPU and memory tiers. Require operation-to-backend traces, supported-operation matrices, fallback behavior and differential correctness for every shipped backend.

6. **The current build and the shipping-loader design conflict.** The default linked-llama feature and current build.rs unconditionally compile the C++ shim and link static libraries from the built vendor/llama.cpp submodule, plus Linux-specific stdc++/gomp libraries. loader.rs has path and dynamic-library helpers, but the active FFI/backend calls the linked shim. The dynamic-llama shipping flow in docs/runtime-loading-design.md is not implemented. Resolve this before claiming clean, repeatable cross-platform deployment builds.

7. **The API and model lifecycle are limited.** The API loads one GGUF at startup from KILN_MODEL_PATH; generation is greedy and only a subset of request options is supported. Chat uses generic role-prefixed text rather than a model-specific template. The CLI now has initial local GGUF discovery, `run auto` when exactly one candidate is found, public Hugging Face GGUF search and verified single-file pull; it relies on system curl/SHA utilities, does not handle gated repositories or resumable downloads, does not rank/select among multiple models, and has no curated compatibility-ranked catalog. `plan` remains unimplemented. GGUF parsing is a structural check, not proof that the runtime can load every architecture. Document and test these boundaries before advertising broad model support.

8. **Acceptance evidence and licensing/release qualification remain open.** The 10.57 tok/s dense result and comparison data are historical; Phase 3.5 still needs a pinned current Dell baseline and exit-gate evidence. Phase 5 still needs real-model correctness, sustained throughput, physical memory/I/O and quality evidence. Define the “within 1% of FP16” calculation; complete dependency/submodule/model license review; define the supported platform/backend matrix; and establish clean-machine release, upgrade/rollback and security checks before a public stable release.

### 15.2 New or newly actionable research, ranked by leverage

| Priority | Research (publication) and technique | Relevance and classification | Smallest KILN decision experiment |
| --- | --- | --- | --- |
| **P0** | **MoE-CORE** (October 2026): asymmetric **per-layer** residency allocation, domain-hot initialization, routing-history replacement and cross-layer prefetch; distinct prefill vs decode staging. https://arxiv.org/abs/2610.01950 | New coordinated policy lead; original evaluation targets GPU/NPU host-device transfers, not Tier 0 SSD→CPU. Main execution mode exact; approximate substitution optional and out of exact quality gate. **Research hypothesis**. | Replay real expert traces with equal/unequal byte budgets, LRU/LFU/recency+frequency, domain hints and phase-specific policies; report SSD bytes/token, misses, cache memory, stall time, quality-neutral end-to-end gains. |
| **P0** | **APEX** (August 2026): dynamically size speculative expert prefetch using predicted confidence rather than fixed top-k. https://arxiv.org/abs/2608.11688 | Keep **exact-routing mode** in primary acceptance; paper's high overlap is not KILN's correctness or throughput. Original evaluation uses accelerator/off-chip-memory setting, not Dell SSD. **Research hypothesis**. | Compare no prefetch, fixed k, and confidence-adaptive k+delta against actual expert traces and measured I/O. Require wasted-read budget and miss-cost reduction. |
| **P0** | **BITCOS** (September 2026): zero-density-aware ternary presence bitmap + compact sign vector; theoretical ideal `2-z` bits/weight for zero fraction `z`, excluding format overhead. https://arxiv.org/abs/2609.16338 | Candidate alternative to KILN TQ1_0 five-trit packing. Reported CPU end-to-end gains are **external results**, not Tier 0 results. **Representation/kernels research**. | Measure zero density and distribution on pinned TQ1.0 models; implement format-sidecar prototype and AVX2 decode/GEMV microbench; compare physical bytes including scaling, conversion latency, quality parity and sustained tok/s. Preserve TQ1_0 compatibility. |
| **P1** | **Q-Strata** (EMNLP October 2026): hierarchical, mixed-precision MoE bit allocation optimizing model-level quality instead of independent tensor proxies. https://aclanthology.org/2026.emnlp-main.2414/ | Relevant to accuracy-within-1% gate and heterogeneous expert bit-width; requires offline calibration and conversion workflow, **not** runtime hot-path training. **Research**. | On one supported MoE compare uniform Q4/Q2 and quality-constrained mixed precision at matched effective bytes; measure WikiText-2 plus task quality, model size, hot-expert bandwidth and SSD bytes/token. |
| **P1** | **ZipMoE on-device serving** (ICML 2026): semantically lossless compression with cache-affinity scheduling and theoretical guarantee under its assumptions. https://proceedings.mlr.press/v306/yang26ds.html | Lossless compressed expert cold tier may reduce SSD reads without consuming the accuracy budget, but decode cost and access sizes may offset gain on i7-8650U. **Theory + experiment**. | Implement **offline** sample expert-block compressor/decompressor; measure compressed physical bytes, decompression cycles, loaded-burst throughput and break-even `bytes_saved / measured_bandwidth > decode_time + added_overhead`. Verify exact bytes. Check licenses before reusing code. |
| **P1** | **SSD-LLaMA** (September 2026): per-expert aligned packs, concurrent delivery, tier-coordinated cache and decoupled residency/execution. https://arxiv.org/abs/2609.18110 | Strong architectural analogue but reports 5090/GPU-class systems and 32 GB RAM, not Tier 0 CPU-only. **Transferable technique, not speed claim**. | Prototype aligned expert blobs, bounded coalescing, queue depth and buffered/direct A/B; measure random I/O and end-to-end stall reduction before changing the runtime. |
| **P2** | **OLED-MoE** (September 2026): cache **inter-iteration** expert reuse during block diffusion generation. https://arxiv.org/abs/2609.33385 | Relevant only to future Phase 6 diffusion or model architectures with iterative denoising; not a drop-in autoregressive MoE speedup. **Retain, defer**. | With a real diffusion MoE later, measure expert overlap across denoising iterations and retention versus prefetch. |
| **P2** | **LTD adaptive speculative drafting** (ICLR 2026): optimize actual draft+verify time rather than acceptance length proxy. https://proceedings.iclr.cc/paper_files/paper/2026/hash/34345e243156da67605d4b63d71c8d98-Abstract-Conference.html | Supports a practical adaptation **without** training a new RL scheduler now: vary draft length from measured acceptance and verification cost. **Phase 3.5 research**. | Compare current no-speculation/ngram/small-drafter across dynamic draft lengths with pinned target quality and total latency on Dell. |
| **P1** | **vLLM LES RFC #63666** (open RFC): shared tiered expert pool and lookahead expert scheduling for XPU, with frequency-aware replacement and prefetching layer L+1 while layer L computes. https://github.com/vllm-project/vllm/issues/63666 | Direct comparison for KILN Phase 5.2/5.3: compute uses the actual router while prediction schedules data movement, which fits exact-routing acceptance. **Unmerged proposal; not validated evidence.** | Extract state machine and tier model; replay KILN traces comparing layer-ahead schedule, cache policy and prefetch waste. Do not port XPU-specific assumptions. |
| **P1** | **MoETier** (MIT repository/spec and simulator): data-first tiering model across VRAM/RAM/NVMe; models CPU/GPU/I/O lanes concurrently and next-layer prefetch. https://github.com/sybil-solutions/moetier | Useful trace schema and cost-model ideas for KILN's existing cache/prefetch replay tools and heterogeneous-tier reasoning. **Small, early project; source-level lead only.** | Compare its schema and lane-cost model to current KILN traces; preserve same workload/pinned trace, include shared-memory topology, and check license/provenance before reuse. |

**Previously tracked leads retained:** Edge0's trained prerouter / Recover-LoRA (https://arxiv.org/abs/2609.18063), FlashMoE RF cache (https://arxiv.org/abs/2601.17063), SPICE surrogates (https://arxiv.org/abs/2608.21240), ternary K/V/RSD, and other research in Sections 6–9. Reuse techniques only after exact method and licensing checks; do not rebrand previous research as newly discovered. Edge0's routing replacement and LoRA alter the execution/quality contract; keep **exact routed-expert execution** as KILN's primary acceptance path, with approximation only as a separately evaluated optional mode.

### 15.3 Mathematical/architectural research gates

**SSD time lower bound, before overlap.** For actual SSD bytes fetched per token `B_ssd` and sustained effective bytes/s `BW_eff`, exposed storage time is bounded below by `B_ssd / BW_eff` absent parallel activity. For requested decode rate `r`, the average SSD traffic budget is `BW_eff/r`. At an illustrative measured sustained bandwidth of 2 GB/s and 4 tok/s, the average budget is only **0.5 GB of SSD data per token**; 2 GB/s is *advertised* in the Tier 0 spec, not a guaranteed measured effective random-read rate. If compulsory expert weights exceed this without cache reuse, compression, lower activation, or changed routing, scheduling cannot manufacture bandwidth. Model overlap can hide time but not violate the sustained traffic bound. Track measured `B_ssd`, `BW_eff`, exposed stall, compute time, CPU cycles and peak RAM separately.

**Online weighted paging with predictions.** Expert selection is a variable-byte-size, sequence-dependent cache/admission problem, not simply maximizing raw hit ratio. Compare a byte-bounded policy (LRU, LFU, ARC-like/adaptive, confidence-aware) to a clairvoyant offline trace optimum only as a **diagnostic bound**, not an implementable baseline. Use a combined objective `expected stall + wasted prefetch cost + decompression cost` under hard memory and quality constraints. Reward useful bytes and avoided latency rather than predictor classification alone. Research survey (July 2026): https://link.springer.com/article/10.1007/s10462-026-11651-1 .

**Compression break-even and entropy.** Lossless methods cannot guarantee meaningful compression for every quantized expert; already-quantized weights may be high entropy. Test compression ratio *and* direct SIMD decode overhead on representative real files. For BITCOS, `2-z < 1.6` only if `z>0.4` under the idealized five-trit 1.6-bit packing assumption; real overhead/alignment and per-block probability change the break-even point. Do not treat 1.585 bits as a universal empirical entropy lower bound for non-uniform ternary symbols.

**Accuracy-preserving vs approximate routing.** Separate exact original-router execution plus prefetch/cache (quality-preserving relative to the same quantized model) from route substitution, surrogate expert execution, training-derived prerouters and lossily compressed/quantized alternatives. Any approximate branch must demonstrate the pinned quality gate independently rather than borrow exact-path claims.

**Stop/go after Gate 5A.** The repository now contains Phase 5.2–5.4 cache, guarded-reader, async-I/O and expert-byte dispatch primitives. Do not expand those mechanisms further or wire prediction into the active model path until Tier 0 representative traces and measured physical memory residency show a credible path to the ≥3 tok/s Phase 5 pilot. The current primitives are not end-to-end streamed inference. If the measured path is not credible, preserve the evidence and evaluate any model/tier change through an explicit mission decision.

### 15.4 Recommended immediate order (reconciled to current main; preserves Section 12)

1. Reconcile current-source facts and roadmap statuses; do not treat historical PR/branch notes as open work.
2. Keep Phase 3.5 as the immediate execution priority: reproduce the pinned Dell dense baseline, profile the hot path, and close its measured speed/correctness gate.
3. Complete Gate 5A using the merged expert-read/cache/evidence tools: real Dell reads on representative model expert ranges, physical-versus-cached traffic bounds, actual total RSS including external shared handles, and an evidence-based bytes-per-token budget.
4. Validate the sidecar/tensor map against the pinned target MoE model, including exact component coverage, fused-tensor limitations, byte-for-byte parity and safe failure on malformed artifacts. Keep the original GGUF intact.
5. Only after credible Gate 5A evidence, connect the Phase 5.1–5.4 building blocks to the pinned llama.cpp MoE router and tensor path; run exact-routing, cache/prefetch/I/O ablations and Phase 5D correctness/quality/performance acceptance.
6. Before shipping, resolve the static-link versus dynamic-loader design, define the supported OS/backend matrix, complete licensing review, and add clean-machine packaging, upgrade/rollback and release qualification.

### 2026-11-06 — Phase 5A validated implementation and storage-counter follow-up

- PR #10 (benchmark statistics) and PR #14 (byte-based *logical* memory admission) were merged with CI passing. Their APIs do not prove physical memory RSS or multi-threaded streaming safety.
- PR #15 was merged as `cdc1df90902a1d4965ccddda13b4a237747b143c` after full CI success. It provides the portable bounded expert-file reader, index validation, cache policy replay, simulated prefetch replay and Dell evidence script. The older conflicting PR #12 is superseded and closed, with its branch preserved.
- This follow-up records Linux `/proc/self/io read_bytes` deltas per sequential/random read pattern, with explicit page-cache/read-ahead limitations. These process-attributed storage counters are **not** physical NVMe device telemetry; the tool is not an inference performance test.
- Pending gates: actual Dell results with pinned model/trace; usable page-cache and physical SSD-byte bounds; combined RSS budget including caller-owned expert copies; GGUF/UMF compatibility proof; and real-model sustained tokens/s and quality. No new performance or phase-completion claims.


### 2026-11-06 — Platform-agnostic research integration

- Re-read the authoritative roadmap and incorporated a broad backend/runtime landscape: ggml registry and dynamic backend loading; Intel OpenVINO; AMD Ryzen AI; Qualcomm Genie/QAIRT; ONNX Runtime GenAI; Apple MLX; IREE, MLC-LLM and ExecuTorch; and the MDMA/Agave implementation leads. The roadmap records what to inspect, the stack each uses, and format/artifact, maturity or portability limits.
- Clarified that the Latitude 7490 is KILN's minimum acceptance system. The required CPU-only Phase 5 path is one acceptance slice; the product remains platform-agnostic across CPU, GPU, NPU, APU/iGPU and available memory tiers. Updated the roadmap and README to remove any implication that Phase 5 defines product scope.
- Added Janas as a RAM-cache baseline and recorded that it does not establish the trained multi-layer prerouter or learned cache replacement KILN proposes. Added the vLLM LES RFC and MoETier as unvalidated Phase 5.2/5.3 comparison leads.
- Preserved phase order, all targets and pending gates. These are source-level research integrations only; no code, benchmark result, backend support, or phase completion is claimed.


### 2026-11-06 — Public README refactor

- Replaced the phase/status-led README with a concise public project overview: mission, intended architecture, platform scope, current maturity, links to technical documentation and a development CLI entry point.
- Removed planning-level phase ledgers, benchmark tables, failed-experiment detail, research audits and internal next steps from the front page; the authoritative roadmap remains the home for that material.
- Kept all performance figures clearly described as targets or left in the roadmap's evidence record. No implementation or performance status changed.


### 2026-11-06 — README style revision

- Reworked README after comparing project-native formats used by Janas and llama.cpp: direct project claim, concrete capability list, honest performance table, hardware context, source-build path, and focused documentation links.
- Removed generic product-brief language. Clearly separated implemented repository components from the unfinished MoE streaming and platform-performance goals.
- No phase status or benchmark result changed.


### 2026-11-06 — Current repository and pull-request reconciliation

- Audited all 58 pull requests visible in the repository: **47 merged, 11 closed unmerged, 0 open**.
- Ten closed PRs are explicitly superseded by merged work: #1→#5, #12→#15, #23→#24, #26→#27, #38→#39, #46→#47, #48→#49, #51→#52, #54→#55, and #57 by the later Phase 5.3 async-prefetch implementation. Their branches remain historical; merging them would duplicate or conflict with the landed work.
- PR #19 (fast Python-only CI workflow) is the only closed-unmerged item not marked as superseded. Its branch is technically mergeable, but its closure records the owner’s instruction to defer workflow convenience work until roadmap milestones are complete. Those milestones remain open, so it remains deferred.
- Updated current Phase 5 ledger and engineering-gap sections to distinguish merged sidecar/cache/async/dispatch primitives from the still-missing llama.cpp MoE graph integration and Dell end-to-end evidence.
- Corrected the memory-manager, I/O, dispatch, build-loader and UMF status descriptions against current main. Older dated session notes are retained as historical records.


### 2026-11-06 — Initial local model library workflow

- Replaced the `kiln list` and `kiln pull` stubs with local GGUF discovery and public Hugging Face GGUF search/download commands; added `kiln search` and `kiln run auto` for model discovery and unambiguous local selection.
- Local discovery scans KILN/Hugging Face/Ollama model locations and optional user paths, recognizes GGUF files, and validates them with KILN's GGUF parser. This is structural validation, not a guarantee of runtime architecture support.
- Downloads require an explicit repository and GGUF filename, verify the Hub-provided SHA-256, parse the completed GGUF, and install it only after verification. No automatic model selection or gated-repository auth is introduced.
- The initial transfer uses the system curl and SHA-256 utility; add a native cross-platform transfer layer, resumable downloads, richer license/model-card review and hardware-aware ranking before broad deployment claims.
- Source and documentation changes are on the feature branch; compilation and CI have not been run in this environment.


### 2026-11-06 — Roadmap-wide UI architecture foundation

- Added docs/ui-architecture.md before UI code so future contributors have the product intent, roadmap mapping, information architecture, API boundaries, capability-driven extension model, privacy/security requirements, packaging direction, implementation sequence and acceptance gates.
- Defined the user's two top-level modes—Simple and Advanced—as views over one runtime/session/configuration contract. The UI is scoped across all roadmap phases and hardware tiers, not only today's CPU/CLI/API implementation.
- Recorded the actual current boundary: existing API has streaming chat/generation and one startup-loaded GGUF; CLI model search/pull exists, but model management, dynamic activation, capability/plan/telemetry APIs and browser UI do not yet exist. Phase 5 streaming primitives are not end-to-end MoE inference.
- No UI code or roadmap phase completion is claimed by this documentation step.


### 2026-11-06 — Initial local UI implementation

- Added the bundled Simple/Advanced web shell to the existing API process, with a local streaming chat screen, stop control, per-model browser-local conversation history, active-model/session display and responsive dark theme.
- Added `/api/ui/capabilities` as a versioned snapshot of current API/profile facts. It marks startup-only model loading, missing UI model management, absent accelerator/per-layer controls and future diffusion accurately; no speculative settings are presented as active.
- Updated the UI continuation guide and README with current behavior and outstanding work. Model search/download/activation, settings APIs, runtime telemetry and accessibility/behavior review remain open.
- `node --check crates/kiln-api/static/ui.js` and `git diff --check` pass. Rust compilation and live browser/API behavior have not been verified in this environment; no phase acceptance gate is claimed complete.
- Expanded the Advanced overview to show the API's actual fixed inference defaults (greedy sampling, 128-token chat limit and role-prefixed prompts), and made its cards adapt to available width. Sampling remains reported as limited rather than presented as an editable setting.
- CI exposed a workspace compile error in the just-merged model-library code (`Option::or_else` passed a value instead of a closure). Corrected the fallback to `Option::or`; rerun CI before merge.


### 2026-11-07 — Phase 3.5 interactive n-gram speculative decode integration

- Wired the existing bounded n-gram proposer and target-model `VerifyGreedyDraft` operation into interactive `kiln run` behind the explicit `--spec-type ngram-mod` option. The ordinary greedy path remains the default; speculative mode uses exact target verification, bounds proposals to the remaining output budget, and updates append-only KV history only for tokens retained by the verifier.
- Added fail-closed validation for impossible verifier acceptance counts and negative next-token IDs, CLI parsing/conflict checks, per-turn proposal/acceptance counters, and an experimental CLI usage example.
- Added an ignored real-GGUF CLI integration test that runs baseline and speculative interactive inference across append-only turns and compares generated response text. The existing real-model verifier rollback test covers native KV restoration separately.
- CI now executes the CLI integration test against its verified SmolLM2 smoke GGUF; this is a functional integration check, not a Tier 0 performance result.
- This is an implementation milestone only. No speedup, output-quality gain, Phase 3.5 completion, or Dell acceptance is claimed. Validate native KV rollback/output parity with a pinned real GGUF, then retain the option only if the controlled Dell A/B demonstrates a repeatable end-to-end gain.


### 2026-11-07 — Phase 3.5 unified capture and profiling workflow

- Added `scripts/run_phase35_suite.sh` to build once and capture the 15-point dense thread/batch/microbatch matrix, isolated Rust/native greedy sampler A/B, three exact-parity n-gram draft widths, and KV reuse A/B under a shared model/revision provenance record.
- Added `scripts/profile_phase35_hotpath.sh` for an isolated Linux `perf` profile; profile samples are not mixed with throughput measurements. The capture summary explicitly reports missing or permission-blocked profiling, incomplete matrices, and any greedy/speculative/KV parity failure.
- Added optional `scripts/capture_phase35_ollama.py` raw-completion capture against a local Ollama model. It alternates paired KILN/Ollama trials using matching prompt length, greedy temperature, thread/batch/context settings and records Ollama version/digest plus the source GGUF SHA. Same-weight identity remains a required manual verification.
- Added an explicit KILN-versus-Ollama rate ratio and per-setting match flags to `summary.json`; model-weight identity and target thermal/power equivalence remain manual gates. The docs include same-GGUF Ollama import commands.
- Dense matrix defaults are now 128 generated tokens and five measured repetitions, overridable through environment variables. A run-notes template captures the Dell target identity, pinned Ollama settings, thermal state, profile interpretation and repeatable optimization evidence.
- CI now invokes the dense, speculative and KV benchmark commands against the verified small real-GGUF smoke model to catch CLI/report integration errors before the Dell run.
- Shell syntax checks, `git diff --check`, and ten synthetic evidence-summary/Ollama API tests pass. GitHub CI also passes with real-GGUF smoke runs for the dense, speculative and KV benchmark commands.
- **Implementation status:** Phase 3.5 code and its capture workflow are ready to deploy; PR #66 is merged as `37e2760ffd48da423432db785b158dbabdae6682`. Deployment readiness is independent of target-hardware acceptance.
- **Measurement status:** Phase 3.5 remains open under the existing exit gate until the pinned Qwen2.5-1.5B Q4_K Dell baseline and Ollama comparison, thermally stable repeated runs, hot-path profile and measured optimization gains are recorded. No performance or acceptance result is claimed.


### 2026-11-07 — Documentation consolidation

- Read and reconciled every document previously under docs/ against the current repository README and authoritative roadmap.
- Consolidated the scattered Phase 3.5 experiment notes into docs/phase35-measurement.md and the Phase 5 cache, predictor, I/O, and dispatch notes into docs/phase5-streaming.md; retained distinct predictor training, sidecar/UMF, runtime-loading, UI, architecture, and quantization references.
- Replaced the October quantization draft with an evidence-scoped policy consistent with KILN-E35. It separates GGUF structural validation, tensor/backend support, and model-level evidence; it does not expand support claims.
- Removed superseded standalone draft/experiment files after incorporating their current procedures, status, and caveats. Git history retains the original text.
- Added docs/README.md as the maintained index and updated this map and the repository README. No implementation, phase status, performance result, or acceptance gate changed.


### 2026-11-11 — Phase 5 streamed-model safety and UI integration (repository verification)

- Merged PRs #85–#91 into `main`: bounded native worker startup and process-group cleanup; verified split-model auto-routing tests; corrected native split-MoE plan output; active-session reuse; incomplete remote shard protection; local native-stream eligibility; and bounded context/recoverable request rejection.
- Native selected-expert compute for supported single- and multi-shard fused MoE layouts was already merged in #81. It is distinct from Rust `cpu_moe_streamed` byte-dispatch and sidecar experiments. Updated the Phase 5 guide to remove obsolete assertions that graph-selected expert execution is unwired.
- GitHub reported successful merges, but Phase 5 PR CI runs had not passed when the merges were issued. CI completion, actual inference smoke tests, Tier 0 hardware throughput/RSS, storage bytes per token, cache effectiveness and WikiText-2 quality **remain unverified**. No Phase 5 exit gate or 70B mission target is declared complete by these changes.
- Next execution gate: inspect merged-head CI and resolve failures, then obtain pinned Qwen3-30B-A3B Tier 0 end-to-end evidence before claiming any usable larger-than-RAM deployment performance.


### 2026-11-11 — Phase 5 split-model memory routing safeguard

- Corrected local API split-GGUF total-size calculation: every conventionally numbered source shard must have readable regular-file metadata; missing/unreadable parts now fail closed instead of being silently omitted from memory routing. Combined-size arithmetic rejects overflow.
- Added focused unit regressions for successful aggregation, missing shard errors and u64 overflow. This is a correctness guard only: CI and target-hardware performance/quality gates remain separate and no Phase 5 acceptance claim is made.


### 2026-11-11 — Native streaming context-rejection API status (reconciled batch)

- Preserve distinction between fully framed native worker preflight rejection and a poisoned/truncated IPC protocol. Return HTTP 400 for client prompt rejections and HTTP 502 for genuine worker failures, with a Unix framed-worker regression. This is API correctness work, not a Phase 5 performance or quality gate.


### 2026-11-11 — Phase 5 CI evidence archive ordering

- Moved `phase5-real-moe-evidence` artifact upload from the middle of the CI job to after the final API shutdown. The previous placement could not capture split-GGUF parity, portable-release and UI evidence generated by later steps.
- The archive remains `if: always()` so an earlier test failure does not suppress available evidence; upload failures stay visible rather than using `continue-on-error`. This is a workflow correctness fix, **not** a claim that the earlier artifact service failure was diagnosed or resolved. Actual completed CI and Tier 0 acceptance remain required.


### 2026-11-11 — Native JSONL frame size preflight

- The native worker reads JSONL requests with a strict 256 KiB maximum. The API previously checked raw UTF-8 prompt bytes (128 KiB), which does not cap the larger escaped JSON serialization. Check serialized request length including newline before writing to the worker and reject oversize frames without poisoning the loaded model. Add regression coverage for control-character escaping and valid maximum raw prompts.
- This is protocol correctness and model-session availability work; it does not demonstrate Phase 5 Tier 0 speed, RSS, cold-I/O savings or accuracy.


### 2026-11-11 — Phase 5 native streaming protocol integrity batch

- Replace lossy terminal token decoding in the native streaming JSONL worker with bounded incremental UTF-8 assembly. Split multi-byte sequences remain intact; invalid or incomplete output now fails closed rather than emitting replacement characters that alter generated text.
- Require explicit JSONL `max_tokens` values to be positive integers in 1..=4096 rather than silently falling back to 128 on malformed types. Tighten parent IPC response ordering: even an empty `chunk` before `reject` is a protocol error, not a recoverable client rejection.
- Add unit and Unix simulated-worker regressions covering split UTF-8, bad/truncated output, rejected token limits, malformed events, zero-length chunk ordering and local encoded-request preflight. This is correctness hardening only; target-hardware performance, RSS, external I/O and quality acceptance remain unverified pending CI and Tier 0 evidence.


### 2026-11-11 — Native streamed worker real-model recovery regression

- Extended the live Linux CI small-MoE activation flow to exercise an encoded JSONL frame size rejection and a tokenized over-context preflight rejection, both HTTP 400 while native worker remains loaded, followed by successful generation and unchanged streaming mode. The over-context request is deliberately below the 128 KiB raw prompt cap so the test reaches tokenization/context checking rather than only checking the input byte limit.
- Archive rejection JSON and post-recovery output/capabilities with the existing real-model evidence. Successful small-model recovery is not evidence of memory-bounded Qwen3-30B-A3B inference or Tier 0 throughput, cache, SSD traffic, accuracy and reliability gates.


### 2026-11-11 — Repair cached real-GGUF fixture preparation

- Diagnosed the first non-artifact failure in CI run 43098936751, job 130784747808: `Prepare real activation and recovery candidates` failed when `ln` tried to recreate an existing `alternate-smoke.gguf` hard link in the restored model cache. Earlier workspace and native parity checks passed; subsequent UI smoke tests did not execute on that job.
- Made the alternate GGUF and Ollama blob fixture setup idempotent: check inode identity (`test -ef`), recreate only missing/stale fixture links, then assert zero-copy identity. Existing model source files are not modified. CI and real-model recovery must pass on a subsequent run before any gate is claimed.
- The same job successfully uploaded `phase5-real-moe-evidence` and the portable release archive; the older artifact-upload failure was separate and transient based on observed HTTP/JSON errors. This does not establish Tier 0 performance or quality.


### 2026-11-11 — Correct native UTF-8 prefix/suffix streaming boundary

- Follow-up correctness review of the incremental UTF-8 decoder found that a token piece containing complete ASCII/UTF-8 text followed by an incomplete multi-byte suffix could exceed the pending-buffer limit and fail despite valid output. The decoder now emits its complete prefix immediately and retains only the trailing incomplete codepoint (max three bytes); malformed bytes and truncated final output still fail closed. Added multi-byte token boundary and invalid-tail regressions. No model weights or Tier 0 acceptance claims changed.


### 2026-11-11 — Parallel fast CI feedback, native gates retained

- Split fast Python unit tests for MoE cache, quality assessment, Tier 0 feasibility, router/trace conversion, and Phase 3.5 evidence capture, plus shell syntax checks, from the heavyweight native test job into an independent `fast-checks` job. Add JavaScript syntax checks for web UI and browser smoke scripts.
- Both jobs run in parallel; the heavyweight job still builds pinned llama.cpp, runs the Rust workspace, actual MoE and dense GGUF tests, portable release, and browser smoke gates. The fast checks are no longer duplicated in that heavyweight job; all checks remain required for green CI. This is feedback efficiency only, not a claim that Phase 5 Tier 0 deployment targets have passed.


### 2026-11-11 — Phase 5 preserve live inference on incomplete source activation

- Reused the split-GGUF source metadata/overflow validation in a dedicated preflight before `ApiState::activate` detaches and unloads an active model. An unavailable source shard is rejected while the active session is left intact; the loader uses the same checked validation to avoid drift.
- Added no-model unit regression with a synthetic active streaming session, incomplete two-shard replacement, and restored shard sizing. Unsupported architecture, OOM after a valid preflight, and Tier 0 inference acceptance remain separate unverified gates.

### 2026-11-12 — Phase 5 native graph integration status reconciled

- PR #81 merged the experimental pinned llama.cpp CPU path that executes graph-selected fused MoE experts from verified single-file and supported complete multi-shard GGUF source mappings. This is separate from the Rust `cpu_moe_streamed` byte-operation backend and the GGUF sidecar/cache experiments.
- CI parity on small real-GGUF fixtures confirms the exercised layouts only. It does not establish Qwen3-30B-A3B Tier 0 throughput, total peak RSS, physical SSD bytes per token, WikiText-2 quality, or the Phase 5 exit gate.
- Phase 5 remains open; continue to require measured Gate 5A feasibility and end-to-end Gate 5D acceptance before making deployment claims.

### 2026-11-12 — Direct-source Phase 5A trace-replay tooling

- Added a bounded diagnostic utility that consumes the verified native single-file GGUF expert index, its export report, and raw CPU MAT_ID operator trace, then replays tensor/expert reads from the original GGUF in recorded order without a sidecar.
- The capture validates source/index/trace identity and byte ranges, caps each request at 64 MiB and the replay at a configured total budget, and records provenance, request latency, and page-cache-influenced throughput.
- Added a CI integration against the existing tiny real MoE GGUF fixture. This exercises index export, native trace capture, and direct-source replay; it validates software behavior only.
- Integrated the capture into `scripts/capture_moe_router_phase5a.sh`: it runs exact trace replay for supported single-file GGUFs and a bounded original-shard I/O sample for split GGUFs, preserving the existing sidecar diagnostic as a separate report.
- This does not establish cold physical SSD bandwidth, Dell Latitude 7490 throughput/RSS, Qwen3-30B-A3B acceptance, model quality, or Phase 5 completion. Gate 5A and end-to-end Gate 5D remain open.


### 2026-11-12 — Phase 5 byte-budgeted real-trace cache policy replay

- Added `scripts/replay_moe_cache_trace.py`: it validates the verified native source index, export report and raw CPU MAT_ID route trace, groups source tensor slabs by `(layer, expert_id)`, and simulates no-cache, LRU, LFU and adaptive admission against configurable byte budgets.
- Reports preserve raw operator-event order and distinguish per-tensor logical demand bytes from modeled full-expert fill bytes on cache misses. Variable expert sizes come from verified GGUF source ranges; the tool does not infer fixed expert sizes.
- Added regression coverage for variable-size eviction/accounting, LFU retention, adaptive cold-scan rejection, disabled-cache behavior, provenance binding and route-event grouping.
- Extended hosted CI to run the unit suite and replay the actual tiny real-MoE fixture through multiple budgets and policies, asserting byte-cap invariants.
- Updated the README and Phase 5 guide with the new capability and limitations. The trace lacks token-boundary markers, and native graph execution is not integrated with KILN's Rust cache, so this remains a deterministic policy simulation—not hardware performance or Gate 5B/Phase 5 acceptance.

### 2026-11-12 — Native streamed MoE cache LFU policy

- Added opt-in `KILN_MOE_STREAM_CACHE_POLICY=lfu` to the pinned llama.cpp fork's native graph-selected expert cache; LRU remains the default. LFU uses saturating slab-hit counters, protects pinned entries, and evicts least-frequent unpinned slabs with oldest-touch tie-break.
- Pinned the fork integration in KILN and extended the real tiny-MoE CI smoke to run identical LRU/LFU prompts and require exact generated-text parity.
- This establishes policy selection and output parity only. The policy has no claimed performance gain. The native cache is per tensor slab; the separate Python replay simulator groups slabs into whole-expert modeled fills and is not a live-cache measurement.
- Dell Latitude 7490 throughput, cache benefit, physical storage bytes/token, total peak RSS, model quality and Phase 5 acceptance remain open; they require the acceptance machine and representative model.


### 2026-11-12 — Phase 6 CLAD software implementation complete (Tier 0 acceptance pending)

- Added the native `kiln diffuse` path for LLaDA masked diffusion with model chat-template formatting, full non-causal sequence evaluation, confidence proposals, and CLAD attention-cluster conflict filtering. The llama.cpp fork exports final-four-layer/head-averaged LLaDA attention only when the KILN path enables it.
- Added JSONL prompt-suite execution that loads the model once, returns per-case JSON, and reports the process peak RSS where Linux exposes it. Added a 12-item fixed factual suite and a capture utility that records artifact hashes, configuration, machine identity, repeated decode rates and paired confidence-decoder exact-answer comparison on the same GGUF.
- The software implementation is complete: native LLaDA masked diffusion, non-causal attention, metadata-based logit alignment, opt-in CLAD attention export, paired confidence decoding, one-load suite execution, and reproducible speed/RSS/quality capture are integrated. Fork PR #9 was merged at `0a851f9234c8f79266b2246b05e7c2c3f7f53046`; its Linux/Windows/ARM64, WebGPU, wasm/style and server checks passed. KILN CI run #835 passed on the complete implementation; the tested submodule tree and merged fork pin were verified identical. Dell Latitude 7490 LLaDA-8B throughput (≥6 tok/s), RSS, quality gates, and Phase 5 acceptance remain open.

### 2026-11-14 — Phase 5 token-aware router trace capture

- Borrowed the useful lesson from `kimi-k3-in-c`: same-token expert reuse must be separated from reuse across generated tokens. The pinned llama.cpp fork now writes opt-in `@decode` markers with monotonically increasing decode-call IDs and batch sizes to `KILN_MOE_ROUTER_TRACE`; trace-enabled decode calls are serialized so concurrent contexts cannot interleave marker/event groups. Ordinary inference is unaffected when tracing is disabled.
- Updated router-trace parsers to accept both marked and legacy four-column traces. Direct-source I/O replay preserves operator events; the byte-cache simulator collapses repeated tensor projections per decode call, batch row, layer and expert and labels legacy replay as operator-event granularity.
- Added expert-byte-weighted cache hit rate beside request hit rate so differently sized experts do not get equal weight in the cache summary.
- This improves trace interpretation only. The simulator remains separate from the live graph cache and does not establish cache effectiveness, physical SSD traffic, Tier 0 throughput/RSS, model quality or Phase 5 acceptance.

### 2026-11-14 — Measurement cache-bias and checkpoint-integrity hardening

- Moved buffered source replay and the full-checkpoint SHA-256 scan until after all timed inference. The measurement output records hash status and duration, and fails if hashing fails or the model file identity changes.
- Added an explicit `os_page_cache_conditioning: uncontrolled` result. The resident baseline runs before the streaming policies, so later policies may use warmed shared kernel pages; this suite does not claim a cold-cache result. The real MoE CI run asserts the ordering, hash consistency, and limitation field.
- Added 250 ms best-effort per-command samples for child-process RSS, host available/cache memory and cgroup usage/limits. Reports preserve their different scopes and label shared host readings as non-attributable; short peaks may be missed. Run #863 asserted the memory sample data in the real-MoE measurement output.
- Full hosted CI run #863 passed at commit `842d550de11cff95c513953c39f645f7048258e5`, including the one-command suite on the real tiny-MoE fixture with two measured runs, generated-token parity, stage memory samples, portable Linux single-binary install/recovery checks, and real-model API/UI smoke. The captured fixture remains integration evidence only.
- Tier 0 remains unaccepted. Qwen3-30B-A3B throughput (≥3 tok/s), total peak RAM (<15 GB), pinned-corpus quality parity, sustained behavior and physical storage bounds still require measurements on the Dell Latitude 7490; this CI run does not satisfy those gates.

### 2026-11-14 — Measurement telemetry retention

- Added raw per-stage samples to `stage-memory.jsonl`, including child-process RSS, host available/cache memory, cgroup usage/limit, CPU scaling frequencies and thermal-zone temperatures when exposed by Linux.
- `summary.json` reports sampled ranges while keeping host/cgroup and process scopes distinct. The raw log remains available for diagnosing changes across a long inference run; sampling can miss brief peaks and does not attribute shared host usage to KILN.
- Local verification passes all 72 Python script tests. The suite remains a source-checkout measurement tool; target-hardware Phase 5 acceptance is still open.

### 2026-11-14 — Measurement suite hosted integration and release verification

- Hosted CI run #867 passed at commit `5a8c5d729a43d7194047e5b8d98ed33b7df18d97`. It included Rust workspace/native checks, browser/accessibility/responsive checks, the one-command suite on the tiny real-MoE fixture, portable Linux single-binary build plus install/recovery, and real-model API/UI smoke.
- The `phase5-real-moe-evidence` artifact contains the fixture measurement outputs; `kiln-linux-portable-ci-smoke` contains the CI-built release candidate. Both are CI artifacts, not a production release or Tier 0 acceptance certificate.
- The fixture run asserted exact token parity across live cache policies, retained raw stage memory samples and logs, deferred model hashing, and explicit shared-page-cache/device-counter limitations. It verifies measurement workflow behavior, not representative-model performance.
- Tier 0 remains open: measure Qwen3-30B-A3B on the Dell Latitude 7490 with pinned-corpus quality comparison, sustained throughput and total RAM, and physical storage bounds before making deployment claims.

### 2026-11-20 — System-aware dashboard startup

- The local dashboard now consumes an API-side startup recommendation derived from live resident-memory headroom and the verified MoE layout flags already collected during local model discovery.
- With no active session, it attempts up to three candidates: largest estimated resident-fit GGUFs first, then verified Linux CPU-streamable MoE candidates. Model activation remains the authoritative recheck and uses the runtime's automatic execution mode; failures are retained in the setup status and the dashboard does not silently alter or download model files.
- The dashboard reports active/recommended model status, runs the profile/model check on open, and retries after an explicit library refresh or a completed download. Unsupported architectures and resource/performance outcomes remain unverified until actual load/target measurements.
- This removes CLI configuration from the common installed-model startup flow. Remote model download, selecting among models when changing an active session, accelerator discovery/placement, and Tier 0 speed/quality acceptance remain separate work.

### 2026-11-20 — One-command dashboard launch

- Added `kiln dashboard`: it starts the loopback API, waits for `/api/version` to become healthy, then opens the local UI in the system browser; it reuses an already-running KILN API and supports `--no-open` for services and CI.
- The Linux release installer now creates a per-user desktop-menu launcher that invokes the installed binary's dashboard command. It refuses to overwrite an existing launcher and rolls back the newly linked binary if launcher creation fails.
- Portable Linux CI run #881 passed at PR head `dd1604f0e2ae230d44f5c300ea0d552b13b7f4cf`, checking the launcher target and starting the installed dashboard command through its health/API smoke path. Rust workspace tests, browser/accessibility/responsive checks, the tiny real-MoE measurement fixture and portable release/install checks also passed. This validates CI integration and packaging, not target-machine acceptance.
- This improves first launch but does not establish full deployment readiness. Tier 0 Qwen3-30B-A3B throughput, total RAM, quality parity, sustained behavior, and physical storage bounds still require measurements on the Dell Latitude 7490.

### 2026-11-20 — Cross-phase Tier 0 qualification command

- Added `kiln qualify --config <json> --out <new-directory>` to run the existing Phase 3.5 dense suite, Phase 5 model/streaming suite, and paired Phase 6 confidence/CLAD capture in one retained evidence bundle. Configuration points to pinned local models; optional reference-model/corpus inputs enable the Phase 5 quality comparison.
- Every command retains stdout/stderr, duration and exit status. Missing model inputs block only that phase and are recorded; the aggregate remains explicitly inconclusive and never certifies deployment readiness automatically.
- This reduces the target run to one command after model/config preparation. The real Dell run, quality review, sustained thermals and physical storage gates are still required; hosted CI for this feature is pending.

### 2026-11-20 — Persistent Linux releases for Kali and Debian

- The Linux release workflow now publishes a persistent GitHub prerelease for each successful `main` build, tagged to its exact commit; version tags continue to publish stable releases. A preview is not a Tier 0 deployment certificate.
- Release packaging now emits an `amd64` or `arm64` `.deb` alongside the standalone binary and tar archive. The package installs `/usr/bin/kiln` and a desktop-menu launcher; CI extracts it and smoke-checks the package metadata, launcher and executable.
- Kali users can install the downloaded package with `sudo apt install ./kiln-linux-ARCH-COMMIT.deb` and launch the prebuilt runtime directly, without compiling KILN. Workflow CI and the first persistent preview publication are pending.

### 2026-11-20 — KILN desktop workspace

- Reworked the bundled dashboard around a Chat, Models, Activity and System details workspace with an adaptive machine-readiness panel, live API-backed memory/model-fit states, local activity metadata, and separate per-model conversations in the Recent sidebar.
- On Kali/Debian, `kiln dashboard` now opens the local interface in a GTK window with WebKitGTK and restricts top-level navigation to the KILN loopback origin. Closing the app window stops only the API instance that command started. The `.deb` installs the Python GObject/WebKitGTK runtime and the KILN icon; the tar installer remains a developer path and does not bring those desktop dependencies.
- The mockup direction was approved before the implementation. Hosted CI and an actual Kali desktop install still need to validate the redesigned UI and app-window behavior. No Tier 0 performance or quality claim is implied.

### 2026-11-23 — UI deployment hardening batch

- Aligned the fourth workspace destination with the roadmap name, **System details**, and added Home/End keyboard navigation to the tablist. The browser E2E script now covers the visible and accessible label and those navigation keys.
- Made the GTK window size adapt to the current monitor work area and added a load-complete marker for the bundled WebKit UI.
- Tightened `kiln dashboard` readiness detection to parse a successful JSON version response rather than searching raw HTTP text; added unit cases for a valid response and failure cases.
- Added a CI path that installs GTK/WebKit and virtual-display dependencies, opens the actual KILN WebKit window, checks the bundled UI loaded, closes the window, and verifies the API process it owns stops. This workflow change has not yet run on this changeset; real Kali desktop verification remains required.
- Kept tarball CLI installation usable without desktop libraries. The installer creates a menu launcher only when the system GTK/WebKit runtime is present and prints the exact Debian/Kali packages otherwise; the `.deb` remains the supported desktop installation path.
- Updated README and UI deployment documentation. No phase status or hardware acceptance result changed; Phase 3.5, Phase 5, and Phase 6 Tier 0 acceptance remain open.

### 2026-11-23 — Automatic setup status visibility follow-up

- The first hosted browser run found that the startup result was written only to the Models panel, which is hidden on the default Chat destination. Mirrored the same status into the visible system-check panel and extended the browser check to assert that the automatic streaming fallback result is visible from Chat.
- The next real-model browser run exposed two test-maintenance issues caused by that improvement and the renamed tab: one assertion matched the duplicate status in both destinations, and the real-model script still requested the former Settings label. Scoped the failure assertion to Models and aligned the test with System details.
- This is a UI visibility correction; it does not change model-selection behavior, capability claims, or any phase acceptance status.

### 2026-11-23 — UI package lifecycle and backup safety

- PR #120 merged as `0565dada3d9ee4a93e2ada0b1b5bfa025f52dfbe`. Hosted CI installs the actual release-built Debian package through apt, launches its registered desktop entry under Xvfb, checks that the WebKit UI and API become ready, and verifies that closing the window stops the owned API process. The complete CI run passed. This validates the package path on Ubuntu CI; a real Kali desktop install and use remains open.
- Conversation backup import now gives legacy chats stable IDs and stable import timestamps so repeating an import does not create duplicates. It refuses a merge that would exceed the 50-conversation per-model limit rather than silently dropping history. The Activity page warns that backup model identifiers may contain local paths.
- PR #121 merged as `447a3de3ce263a411ad768caf60e8069b7212d09`, adding browser regressions for repeated legacy import and for refusing a multi-model overflow before any storage write. The fast lane and the updated browser/accessibility suite passed. Its full real-model rerun was still running at merge; run #917 later completed successfully on that PR head. PR #120's full CI had also passed on the same runtime base.
- Neither PR changes Phase 3.5, Phase 5, or Phase 6 acceptance. Tier 0 performance/quality and the real Kali desktop check remain open.

### 2026-11-23 — Measurement evidence and runtime-state hardening

- Phase 3.5's one-command dense capture now requires a newly created output directory and refuses reuse before writing provenance, notes, or measurements. A sentinel regression proves stale capture files remain untouched; the test is in the fast CI lane. Phase 3.5 remains open pending the pinned Dell baseline, profile, and measured optimization gates.
- The native LLaDA diffusion shim resets its autoregressive position bookkeeping immediately after a successful full-sequence diffusion decode, before any logits/softmax validation can return an error. A regression checks this ordering. Direct native failure injection is not available in this workspace; hosted compile and CI validation remain required. Phase 6 Tier 0 acceptance is unchanged.
- Split-GGUF source identities are captured around parsing, carried with inventory but omitted from serialized API data, and verified before and after the external inference child. A replacement-during-inspection fixture and snapshot mismatch regression fail closed. This is filesystem metadata protection, not a cryptographic hash of runtime reads. Phase 5 target-hardware and end-to-end gates remain open.

### 2026-11-28 — Urgent OpenSet-LLM integration research

- User authorized urgent integration roadmap following source-based OpenSet audit. Added OS-01–OS-12 under Section 12, preserving all existing phase gates and history. No implementation, test execution, or measured KILN gain claimed.


## P0 URGENT — 100x Engineer verification and completion discipline

**Priority: P0 / URGENT. Status: planned; not implemented or verified.** Begin evaluation and integration immediately alongside existing critical work; do not bypass current release gates or change established scope.

Reference: https://github.com/deadinternetstudios/100x-engineer-skill — audit source, license and dependencies before adapting; benchmark claims independently. Prefer native, minimal implementations over mandatory external agent/runtime dependencies.

- [ ] Audit upstream architecture, threat model, license and reproducibility; record adoption/rejection decisions.
- [ ] Translate requirements into executable contracts, invariants and acceptance criteria; use bounded model checking where appropriate and report its limits.
- [ ] Implement mutation and adversarial tests, cross-component integration verification and independent review with explicit findings and remediation.
- [ ] Maintain an authenticated evidence ledger bound to source/dependency/configuration hashes and CI run artifacts; invalidate stale results and distinguish unchecked, failed, stale and verified evidence.
- [ ] Enforce non-bypassable CI completion gates for required evidence; sandbox verification commands, protect against fabricated results, and record exceptions explicitly without silently marking work complete.
- [ ] Use isolated parallel workstreams, incremental verification/caching, resource-aware local reviewers where suitable, and reproducible release reports. Evaluate SMT/TLA+ only where justified.
- [ ] Project-specific scope: Verify quantization parity, expert routing/cache correctness, memory limits, streaming recovery and Tier 0 throughput/accuracy using reproducible source-bound benchmarks. Do not add Node.js to inference runtime.
- [ ] Acceptance: demonstrate that intentional defects and stale/missing evidence block completion, independent findings are resolved, and all existing project acceptance gates pass. Record exact commit, environment, test results and limitations; no unsupported readiness claims.


## P2 — PentAGI architectural reference and evaluation

**Priority: P2. Status: planned research; not implemented or validated.**

Reference: https://github.com/vxcontrol/pentagi

- [ ] Review upstream source, architecture, licensing (including NOTICE and separately licensed components), dependency footprint and security claims; document reproducible findings and adoption/rejection decisions.
- [ ] Project-specific scope: Evaluate representative benign multi-agent local inference workloads for concurrency, memory pressure, context reuse and latency; keep agent orchestration outside inference runtime.
- [ ] Evaluate least-privilege access, explicit approval, isolation, data retention and redaction, and auditable failure handling wherever applicable. Use synthetic or authorized test data only.
- [ ] Compare lightweight native alternatives against upstream design; measure resource cost and reliability before adoption. Do not blindly fork the stack.
- [ ] Apply the existing 100x Engineer evidence discipline: source-bound test evidence, independent review, negative tests, stale-evidence invalidation and existing release gates. No unsupported readiness claims.


## External architecture research — consolidated references (2026-11-28)

- [ ] **P2 — https://github.com/google/skills:** Evaluate relevant Rust safety and inference engineering procedures as development aids only; no mandatory skill runtime or cloud dependency.
- [ ] **P0 / URGENT — https://github.com/mksglu/context-mode:** Benchmark a separate native context-budgeting companion for local inference: prompt prefill, actual allocated and used KV memory, time to first token, throughput and task quality with controlled baselines. Compare full versus selective context, including retrieval overhead and loss of relevant details. Keep SQLite, Node.js and agent infrastructure outside inference runtime; preserve Tier 0 acceptance and numerical correctness.

All items are research/evaluation targets, not implemented capabilities. Audit current upstream source, licenses and dependencies before adoption; record exact revisions, independently reproduce any claimed benchmarks, compare simpler permissively licensed alternatives, and record explicit adoption/rejection decisions. Google Skills is not a permission system; Firecrawl licensing (including AGPL and component-specific terms) and Context Mode licensing (including Elastic 2.0 restrictions) require review before copying or distribution. Treat external content and skill scripts as untrusted; enforce explicit permissions, isolated execution, privacy and consent, URL validation/SSRF protections where applicable, and source-linked verification. Prefer local-first minimal native components, no mandatory external APIs or unnecessary services. Preserve all existing acceptance criteria and scope. Apply 100x Engineer evidence discipline, including failure and stale-evidence tests, to each adopted component.

Previously recorded 100x Engineer and PentAGI entries remain authoritative where present; no duplication or scope expansion is intended.


## External architecture research — Claude-Red, RAGFlow, XERJ, LocalCode and NectarLink (2026-11-28)

- [ ] **P0 / URGENT — https://github.com/mjwsolo/localcode:** Evaluate copy drafting for unchanged source sequences, speculative decoding, prompt-cache reuse and quantized KV cache against existing KILN mechanisms. Benchmark accepted-token rate, end-to-end throughput, quality/parity, peak RAM and TTFT on mandatory Intel CPU Tier 0; separate Apple-specific optimizations from portable techniques. Preserve one-binary and accuracy requirements.
- [ ] **P2 — https://github.com/thtbee/nectarlink:** Evaluate optional downstream authenticated local-device inference clients and transport interoperability. Keep networking/client integration outside core inference optimizations; no mandatory dependency or public exposure.

Research candidates only, not implemented features or mandatory dependencies. Audit upstream source, revision, component licenses and dependencies before adoption; independently reproduce claimed performance and compare existing/native alternatives. Record adoption/rejection decisions, resource costs, negative tests and source-bound evidence under existing 100x Engineer gates. Treat external inputs as untrusted; preserve explicit authorization, privacy, provenance and existing acceptance gates. For NectarLink verify GPL/MPL/protocol-specific licensing and interoperability boundaries. Do not weaken project scope or existing deployment gates.


### 2026-11-30 — VM-first acceptance profile

- The user has no access to the Dell Latitude 7490. The 2-vCPU cloud Linux VM (Xeon @ 2.30 GHz, AVX2/FMA/F16C, 7.8 GiB RAM, 8 GiB swap, virtualized block storage) is now the active qualification host. Pin its allocation, guest OS/kernel, cgroup limits, CPU features and storage per run.
- Retain Dell measurements and targets as deferred history; no Dell-specific result is inferred from VM performance. VM results qualify only the recorded VM profile.
- Phase 3.5 VM dense gate: exact greedy output parity and ≥96% of matched raw llama.cpp median decode throughput across at least five warmed paired trials; record prompt processing, spread and sustained behavior. The supplied short-prompt 3-run numbers are provisional pending apples-to-apples rerun.
- Phase 5 VM pilot retains ≥3 tok/s and ≥85% cache hit; use <7 GiB process RSS on 7.8 GiB RAM and report swap separately. Measure real end-to-end inference after the PR #130 native prefetch/cache bridge, including virtualized storage traffic, correctness and quality. Do not silently relax a failed target.
- Phase 6, if shipped as supported, uses the same VM with the existing ≥6 tok/s and ≤1 percentage-point quality-drop targets. Release qualification means a clean/reprovisioned install on the VM's actual guest OS; do not claim Kali or other-host support without separate tests.
- This changes the active test host and host-specific memory ceiling. It does not claim bare-metal laptop performance or close the separate 70B-class mission target.


### 2026-12-16 — Reproducible low-memory MoE tuning sweep

- Added `scripts/sweep_moe_tuning.py` to sweep existing exact-greedy `kiln bench` controls for thread count, byte-bounded expert-cache capacity, and context allocation. It records model/binary hashes, per-configuration JSON/logs, decode statistics, RSS, storage-read bytes per generated token, expert-cache telemetry, and generated-token hash parity.
- Added optional fixed UTF-8 prompt-file input so context-depth comparisons can supply a long, repeatable prompt. A larger `--ctx` with a short prompt is explicitly documented as an allocation comparison, not a long-context decode test.
- The harness stops after a failed benchmark, refuses to overwrite output, labels missing token hashes inconclusive, and never enables approximate routing. Added unit tests and a usage guide; added both tests to fast CI and added a short exact-output cache sweep on the real tiny-MoE CI fixture.
- Local verification: `python3 -m py_compile scripts/sweep_moe_tuning.py scripts/test_sweep_moe_tuning.py` and `python3 -m unittest scripts.test_sweep_moe_tuning -v` passed (11 tests). Repository CI and hardware/model measurements are pending. This change adds measurement capability only; it does not claim a runtime speedup or close Phase 5.


### 2026-12-18 — Low-memory inference research and implementation

- Added `docs/low-memory-inference-research.md` and indexed it in the README/docs guide. The review covers automatic resource fitting, MoE expert locality and prefetch, NVMe scheduling, KV compression/offload, speculative decoding, local-first architectures and hardware-specific kernel claims. External results remain research findings, not KILN results.
- PR #139 now combines cgroup-aware expert-cache headroom, CPU/memory/cgroup/thermal benchmark provenance, a conservative staged `sweep_moe_tuning.py --auto` plan with `--plan-only`, and an exact resource-profile signature that reprobes when CPU topology, host RAM or cgroup limits change. Local Python tests: 16 passed; Python compilation passed. The full Rust/native CI run is pending.
- PR #141's real-MoE workflow exposed a smoke-check contract bug: the runtime intentionally records unavailable grouped router events as an inconclusive, nonblocking coverage gap, while CI required a successful predictor artifact from every fixture. The CI gate now preserves required live inference, cache parity, memory and storage checks while validating the holdout only when the fixture provides usable events. The post-fix full CI result is pending.
- PR #142 adds draft-token acceptance rate beside throughput for KILN's target-verified n-gram speculative benchmark; the metric is null for invalid/no-proposal cases and is explicitly not a speedup claim.
- PR #143 adds phase-window cache locality diagnostics (miss bytes, hot-expert concentration and hot-set drift) while carrying one continuous simulated cache across windows. It does not change runtime routing or claim physical I/O.
- Independent local verification against the current PR #139/#143 branch files: Python compilation passed and 23 unit tests passed (16 tuner + 7 trace-replay). Rust CI remains pending for the resource-profile and speculative-metric changes.
- Existing Qwen4 lazy PLE row access is retained in KILN's llama.cpp fork; Qwen4 model activation with real weights remains unverified. No Dell Latitude result is claimed.
- KV compression/offload, cross-layer expert prefetch in the live runtime, persistent native state snapshots and Qwen4 MTP activation remain follow-up work. They require model-specific or exact state/quality/performance validation before runtime defaults can change.


## 16. Frontier low-memory inference research and engineering programme — 2027-01-02

**Status: APPROVED FOR ROADMAP INCLUSION; all new implementation and reproduction gates OPEN.** This is a research-to-engineering programme supplementing Sections 1–15, OpenSet-LLM OS-01–OS-12 and the existing Phase 3.5/4/4.5/5/7 gates. It does not replace KILN's architecture, erase earlier research, relax acceptance thresholds, or authorize an unqualified model/backend. Work follows the existing phase ordering, dependency gates, KILN-E34/E35 and E36–E51 rules. The scores below are qualitative relevance assessments for KILN, not measured speed or quality.

### 16.1 Baseline and priority matrix

Source audit: KILN main at [4e18bdf55d464b199fc19188bd7fc6b4ad195b2c](https://github.com/andreipath26/KILN/commit/4e18bdf55d464b199fc19188bd7fc6b4ad195b2c), 2026-12-29. [PR #145](https://github.com/andreipath26/KILN/pull/145) adds PTQ1_0 distinct from TQ1_0 and AVX2 multi-row kernel; [PR #146](https://github.com/andreipath26/KILN/pull/146) adds KV8 AVX2, GGUF IDs 139–141 and reusable graph-local KvqAttentionWorkspace exported by kiln-runtime. These are components, not proof of native graph execution or whole-model speed/quality. Inspect the exact pinned submodule revision before implementation.

| Existing capability | Reconciled boundary |
|---|---|
| NVMe expert streaming and native graph-selected expert execution | Experimental; compatible single/multi-shard GGUF, performance unqualified |
| io_uring / bounded asynchronous I/O | Implemented components; verify actual consumption and physical read overlap |
| Byte-bounded LRU/LFU expert cache | Implemented; live native slab cache, Rust cache and OS page cache are distinct |
| Prediction/prefetch | Partial; routed-demand bridge present; predictive cross-layer integration not qualified |
| Hardware-aware configuration | Partial; cgroup-aware fitting and sweep tools exist |
| TQ1_0 / PTQ1_0 AVX2 and multi-row kernels | Components implemented; no blanket model quality or throughput guarantee |
| Low-bit KV | KVQ/KV8 components; complete native graph, long-context and model-specific qualification pending |
| Dynamic expert precision | Not demonstrated |
| Speculative decoding | Existing exact-greedy n-gram/target verification path; hybrid recurrent rollback needs verification |
| Conversation prefix reuse | Implemented for selected paths; benchmark result not universal |
| Persistent inference-state recovery | Native get/set hooks exist; authenticated/validated persistent session lifecycle partial |
| Qwen4 PLE lazy rows | Present in fork; activation and quality on real compatible weights unverified |
| Adaptive output-head caching | Not demonstrated |

Recorded VM evidence ([BENCHMARKS.md](BENCHMARKS.md)): Qwen3-30B-A3B-Q4_K_M file 18.56 GB / 17.28 GiB, 3.68 GiB peak process RSS, no observed swap use, 2,272 reported prefetch-bridge hits, 9.31 MB bridge-streamed bytes, 984,884 major page faults, 408.20 s prefill for 5 prompt tokens, 0.02 tok/s decode for 2 generated tokens; **FAIL** vs 3 tok/s target. This demonstrates oversized-model execution, not practical speed or actual physical expert-byte savings; bridge counters must not be interpreted as physical storage traffic or a validated hit ratio. Dense VM baseline: 12.32 tok/s short / 10.57 tok/s long; raw llama.cpp matched-context parity 101.34% / 100.54%; existing n-gram benchmark 13.95 tok/s (+14.4%), prefix reuse 386.44 ms vs 662.86 ms (1.72x) under the recorded workload. No new test was run in the January 2 review.

| Research | Relevance /10 | Priority | Decision |
|---|---:|---|---|
| QW4 | 10 | P0 | Reference CPU engine; selectively adapt exact optimizations |
| llama.cpp v1.3.0 | 10 | P0 | Audit and selectively integrate upstream; preserve native fork |
| MatMoE | 9.5 | P0 | Dynamic expert precision research and integration |
| BaseQuant | 9 | P0 | Model compatibility and tensor-sensitive calibration |
| SealKV | 8.5 | P1 | CPU-specific block KV compression research |
| SLMCoach | 8 | P1 | Experimental contextual output-head caching |
| GGUFlash | 7 | P1 | Adapt verification and state semantics, not CUDA speed claims |

### 16.2 QW4 — CPU-first reference engine (P0; KW-01)

Sources: [repository](https://github.com/Eric-Lautanen/qw4), [experiment log](https://github.com/Eric-Lautanen/qw4/blob/main/docs/experiments.md), [roofline](https://github.com/Eric-Lautanen/qw4/blob/main/docs/perf-roofline.md), [architecture](https://github.com/Eric-Lautanen/qw4/blob/main/docs/qwen4exp-arch.md). Apache-2.0 repository; audit source, exact revision, model and dependency licenses before code reuse. C11, handcrafted AVX2/FMA, AVX-512 and NEON assembly, scalar/SSE2 fallback. Qwen4-35B-A3B is a specific hybrid architecture (40 layers: 30 Gated DeltaNet, 10 sparse attention; 256 experts, top-8; hyper-connections and PLE); model naming is not proof of on-disk parameter count. It uses a 35.78 GB (33.3 GiB) repacked .qw4 container, not the same checkpoint representation as KILN's Qwen3-30B GGUF pilot. On Ryzen 7 8840HS, 15.6 GB RAM, Windows 11 / AVX-512: reported 8.2 tok/s at ~1.8K context once cache settles, 1–2 tok/s on real tasks at ctx 512 after eviction, prefill 512 tokens in 46.9 s (10.9 tok/s); 582-token TTFT 56–65 s, 2022 tokens ~4.3 min, 4086 tokens ~8.8–11.5 min in the documented tests. Six or more repetitions may be needed to reach warm plateau; neither warm burst nor repeated same-prompt performance implies cold or diverse-task throughput. The Dell has older 4C/8T AVX2/FMA/F16C CPU, no AVX-512 or VNNI; POSIX prefetch path and ARM tier are not qualified by Windows results.

- [ ] KW-01a: profile per-token/per-phase data movement, matrix compute, routing, gate/up/down, fused activations, hyper-connection mixing, PLE, GDN/recurrent state, attention, output head, synchronization and page faults; build a storage/RAM/compute roofline on each host.
- [ ] KW-01b: compare contiguous blocked row assignment vs existing partitioning; maintain per-thread contiguous runs and measured ISA selection (AVX2/FMA, scalar oracle; other ISAs separately qualified). External warm result 5.5 -> 7.7 tok/s (+40%); 186.0 -> 123.4 ms/token in another paired test, MoE 81.5 -> 45 ms; avoid transplanting gains or blindly using physical x1.5 threads (compare 2/4/6/8 on Dell if available).
- [ ] KW-01c: fuse gate/up projection dispatch, SiLU epilogue and appropriate vector sigmoid/AXPY operations; compare exact/tolerance-appropriate kernels and end-to-end effects. External gate/up phase ~51 -> 44 ms/token; fused SiLU additional small improvement. Prefer existing GGML kernels when competitive; optimize only measured gaps.
- [ ] KW-01d: route prefill chunks before expert-major computation, deduplicate expert union and reuse projection rows across tokens; investigate batch sizes 32/64/96/128; skip unnecessary output logits except at required positions while preserving valid verification/evaluation rows. External 512-token union prefetch 63.9 -> 50.5 s, ~96.9 MiB/token and ~82.5 distinct experts/layer/chunk at batch 64. Windows prefetch result is not a Linux result; evaluate bounded Linux madvise, pread/direct I/O/io_uring and true overlap against lazy mmap. Do not fetch an oversized union without a memory/backpressure limit.
- [ ] KW-01e: audit Qwen4 hybrid, hyper-connection and PLE support against reference logits; lazy PLE rows, quantization of frequent hyper-connection tensors (Q8 before considering Q4), selectively lower PLE/down/other insensitive tensor precision with independent quality gates. External hc-Q8 7.17 -> 8.72 tok/s on plateau; PLE/down Q4 reduced reported expert bytes from 760 to 600 MiB/token. Earlier NLL values in QW4 were void due to missing PLE gated term; corrected cited prose baseline 2.2273 is not a KILN baseline. Some Q4 reductions and dropping top-8 to top-6 incur coding quality losses; do not make approximate routing default. Preserve all exact selected experts.
- [ ] KW-01f: hardware-specific kernel microbenchmarking with scalar correctness twins, numeric tolerance versus token parity distinction; reject unsupported instructions, preserve portable fallback. Profile memory bandwidth saturation and heat, not just core/thread count.
- [ ] KW-01g: compare full state/prefix snapshots, exact token-prefix matching, divergence rejection, recurrent/hybrid state restore, reset/cross-session isolation and atomic integrity-bound persistence (see KW-08); external two-turn reused 12.1 s vs fresh 100.5 s, identical output in reported test.
- [ ] KW-01h: implement cold/settling/warm/long/varied task qualification with fixed model, seed, prompt, context, memory pressure and physical bytes/token; discard warmups only under preregistered plateau rule, then record medians/spread; report cold independently. Use QW4 as a benchmark competitor, compare same model/quality/format where possible, disclose repacking differences. No mandatory .qw4 container, whole-engine replacement or unsupported architecture activation.

Negative evidence to retain: private copied arenas were slower than mapped weights (2.93 vs 3.81 tok/s in one test), whole-head RAM pinning showed no benefit, forced iGPU on its shared-memory Radeon gave 0.18 vs 1.11 tok/s, and cold storage can already approach device limits; no assumption that direct reads, larger queues, more threads, AVX-512/VNNI or reordering will automatically help. In QW4, repacking can change outputs; the scalar oracle validates numerical tolerance, not universal bit identity. Treat negative findings as hypotheses to recheck on Linux and KILN, not universal prohibitions.

### 16.3 llama.cpp v1.3.0 — narrow upstream integration (P0; KW-02)

Sources: [PR #33248](https://github.com/ggml-org/llama.cpp/pull/33248) merged 2026-12-28; [release v1.3.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.3.0) 2026-12-31; release commit f1abd29. Storage-backed host tier, warmup, automatic cache fitting, in-graph lookup and CPU sharing, deduplication/device binding, shared/integrated-memory fitting, persistent disk prompt cache, shared prefix/preemption scheduling, sparse KV offload, BF16 activations, delta-KL/tensor-type quantization allocation, tokenizer and GGUF fixes, new BitNet support, ggml 1.4.0 CPU/accelerator kernels. Disk-backed host tier primarily serves device-cache uploads: CPU-executed expert layers can still read mmap weights, and GPU results do not prove CPU-only benefit. External 96 GB RTX PRO 6000 Blackwell example with memory cap 28 GiB: fitted host tier 23.8 t/s direct I/O vs no tier 21.9 page-cache/13.4 direct-I/O; identical text in reported comparison; this is not Dell evidence.

- [ ] KW-02a: diff exact pinned kiln-llama against v1.3.0; map overlapping and incompatible changes, inspect license/notices and API/ABI, dependencies and build flags. Preserve native selected-expert stream maps (including split-GGUF identities), io_uring/cache/telemetry, lazy PLE, TQ/PTQ, CLAD diffusion and existing state/CLI/API semantics. Never blindly replace fork.
- [ ] KW-02b: selectively port cache deduplication, host tier, admission/fitting, warmup, CPU sharing and memory budget semantics only where CPU tests show gain; evaluate device tier separately in Phase 7. Cooperate with OS page cache without duplicate full expert copies, and reserve fixed tensors, KV/scratch, OS and draft memory.
- [ ] KW-02c: evaluate persistent disk prompt cache, shared prefix scheduling, sparse KV offload, BF16 and new GGML CPU kernels, tokenizer/GGUF correctness, delta-KL quantization allocation, top-k sampling, compatible BitNet variants and new architecture support. Preserve local-only, bounded/private state and typed unsupported results; no silent activation or cache-format mismatch.
- [ ] KW-02d: run existing dense/MoE/diffusion/quantization/parity/packaging regressions and matched upstream vs KILN baselines; update native API/FFI, pin verified commit and preserve rollback path. Adopt only compatible improvements demonstrated to be correct and beneficial.

### 16.4 MatMoE — adaptive expert precision (P0; KW-03)

Source: [MatMoE, arXiv:2611.01704](https://arxiv.org/abs/2611.01704), 2026-11-01, accepted ICCAD 2026 as stated by authors. Matryoshka post-training quantization represents experts at multiple precisions with floor-plus-compensation, dynamically allocates bit-width from router importance and a latency budget. Authors report 1.3–3.7x on Raspberry Pi 5, 1.2–1.3x on RTX 4090/Jetson and 4.0–18.3% higher accuracy than the static mixed-precision comparator. Not a forecast for the Dell; results depend on representation, model, workload and baseline. Ordinary static Q4 GGUF cannot become equivalent nested precision by toggling a flag.

- [ ] KW-03a: research format/license/calibration, tensor and expert sensitivity; design hierarchical multi-precision weights with bounded overhead and incremental precision (base representation + correction). Prefer source GGUF and keyed derived artifacts within one-source-model/one-API contract; version/provenance, invalidation and failure handling required before changing format policy.
- [ ] KW-03b: implement scalar reference and AVX2-compatible multi-bit/ternary kernels (2/3/4-bit candidates, PTQ1_0/TQ1_0 distinct; preserve 8-bit or higher for sensitive tensors where warranted); use existing Phase 4 safeguards.
- [ ] KW-03c: implement exact-router precision allocator using routing scores, byte residency, measured I/O/compute bandwidth, dynamic latency/RAM budget; high-score experts may use higher precision, others lower under calibrated policy. Never alter original routing silently. Precision selection is lossy even with identical expert set; disabled default until quality gate. Include stable static/exact fallback.
- [ ] KW-03d: integrate representation and precision-aware cache admission/prefetch/upgrade with native graph, account for base + correction residency and physical bytes rather than nominal bits. Test resource variation, eviction, low-memory and unsupported layout cases.
- [ ] KW-03e: compare fixed Q4, fixed ternary, static mixed precision and dynamic precision at matched quality/size, real workloads and baseline router; report NLL/perplexity/KL, coding/reasoning/factual tasks, WikiText-2 criterion, SSD bytes/token, latency/throughput and memory. Reject or retain as experimental if the defined quality or speed gate fails.

### 16.5 BaseQuant — high-fidelity quantization at fixed memory (P0; KW-04)

Sources: [BaseQuant, arXiv:2612.45785](https://arxiv.org/abs/2612.45785), 2026-12-29; [BaseQuant V1 collection](https://huggingface.co/collections/basecompute/basequant-v1); [Qwen4 checkpoint](https://huggingface.co/basecompute/Qwen4-35B-A3B-BaseQuant-V1). Tensor-specific format allocation, K/i-quants, importance matrix and GPTQ rounding, deployment-relevant calibration corpus; GGUF and .base releases. Authors report reduction in KL divergence versus their reference quantization at recommended Medium size: Gemma 4 E4B-it 81%, Bienenelfe-Mini 69%, Qwen4-35B-A3B 15%, Qwen3.8-27B 15%. Not percent increase in intelligence or a throughput claim. Other collection candidates include Gemma 4 26B-A4B, Qwen3.6-35B-A3B, Qwen3.8-Flash-Next and Muse Glimmer; compatibility/size/license not assumed.

- [ ] KW-04a: inspect model card, exact files/tensor types, hashes/licenses, tokenizer and architecture compatibility; test available GGUF variants first without mandatory BaseRT/.base support. Fail closed on unsupported tensor/architecture or insufficient resources.
- [ ] KW-04b: benchmark matched-file-size reference vs BaseQuant variants, quantify KL, reference perplexity/NLL, coding/reasoning and actual latency/RAM/SSD traffic. Separate model checkpoint quality from runtime exact parity.
- [ ] KW-04c: build optional offline calibration pipeline with representative training/held-out prompts, importance matrix/GPTQ or equivalent reviewed rounding, per-tensor sensitivity and bit allocation under byte budget. Coordinate with quantization policy, Phase 4/4.5, upstream delta-KL and PTQ/TQ; high precision for sensitive weights and lower where objectively tolerated.
- [ ] KW-04d: integrate model selection/verification and quality-aware quantization profiles with planner and MatMoE research; persist artifact provenance, compare original full-precision reference, test deterministic regeneration and malformed/missing metadata. No lossy upgrades by default until accepted.

### 16.6 SealKV — low-memory context and attention (P1; KW-05)

Source: [SealKV, arXiv:2612.02036](https://arxiv.org/abs/2612.02036), 2026-12-01. Sealed blocks quantized when complete, per-channel offset correction and short online trellis-coded quantization; fused decode/attention reconstructs values in registers. Reported 6.6x KV memory reduction at 2-bit, Qwen3-14B loss as little as 0.37 points, vLLM peak decode throughput relative to BF16 at 64K context 2.81x (4-bit), 3.44x (2-bit); accelerator results, not CPU validation. Illustrative calculation: if original KV alone is 4 GiB, at 6.6x it would occupy ~0.61 GiB, freeing ~3.39 GiB before other allocations. Do not imply this is total model RAM or universal ratio.

- [ ] KW-05a: evaluate existing KV8/KVQ/KvQAttentionWorkspace, native supported K/V formats, memory estimates and active graph integration; benchmark actual allocated/used KV separately from weights, recurrent state, scratch and cache.
- [ ] KW-05b: implement CPU-friendly sealed blocks, per-channel offsets, short trellis codec, higher-precision live tail, loss/size-aware policy (2/3/4/8-bit with uncompressed baseline), bounded encode overhead; account scale/offset/index overhead. AVX2 fused decode/attention and vector/scalar reference, no full-cache dequant-copy on every step.
- [ ] KW-05c: test block boundaries, partial/tail blocks, position/orientation, reset, prefix reuse, long-context retrieval, hybrid/sparse attention, cancellation and snapshot compatibility. Profile at realistic 512/2K/4K and longer contexts only when memory permits; include 64K where supported, never compare a changed allocation with genuinely deep context.
- [ ] KW-05d: measure memory saved vs encoding/decode cost and quality separately, then reallocate released RAM to hot experts and quantify effect on missed bytes and end-to-end latency. Evaluate sparse KV offload separately; avoid active storage paging regressions. Disabled until quality and performance gates pass.

### 16.7 GGUFlash — lossless speculation and recurrent state (P1; KW-06)

Source: [GGUFlash, arXiv:2612.48743](https://arxiv.org/abs/2612.48743), 2026-12-30. CUDA engine uses load-time INT8 repacking, row-invariant reduction, position-keyed sampling and tape-and-fold recurrent rollback for dense/Gated DeltaNet/MoE. On NVIDIA H100 reports 2.96–6.21x vs plain llama.cpp, 1.29–1.88x vs native DFlash(2), 2.0–3.8x long prefill vs llama.cpp and token-identical outputs in tested cases. Not an Intel estimate; CUDA tensor-core kernels are not transplantable to AVX2.

- [ ] KW-06a: audit `cpp/llama_shim/kiln_llama_shim.cpp` greedy verifier and draft handling, including first-token verification, batched rows, rejected tail via sequence removal, errors and n_past. Reject or disable speculative hybrid paths until full recurrent state rollback is correct: ordinary KV removal may not restore GDN/SSM/PLE history.
- [ ] KW-06b: adopt portable per-position verification, reduction-order/numerical stability and sampling-state identity (position-keyed sampling/RNG semantics as appropriate); tape-and-fold or snapshot/replay rollback with exact state restoration. Test all acceptance/rejection lengths, entropy/ties, greedy and supported seeded sampler behavior, cancellation/failure/overflow, fresh-vs-restored state.
- [ ] KW-06c: benchmark n-gram, compatible MTP and other draft approaches; batch verification reuses target weights but may expand expert unions and disk traffic. Adapt block length based on acceptance and physical bytes, net tokens/s, TTFT and RAM; disable if no gain. No extra draft model without accounted budget.
- [ ] KW-06d: demonstrate token-identical outputs on matched reference conditions and recurrent state/logit correctness over diverse dense/hybrid/MoE tasks; ensure no stale logits or rejected state. Numerical equivalence and exact tokens must be measured, not inferred.

### 16.8 SLMCoach — contextual output-head caching (P1; KW-07)

Source: [SLMCoach, arXiv:2612.49216](https://arxiv.org/abs/2612.49216), 2026-12-30. Cross-turn context locality of vocabulary-dependent head rows, cache retains likely reused rows and loads incrementally. Authors report 99.2% reduction in output-head footprint, 51.5% peak GPU memory reduction and 7.5x less head movement vs independent query loading at matched response fidelity on a multi-turn SLM benchmark. Not reduction of total model weights or guaranteed exact greedy/sampling parity. Particularly relevant to AIR and Zalmoxis as optional separate future adoption; no edits to those repos in this batch.

- [ ] KW-07a: profile output projection phase, bytes, cold/steady RAM and tied embeddings on candidate small/large models. Compare whole-head mmap, normal quantized matvec and row caching; QW4 whole-head pin was unhelpful, caching must prove its own net benefit.
- [ ] KW-07b: design budgeted row cache across conversation turns, temporal/reuse-aware admissions and eviction, vocabulary candidates by context/task (e.g. recurring identifiers, keywords and syntax in code), incremental loads with opaque model/tokenizer/session identity; avoid cross-user leakage or stale state.
- [ ] KW-07c: exact baseline full-head inference; evaluate conservative vocabulary prediction and full-head fallback. Restricting logits is generally approximate; cannot claim equivalence simply because cached rows are scored correctly. Require proven exact candidate exclusion if claiming lossless; otherwise clearly opt-in and gated for response fidelity, rare tokens, multilingual/Unicode, code, sampling distribution and out-of-domain prompts.
- [ ] KW-07d: measure physical head bytes, peak memory, cached-row precision/recall, fallback rate and cost, latency/throughput, quality, varied multi-turn vs single-turn and full-head baseline. Verify cancellation, model swap, tied-embedding ownership and bounded residency. Adopt only if net positive and quality constraints met.

### 16.9 Shared integration: state, architecture, and physical bottleneck (KW-08–KW-10)

- [ ] KW-08 (P1, Phase 3.5/5): persistent full-state snapshots across process restarts and turns; exact-prefix identity, divergent-tail fallback/replay, model/tokenizer/adapter/quantization/context/backend/format identity, sequence position, KV/recurrent/PLE/draft/RNG state; secure bounded local storage, checksums/hash, versioned schema, atomic writes, private permissions, eviction, cancellation, negative tests (truncation, corruption, stale/changed model, wrong session, partial restore and cross-user leak). Existing native state get/set and prefix APIs are foundations, not end-to-end persistence. Align OS-07; test restored/fresh equivalence and TTFT.
- [ ] KW-09 (P0, Phase 5A–D): optimize physical byte traffic and native graph integration, track logical/slab/source/physical-bytes separately; exact router and bounded caches, deduplicate prefetch, combine predicted and demand reads with cancellation/hit/waste metrics, avoid duplicated cache/page-cache residency and stale reads. Compare policies on held-out traces and actual graph, not simulation alone.
- [ ] KW-10 (P0 final integration, Phase 7/8 only as permitted): adaptive host planner coordinates CPU capabilities, observed effective NVMe and RAM bandwidth, memory topology, cgroup/OS/thermal headroom, fixed weights, context, scratch, cache, draft and output-head budgets. Select supported kernels/memory placements at operation/layer granularity and expose decisions, constraints, fallback and reproducible profiles to CLI/API/UI. Keep optional accelerators separate but preserve common contract; one binary per platform, one source model, one local API.

Proposed data flow (design, not current implementation):

```text
GGUF repository (standard, BaseQuant or calibrated compatible weights)
    -> adaptive hardware/resource planner (CPU/RAM/NVMe/thermal limits)
    -> unified inference runtime (exact router, precision allocator,
       predictive prefetch, expert-major prefill, target-verified speculation)
    <-> CPU optimized AVX2/fused kernels
    <-> RAM bounded hot expert/KV/head/state caches
    <-> NVMe cold weights and secure versioned snapshots
    -> adaptive output head with full-head baseline/fallback
    -> verified output through current CLI/UI/API
```

Hypothetical storage-only requirement at 3 tok/s with 600 MiB of logical selected-expert bytes per token (not a KILN measurement; assumes byte-weighted hit ratio, no read amplification, all misses from storage, ignores other weights/compute/latency): 0% hit = 1800 MiB/s; 50% = 900; 75% = 450; 85% = 270; 95% = 90. Formula: `physical_miss_bandwidth ~= expert_bytes_per_token * (1 - byte_hit_fraction) * tokens_per_second`. Measure actual device latency, alignment/readahead/amplification, cache residency and overlap; request counts are not byte hits. This explains why reducing expert bytes and improving locality matter more on storage-bound hardware than kernel speed alone.

### 16.10 Execution batches and gates (all OPEN)

| Batch | Scope | Priority | Exit evidence |
|---|---|---|---|
| 1 | KW-02 upstream llama.cpp audit and selective integration | P0 | Source/ABI comparison, pinned fork, regressions, matched baseline |
| 2 | KW-01 QW4 CPU execution and profiling | P0 | Scalar/AVX2 parity, per-phase timers, real cold/warm A/B |
| 3 | KW-01 + KW-09 expert streaming, cache, batched prefill | P0 | Existing 5A storage feasibility, 5B cache/trace, 5C I/O overlap, 5D real graph throughput/quality |
| 4 | KW-04 BaseQuant compatibility and tensor calibration | P0 | Quantization policy, matched-size reference quality and native compatibility |
| 5 | KW-03 MatMoE adaptive expert precision | P0 | Prepared weights, dynamic precision, exact routing, quality and latency/RAM gates |
| 6 | KW-05 SealKV-inspired context compression | P1 | Graph-integrated codec, memory and context/quality/throughput evidence |
| 7 | KW-06 GGUFlash-style speculative verification | P1 | Recurrent rollback and token identity, net full-model throughput |
| 8 | KW-07 SLMCoach-inspired output-head caching | P1 | Held-out multi-turn fidelity, full-head baseline and fallback, measured net benefit |
| 9 | KW-08 persistent state snapshots | P1 | Durable state integrity, isolation and fresh/restore parity |
| 10 | KW-10 integrated hardware optimizer and qualification | P0 | Individually verified changes, combination A/B, clean deployment and existing phase acceptance gates |

Batch numbers are work packages within the authoritative phases, not permission to bypass prior phase requirements. Dependencies: baseline/profile before optimization; native and representation correctness before adaptive policies; KW-04 calibration informs KW-03 precision; KW-05 and KW-08 coordinate state formats; KW-06 depends on verified recurrent rollback; KW-07 uses full-head reference/fallback; KW-10 integrates only demonstrated gains. Do not multiply published speedups or treat them as additive. Re-profile after each isolated change and after each combination; preserve rejected results and rollback.

Acceptance protocol for every relevant candidate:
- Pin repository/fork commits, exact model/tokenizer hashes and licenses, source/derived formats, build/compiler/flags, detected CPU ISA, context/depth/prompt/sampler/seed, cache state, run count and order, hardware/VM allocation/kernel/cgroups, real storage, CPU frequencies/thermal conditions. Use existing measure and sweep tooling, extend if needed rather than bypass.
- Record cold start, TTFT, prefill rate, cache settling, sustained decode at representative fixed depths and diverse tasks, repeat at least five paired warmed trials where feasible and retain cold evidence separately. Include 512-token and long code/reasoning prompts as appropriate, context/truncation behavior, varied task holdout, median/spread and tail latencies.
- Report actual RSS, cgroup memory, available RAM, OS page cache, allocated/used KV, expert/prefetch byte hit/miss/waste, output-head/draft/scratch allocation, actual physical storage reads and per-token read amplification, page faults and swap via multiple counters, CPU/IO overlap and heat. A logical cache counter is not the storage measure.
- Exact paths require pinned-output/logits/state parity appropriate to their numeric contract; lossy PTQ/KV/precision/shortlist paths require separate reference NLL/perplexity/KL, WikiText-2 and representative coding/reasoning/factual/long-context quality. Do not claim better intelligence from KL or pass from a microbenchmark. Negative tests, rollback/disable, unsupported detection and private local defaults.
- Active 2-vCPU 7.8 GiB VM remains qualification host; Qwen3-30B-A3B pilot >=3 tok/s, >=85% expert-cache hit and <7 GiB process RSS with separately reported physical traffic, swap and quality. Preserve Phase 3.5 >=96% matched dense parity, Phase 6 existing conditional gate, release/clean install and all 100x Engineer evidence rules. Do not label an optimized short VM smoke as Phase 5 passed.
- Deferred Dell 7490: 16 GiB DDR4, i7-8650U (AVX2/FMA/F16C, no AVX-512/VNNI), local NVMe, CPU-only, pilot >=3 tok/s, >=85% cache hits, <15 GB historical peak RAM threshold (report exact bytes and units). Long-term mission: 70B-class MoE (~4B active/token) >=4 tok/s and existing WikiText-2 within-1% FP16 reference criterion. No published external speed or the active VM can qualify the Dell. Retain all original thresholds and report infeasibility if evidence fails.

### 2027-01-02 — Seven breakthrough assessment added in full

- User explicitly requested every item from the January 2 assessment be added to the roadmap. Added Section 16 with all seven publications/repositories, source links, measured claims and caveats, relevance priorities, KILN implementation boundaries and dated baseline, positive and negative QW4 experiments, complete KW-01–KW-10 work packages and dependencies, architecture proposal, illustrative byte budget, cold/warm qualification and cross-phase acceptance.
- Read current repository documentation, benchmark report, native shim, latest kernel files and PR metadata via GitHub. Root AGENTS.md was not present through the connector; followed master roadmap engineering rules. Local clone in preceding assessment failed certificate validation; no external benchmark reproduction or runtime tests performed.
- Updated README and low-memory research index to reference this authoritative section. Documentation-only; no runtime changes, no new benchmark results, no phase closures, no change to VM-first acceptance or deferred Dell goals.

## Additional research — 2027-01-02

6. Recurrent and hybrid architectures

Instead of maintaining a growing record of every earlier token, recurrent layers maintain a compact, continually updated state.

Recent research includes:

• Switching Linear Attention: selects among multiple recurrent representations depending on the input. • Triadic Linear Attention: improves recall through a richer three-dimensional recurrent state. • Bilateral Log-Linear Attention: uses memory that grows logarithmically with context length instead of linearly. • Liquid LFM3: combines short convolutions, local attention and global attention. Its 1.7B text model fits in approximately 1 GB at 4-bit precision.

These alternatives significantly change how long-context inference works, though exact recall remains a challenge for purely recurrent models.

Papers: Switching · Triadic · Bilateral · Liquid AI

7. Diffusion-based language inference

Instead of generating one token at a time, diffusion models refine multiple tokens simultaneously.

Recent developments:

• Metacognitive decoding reduced inference FLOPs by 20.6% on average against its strongest efficiency baseline. • CAPDEC improves coherence during parallel generation without requiring additional forward passes.

Promising, but parallel generation is generally more attractive on powerful accelerators. CPU energy savings have not been established by these papers.

Metacognitive decoding | CAPDEC

8. Latent reasoning

Latent-R1, published December 19, trains models to reason using compact internal codes rather than expressing every intermediate step in ordinary words.

In one 4B model experiment, average response time dropped from 18 to 10 seconds. However, accuracy also fell from 89.6% to 74.4%.

Interesting research, but I wouldn't adopt that particular configuration for KILN given our requirement to preserve model capabilities.

Paper

9. Spiking and event-driven neural networks

These architectures activate neurons only when an event needs processing.

SymbolicLight V2 demonstrated a 194M-parameter model running at 65.4 tokens/sec and 9.8 W on a four-core ARM system, equivalent to approximately 0.15 joules per token. Its quality was below its dense comparison model, so this is not yet a substitute for capable general-purpose LLMs.

Papers: SymbolicLight V2 | Billion-parameter spiking models

What I would prioritize for KILN

Approach
Priority
RegLUT and CPU table-lookup arithmetic
Very high
Non-neural drafting with exact verification
Very high
Dory-style shared-weight reasoning
High
Recurrent and hybrid model support
High
Native MatMul-free models
Research priority
Zero-decode decision processing
High for AIR
Diffusion inference
Experimental
Spiking networks
Longer-term research

The most promising direction, in my opinion, is combining cheap memory-based prediction, efficient ternary arithmetic and recurrent architectures with selective, verified neural computation.

We should measure not only tokens per second, but joules per token, joules per successfully completed task, peak RAM and answer quality. A model that thinks less but makes more mistakes isn't necessarily more efficient.

None of these new results establishes that a 30B model can already run at our desired speed and quality on the Dell, but several give us concrete, testable new directions.


### 2027-01-02 — KW-02 Batch 1 selective upstream integration started

- Exact source diff of pinned fork `92c91baba439619a37e89a9f93575c89909a2e6b` against llama.cpp v1.3.0 `f1abd29bce8675f9c57a8d970e8a520b37f87b2a`; audit [docs/kw02-upstream-integration.md](docs/kw02-upstream-integration.md). Found changed context and serialization formats, absent KILN CPU streaming and CLAD seams, and conflicting PTQ1_0 format IDs (KILN 134, upstream 143). Do not blindly switch pins or alias those formats.
- Selected compatible native GGUF correctness subset: bounded 1 MiB copy buffer, custom-alignment preservation, fail-closed short reads and split index/count/duplicate validation. Candidate fork commit `c55b617dc0ffe64ae6fa692ca8916361085a14c8`, source identical to local compiled change. Six native split/merge tests passed, including generated multi-chunk fixtures and malformed inputs; 96 other Python tests passed, native tests skipped during Python-only discovery and executed explicitly. Added native fixture check before existing real-model split qualification CI.
- Batch 1 remains **OPEN**: physical-target cache and inference comparisons, prompt cache/state compatibility, remaining upstream candidates and complete native/Rust/real-model/diffusion/packaging verification pending. No new inference throughput measurement or phase closure. The device-targeted upstream MoE tier must not be copied wholesale into the CPU-only path; select improvements through existing Phase 5 evidence order. No progression to Batch 2 declared.

### 2027-01-02 — KW-02 CPU selective integration and matched evidence

- Native candidate `1eff811bd9b241b96cf4f489900cfa53aa3c9c0d` preserves the KILN fork and selectively ports the Q2_0 AVX2 integer dot product and greedy candidate-ID correctness fix. The unmodified upstream floating-point reduction failed real Q2_0 token parity; the corrected reduction matches scalar order and prevents FMA contraction. Native differential tests and real-model parity are documented in [KW-02 audit](docs/kw02-upstream-integration.md).
- Added opt-in `kiln stream --cache-fit` with verified single/split model byte accounting, current RAM/cgroup headroom, fixed/reserve/page-cache budget and 512 MiB cap; existing explicit/default cache behavior stays intact. The small real MoE fixture fitted 1 MiB and matched fixed 64 MiB generation and graph-read counters. Zero-cache control read every operand from the source; no physical SSD throughput conclusion.
- Isolated long-prefix KV logit divergence to the flash-attention path on the Q4 dense fixture. Explicit append-only CLI reuse and the KV A/B benchmark use non-flash attention; other inference paths retain existing settings. No claim of universal exact parity or Dell performance.
- Batch 1 **OPEN** until candidate CI/release and remaining hardware/model qualification evidence is available. See the audit for matched baseline results and disposition of remaining upstream features. No new phase closure or default adoption of device/cache/state/quant formats.

- Follow-up native pin `9f0778a91a93be3b44a565af83bbd6a8b22c75a6` fixes cross-compiler FP32 rounding for Q2_0 after CI identified a reference FMA mismatch; local exact numerical and real-model parity preserved. Added dependency-free synthetic LLaDA GGUF regression for both real native diffusion decoders. Matched AVX2 Q2_0 fixture baseline 14.15 -> 50.72 decode tok/s; this is not portable-release or Dell performance evidence. See audit for complete context.
