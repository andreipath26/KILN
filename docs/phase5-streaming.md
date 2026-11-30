# Phase 5 — expert streaming implementation and feasibility guide

**Authority:** The [master roadmap](../KILN%20MASTER%20ROADMAP%20AND%20RULES%20SET.md) owns phase order, research, targets, and exit criteria. This page consolidates Phase 5 implementation notes. A pinned native llama.cpp CPU worker now executes graph-selected fused MoE experts from compatible single- and multi-shard GGUF sources; this is an implementation milestone, **not** proof of Tier 0 throughput, accuracy, peak RAM, or physical SSD-traffic acceptance.

## Mission and gates

Phase 5 investigates exact MoE expert execution across RAM and storage. The active acceptance host is the 2-vCPU cloud Linux VM documented in [BENCHMARKS.md](../BENCHMARKS.md); it replaces the unavailable Dell for current execution, but VM results do not certify physical laptops or other VM shapes. Pin guest OS/kernel, cgroup limits, CPU features, provider allocation, virtualized storage and cache state. The Qwen3-30B-A3B pilot remains **≥3 tok/s** and **≥85% expert-cache hit**; adapt the host process ceiling to **<7 GiB RSS** on the 7.8-GiB VM and report swap separately. Keep the top-level 70B-class mission as a separate, unpassed target.

Proceed in evidence order: measure representative expert storage/RAM/compute bounds (Gate 5A); compare byte-bounded cache, predictor and prefetch policies on leakage-free traces (5B); evaluate asynchronous I/O and overlap on relevant platforms (5C); then prove correctness, quality, resource use and sustained end-to-end performance in the actual model graph (5D).

For measured effective bandwidth, use effective bytes/token and cold/warm behavior, not advertised sequential SSD bandwidth. Record page-cache effects, random-read latency, bytes fetched, useful prefetch, read amplification, total RSS, thermal state and compute time. A cache-hit or predictor score is diagnostic, not a performance result.

### One-command measurement bundle

From a source checkout with the pinned native build available, run:

```sh
cargo run -p kiln-cli -- measure /path/to/model.gguf --out ./measurements/model-run \
  --tokens 128 --runs 5 --threads 2
```

`kiln measure` builds the release CLI and benchmark utility, then records the host and model, repository and submodule revisions, a read-only plan, a resident inference baseline, an actual CPU router trace, verified native single-file MoE indexing when supported, indexed source-I/O evidence, live graph-selected no-cache/LRU/LFU runs, an offline byte-bounded cache replay, and a chronological top-2 router holdout when decode boundaries are available. Pass `--reference FP16.gguf --corpus eval.txt` to add paired next-token NLL and perplexity parity. Every command is recorded in `commands.jsonl`; raw JSON, stdout, stderr and provenance remain in the new run directory even when a stage fails. Existing directories are never overwritten.

The configurable quick checks default to 3 generated tokens/s and 15 GiB process peak RSS. For VM qualification, explicitly set the check to 3 tokens/s and 7 GiB process RSS; the generic 15-GiB default exceeds this VM's physical RAM and is not an acceptable VM limit. These limits provide a first signal, not an acceptance certificate. On Linux, the runner samples child-process RSS, host available/cache bytes, cgroup usage, CPU frequency and thermal zones during each command; raw samples are retained in `stage-memory.jsonl`. Host/cgroup readings include unrelated work and short peaks can be missed. Quality is inconclusive unless a reference and corpus are supplied. Native expert indexing may be unsupported for dense, split, or incompatible layouts; those stages explain the gap in the summary. Linux process I/O counters are not physical device telemetry, cache replay is a simulation, and the suite leaves target-hardware acceptance inconclusive until the named machine and all roadmap gates have been measured.

## Implemented components and boundaries

The main branch includes validated expert tensor maps and GGUF-preserving sidecars; byte-bounded cache admission and shared byte handles; guarded reads and bounded asynchronous prefetch; Linux io_uring reader with fallback; and `cpu_moe_streamed` dispatch for token-scoped expert-byte operations. It also includes the pinned native llama.cpp CPU selected-expert compute path using a versioned `KILN-MOE-STREAM-2` source map, including supported complete multi-shard GGUF layouts (merged via PR #81). Split-GGUF inventory now binds each shard's size, available modification/change timestamps, and Unix device/inode identity during parsing; it rejects changes during inventory and the launcher rechecks source identities immediately before and after inference. This closes the validation-to-snapshot gap for observed metadata changes, but it is not cryptographic verification of every byte read and does not establish model performance or Tier 0 acceptance.

These remain distinct paths: the original Rust `cpu_moe_streamed` and sidecar experiments are not the same mechanism as pinned native llama.cpp graph-selected expert execution. The native path is implemented for supported fused-expert layouts, but real-model VM throughput, virtualized storage traffic per generated token, total peak memory under shared handles, model quality, and Phase 5 exit criteria remain open. See [UMF and sidecar status](umf-design.md) for artifact details and the [roadmap](../KILN%20MASTER%20ROADMAP%20AND%20RULES%20SET.md) for gates.

### Supported-MoE lazy-mmap baseline

The KILN llama.cpp fork's shared loader recognizes the standard routed-expert GGUF tensor types used by supported MoE architectures, including split, merged, gate-up and chunk expert tensors. `kiln run MODEL --lazy-moe-experts` and `kiln chat --model MODEL --lazy-moe-experts` opt into `LLAMA_LAZY_MODE_ON`; `kiln bench MODEL --lazy-moe-experts --json` records the selected mode in its report for paired measurements. The default remains the normal loader mode. Dense models are unaffected. Architecture coverage still follows the pinned llama.cpp fork and its GGUF support; this option does not make unsupported models loadable.

This is a resident-GGUF feasibility baseline. It does not use the KILN sidecar, expert cache, predictor, prefetch queue or `cpu_moe_streamed`, and it does not establish bounded RSS or SSD bytes per token. Compare it against the default loader on the same pinned model and host, recording peak RSS and cold/warm behavior. Treat results as diagnostic evidence, not completion of Gate 5A or Phase 5. The roadmap names Qwen3-30B-A3B as a Tier 0 pilot target; that target does not limit the runtime's architecture scope.

## Predictor evaluation

Evaluate the exact active expert set for each token/layer using real router traces from a pinned model and fork. Keep chronological train/holdout separation; never train on future labels. Group simultaneous experts per token/layer and report coverage, precision/recall, cold-start behavior, distribution shift, predictor CPU cost and memory. The grouped `router-holdout` tool is exploratory evaluation; it is not a trained neural prerouter and does not physically prefetch expert bytes.

The ≥80% at k=2 figure is a feasibility target, not a completion certificate. Predictor work advances only after storage feasibility and must be evaluated against simple baselines and end-to-end miss/wasted-I/O costs. See [training and evaluation protocol](training-pipeline-design.md).

## Native streamed-cache eviction policy

The experimental native graph-selected expert cache supports a runtime eviction-policy A/B:

```sh
# LRU is the default
printf "Hello from KILN\n/exit\n" | kiln stream "$MODEL" --max-tokens 128

# Opt into LFU for this process
printf "Hello from KILN\n/exit\n" | KILN_MOE_STREAM_CACHE_POLICY=lfu kiln stream "$MODEL" --max-tokens 128
```

The policy applies to the native fork's byte-bounded, per-tensor-slab cache. LRU remains the default. LFU counts repeated slab cache hits with a saturating counter, evicts the least-frequently-used unpinned slab first, and uses oldest touch as its tie-break. Entries currently pinned by the active graph cannot be evicted. Any policy value other than `lru` or `lfu` disables cache reuse/admission; exact graph-selected source reads remain available.

This control changes cache residency only: it does not alter routing, expert weights, math, or output semantics. KILN CI runs the same tiny real-MoE prompt and token limit under LRU and LFU and requires byte-for-byte matching generated text. That is a correctness/parity check, not a performance comparison. No LFU speedup, hit-rate improvement, or RAM reduction is claimed until paired measurements on the active VM profile.

Do not conflate this live slab cache with `scripts/replay_moe_cache_trace.py`: that offline simulator groups source slabs into whole-expert fills and replays raw operator events. It does not execute the native cache policy. Both are diagnostics; only full-model measurements can establish latency, storage traffic, RSS, quality, or Phase 5 acceptance.

## I/O and cache controls

Keep queues, bytes and speculative reads bounded. A cancellation/epoch guard must prevent stale or uncommitted reads from being used. Compare synchronous buffered reads, portable asynchronous fallback and Linux io_uring under the same pinned traces/model/storage. Measure latency tails, queue depth, useful versus wasted bytes, memory contention and time actually hidden by compute. Linux-specific I/O is one implementation, not the cross-platform contract.

Treat expert caching as a variable-size admission problem. Compare transparent LRU/LFU baselines and confidence/reuse-aware options on the same byte budget and trace. Include caller-owned shared handles in physical RSS even if evicted entries leave the logical cache. Synthetic traces and simulated hit rates must remain separate from real model routing and hardware results.

## Gate 5A indexed expert-read capture

The probe samples real byte ranges from a validated `ExpertTable`; arbitrary fixed offsets are not evidence about expert reads. Build an index for the representative blob/model, then run:

```sh
kiln-bench expert-io --file /path/to/expert-blob.bin \
  --index-file /path/to/experts.index.json --block-bytes 1048576 \
  --requests 256 --runs 5 --seed 42 --json

bash scripts/run_tier0_gate5a.sh /path/to/expert-blob.bin \
  /path/to/experts.index.json [output-directory]
```

The CLI validates the index against the blob, samples sequential and seeded-random offsets within indexed experts, and clips each request to the expert's real byte range. JSON records the input paths/size, indexed range count, sampled `(layer, expert_id)` keys, request-size bounds, requested bytes, latency and throughput. The wrapper records model/blob and index SHA-256 hashes with host/toolchain provenance and runs the block-size sweep. Keep `provenance.txt` beside the JSON reports.

This is a buffered read probe. OS page cache is uncontrolled, and Linux process `read_bytes` includes readahead; neither reported throughput nor that counter is a direct cold-NVMe measurement. It does not measure inference, total RSS, useful overlap, or model quality. Use the capture only as Gate 5A input evidence, and apply the roadmap's storage/RAM/compute gate before expanding runtime integration.

**Index-format and source-layout boundary.** `run_tier0_gate5a.sh` and `kiln-bench expert-io --index-file` consume a JSON `ExpertTable` that maps each `(layer, expert_id)` to one contiguous range in the measured blob. The native `expert-export-gguf-stream-index --auto-verified` command emits a `KILN-MOE-STREAM-1` TSV of individually named projection slabs from the original single-file GGUF; that TSV is not an `ExpertTable` and must not be passed to `--index-file`. The sidecar `expert-pack-fused` workflow can produce an `ExpertTable`, but it copies the selected slabs to a new blob, so its I/O figures describe that sidecar layout rather than direct reads from the native source GGUF.

For supported **single-file** layouts, the direct-source replay tool consumes the native verified TSV index and the raw router trace, so it reads the exact tensor/expert slabs from the original GGUF without creating a sidecar. Generate both artifacts from the same pinned model and build:

```sh
MODEL=/path/to/model.gguf
OUT="phase5a-direct-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
target/release/kiln-bench expert-export-gguf-stream-index \
  --source-gguf "$MODEL" --auto-verified \
  --output-file "$OUT/native-index.tsv" --json > "$OUT/index-report.json"
KILN_MOE_ROUTER_TRACE="$OUT/router-operators.tsv" \
  target/release/kiln bench "$MODEL" --native-greedy --tokens 32 \
  --warmup 0 --runs 1 --threads 4 --batch 128 --ubatch 128 --json \
  > "$OUT/router-capture.json" 2> "$OUT/router-capture.log"
python3 scripts/capture_direct_gguf_expert_io.py "$MODEL" \
  "$OUT/native-index.tsv" "$OUT/index-report.json" "$OUT/router-operators.tsv" \
  --output "$OUT/direct-source-io.json"
```

The script preserves operator order and repeated events, caps each expert read at 64 MiB plus total replay size, records model/index/trace provenance, and refuses malformed, overlapping or out-of-file ranges. It reports page-cache-influenced file-read throughput only; it does not satisfy cold SSD, full inference, RAM, quality or Tier 0 acceptance gates. An empty trace means the model/build did not produce the expected CPU operator events and the capture must be treated as incomplete.

Current `KILN_MOE_ROUTER_TRACE` captures include `@decode <sequence> <batch-token-count>` markers before each `llama_decode` call. The marker and its route events stay contiguous while tracing, including when more than one context is active. Direct-source I/O replay still preserves every operator event. The byte-cache policy simulator uses the markers to collapse repeated tensor projections into one expert demand per decode call, batch row, layer and expert, avoiding artificial same-token cache hits. Older four-column traces remain readable, but their cache replay is explicitly labeled `legacy_operator_event` and can overcount projection reuse. The marker sequence identifies decode calls and batch rows; it is not a global conversation token ID.

The existing `scripts/capture_moe_router_phase5a.sh` now includes this direct-source capture in its evidence bundle: it emits the exact operator-trace replay for supported single-file GGUFs, or a bounded original-shard sample for split GGUFs, alongside the existing ExpertTable/sidecar probe. The direct-source artifact is named `direct-source-io.json`; `direct-source-io-status.txt` identifies the split sample interpretation.

### Byte-budgeted cache policy replay on real router traces

The native trace and verified source index can also drive a deterministic cache-policy simulation with variable expert sizes:

```sh
python3 scripts/replay_moe_cache_trace.py "$MODEL" \
  "$OUT/native-index.tsv" "$OUT/index-report.json" "$OUT/router-operators.tsv" \
  --cache-mib 64 256 512 --output "$OUT/cache-trace-policy.json"
```

The simulator groups indexed tensor slabs by `(layer, expert_id)`, uses the summed source bytes as each expert's cache-fill size, and preserves each raw operator event's order. It reports request hit rate alongside expert-byte hit rate, plus logical tensor bytes, modeled full-expert fill bytes on misses, final resident bytes and evictions for no-cache, LRU, LFU and adaptive admission. The byte-weighted rate matters when experts have different sizes; neither hit metric is a substitute for measured latency or physical I/O.

This fills a software comparison gap: the existing synthetic simulator uses fixed-size experts and generated traces, while this tool uses captured router selections and verified variable-size source ranges. The cache report identifies trace granularity and counts projection events collapsed for token-aware traces. Even with decode markers, this remains a policy simulation, not execution of the live cache inside the native graph, physical SSD traffic, latency, throughput, RSS, or Tier 0 acceptance. Use it to compare policy behavior on a pinned trace before deciding what target-hardware experiments to run.

For a supported complete **split** GGUF, `kiln-bench expert-io-split --source-gguf <first-shard.gguf> --requests 64 --max-read-mib 256 --json` reads verified fused-expert slabs from the original shard files without packing a sidecar. It is a bounded source-order sample (interleaved across shards), not a router-trace replay, block-size sweep, cold-SSD test, or end-to-end inference result. Treat each capture according to its actual layout and workload; use the preceding direct-source replay procedure for supported single-file models.

## Stop/go rule

The pinned native graph-selected expert path is already wired experimentally. Treat it as an unvalidated feasibility implementation, not as completed Gate 5A or 5D evidence. Do not declare Phase 5 complete until the exact model graph produces a reproducible end-to-end result with pinned model/runtime, sustained tokens/s, memory peak, storage bytes/token, cache/prefetch behavior, quality, and a fair baseline. If evidence fails, retain it and use the explicit mission decision process in the roadmap.
