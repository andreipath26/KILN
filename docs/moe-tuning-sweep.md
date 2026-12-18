# Reproducible MoE cache and CPU tuning

`scripts/sweep_moe_tuning.py` runs a controlled matrix of KILN's existing MoE benchmark settings. It varies worker threads, expert-cache capacity, and context allocation while keeping the model, prompt, batch sizes, sampler, and token count fixed. Each configuration runs in a fresh process with exact greedy sampling.

## Resource-aware automatic plan

The planner reads CPU topology plus Linux host and cgroup memory headroom. It emits a short staged matrix: thread scaling, cache sizing and context sizing are varied one at a time to keep the run practical. Candidate expert-cache capacity is capped at 25% of observed available headroom and 2 GiB; unknown memory produces a zero-cache candidate. Context candidates are conservative tiers. These are starting points, not a fit guarantee, because model-resident weights, KV, graph buffers, other processes and changing cgroup pressure also consume memory.

Inspect the plan without launching KILN:

```bash
python3 scripts/sweep_moe_tuning.py \
  --model /path/to/model.gguf \
  --out measurements/auto-plan-01 \
  --auto --plan-only
```

Run the plan against the built binary:

```bash
cargo build --release -p kiln-cli
python3 scripts/sweep_moe_tuning.py \
  --model /path/to/model.gguf \
  --out measurements/auto-sweep-01 \
  --auto --tokens 128 --runs 5 --warmup 1
```

`--auto` cannot be combined with explicit `--threads`, `--cache-mib`, or `--contexts`; use the manual commands below when controlling those values. The tuner still uses exact greedy sampling, never changes router decisions, and stops after an unsuccessful or parity-changing configuration.

Build KILN, then run a small first sweep:

```bash
cargo build --release -p kiln-cli
python3 scripts/sweep_moe_tuning.py \
  --model /path/to/Qwen3-30B-A3B-Q4_K_M.gguf \
  --out measurements/qwen3-30b-tuning-01 \
  --threads 2,4 \
  --cache-mib 0,512,1024,2048 \
  --contexts 4096 \
  --tokens 128 --runs 5 --warmup 1 --batch 128 --ubatch 64
```

For a real decode-at-depth comparison, provide the same prepared UTF-8 prompt at every setting and increase the contexts to contain it:

```bash
python3 scripts/sweep_moe_tuning.py \
  --model /path/to/Qwen3-30B-A3B-Q4_K_M.gguf \
  --out measurements/qwen3-30b-context-depth \
  --prompt-file /path/to/fixed-4096-token-prompt.txt \
  --threads 2 --cache-mib 1024 --contexts 4096,8192 \
  --tokens 128 --runs 5 --warmup 1 --batch 128 --ubatch 64
```

The prompt file should contain the intended number of tokens under the selected model's tokenizer. KILN reports the actual prompt-token count for each run. Raising `--contexts` while using a short prompt tests context allocation overhead, not attention cost at a long context depth.

Each output directory must be new. It contains model and binary hashes, host identity, the full configuration, raw JSON and stderr per run, and `summary.json` plus `summary.csv`. The summary reports median and mean decode throughput, process RSS, storage-read MiB per generated token, expert-cache telemetry, and exact generated-token hash parity against the first successful configuration. If a configuration exits unsuccessfully, later settings are marked not run so the tool does not continue blindly after a possible resource failure.

The `--cache-mib 0` setting is a no-cache control. Other values cap KILN's byte-bounded expert cache. Keep this independent from any routing approximation: this sweep uses exact greedy output, does not alter expert selection, and does not measure FP16-relative quality. A token-hash mismatch is recorded as a failure; missing hashes make the result inconclusive rather than a pass. A matching hash establishes only parity for this prompt and run, not general model quality. Cold/warm page-cache state is not reset between subprocesses, so retain that limitation when interpreting storage results.

This utility supports Phase 5 investigation; it is not a Phase 5 acceptance certificate. Acceptance still requires the roadmap's real-model correctness, memory, I/O, quality, and sustained-throughput gates on the declared hardware profile.
