# Phase 6 — LLaDA diffusion with CLAD

**Scope:** add a native KILN inference path for LLaDA masked diffusion using Cluster-Level Attention-Guided Parallel Decoding (CLAD). This is a separate decoding mode from autoregressive `kiln run` and Phase 5 MoE streaming.

**Active target:** LLaDA-8B on the available 2-vCPU cloud Linux VM (profile and provenance requirements in [BENCHMARKS.md](../BENCHMARKS.md)), with CLAD reaching 6 generated tokens/s on a fixed factual-prompt suite. The VM speed and quality target is not yet validated; it does not certify performance on a bare-metal laptop.

## Implementation

`kiln diffuse MODEL.gguf --prompt "..." --max-tokens 128 --steps 128 --block-length 32 --threshold 0.70 --decoder clad --json` runs the CLAD path. `--decoder confidence` selects the same model's standard greedy top-confidence/block-transfer schedule without CLAD attention filtering, for a paired quality baseline. It applies the GGUF model's chat template, fills response positions with the model mask token, and repeatedly evaluates the full non-causal sequence. Each pass proposes the top token and its probability for every position, honoring the model's `diffusion.shift_logits` metadata (llama.cpp's default is shifted when the key is absent). The C++ llama.cpp fork exposes the mean attention probabilities from LLaDA's final four layers, averaged over heads. KILN groups adjacent high-confidence proposals into spans and uses CLAD's mutual top-attention conflict matching to select spans that can be committed together.

The attention export is opt-in and graph-cache aware. It is disabled during ordinary inference and enabled by the KILN diffusion step. Models that do not expose the expected LLaDA attention map fail closed instead of silently switching to a different decoder.

The initial reference configuration is 128 generated positions, four blocks of 32, 128 total denoising steps, greedy proposals, and 0.70 confidence threshold. These are starting settings from the CLAD LLaDA evaluation recipe, not tuned Tier 0 parameters. The current CLI caps the complete prompt-plus-generation sequence at 512 tokens and returns an error when the requested sequence does not fit. Use `--prompt-file` with JSONL records containing `id` and `prompt` to process a fixed suite after loading the model once; every result is emitted as a separate JSON line containing its `case_id`.

## Acceptance protocol

Run `benchmarks/phase6/factual.jsonl` under a pinned LLaDA-8B-Instruct GGUF and tokenizer/template. `scripts/run_phase6_clad_suite.py` invokes the multi-prompt CLI so each repetition loads the model once, validates that output IDs match the suite, hashes the model and prompts, and records KILN revision/version, OS/kernel, CPU, total and available RAM, thread count, generation settings including the resolved logit-shift behavior, every output, per-prompt rate and Linux process peak RSS. First capture the baseline with `--decoder confidence --answers-jsonl results/confidence.jsonl`; then run CLAD with `--decoder clad --reference-jsonl results/confidence.jsonl --reference-model-sha256 <same GGUF SHA-256> --reference-runtime "KILN confidence decoder @ <revision>"`. The baseline and CLAD outputs must use the same model hash and IDs. This records the reference-results hash and binds the quality comparison to the same checkpoint.

For speed, report the median and range across repeated suite runs, with model load excluded from the per-prompt decode interval used by `--json`. The capture runner defaults to three runs; each run reuses one model session across all prompts. The active VM target is at least 6 generated tokens/s. Preserve the VM's two-vCPU limit in the benchmark, record swap/RSS and virtualized storage conditions, and report the result as VM-specific.

For quality, compare the CLAD answers against KILN's pinned same-model `confidence` decoder: the same GGUF, chat template, greedy top-1 token proposals and blockwise top-confidence transfer quota, with CLAD attention conflict filtering disabled. This isolates the CLAD commit-selection effect; it is not a comparison against a different autoregressive or sampling configuration. The capture reports exact normalized matches against each case's accepted answers; record the same score for vanilla, calculate the absolute percentage-point difference, and manually review every miss because exact matching is only a screening metric. Per KILN's accuracy-preservation principle, the operational Phase 6 quality gate is no more than a one percentage-point drop against that baseline. Do not report Phase 6 complete from speed alone.

The fixed suite is the implementation smoke/evidence capture set; any held-out factual evaluation should remain separate and be run after implementation freezes. No target-machine acceptance result is present yet.

## Boundaries

- Phase 6 work is proceeding under the user's explicit instruction while Phase 5 hardware acceptance remains open. This does not close Phase 3.5 or Phase 5, change their targets, or certify the 70B MoE mission.
- `kiln diffuse` is the supported Phase 6 entry point. The autoregressive REST/UI path and other diffusion architectures are not silently redirected to CLAD.
- CLAD's published results and the original Python implementation are reference material, not KILN performance or quality evidence.
- The 6 tok/s result, factual accuracy comparison, model memory footprint, and sustained VM behavior remain open. Dell and other bare-metal performance remain untested and are not inferred from VM results.
