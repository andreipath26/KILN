# KILN quantization policy

**Status:** Active policy record under KILN-E35. The master roadmap remains authoritative for phase status and acceptance gates.

## Policy

GGUF structural recognition, tensor decoding, backend kernel coverage, and end-to-end model compatibility are separate claims. A file that parses is not necessarily executable by the active inference backend. Format support must be stated at the level actually demonstrated: parser, tensor operation, backend, or pinned model/workload.

KILN should retain compatibility with widely used GGUF formats while developing its TQ1_0 path. Ternary is an optimization and research direction; it is not a requirement imposed on users. No quantization format may be called generally supported based only on a design draft, converter, isolated decoder, or synthetic test.

## Current evidence

| Format or layer | Evidence/status | What may be claimed |
|---|---|---|
| GGUF container | The repository has GGUF discovery and structural validation. | Structural validation only; it does not certify architecture or runtime compatibility. |
| Q4_K | README records a historical Qwen2.5-1.5B Q4_K run on the Dell Latitude 7490. | This is a historical model-level result, not a current-head benchmark or universal Q4_K support guarantee. |
| TQ1_0 | GGML type 34 uses 256-weight blocks: 48 base-3 `qs` bytes, 4 base-3 `qh` bytes, and a 16-bit scale (54 bytes total). KILN's compact internal trit stream is a separate format and must not be written as GGUF TQ1_0. | Claim standard TQ1_0 only for files using the GGML block layout; performance and quality still require their specific gates. |
| PTQ1_0 | Custom non-colliding ID 134 (`GGUF_TYPE_PTQ1_0`, outside GGML 0..42) uses 128-weight blocks: 24 `qs` bytes, 2 `qh` bytes, and a 16-bit `d` scale (28 bytes total, ~1.75 bpw). Scalar reference and AVX2+FMA+F16C GEMM implemented in `kiln-kernels` (`cpp/kernels/ptq1_avx2.c`). Never aliased to TQ1_0 (34). | Parser recognition and isolated kernel/differential tests only; end-to-end Bonsai-2-27B model load/inference still requires pinned model evidence. |
| Other GGUF tensor types | Support depends on the pinned parser, tensor operations, and backend path. | Do not claim broad support without a verified support matrix and model-level evidence. |

The roadmap records measured and historical results with their conditions. Re-run the pinned Phase 3.5 benchmark before using old rates as current performance.

## Adding or changing a format

Before declaring a format supported, document:

1. GGUF type ID, block layout, alignment, effective bits/weight, scales and metadata.
2. Parser and validation behavior, including malformed/truncated input handling.
3. Implemented decode and compute operations, supported backends, and fallback behavior.
4. Differential correctness against a pinned reference implementation and representative tensors.
5. At least one pinned real-model load/inference result, with quality and performance reported separately.
6. Licensing/provenance and whether conversion is required.

Keep exact execution and lossy/approximate changes distinct. Any loss of precision or route substitution requires an explicit quality budget and evaluation. Never infer runtime performance from nominal bits per parameter alone.
