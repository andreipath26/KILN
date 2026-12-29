/* KILN kernel: PTQ1_0 ternary quantization and fused matmul (OS-03).
 *
 * Reference: OpenSet-LLM ptq1-common.h and ptq1-avx2.inc.
 *
 * PTQ1_0 block: 128 ternary weights, 28 bytes.
 *   24 bytes: qs (24 bytes * 5 trits = 120 trits)
 *    2 bytes: qh (2 bytes * 4 trits = 8 trits)
 *    2 bytes: d  (fp16 super-block scale)
 */

#ifndef KILN_PTQ1_H
#define KILN_PTQ1_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t qs[24];
    uint8_t qh[2];
    uint16_t d; /* fp16 scale */
} block_ptq1_0;

/* Reference trit decode: extract n-th trit in {0, 1, 2} from base-3 packed byte b. */
static inline uint8_t ptq1f_trit(uint8_t b, int n) {
    static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    const uint8_t v = (uint8_t)(b * pow3[n]);
    return (uint8_t)(((uint16_t)v * 3) >> 8);
}

/* Unpack block_ptq1_0 into 128 trit codes in {0, 1, 2} in element order. */
static inline void ptq1f_unpack_block(const block_ptq1_0* b, uint8_t* c) {
    int o = 0;
    for (int n = 0; n < 5; ++n) for (int m = 0;  m < 16; ++m) c[o++] = ptq1f_trit(b->qs[m], n);
    for (int n = 0; n < 5; ++n) for (int m = 16; m < 24; ++m) c[o++] = ptq1f_trit(b->qs[m], n);
    for (int n = 0; n < 4; ++n) for (int h = 0; h < 2;  ++h) c[o++] = ptq1f_trit(b->qh[h], n);
}

/* Five codes in {0, 1, 2} -> one byte whose successive decode steps reproduce them. */
static inline uint8_t ptq1f_pack5(const uint8_t* c5) {
    int q = 0;
    for (int n = 0; n < 5; ++n) q = q * 3 + c5[n];
    return (uint8_t)((q * 256 + 242) / 243);
}

/* Scalar reference row GEMM:
 * Computes dot product between a PTQ1_0 weight row and float activations.
 * weights: array of block_ptq1_0 (k / 128 blocks, k must be multiple of 128).
 * activations: float array of length k.
 * output: pointer to float result.
 * Returns 0 on success, non-zero on error.
 */
int ptq1_scalar_gemm_row(
    const block_ptq1_0* weights,
    const float* activations,
    size_t k,
    float* output
);

/* AVX2 accelerated row GEMM:
 * Uses genuine AVX2+FMA+F16C (_mm256_maddubs_epi16 + _mm256_madd_epi16)
 * for 1.58-bit ternary models without requiring AVX-512 or VNNI.
 * Returns 0 on success, non-zero on error.
 */
int ptq1_avx2_gemm_row(
    const block_ptq1_0* weights,
    const float* activations,
    size_t k,
    float* output
);

/* Multi-row scalar reference GEMM (OS-03):
 * weights: N rows of (k / 128) block_ptq1_0 blocks.
 * activations: M rows of k floats.
 * output: M rows of N floats (output[m * n + j] = dot(weights[j], activations[m])).
 * Returns 0 on success, non-zero on error.
 */
int ptq1_scalar_gemm(
    const block_ptq1_0* weights,
    const float* activations,
    size_t m,
    size_t n,
    size_t k,
    float* output
);

/* Multi-row AVX2+FMA+F16C GEMM with M=1, small-M (2..8), and tiled GEMM (M>8) paths (OS-03).
 * Falls back to ptq1_scalar_gemm on non-AVX2 targets.
 */
int ptq1_avx2_gemm(
    const block_ptq1_0* weights,
    const float* activations,
    size_t m,
    size_t n,
    size_t k,
    float* output
);

#ifdef __cplusplus
}
#endif

#endif /* KILN_PTQ1_H */
