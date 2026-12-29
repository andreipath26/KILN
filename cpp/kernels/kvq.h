/* KILN kernel: KV cache low-bit quantization (KV4, KV5, KV6) and AVX2 fallback (OS-06).
 *
 * Implements Lloyd-Max unit Gaussian quantized KV cache rows:
 *   - KV4: 4-bit, 132 bytes per 256 values (4-byte f32 gain + 128 bytes codes)
 *   - KV5: 5-bit, 164 bytes per 256 values (4-byte f32 gain + 160 bytes codes)
 *   - KV6: 6-bit, 196 bytes per 256 values (4-byte f32 gain + 192 bytes codes)
 *
 * Reference: OpenSet-LLM kernels/kvq.h and kernels/attn-fast.inc.
 */

#ifndef KILN_KVQ_H
#define KILN_KVQ_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Lloyd-Max unit Gaussian levels, rounded to int8 */
static const int8_t KVQ_LV4[8]  = { 6, 18, 30, 43, 58, 74, 95, 126 };
static const int8_t KVQ_LV5[16] = { 3, 8, 13, 18, 23, 28, 34, 40, 46, 53, 60, 68, 77, 88, 102, 124 };
static const int8_t KVQ_LV6[32] = {
    1, 3, 6, 8, 10, 12, 15, 17, 19, 22, 24, 27, 29, 32, 34, 37,
    40, 43, 46, 49, 52, 55, 59, 63, 67, 72, 77, 83, 89, 97, 108, 125
};

/* Level units per sigma */
static const float KVQ_UNIT[7] = { 0, 0, 0, 0, 46.0f, 37.81f, 33.68f };

static inline const int8_t* kvq_levels(int bits) {
    return bits == 4 ? KVQ_LV4 : bits == 5 ? KVQ_LV5 : KVQ_LV6;
}

static inline size_t kvq_block_size(int bits) {
    return 4 + 32 * (size_t)bits;
}

/* Scalar unpacker: unpacks 256 b-bit codes into 256 int8 levels. Returns sum of levels. */
static inline int32_t kvq_unpack_scalar(const uint8_t* qs, int bits, int8_t* out) {
    const int nl = 1 << (bits - 1);
    const int8_t* lv = kvq_levels(bits);
    int32_t s = 0;
    for (int i = 0; i < 256; ++i) {
        const int bit = i * bits, byte = bit >> 3, sh = bit & 7;
        const uint32_t w = (uint32_t)qs[byte] | (byte + 1 < 32 * bits ? (uint32_t)qs[byte + 1] << 8 : 0u);
        const int c = (int)((w >> sh) & ((1u << bits) - 1));
        out[i] = (int8_t)(c < nl ? lv[c] : -lv[c - nl]);
        s += out[i];
    }
    return s;
}

/* Quantize k floats (multiple of 256) into KV row vy (bits = 4, 5, 6, 8) using scalar path. */
void kvq_quantize_row_scalar(const float* x, void* vy, int64_t k, int bits);

/* Dot product of quantized KV row vx (gain + codes) with float vector y using scalar path. */
int kvq_vec_dot_scalar(const void* vx, const float* y, int64_t k, int bits, float* result);

/* Accumulate weight * dequant(vx) into float out[k] using scalar path (for fused attention V). */
int kvq_dequant_add_scaled_scalar(const void* vx, float weight, float* out, int64_t k, int bits);

/* Quantize k floats into KV row vy (bits = 4, 5, 6, 8) using AVX2. */
void kvq_quantize_row_avx2(const float* x, void* vy, int64_t k, int bits);

/* Dot product of quantized KV row vx with float vector y using AVX2. */
int kvq_vec_dot_avx2(const void* vx, const float* y, int64_t k, int bits, float* result);

/* Accumulate weight * dequant(vx) into float out[k] using AVX2 (for fused attention V). */
int kvq_dequant_add_scaled_avx2(const void* vx, float weight, float* out, int64_t k, int bits);

#ifdef __cplusplus
}
#endif

#endif /* KILN_KVQ_H */
