/* KILN kernel: PTQ1_0 genuine non-VNNI AVX2 ternary kernel (OS-03).
 *
 * Implements AVX2+FMA+F16C ternary GEMM using _mm256_maddubs_epi16 and
 * _mm256_madd_epi16 for 1.58-bit ternary models without requiring AVX-512
 * or VNNI, matching Dell Latitude 7490 (i7-8650U).
 *
 * Reference: OpenSet-LLM kernels/ptq1-common.h and kernels/ptq1-avx2.inc.
 */

#include "ptq1.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define KILN_FP16_TO_FP32(h) _cvtsh_ss(h)
#define KILN_FP32_TO_FP16(f) _cvtss_sh((f), 0)
#else
static inline float kiln_half_to_float(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h & 0x7C00) >> 10;
    uint32_t mant = (h & 0x03FF) << 13;
    if (exp == 0x1F) {
        exp = 0xFF;
    } else if (exp != 0) {
        exp += (127 - 15);
    } else if (mant != 0) {
        while ((mant & 0x00800000) == 0) {
            mant <<= 1;
            exp--;
        }
        exp++;
        mant &= ~0x00800000;
        exp += (127 - 15);
    }
    uint32_t res = sign | (exp << 23) | mant;
    float f;
    memcpy(&f, &res, sizeof(f));
    return f;
}

static inline uint16_t kiln_float_to_half(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFF;
    if (exp <= 0) {
        return (uint16_t)sign;
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00);
    }
    return (uint16_t)(sign | (exp << 10) | (mant >> 13));
}
#define KILN_FP16_TO_FP32(h) kiln_half_to_float(h)
#define KILN_FP32_TO_FP16(f) kiln_float_to_half(f)
#endif

#define PTQ1P_KPAD 160

static void ptq1_quantize_col_scalar(const float* x, int64_t k, int64_t kpad, uint8_t* out, int neg_asum) {
    int8_t* q = (int8_t*)out;
    float* dy = (float*)(out + kpad);
    int32_t* asum = (int32_t*)(dy + kpad / 32);

    memset(q + k, 0, (size_t)(kpad - k));
    for (int64_t b = k / 32; b < kpad / 32; ++b) {
        dy[b] = 0.0f;
        asum[b] = 0;
    }

    for (int64_t b = 0; b < k / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = fmaxf(amax, fabsf(x[b * 32 + j]));
        }
        const float d = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        int s = 0;
        for (int j = 0; j < 32; ++j) {
            const int v = (int)roundf(x[b * 32 + j] * id);
            q[b * 32 + j] = (int8_t)v;
            s += v;
        }
        dy[b] = KILN_FP16_TO_FP32(KILN_FP32_TO_FP16(d));
        asum[b] = neg_asum ? -s : s;
    }
}

int ptq1_scalar_gemm_row(
    const block_ptq1_0* weights,
    const float* activations,
    size_t k,
    float* output
) {
    if (weights == NULL || activations == NULL || output == NULL) return 1;
    if (k == 0) {
        *output = 0.0f;
        return 0;
    }
    if ((k % 128) != 0) return 2;

    int64_t kpad = (int64_t)((k + PTQ1P_KPAD - 1) / PTQ1P_KPAD * PTQ1P_KPAD);
    size_t act_bytes = (size_t)(kpad + (kpad / 32) * (int64_t)sizeof(float) + (kpad / 32) * (int64_t)sizeof(int32_t));

    uint8_t stack_buf[4096];
    uint8_t* acts = (act_bytes <= sizeof(stack_buf)) ? stack_buf : (uint8_t*)malloc(act_bytes);
    if (acts == NULL) return 3;

    ptq1_quantize_col_scalar(activations, (int64_t)k, kpad, acts, 1);

    const int8_t* q = (const int8_t*)acts;
    const float* dy = (const float*)(acts + kpad);
    const int32_t* as = (const int32_t*)(dy + kpad / 32);

    uint8_t codes[128];
    float accf = 0.0f;

    for (int64_t b = 0; b < kpad / 32; ++b) {
        int32_t acc = 0;
        float dx = 0.0f;
        if (b * 32 < (int64_t)k) {
            int64_t block_idx = b / 4;
            if ((b % 4) == 0) {
                ptq1f_unpack_block(weights + block_idx, codes);
            }
            int sub_idx = (int)(b % 4);
            for (int j = 0; j < 32; ++j) {
                acc += (int32_t)codes[sub_idx * 32 + j] * (int32_t)q[b * 32 + j];
            }
            dx = KILN_FP16_TO_FP32(weights[block_idx].d);
        }
        accf = fmaf((float)(acc + as[b]), dx * dy[b], accf);
    }

    if (acts != stack_buf) free(acts);
    *output = accf;
    return 0;
}

static float ptq1_scalar_dot_quantized(
    const block_ptq1_0* weights_row,
    const uint8_t* acts,
    size_t k,
    int64_t kpad
) {
    const int8_t* q = (const int8_t*)acts;
    const float* dy = (const float*)(acts + kpad);
    const int32_t* as = (const int32_t*)(dy + kpad / 32);

    uint8_t codes[128];
    float accf = 0.0f;

    for (int64_t b = 0; b < kpad / 32; ++b) {
        int32_t acc = 0;
        float dx = 0.0f;
        if (b * 32 < (int64_t)k) {
            int64_t block_idx = b / 4;
            if ((b % 4) == 0) {
                ptq1f_unpack_block(weights_row + block_idx, codes);
            }
            int sub_idx = (int)(b % 4);
            for (int j = 0; j < 32; ++j) {
                acc += (int32_t)codes[sub_idx * 32 + j] * (int32_t)q[b * 32 + j];
            }
            dx = KILN_FP16_TO_FP32(weights_row[block_idx].d);
        }
        accf = fmaf((float)(acc + as[b]), dx * dy[b], accf);
    }
    return accf;
}

int ptq1_scalar_gemm(
    const block_ptq1_0* weights,
    const float* activations,
    size_t m,
    size_t n,
    size_t k,
    float* output
) {
    if (m == 0 || n == 0) return 0;
    if (weights == NULL || activations == NULL || output == NULL) return 1;
    if (k == 0) {
        memset(output, 0, m * n * sizeof(float));
        return 0;
    }
    if ((k % 128) != 0) return 2;

    int64_t kpad = (int64_t)((k + PTQ1P_KPAD - 1) / PTQ1P_KPAD * PTQ1P_KPAD);
    size_t act_bytes = (size_t)(kpad + (kpad / 32) * (int64_t)sizeof(float) + (kpad / 32) * (int64_t)sizeof(int32_t));
    size_t blocks_per_row = k / 128;

    uint8_t stack_buf[4096];
    uint8_t* acts = (act_bytes <= sizeof(stack_buf)) ? stack_buf : (uint8_t*)malloc(act_bytes);
    if (acts == NULL) return 3;

    for (size_t i = 0; i < m; ++i) {
        ptq1_quantize_col_scalar(activations + i * k, (int64_t)k, kpad, acts, 1);
        for (size_t j = 0; j < n; ++j) {
            output[i * n + j] = ptq1_scalar_dot_quantized(
                weights + j * blocks_per_row, acts, k, kpad);
        }
    }

    if (acts != stack_buf) free(acts);
    return 0;
}

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)

/* Genuine AVX2 SIMD register trit decode for 128 weights in block_ptq1_0:
 * Extracts base-3 trits in {0, 1, 2} into 4x __m256i (32 bytes each) matching
 * ptq1f_unpack_block element order.
 */
static inline void ptq1_unpack_block_avx2_regs(const block_ptq1_0* b, __m256i out[4]) {
    const __m256i mask_ff = _mm256_set1_epi16(0x00FF);
    const __m256i c3 = _mm256_set1_epi16(3);
    const __m256i p1 = _mm256_set1_epi16(1);
    const __m256i p3 = _mm256_set1_epi16(3);
    const __m256i p9 = _mm256_set1_epi16(9);
    const __m256i p27 = _mm256_set1_epi16(27);
    const __m256i p81 = _mm256_set1_epi16(81);

    /* qs[0..15]: 16 bytes -> 5 trits each = 80 trits. */
    const __m256i qs0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)b->qs));
    /* qs[16..23] + qh[0..1]: 10 bytes -> pad upper 6 bytes. */
    uint8_t tail16[16];
    memcpy(tail16, b->qs + 16, 10);
    memset(tail16 + 10, 0, 6);
    const __m256i qs1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)tail16));

    #define DECODE_16(vec16, powv) \
        _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_and_si256(_mm256_mullo_epi16((vec16), (powv)), mask_ff), c3), 8)

    __m256i t0 = DECODE_16(qs0, p1);
    __m256i t1 = DECODE_16(qs0, p3);
    __m256i t2 = DECODE_16(qs0, p9);
    __m256i t3 = DECODE_16(qs0, p27);
    __m256i t4 = DECODE_16(qs0, p81);

    __m256i u0 = DECODE_16(qs1, p1);
    __m256i u1 = DECODE_16(qs1, p3);
    __m256i u2 = DECODE_16(qs1, p9);
    __m256i u3 = DECODE_16(qs1, p27);
    __m256i u4 = DECODE_16(qs1, p81);

    #undef DECODE_16

    uint8_t codes[128];
    /* Store 16-byte chunks into codes[128] via packus (low 16 bytes of each pack). */
    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packus_epi16(t0, t1), 0xD8);
    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packus_epi16(t2, t3), 0xD8);
    _mm256_storeu_si256((__m256i*)(codes + 0), p01);
    _mm256_storeu_si256((__m256i*)(codes + 32), p23);

    __m128i t4_lo = _mm_packus_epi16(_mm256_castsi256_si128(t4), _mm256_extracti128_si256(t4, 1));
    _mm_storeu_si128((__m128i*)(codes + 64), t4_lo);

    /* u0..u4 have 8 bytes from qs[16..23] followed by 2 bytes from qh[0..1]. */
    __m128i u0_8 = _mm_packus_epi16(_mm256_castsi256_si128(u0), _mm256_extracti128_si256(u0, 1));
    __m128i u1_8 = _mm_packus_epi16(_mm256_castsi256_si128(u1), _mm256_extracti128_si256(u1, 1));
    __m128i u2_8 = _mm_packus_epi16(_mm256_castsi256_si128(u2), _mm256_extracti128_si256(u2, 1));
    __m128i u3_8 = _mm_packus_epi16(_mm256_castsi256_si128(u3), _mm256_extracti128_si256(u3, 1));
    __m128i u4_8 = _mm_packus_epi16(_mm256_castsi256_si128(u4), _mm256_extracti128_si256(u4, 1));

    _mm_storel_epi64((__m128i*)(codes + 80), u0_8);
    _mm_storel_epi64((__m128i*)(codes + 88), u1_8);
    _mm_storel_epi64((__m128i*)(codes + 96), u2_8);
    _mm_storel_epi64((__m128i*)(codes + 104), u3_8);
    _mm_storel_epi64((__m128i*)(codes + 112), u4_8);

    /* Extract 2 bytes each from bytes 8..9 of u0_8..u3_8 for qh[0..1] (8 trits). */
    uint16_t qh0 = (uint16_t)_mm_extract_epi16(u0_8, 4);
    uint16_t qh1 = (uint16_t)_mm_extract_epi16(u1_8, 4);
    uint16_t qh2 = (uint16_t)_mm_extract_epi16(u2_8, 4);
    uint16_t qh3 = (uint16_t)_mm_extract_epi16(u3_8, 4);
    memcpy(codes + 120, &qh0, 2);
    memcpy(codes + 122, &qh1, 2);
    memcpy(codes + 124, &qh2, 2);
    memcpy(codes + 126, &qh3, 2);

    out[0] = _mm256_loadu_si256((const __m256i*)(codes + 0));
    out[1] = _mm256_loadu_si256((const __m256i*)(codes + 32));
    out[2] = _mm256_loadu_si256((const __m256i*)(codes + 64));
    out[3] = _mm256_loadu_si256((const __m256i*)(codes + 96));
}

static void ptq1_quantize_col_avx2(const float* x, int64_t k, int64_t kpad, uint8_t* out, int neg_asum) {
    int8_t* q = (int8_t*)out;
    float* dy = (float*)(out + kpad);
    int32_t* asum = (int32_t*)(dy + kpad / 32);

    memset(q + k, 0, (size_t)(kpad - k));
    for (int64_t b = k / 32; b < kpad / 32; ++b) {
        dy[b] = 0.0f;
        asum[b] = 0;
    }

    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 mone = _mm256_set1_ps(-1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i lanes = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for (int64_t b = 0; b < k / 32; ++b) {
        __m256 xv[4], am = zero;
        for (int h = 0; h < 4; ++h) {
            xv[h] = _mm256_loadu_ps(x + b * 32 + 8 * h);
            am = _mm256_max_ps(am, _mm256_and_ps(xv[h], absm));
        }
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float amax = _mm_cvtss_f32(m4);
        const float d = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        const __m256 idv = _mm256_set1_ps(id);

        __m256i qi[4], sv = _mm256_setzero_si256();
        for (int h = 0; h < 4; ++h) {
            const __m256 v = _mm256_mul_ps(xv[h], idv);
            const __m256 r = _mm256_round_ps(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            const __m256 away = _mm256_cmp_ps(_mm256_and_ps(_mm256_sub_ps(v, r), absm), half, _CMP_GE_OQ);
            const __m256 sg = _mm256_blendv_ps(one, mone, _mm256_cmp_ps(v, zero, _CMP_LT_OQ));
            qi[h] = _mm256_cvttps_epi32(_mm256_add_ps(r, _mm256_and_ps(away, sg)));
            sv = _mm256_add_epi32(sv, qi[h]);
        }
        const __m256i p16a = _mm256_packs_epi32(qi[0], qi[1]);
        const __m256i p16b = _mm256_packs_epi32(qi[2], qi[3]);
        const __m256i p8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), lanes);
        _mm256_storeu_si256((__m256i*)(q + b * 32), p8);

        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sv), _mm256_extracti128_si256(sv, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xb1));
        const int s = _mm_cvtsi128_si32(s4);
        dy[b] = _cvtsh_ss(_cvtss_sh(d, 0));
        asum[b] = neg_asum ? -s : s;
    }
}

static inline int32_t ptq1_hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum4 = _mm_add_epi32(lo, hi);
    sum4 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, 0x4e));
    sum4 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, 0xb1));
    return _mm_cvtsi128_si32(sum4);
}

static float ptq1_avx2_dot_quantized(
    const block_ptq1_0* weights_row,
    const uint8_t* acts,
    size_t k,
    int64_t kpad
) {
    const int8_t* q = (const int8_t*)acts;
    const float* dy = (const float*)(acts + kpad);
    const int32_t* as = (const int32_t*)(dy + kpad / 32);

    __m256i vc[4];
    float accf = 0.0f;
    const __m256i ones = _mm256_set1_epi16(1);

    for (int64_t b = 0; b < kpad / 32; ++b) {
        int32_t acc = 0;
        float dx = 0.0f;
        if (b * 32 < (int64_t)k) {
            int64_t block_idx = b / 4;
            int sub_idx = (int)(b % 4);
            if (sub_idx == 0) {
                if (block_idx + 1 < (int64_t)(k / 128)) {
                    _mm_prefetch((const char*)(weights_row + block_idx + 1), _MM_HINT_T0);
                }
                ptq1_unpack_block_avx2_regs(weights_row + block_idx, vc);
            }
            __m256i vq = _mm256_loadu_si256((const __m256i*)(q + b * 32));
            __m256i dot16 = _mm256_maddubs_epi16(vc[sub_idx], vq);
            __m256i dot32 = _mm256_madd_epi16(dot16, ones);
            acc = ptq1_hsum_epi32(dot32);
            dx = _cvtsh_ss(weights_row[block_idx].d);
        }
        accf = fmaf((float)(acc + as[b]), dx * dy[b], accf);
    }
    return accf;
}

/* Tile kernel: reuses unpacked weight trits across up to 8 quantized activation rows (small-M / GEMM). */
static void ptq1_avx2_dot_tile(
    const block_ptq1_0* weights_row,
    const uint8_t* const* acts_tile,
    size_t tile_m,
    size_t k,
    int64_t kpad,
    float* out_tile
) {
    float accf[8] = {0};
    __m256i vc[4];
    const __m256i ones = _mm256_set1_epi16(1);
    size_t blocks = k / 128;

    for (size_t blk = 0; blk < blocks; ++blk) {
        if (blk + 1 < blocks) {
            _mm_prefetch((const char*)(weights_row + blk + 1), _MM_HINT_T0);
        }
        ptq1_unpack_block_avx2_regs(weights_row + blk, vc);
        float dx = _cvtsh_ss(weights_row[blk].d);

        for (size_t m_idx = 0; m_idx < tile_m; ++m_idx) {
            const uint8_t* acts = acts_tile[m_idx];
            const int8_t* q = (const int8_t*)acts;
            const float* dy = (const float*)(acts + kpad);
            const int32_t* as = (const int32_t*)(dy + kpad / 32);

            float row_acc = accf[m_idx];
            for (int sub = 0; sub < 4; ++sub) {
                int64_t b = (int64_t)(blk * 4 + (size_t)sub);
                __m256i vq = _mm256_loadu_si256((const __m256i*)(q + b * 32));
                __m256i dot16 = _mm256_maddubs_epi16(vc[sub], vq);
                __m256i dot32 = _mm256_madd_epi16(dot16, ones);
                int32_t acc = ptq1_hsum_epi32(dot32);
                row_acc = fmaf((float)(acc + as[b]), dx * dy[b], row_acc);
            }
            accf[m_idx] = row_acc;
        }
    }

    for (size_t m_idx = 0; m_idx < tile_m; ++m_idx) {
        out_tile[m_idx] = accf[m_idx];
    }
}

int ptq1_avx2_gemm_row(
    const block_ptq1_0* weights,
    const float* activations,
    size_t k,
    float* output
) {
    if (weights == NULL || activations == NULL || output == NULL) return 1;
    if (k == 0) {
        *output = 0.0f;
        return 0;
    }
    if ((k % 128) != 0) return 2;

    int64_t kpad = (int64_t)((k + PTQ1P_KPAD - 1) / PTQ1P_KPAD * PTQ1P_KPAD);
    size_t act_bytes = (size_t)(kpad + (kpad / 32) * (int64_t)sizeof(float) + (kpad / 32) * (int64_t)sizeof(int32_t));

    uint8_t stack_buf[4096];
    uint8_t* acts = (act_bytes <= sizeof(stack_buf)) ? stack_buf : (uint8_t*)malloc(act_bytes);
    if (acts == NULL) return 3;

    ptq1_quantize_col_avx2(activations, (int64_t)k, kpad, acts, 1);
    *output = ptq1_avx2_dot_quantized(weights, acts, k, kpad);

    if (acts != stack_buf) free(acts);
    return 0;
}

int ptq1_avx2_gemm(
    const block_ptq1_0* weights,
    const float* activations,
    size_t m,
    size_t n,
    size_t k,
    float* output
) {
    if (m == 0 || n == 0) return 0;
    if (weights == NULL || activations == NULL || output == NULL) return 1;
    if (k == 0) {
        memset(output, 0, m * n * sizeof(float));
        return 0;
    }
    if ((k % 128) != 0) return 2;

    int64_t kpad = (int64_t)((k + PTQ1P_KPAD - 1) / PTQ1P_KPAD * PTQ1P_KPAD);
    size_t act_bytes = (size_t)(kpad + (kpad / 32) * (int64_t)sizeof(float) + (kpad / 32) * (int64_t)sizeof(int32_t));
    size_t blocks_per_row = k / 128;

    /* M = 1 fast path (single decode step). */
    if (m == 1) {
        uint8_t stack_buf[4096];
        uint8_t* acts = (act_bytes <= sizeof(stack_buf)) ? stack_buf : (uint8_t*)malloc(act_bytes);
        if (acts == NULL) return 3;
        ptq1_quantize_col_avx2(activations, (int64_t)k, kpad, acts, 1);
        for (size_t j = 0; j < n; ++j) {
            if (j + 1 < n) {
                _mm_prefetch((const char*)(weights + (j + 1) * blocks_per_row), _MM_HINT_T0);
            }
            output[j] = ptq1_avx2_dot_quantized(weights + j * blocks_per_row, acts, k, kpad);
        }
        if (acts != stack_buf) free(acts);
        return 0;
    }

    /* Small-M (2..8) and tiled GEMM (M > 8) path: process 8 activation rows per tile. */
    uint8_t* acts_pool = (uint8_t*)malloc(8 * act_bytes);
    if (acts_pool == NULL) return 3;

    for (size_t m0 = 0; m0 < m; m0 += 8) {
        size_t tile_m = (m - m0 < 8) ? (m - m0) : 8;
        const uint8_t* acts_tile[8];
        for (size_t t = 0; t < tile_m; ++t) {
            uint8_t* dst = acts_pool + t * act_bytes;
            ptq1_quantize_col_avx2(activations + (m0 + t) * k, (int64_t)k, kpad, dst, 1);
            acts_tile[t] = dst;
        }
        for (size_t j = 0; j < n; ++j) {
            if (j + 1 < n) {
                _mm_prefetch((const char*)(weights + (j + 1) * blocks_per_row), _MM_HINT_T0);
            }
            float out_tile[8];
            ptq1_avx2_dot_tile(
                weights + j * blocks_per_row,
                acts_tile,
                tile_m,
                k,
                kpad,
                out_tile
            );
            for (size_t t = 0; t < tile_m; ++t) {
                output[(m0 + t) * n + j] = out_tile[t];
            }
        }
    }

    free(acts_pool);
    return 0;
}

#else

int ptq1_avx2_gemm_row(
    const block_ptq1_0* weights,
    const float* activations,
    size_t k,
    float* output
) {
    /* Fallback on platforms without AVX2+FMA+F16C */
    return ptq1_scalar_gemm_row(weights, activations, k, output);
}

int ptq1_avx2_gemm(
    const block_ptq1_0* weights,
    const float* activations,
    size_t m,
    size_t n,
    size_t k,
    float* output
) {
    /* Fallback on platforms without AVX2+FMA+F16C */
    return ptq1_scalar_gemm(weights, activations, m, n, k, output);
}

#endif
