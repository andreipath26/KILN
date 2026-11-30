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

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)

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

    const int8_t* q = (const int8_t*)acts;
    const float* dy = (const float*)(acts + kpad);
    const int32_t* as = (const int32_t*)(dy + kpad / 32);

    uint8_t codes[128];
    float accf = 0.0f;
    const __m256i ones = _mm256_set1_epi16(1);

    for (int64_t b = 0; b < kpad / 32; ++b) {
        int32_t acc = 0;
        float dx = 0.0f;
        if (b * 32 < (int64_t)k) {
            int64_t block_idx = b / 4;
            int sub_idx = (int)(b % 4);
            if (sub_idx == 0) {
                ptq1f_unpack_block(weights + block_idx, codes);
            }
            __m256i vc = _mm256_loadu_si256((const __m256i*)(codes + sub_idx * 32));
            __m256i vq = _mm256_loadu_si256((const __m256i*)(q + b * 32));
            __m256i dot16 = _mm256_maddubs_epi16(vc, vq);
            __m256i dot32 = _mm256_madd_epi16(dot16, ones);

            __m128i lo = _mm256_castsi256_si128(dot32);
            __m128i hi = _mm256_extracti128_si256(dot32, 1);
            __m128i sum4 = _mm_add_epi32(lo, hi);
            sum4 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, 0x4e));
            sum4 = _mm_add_epi32(sum4, _mm_shuffle_epi32(sum4, 0xb1));
            acc = _mm_cvtsi128_si32(sum4);

            dx = _cvtsh_ss(weights[block_idx].d);
        }
        accf = fmaf((float)(acc + as[b]), dx * dy[b], accf);
    }

    if (acts != stack_buf) free(acts);
    *output = accf;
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

#endif
