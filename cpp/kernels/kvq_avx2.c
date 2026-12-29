/* KILN kernel: KV cache low-bit quantization (KV4, KV5, KV6) and AVX2 fallback (OS-06).
 *
 * Implements AVX2-accelerated kvq_quantize_row_avx2 and kvq_vec_dot_avx2
 * for 4-bit, 5-bit, and 6-bit KV rows, ensuring Tier 0 AVX2 hardware can
 * run compressed KV attention without hitting GGML_ABORT.
 *
 * Reference: OpenSet-LLM kernels/kvq.h and kernels/attn-fast.inc.
 */

#include "kvq.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline int kvq_valid_bits(int bits) {
    return bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

void kvq_quantize_row_scalar(const float* x, void* vy, int64_t k, int bits) {
    if (x == NULL || vy == NULL || k <= 0 || (k % 256) != 0 || !kvq_valid_bits(bits)) {
        return;
    }
    const size_t bs = kvq_block_size(bits);
    uint8_t* y = (uint8_t*)vy;

    if (bits == 8) {
        for (int64_t b = 0; b < k / 256; ++b, x += 256, y += bs) {
            float amax = 0.0f;
            for (int i = 0; i < 256; ++i) {
                float a = fabsf(x[i]);
                if (a > amax) amax = a;
            }
            const float d = amax / 127.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            memcpy(y, &d, 4);
            int8_t* qs = (int8_t*)(y + 4);
            for (int i = 0; i < 256; ++i) {
                int v = (int)roundf(x[i] * id);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                qs[i] = (int8_t)v;
            }
        }
        return;
    }

    const int nl = 1 << (bits - 1);
    const int8_t* lv = kvq_levels(bits);
    float thr[32];
    for (int t = 0; t + 1 < nl; ++t) {
        thr[t] = 0.5f * (float)(lv[t] + lv[t + 1]);
    }
    for (int64_t b = 0; b < k / 256; ++b, x += 256, y += bs) {
        float ss = 0.0f;
        for (int i = 0; i < 256; ++i) {
            ss += x[i] * x[i];
        }
        const float rms = sqrtf(ss / 256.0f);
        const float is = rms > 0.0f ? KVQ_UNIT[bits] / rms : 0.0f;
        float a[256];
        int32_t idx[256];
        for (int i = 0; i < 256; ++i) {
            a[i] = fabsf(x[i]) * is;
            idx[i] = 0;
        }
        for (int t = 0; t + 1 < nl; ++t) {
            for (int i = 0; i < 256; ++i) {
                idx[i] += (a[i] > thr[t]);
            }
        }
        float xc = 0.0f, cc = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float l = (float)lv[idx[i]];
            xc += fabsf(x[i]) * l;
            cc += l * l;
        }
        const float d = cc > 0.0f ? xc / cc : 0.0f;
        memcpy(y, &d, 4);
        uint8_t* qs = y + 4;
        memset(qs, 0, bs - 4);
        for (int i = 0; i < 256; ++i) {
            const uint32_t code = (uint32_t)idx[i] | (x[i] < 0.0f ? (uint32_t)nl : 0u);
            const int bit = i * bits, byte = bit >> 3, sh = bit & 7;
            const uint32_t v = code << sh;
            qs[byte] |= (uint8_t)v;
            if (v >> 8) {
                qs[byte + 1] |= (uint8_t)(v >> 8);
            }
        }
    }
}

int kvq_vec_dot_scalar(const void* vx, const float* y, int64_t k, int bits, float* result) {
    if (vx == NULL || y == NULL || result == NULL) return 1;
    if (k <= 0 || (k % 256) != 0) return 2;
    if (!kvq_valid_bits(bits)) return 3;

    const size_t bs = kvq_block_size(bits);
    const uint8_t* ptr = (const uint8_t*)vx;
    int8_t levels[256];
    float total = 0.0f;

    for (int64_t b = 0; b < k / 256; ++b, ptr += bs, y += 256) {
        float d;
        memcpy(&d, ptr, 4);
        const int8_t* lv;
        if (bits == 8) {
            lv = (const int8_t*)(ptr + 4);
        } else {
            kvq_unpack_scalar(ptr + 4, bits, levels);
            lv = levels;
        }
        float acc = 0.0f;
        for (int i = 0; i < 256; ++i) {
            acc += (float)lv[i] * y[i];
        }
        total += acc * d;
    }
    *result = total;
    return 0;
}

int kvq_dequant_add_scaled_scalar(const void* vx, float weight, float* out, int64_t k, int bits) {
    if (vx == NULL || out == NULL) return 1;
    if (k <= 0 || (k % 256) != 0) return 2;
    if (!kvq_valid_bits(bits)) return 3;

    const size_t bs = kvq_block_size(bits);
    const uint8_t* ptr = (const uint8_t*)vx;
    int8_t levels[256];

    for (int64_t b = 0; b < k / 256; ++b, ptr += bs, out += 256) {
        float d;
        memcpy(&d, ptr, 4);
        const float scale = d * weight;
        const int8_t* lv;
        if (bits == 8) {
            lv = (const int8_t*)(ptr + 4);
        } else {
            kvq_unpack_scalar(ptr + 4, bits, levels);
            lv = levels;
        }
        for (int i = 0; i < 256; ++i) {
            out[i] += (float)lv[i] * scale;
        }
    }
    return 0;
}

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

void kvq_quantize_row_avx2(const float* x, void* vy, int64_t k, int bits) {
    if (x == NULL || vy == NULL || k <= 0 || (k % 256) != 0 || !kvq_valid_bits(bits)) {
        return;
    }
    const size_t bs = kvq_block_size(bits);
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    uint8_t* y = (uint8_t*)vy;

    if (bits == 8) {
        const __m256i lanes = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        const __m256 cmin = _mm256_set1_ps(-127.0f);
        const __m256 cmax = _mm256_set1_ps(127.0f);
        for (int64_t b = 0; b < k / 256; ++b, x += 256, y += bs) {
            __m256 am = _mm256_setzero_ps();
            for (int i = 0; i < 256; i += 8) {
                __m256 xv = _mm256_loadu_ps(x + i);
                am = _mm256_max_ps(am, _mm256_and_ps(xv, absm));
            }
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            const float amax = _mm_cvtss_f32(m4);
            const float d = amax / 127.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            const __m256 idv = _mm256_set1_ps(id);
            memcpy(y, &d, 4);
            int8_t* qs = (int8_t*)(y + 4);
            for (int i = 0; i < 256; i += 32) {
                __m256i qi[4];
                for (int h = 0; h < 4; ++h) {
                    __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i + 8 * h), idv);
                    v = _mm256_max_ps(cmin, _mm256_min_ps(cmax, v));
                    __m256 r = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    qi[h] = _mm256_cvtps_epi32(r);
                }
                __m256i p16a = _mm256_packs_epi32(qi[0], qi[1]);
                __m256i p16b = _mm256_packs_epi32(qi[2], qi[3]);
                __m256i p8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), lanes);
                _mm256_storeu_si256((__m256i*)(qs + i), p8);
            }
        }
        return;
    }

    const int nl = 1 << (bits - 1);
    const int8_t* lv = kvq_levels(bits);
    float thr[32];
    for (int t = 0; t + 1 < nl; ++t) {
        thr[t] = 0.5f * (float)(lv[t] + lv[t + 1]);
    }

    for (int64_t b = 0; b < k / 256; ++b, x += 256, y += bs) {
        /* AVX2 sum of squares */
        __m256 ss_v = _mm256_setzero_ps();
        for (int i = 0; i < 256; i += 8) {
            __m256 xv = _mm256_loadu_ps(x + i);
            ss_v = _mm256_fmadd_ps(xv, xv, ss_v);
        }
        __m128 lo_s = _mm256_castps256_ps128(ss_v);
        __m128 hi_s = _mm256_extractf128_ps(ss_v, 1);
        __m128 s4 = _mm_add_ps(lo_s, hi_s);
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
        const float ss = _mm_cvtss_f32(s4);
        const float rms = sqrtf(ss / 256.0f);
        const float is = rms > 0.0f ? KVQ_UNIT[bits] / rms : 0.0f;
        const __m256 isv = _mm256_set1_ps(is);

        int32_t idx[256];
        for (int i = 0; i < 256; i += 8) {
            __m256 xv = _mm256_loadu_ps(x + i);
            __m256 av = _mm256_mul_ps(_mm256_and_ps(xv, absm), isv);
            __m256i iv = _mm256_setzero_si256();
            for (int t = 0; t + 1 < nl; ++t) {
                __m256 cmp = _mm256_cmp_ps(av, _mm256_set1_ps(thr[t]), _CMP_GT_OQ);
                iv = _mm256_sub_epi32(iv, _mm256_castps_si256(cmp));
            }
            _mm256_storeu_si256((__m256i*)(idx + i), iv);
        }

        float xc = 0.0f, cc = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float l = (float)lv[idx[i]];
            xc += fabsf(x[i]) * l;
            cc += l * l;
        }
        const float d = cc > 0.0f ? xc / cc : 0.0f;
        memcpy(y, &d, 4);
        uint8_t* qs = y + 4;
        memset(qs, 0, bs - 4);
        for (int i = 0; i < 256; ++i) {
            const uint32_t code = (uint32_t)idx[i] | (x[i] < 0.0f ? (uint32_t)nl : 0u);
            const int bit = i * bits, byte = bit >> 3, sh = bit & 7;
            const uint32_t v = code << sh;
            qs[byte] |= (uint8_t)v;
            if (v >> 8) {
                qs[byte + 1] |= (uint8_t)(v >> 8);
            }
        }
    }
}

int kvq_vec_dot_avx2(const void* vx, const float* y, int64_t k, int bits, float* result) {
    if (vx == NULL || y == NULL || result == NULL) return 1;
    if (k <= 0 || (k % 256) != 0) return 2;
    if (!kvq_valid_bits(bits)) return 3;

    const size_t bs = kvq_block_size(bits);
    const uint8_t* ptr = (const uint8_t*)vx;
    float total = 0.0f;

    if (bits == 8) {
        /* KV8 direct AVX2 path: 256 int8 values + f32 scale */
        for (int64_t b = 0; b < k / 256; ++b, ptr += bs, y += 256) {
            float d;
            memcpy(&d, ptr, 4);
            const int8_t* qs = (const int8_t*)(ptr + 4);
            __m256 acc_v = _mm256_setzero_ps();
            for (int i = 0; i < 256; i += 8) {
                __m128i lv8_i8 = _mm_loadl_epi64((const __m128i*)(qs + i));
                __m256i lv8_i32 = _mm256_cvtepi8_epi32(lv8_i8);
                __m256 lv8_f = _mm256_cvtepi32_ps(lv8_i32);
                __m256 yv = _mm256_loadu_ps(y + i);
                acc_v = _mm256_fmadd_ps(lv8_f, yv, acc_v);
            }
            __m128 lo_a = _mm256_castps256_ps128(acc_v);
            __m128 hi_a = _mm256_extractf128_ps(acc_v, 1);
            __m128 s4 = _mm_add_ps(lo_a, hi_a);
            s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
            float acc = _mm_cvtss_f32(s4);
            total += acc * d;
        }
        *result = total;
        return 0;
    }

    if (bits == 4) {
        /* KV4 fast path: 16-entry LUT for sign + level */
        static const int8_t lut[16] __attribute__((aligned(16))) = {
            6, 18, 30, 43, 58, 74, 95, 126,
            -6, -18, -30, -43, -58, -74, -95, -126
        };
        const __m128i lut128 = _mm_load_si128((const __m128i*)lut);
        const __m128i mask_nibble = _mm_set1_epi8(0x0F);

        for (int64_t b = 0; b < k / 256; ++b, ptr += bs, y += 256) {
            float d;
            memcpy(&d, ptr, 4);
            const uint8_t* qs = ptr + 4;
            __m256 acc_v = _mm256_setzero_ps();

            for (int i = 0; i < 256; i += 32) {
                __m128i raw = _mm_loadu_si128((const __m128i*)(qs + (i / 2)));
                __m128i lo = _mm_and_si128(raw, mask_nibble);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_nibble);
                __m128i int_lo = _mm_unpacklo_epi8(lo, hi);
                __m128i int_hi = _mm_unpackhi_epi8(lo, hi);
                __m128i lv0 = _mm_shuffle_epi8(lut128, int_lo);
                __m128i lv1 = _mm_shuffle_epi8(lut128, int_hi);

                __m256i lv0_lo = _mm256_cvtepi8_epi32(lv0);
                __m256i lv0_hi = _mm256_cvtepi8_epi32(_mm_srli_si128(lv0, 8));
                __m256i lv1_lo = _mm256_cvtepi8_epi32(lv1);
                __m256i lv1_hi = _mm256_cvtepi8_epi32(_mm_srli_si128(lv1, 8));

                acc_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lv0_lo), _mm256_loadu_ps(y + i + 0), acc_v);
                acc_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lv0_hi), _mm256_loadu_ps(y + i + 8), acc_v);
                acc_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lv1_lo), _mm256_loadu_ps(y + i + 16), acc_v);
                acc_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lv1_hi), _mm256_loadu_ps(y + i + 24), acc_v);
            }

            __m128 lo_a = _mm256_castps256_ps128(acc_v);
            __m128 hi_a = _mm256_extractf128_ps(acc_v, 1);
            __m128 s4 = _mm_add_ps(lo_a, hi_a);
            s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
            float acc = _mm_cvtss_f32(s4);
            total += acc * d;
        }
    } else {
        /* KV5 and KV6 paths */
        int8_t levels[256];
        for (int64_t b = 0; b < k / 256; ++b, ptr += bs, y += 256) {
            float d;
            memcpy(&d, ptr, 4);
            kvq_unpack_scalar(ptr + 4, bits, levels);
            __m256 acc_v = _mm256_setzero_ps();
            for (int i = 0; i < 256; i += 8) {
                __m128i lv8_i8 = _mm_loadl_epi64((const __m128i*)(levels + i));
                __m256i lv8_i32 = _mm256_cvtepi8_epi32(lv8_i8);
                __m256 lv8_f = _mm256_cvtepi32_ps(lv8_i32);
                __m256 yv = _mm256_loadu_ps(y + i);
                acc_v = _mm256_fmadd_ps(lv8_f, yv, acc_v);
            }
            __m128 lo_a = _mm256_castps256_ps128(acc_v);
            __m128 hi_a = _mm256_extractf128_ps(acc_v, 1);
            __m128 s4 = _mm_add_ps(lo_a, hi_a);
            s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
            float acc = _mm_cvtss_f32(s4);
            total += acc * d;
        }
    }

    *result = total;
    return 0;
}

int kvq_dequant_add_scaled_avx2(const void* vx, float weight, float* out, int64_t k, int bits) {
    if (vx == NULL || out == NULL) return 1;
    if (k <= 0 || (k % 256) != 0) return 2;
    if (!kvq_valid_bits(bits)) return 3;

    const size_t bs = kvq_block_size(bits);
    const uint8_t* ptr = (const uint8_t*)vx;
    int8_t levels[256];

    for (int64_t b = 0; b < k / 256; ++b, ptr += bs, out += 256) {
        float d;
        memcpy(&d, ptr, 4);
        const __m256 sv = _mm256_set1_ps(d * weight);
        const int8_t* lv;
        if (bits == 8) {
            lv = (const int8_t*)(ptr + 4);
        } else {
            kvq_unpack_scalar(ptr + 4, bits, levels);
            lv = levels;
        }
        for (int i = 0; i < 256; i += 8) {
            __m128i lv8_i8 = _mm_loadl_epi64((const __m128i*)(lv + i));
            __m256 lv8_f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lv8_i8));
            __m256 ov = _mm256_loadu_ps(out + i);
            _mm256_storeu_ps(out + i, _mm256_fmadd_ps(lv8_f, sv, ov));
        }
    }
    return 0;
}

#else

void kvq_quantize_row_avx2(const float* x, void* vy, int64_t k, int bits) {
    kvq_quantize_row_scalar(x, vy, k, bits);
}

int kvq_vec_dot_avx2(const void* vx, const float* y, int64_t k, int bits, float* result) {
    return kvq_vec_dot_scalar(vx, y, k, bits, result);
}

int kvq_dequant_add_scaled_avx2(const void* vx, float weight, float* out, int64_t k, int bits) {
    return kvq_dequant_add_scaled_scalar(vx, weight, out, k, bits);
}

#endif
