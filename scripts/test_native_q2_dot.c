/* Differential test for llama.cpp v1.3.0 Q2_0 x86 dot-product port.
 * Q2_0 is type 42; this is NOT the PTQ1_0/TQ1_0 format.
 * Build against the exact native static libraries under test. */
#define _POSIX_C_SOURCE 200809L
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "quants.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint32_t rng = 0x165ca2u;
static uint32_t random_value(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void fill(block_q2_0 *x, block_q8_0 *y, int blocks, unsigned trial) {
    for (int b = 0; b < blocks; b++) {
        x[b].d = ggml_fp32_to_fp16((trial % 9 == 0) ? 0.0f : ldexpf((float)(random_value()%1024+1)/1024.0f, (int)(random_value() % 9) - 4));
        for (int i = 0; i < 16; i++)
            x[b].qs[i] = (uint8_t)random_value();
        for (int j = 0; j < 2; j++) {
            y[2*b+j].d = ggml_fp32_to_fp16(ldexpf((float)(random_value()%1024+1)/1024.0f, (int)(random_value() % 9) - 4));
            for (int i = 0; i < 32; i++) {
                int value = (int)(random_value() % 256) - 128;
                y[2*b+j].qs[i] = trial % 7 == 0 ? (i % 2 ? 127 : -128) : (int8_t)value;
            }
        }
    }
}

static double reference(const block_q2_0 *x, const block_q8_0 *y, int blocks, double *absolute_sum) {
    double sum = 0;
    *absolute_sum = 0;
    for (int b = 0; b < blocks; b++) {
        for (int k = 0; k < 64; k++) {
            int v = ((x[b].qs[k/4] >> (2*(k%4))) & 3) - 1;
            const block_q8_0 *yb = &y[2*b+k/32];
            double term = (double)v * yb->qs[k%32] * ggml_fp16_to_fp32(x[b].d) * ggml_fp16_to_fp32(yb->d);
            sum += term;
            *absolute_sum += fabs(term);
        }
    }
    return sum;
}

typedef void (*dot_fn)(int,float*,size_t,const void*,size_t,const void*,size_t,int);
static double elapsed(dot_fn fn, const block_q2_0 *x, const block_q8_0 *y, int n) {
    volatile float sink = 0.0f;
    double start = now();
    for (int i = 0; i < 20000; i++) {
        float s;
        fn(n, &s, 0, x, 0, y, 0, 1);
        sink += s;
    }
    (void)sink;
    return now() - start;
}

int main(int argc, char **argv) {
    (void)argv;
    ggml_cpu_init();
    enum { BLOCKS = 64 };
    block_q2_0 x[BLOCKS];
    block_q8_0 y[2*BLOCKS];
    const int sizes[] = {1, 2, 3, 5, 16, 63, 64};
    for (unsigned trial = 0; trial < 128; trial++) {
        for (unsigned i = 0; i < sizeof(sizes)/sizeof(sizes[0]); i++) {
            int blocks = sizes[i];
            fill(x,y,blocks,trial);
            double absolute_sum;
            double expected = reference(x,y,blocks,&absolute_sum);
            float got = 0, scalar = 0;
            ggml_vec_dot_q2_0_q8_0(blocks*64,&got,0,x,0,y,0,1);
            ggml_vec_dot_q2_0_q8_0_generic(blocks*64,&scalar,0,x,0,y,0,1);
            double tolerance = 1e-5 + 2e-6 * absolute_sum;
            if (!isfinite(got) || got != scalar || fabs(got-expected)>tolerance || fabs(scalar-expected)>tolerance) {
                fprintf(stderr,"trial %u blocks %d: optimized %.9g scalar %.9g expected %.9g\n",trial,blocks,got,scalar,expected);
                return 1;
            }
        }
    }
    puts("896 Q2_0 scalar/optimized differential cases passed");
    if (argc > 1) {
        fill(x,y,BLOCKS,1);
        for (int trial = 0; trial < 5; trial++) {
            double scalar, selected;
            if (trial % 2) {
                selected = elapsed(ggml_vec_dot_q2_0_q8_0,x,y,64*BLOCKS);
                scalar = elapsed(ggml_vec_dot_q2_0_q8_0_generic,x,y,64*BLOCKS);
            } else {
                scalar = elapsed(ggml_vec_dot_q2_0_q8_0_generic,x,y,64*BLOCKS);
                selected = elapsed(ggml_vec_dot_q2_0_q8_0,x,y,64*BLOCKS);
            }
            printf("trial=%d scalar_seconds=%.9f selected_seconds=%.9f speedup=%.3f\n",trial,scalar,selected,scalar/selected);
        }
    }
    return 0;
}
