// Run the same pinned Q2_0 model through the native selected and scalar dot paths.
// Link a second executable with -Wl,--wrap=ggml_vec_dot_q2_0_q8_0 and
// -DKILN_TEST_SCALAR. The wrapper is for qualification only.
#include "llama.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef KILN_TEST_SCALAR
static unsigned long long scalar_calls = 0;
extern "C" void ggml_vec_dot_q2_0_q8_0_generic(int, float *, size_t, const void *, size_t, const void *, size_t, int);
extern "C" void __wrap_ggml_vec_dot_q2_0_q8_0(int n, float *s, size_t bs, const void *x, size_t bx, const void *y, size_t by, int nrc) {
    // All calls use two inference threads. Count safely without changing math.
    __atomic_fetch_add(&scalar_calls, 1, __ATOMIC_RELAXED);
    ggml_vec_dot_q2_0_q8_0_generic(n,s,bs,x,bx,y,by,nrc);
}
#endif

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    const auto *vocab = llama_model_get_vocab(model);
    const char *prompts[] = {"The capital of France is", "Write a Python function to add two numbers:", "Repeat red blue red blue."};
    for (const char *prompt : prompts) {
        auto cp = llama_context_default_params();
        cp.n_ctx = 128;
        cp.n_batch = 128;
        cp.n_ubatch = 128;
        cp.n_threads = 2;
        cp.n_threads_batch = 2;
        auto *ctx = llama_init_from_model(model, cp);
        if (!ctx) return 2;
        std::vector<llama_token> ids(128);
        int n = llama_tokenize(vocab,prompt,(int)std::strlen(prompt),ids.data(),(int)ids.size(),true,false);
        if (n <= 0 || llama_decode(ctx,llama_batch_get_one(ids.data(),n)) != 0) return 2;
        for (int step=0;step<16;step++) {
            const float *logits = llama_get_logits_ith(ctx,-1);
            if (!logits) return 2;
            auto next = (llama_token)(std::max_element(logits, logits+llama_vocab_n_tokens(vocab))-logits);
            std::printf("%d ", next);
            if (llama_vocab_is_eog(vocab,next)) break;
            if (llama_decode(ctx,llama_batch_get_one(&next,1)) != 0) return 2;
        }
        std::puts("");
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
#ifdef KILN_TEST_SCALAR
    std::fprintf(stderr,"scalar Q2_0 calls: %llu\n",scalar_calls);
    if (!scalar_calls) return 3;
#endif
    return 0;
}
