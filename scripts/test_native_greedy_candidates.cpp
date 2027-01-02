// Regression for upstream v1.3.0 candidate-ID mapping in backend greedy.
#include "llama.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <initializer_list>

static bool check(bool restricted, bool top_k) {
    auto *ctx = ggml_init({ 4 * 1024 * 1024, nullptr, false });
    auto *graph = ggml_new_graph(ctx);
    auto *greedy = llama_sampler_init_greedy();
    auto *top = top_k ? llama_sampler_init_top_k(2) : nullptr;
    llama_sampler_data data{};
    data.logits = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    const float logits[] = { -4.0f, 0.1f, 8.0f, 1.0f };
    const int ids[] = { 37, 91, 1234, 17 };
    for (int i = 0; i < 4; ++i) ggml_set_f32_1d(data.logits, i, logits[i]);
    if (restricted) {
        data.candidates = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
        for (int i = 0; i < 4; ++i) ggml_set_i32_1d(data.candidates, i, ids[i]);
    }
    auto buft = ggml_backend_cpu_buffer_type();
    bool ok = greedy->iface->backend_init(greedy, buft, 1);
    if (top) {
        ok = ok && top->iface->backend_init(top, buft, 1);
        top->iface->backend_apply(top, ctx, graph, &data);
    }
    greedy->iface->backend_apply(greedy, ctx, graph, &data);
    ggml_build_forward_expand(graph, data.sampled);
    ok = ok && ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS;
    const int actual = ggml_get_i32_1d(data.sampled, 0);
    const int expected = restricted ? ids[2] : 2;
    if (actual != expected) {
        std::fprintf(stderr, "restricted=%d top_k=%d: expected %d got %d\n", restricted, top_k, expected, actual);
        ok = false;
    }
    if (top) llama_sampler_free(top);
    llama_sampler_free(greedy);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_cpu_init();
    bool ok = true;
    for (bool restricted : {false,true}) {
        for (bool top_k : {false,true}) ok = check(restricted,top_k) && ok;
    }
    if (ok) std::puts("4 native greedy candidate-ID graph cases passed");
    return ok ? 0 : 1;
}
