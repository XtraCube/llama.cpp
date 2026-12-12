// bench-mmvq: benchmark Qwen4-shaped batch-1 matmuls on the CUDA backend.
// Times the same kernels the decode path uses: dense MUL_MAT and MoE MUL_MAT_ID
// at the shapes Qwen4-35B-A3B actually runs (hidden 2048, expert inter 512,
// 256 experts, 9 selected, vocab 248320).
//
// Usage: bench-mmvq [filter]   (filter = substring of case name)
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct bench_case {
    const char * name;
    ggml_type    type;
    int64_t      k;        // input dim
    int64_t      n;        // output dim per expert
    int64_t      n_mats;   // 0 = dense MUL_MAT, otherwise number of experts
    int64_t      n_used;   // experts selected per token (MUL_MAT_ID)
    int64_t      n_tokens; // batch
};

static const std::vector<bench_case> cases = {
    // dense projections, batch 1
    { "dense_q8_0_2048x2048",   GGML_TYPE_Q8_0,   2048,   2048,   0, 0, 1 },
    { "dense_q4_k_2048x2048",  GGML_TYPE_Q4_K,   2048,   2048,   0, 0, 1 },
    { "dense_q5_k_2048x2048",  GGML_TYPE_Q5_K,   2048,   2048,   0, 0, 1 },
    { "dense_q6_k_2048x2048",  GGML_TYPE_Q6_K,   2048,   2048,   0, 0, 1 },
    { "dense_iq4_xs_2048x2048", GGML_TYPE_IQ4_XS, 2048,  2048,   0, 0, 1 },
    { "dense_q8_0_2048x1024",  GGML_TYPE_Q8_0,   2048,   1024,   0, 0, 1 },
    { "dense_iq4_xs_512x2048", GGML_TYPE_IQ4_XS,  512,   2048,   0, 0, 1 },
    { "dense_q6_k_lmhead",     GGML_TYPE_Q6_K,   2048, 248320,   0, 0, 1 },
    // DeltaNet fused qkv: hidden 2048 -> 16*128 k + 16*128 q + 32*128 v
    { "dense_q5_k_2048x8192",  GGML_TYPE_Q5_K,   2048,   8192,   0, 0, 1 },
    // MoE experts, batch 1 decode, 9 of 256 selected, one per quant type to compare kernels
    { "moe_iq4_xs_down_b1",    GGML_TYPE_IQ4_XS,  512,   2048, 256, 9, 1 },
    { "moe_iq4_xs_up_b1",      GGML_TYPE_IQ4_XS, 2048,    512, 256, 9, 1 },
    { "moe_q8_0_down_b1",      GGML_TYPE_Q8_0,    512,   2048, 256, 9, 1 },
    { "moe_q4_k_down_b1",      GGML_TYPE_Q4_K,    512,   2048, 256, 9, 1 },
    { "moe_q4_k_up_b1",        GGML_TYPE_Q4_K,   2048,    512, 256, 9, 1 },
    { "moe_q5_k_down_b1",      GGML_TYPE_Q5_K,    512,   2048, 256, 9, 1 },
    { "moe_q6_k_down_b1",      GGML_TYPE_Q6_K,    512,   2048, 256, 9, 1 },
    { "moe_iq4_nl_down_b1",    GGML_TYPE_IQ4_NL,  512,   2048, 256, 9, 1 },
    { "moe_iq3_s_down_b1",     GGML_TYPE_IQ3_S,   512,   2048, 256, 9, 1 },
    // MTP-style verify, 4 tokens per pass
    { "moe_iq4_xs_down_b4",    GGML_TYPE_IQ4_XS,  512,   2048, 256, 9, 4 },
};

static void fill_random_bytes(void * data, size_t nbytes) {
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> dist(0, 255);
    auto * p = (uint8_t *) data;
    for (size_t i = 0; i < nbytes; i++) {
        p[i] = (uint8_t) dist(rng);
    }
}

static void fill_uniform_f32(void * data, size_t n) {
    std::mt19937 rng(5678);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto * p = (float *) data;
    for (size_t i = 0; i < n; i++) {
        p[i] = dist(rng);
    }
}

// distinct expert ids per token
static void fill_ids(int32_t * ids, int64_t n_used, int64_t n_tokens, int64_t n_mats) {
    std::mt19937 rng(9012);
    for (int64_t t = 0; t < n_tokens; t++) {
        std::vector<int64_t> pool(n_mats);
        for (int64_t i = 0; i < n_mats; i++) {
            pool[i] = i;
        }
        for (int64_t i = 0; i < n_mats; i++) {
            std::swap(pool[i], pool[std::uniform_int_distribution<int64_t>(0, (int64_t) pool.size() - 1)(rng)]);
        }
        for (int64_t u = 0; u < n_used; u++) {
            ids[t * n_used + u] = (int32_t) pool[u];
        }
    }
}

static double bench_case(ggml_backend_t backend, const bench_case & c, double * gbps_out) {
    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(8192, false),
        /* .mem_base = */ NULL,
        /* .no_alloc = */ true,
    };

    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        fprintf(stderr, "%s: ggml_init failed\n", c.name);
        return -1.0;
    }

    ggml_tensor * w;
    ggml_tensor * x;
    ggml_tensor * ids = NULL;
    ggml_tensor * out;

    if (c.n_mats == 0) {
        w   = ggml_new_tensor_2d(ctx, c.type, c.k, c.n);
        x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, c.n_tokens);
        out = ggml_mul_mat(ctx, w, x);
    } else {
        w   = ggml_new_tensor_3d(ctx, c.type, c.k, c.n, c.n_mats);
        x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.k, 1, c.n_tokens);
        ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_used, c.n_tokens);
        out = ggml_mul_mat_id(ctx, w, x, ids);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "%s: buffer alloc failed\n", c.name);
        ggml_free(ctx);
        return -1.0;
    }

    // weights: random bytes are fine for timing, values do not affect kernel duration
    std::vector<uint8_t> host(w->nb[0] * w->ne[1] * w->ne[2] * w->ne[3]);
    fill_random_bytes(host.data(), host.size());
    ggml_backend_tensor_set(w, host.data(), 0, host.size());

    std::vector<float> xh(ggml_nelements(x));
    fill_uniform_f32(xh.data(), xh.size());
    ggml_backend_tensor_set(x, xh.data(), 0, xh.size() * sizeof(float));

    if (ids) {
        std::vector<int32_t> idsh(c.n_used * c.n_tokens);
        fill_ids(idsh.data(), c.n_used, c.n_tokens, c.n_mats);
        ggml_backend_tensor_set(ids, idsh.data(), 0, idsh.size() * sizeof(int32_t));
    }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 8192, false);
    ggml_build_forward_expand(gf, out);

    // bytes read per op: all weights for dense, selected experts only for MoE.
    // Multi-token ids cases read up to n_used * n_tokens distinct experts (upper bound, ignores overlap).
    double bytes = (double) ggml_nbytes(w);
    if (c.n_mats != 0) {
        bytes = bytes / c.n_mats * c.n_used * c.n_tokens;
    }

    // duplicate the op to amortize per-call overhead, like test-backend-ops does
    const size_t GB = 1ULL << 30;
    int n_runs = (int) std::min<int64_t>(8192 - ggml_graph_n_nodes(gf), (int64_t) (32 * GB) / (int64_t) std::max<size_t>(bytes, 1)) + 1;
    for (int i = 1; i < n_runs; i++) {
        ggml_graph_add_node(gf, out);
    }

    // warmup
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: compute failed\n", c.name);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return -1.0;
    }

    int64_t total_us = 0;
    int64_t total_runs = 0;
    do {
        if (ids) {
            // re-draw expert ids outside the timed region
            std::vector<int32_t> idsh(c.n_used * c.n_tokens);
            fill_ids(idsh.data(), c.n_used, c.n_tokens, c.n_mats);
            ggml_backend_tensor_set(ids, idsh.data(), 0, idsh.size() * sizeof(int32_t));
        }
        int64_t t0 = ggml_time_us();
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: compute failed\n", c.name);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return -1.0;
        }
        total_us += ggml_time_us() - t0;
        total_runs += n_runs;
    } while (total_us < 500 * 1000);

    double avg_us = (double) total_us / total_runs;
    double gbps = bytes / (avg_us * 1e-6) / 1e9;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    *gbps_out = gbps;
    return avg_us;
}

int main(int argc, char ** argv) {
    const char * filter = argc > 1 ? argv[1] : nullptr;

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        fprintf(stderr, "failed to init CUDA backend\n");
        return 1;
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    printf("device: %s\n\n", ggml_backend_dev_name(dev));
    printf("%-24s %12s %12s\n", "case", "us/op", "GB/s");

    for (const auto & c : cases) {
        if (filter && strstr(c.name, filter) == NULL) {
            continue;
        }
        double gbps = 0;
        double us = bench_case(backend, c, &gbps);
        if (us < 0) {
            continue;
        }
        printf("%-24s %12.2f %12.1f\n", c.name, us, gbps);
    }

    ggml_backend_free(backend);
    return 0;
}
