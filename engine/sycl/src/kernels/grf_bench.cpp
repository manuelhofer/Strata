// grf_bench: small decode kernels alone - launched one by one (eager) and replayed as a recorded graph (as STRATA_VERIFY_STEPPED=1 does).
// Run with and without IGC_TotalGRFNum=256: is the slowdown seen by kprof (EAGER only) present in a replay as well?
// Wall time per kernel over 200 launches, median of 7. Sequence "mix" alternates the kernels as a layer does.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <vector>
namespace k = strata::kernels;
namespace sx = sycl::ext::oneapi::experimental;
int main() {
    sycl::queue& q = dpct::get_in_order_queue();
    k::QsaShapes s = k::qsa_real_shapes(); s.page_size = 64;
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, G = D / k::KV_Q8_GROUP, cells = 512, N = 200;
    auto z = [&](size_t bytes) { void* p = sycl::malloc_device(bytes + 64, q); q.memset(p, 0, bytes + 64).wait(); return p; };
    auto* kq = (int8_t*) z((size_t) cells * H * D); auto* vq = (int8_t*) z((size_t) cells * H * D);
    auto* ks = (uint16_t*) z((size_t) cells * H * G * 2); auto* vs = (uint16_t*) z((size_t) cells * H * G * 2);
    auto* table = (int32_t*) z(8 * 4); auto* step = (int32_t*) z(8 * k::kStepCount * 4);
    auto* kc = (float*) z((size_t) 8 * H * D * 4); auto* vc = (float*) z((size_t) 8 * H * D * 4);
    auto* x = (float*) z(8 * 2048 * 4); void* xq = z(8 * 2048 * 2);
    q.fill(kc, 0.7f, (size_t) 8 * H * D); q.fill(vc, 0.3f, (size_t) 8 * H * D); q.fill(x, 0.5f, 8 * 2048); q.wait();
    for (int T : {1, 3}) {
        auto kv = [&] { k::kv_append_q8_steps(kq, vq, ks, vs, table, step, k::kStepCount, kc, vc, H * D, T, s, &q, nullptr); };
        auto qu = [&] { k::native_quantize_q8_1(x, xq, 2048, T, &q); };
        struct Seq { const char* n; std::function<void()> f; int per; };
        std::vector<Seq> seqs = {{"kv_append", kv, 1}, {"quantize", qu, 1}, {"mix kv+quantize", [&] { kv(); qu(); }, 2}};
        for (auto& e : seqs) {
            auto med = [&](std::function<void()> run) {
                run(); q.wait(); std::vector<double> t;
                for (int r = 0; r < 7; ++r) { auto a = std::chrono::steady_clock::now(); run(); q.wait();
                    t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / (N * e.per)); }
                std::sort(t.begin(), t.end()); return t[3]; };
            const double eager = med([&] { for (int i = 0; i < N; ++i) e.f(); });
            dpct::experimental::begin_recording(&q);
            for (int i = 0; i < N; ++i) e.f();
            dpct::experimental::command_graph_ptr g = nullptr; dpct::experimental::end_recording(&q, &g);
            sx::command_graph<sx::graph_state::executable> ex = g->finalize();
            const double graph = med([&] { q.ext_oneapi_graph(ex); });
            std::printf("T %d  %-16s eager %8.1f us   graph %8.1f us\n", T, e.n, eager, graph); std::fflush(stdout);
        }
    }
    return 0;
}
