// sycl/src/kernels/cuda/tree_verify_kernels.dp.cpp - SYCL port of Spec S2 UBTree + Bole/TreeWY + MTP Top-4 kernels.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <dpct/dpct.hpp>
#include "strata/kprof.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int S = 128;
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size,
              "tree_verify_kernels is compiled for core/geometry.hpp");

__dpct_inline__ float sg_shfl_xor(float v, int off) {
    return sycl::permute_group_by_xor(
        sycl::ext::oneapi::this_work_item::get_sub_group(), v, off);
}

__dpct_inline__ int32_t sg_shfl_xor_i32(int32_t v, int off) {
    return sycl::permute_group_by_xor(
        sycl::ext::oneapi::this_work_item::get_sub_group(), v, off);
}

__dpct_inline__ float sg_shfl(float v, int lane) {
    return sycl::select_from_group(
        sycl::ext::oneapi::this_work_item::get_sub_group(), v, (uint32_t) lane);
}

__dpct_inline__ int32_t sg_shfl_i32(int32_t v, int lane) {
    return sycl::select_from_group(
        sycl::ext::oneapi::this_work_item::get_sub_group(), v, (uint32_t) lane);
}

// ============================================================================
// 1. Tree-Aware GDN Conv1D (d_conv=4) + SiLU + L2-Norm (read-only hist)
// ============================================================================
__dpct_inline__ void gdn_conv_l2_tree_body(
    const float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
    float* __restrict__ h, int C, int qk_heads, float eps, const int32_t* __restrict__ d_parent,
    sycl::nd_item<3> item) {
    auto& part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[S / 32]>(
        item.get_group());
    const int bx = (int) item.get_group(2);
    const int u = (int) item.get_group(1);
    const int tid = (int) item.get_local_id(2);
    const int c = bx * S + tid;

    const int p1 = d_parent[u];
    const int p2 = p1 >= 0 ? d_parent[p1] : -1;
    const int p3 = p2 >= 0 ? d_parent[p2] : -1;

    const float x = qkv[(size_t) u * C + c];
    const float v2 = p1 >= 0 ? qkv[(size_t) p1 * C + c] : hist[c * 3 + 2];
    const float v1 = p2 >= 0 ? qkv[(size_t) p2 * C + c] : (p1 >= 0 ? hist[c * 3 + 2] : hist[c * 3 + 1]);
    const float v0 = p3 >= 0 ? qkv[(size_t) p3 * C + c]
                             : (p2 >= 0 ? hist[c * 3 + 2] : (p1 >= 0 ? hist[c * 3 + 1] : hist[c * 3 + 0]));

    const float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + sycl::native::exp(-sum));
    if (bx < qk_heads) {
        float sq = y * y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += sg_shfl_xor(sq, o);
        if ((tid & 31) == 0) part[tid >> 5] = sq;
        item.barrier(sycl::access::fence_space::local_space);
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= sycl::rsqrt(ss + eps);
    }
    h[(size_t) u * C + c] = y;
}

// ============================================================================
// 2. 0-ULP Bit-Exact 1-Warp BV=8 Heavy-Child-Last DFS GDN Tree Verify
// ============================================================================
constexpr int kTreeDfsCols = 8;
constexpr int kTreeDfsRG = 4;
constexpr int kTreeDfsRPG = S / kTreeDfsRG;  // 32

template <int kMaxStack>
__dpct_inline__ void gdn_tree_dfs_split8_body(
    const float* __restrict__ state, const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate, const float* __restrict__ beta, float* __restrict__ y_raw,
    int h_k, int h_v, int T, const int32_t* __restrict__ d_dfs_ops,
    sycl::nd_item<3> item) {
    auto& sk = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[S]>(item.get_group());
    auto& sq = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[S]>(item.get_group());
    auto& s_stack = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kMaxStack][kTreeDfsRPG][32]>(
        item.get_group());

    const int head = (int) item.get_group(2);
    const int c0 = (int) item.get_group(1) * kTreeDfsCols;
    const int lane = (int) item.get_local_id(2);  // 0..31 (1 subgroup/WG)
    const int lc = lane & 7;                      // 0..7
    const int rg = lane >> 3;                     // 0..3
    const int col = c0 + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;

    float s[kTreeDfsRPG];
    const float* base_ro = state + ((size_t) (rg * kTreeDfsRPG) * h_v + head) * S + col;
#pragma unroll
    for (int r = 0; r < kTreeDfsRPG; ++r) s[r] = base_ro[r * row_stride];

    const int my_op = (lane < T) ? d_dfs_ops[lane] : 0;
    const bool wide_ops = ((sg_shfl_i32(my_op, 0) >> 17) & 1) != 0;
    const float inv_sqrt_s = sycl::rsqrt((float) S);
    for (int step = 0; step < T; ++step) {
        const int op = sg_shfl_i32(my_op, step);
        const int u = wide_ops ? (op & 31) : (op & 15);
        const int rslot = wide_ops ? (((op >> 5) & 15) - 1) : (((op >> 4) & 15) - 1);
        const int sslot = wide_ops ? (((op >> 9) & 15) - 1) : (((op >> 8) & 15) - 1);
        if (rslot >= 0) {
#pragma unroll
            for (int r = 0; r < kTreeDfsRPG; ++r) s[r] = s_stack[rslot][r][lane];
        }
        const float* ht = hbuf + (size_t) u * C;
        item.barrier(sycl::access::fence_space::local_space);
        *reinterpret_cast<sycl::float4*>(&sk[lane * 4]) =
            *reinterpret_cast<const sycl::float4*>(ht + qk + qh * S + lane * 4);
        *reinterpret_cast<sycl::float4*>(&sq[lane * 4]) =
            *reinterpret_cast<const sycl::float4*>(ht + qh * S + lane * 4);
        item.barrier(sycl::access::fence_space::local_space);

        const float g = sycl::native::exp(gate[(size_t) u * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < kTreeDfsRPG; ++r) kv = sycl::fma(s[r], sk[rg * kTreeDfsRPG + r], kv);
        const float k0 = sg_shfl(kv, lc + 0);
        const float k1 = sg_shfl(kv, lc + 8);
        const float k2 = sg_shfl(kv, lc + 16);
        const float k3 = sg_shfl(kv, lc + 24);
        const float kv_col = k0 + k1 + k2 + k3;

        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) u * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < kTreeDfsRPG; ++r) {
            s[r] = sycl::fma(g, s[r], sk[rg * kTreeDfsRPG + r] * delta);
            o = sycl::fma(s[r], sq[rg * kTreeDfsRPG + r], o);
        }
        const float o0 = sg_shfl(o, lc + 0);
        const float o1 = sg_shfl(o, lc + 8);
        const float o2 = sg_shfl(o, lc + 16);
        const float o3 = sg_shfl(o, lc + 24);
        if (rg == 0) y_raw[(size_t) u * value_dim + head * S + col] = (o0 + o1 + o2 + o3) * inv_sqrt_s;
        if (sslot >= 0) {
#pragma unroll
            for (int r = 0; r < kTreeDfsRPG; ++r) s_stack[sslot][r][lane] = s[r];
        }
    }
}

struct TreeGdnQ81 { sycl::half2 ds; int8_t qs[32]; };

__dpct_inline__ float gdn_tree_ordered_row_sum16(sycl::sub_group sg, float value) {
    constexpr int columns = 16 / kTreeDfsRG;
    const float p1 = sycl::permute_group_by_xor(sg, value, columns);
    const float p2 = sycl::permute_group_by_xor(sg, value, 2 * columns);
    const float p3 = sycl::permute_group_by_xor(sg, value, 3 * columns);
    return value + p1 + p2 + p3;
}

// Fast 1-kernel SIMD16 + GRF256 fused Qwen4 Tree-GDN (matches gdn_qwen4_readonly_norm speed, 0 SLM stack, 0-ULP exact).
template <bool Quantize>
void gdn_qwen4_tree_readonly_norm(sycl::queue& q, const float* state, const float* h,
                                  const float* gate, const float* beta, const float* z,
                                  const float* gamma, float eps, float* y, int tokens,
                                  const int32_t* d_dfs_ops, TreeGdnQ81* xq) {
    constexpr int K = 16, H = 32, C = (H + 2 * K) * S;
    constexpr int width = 16, cols = width / kTreeDfsRG, threads = S * kTreeDfsRG;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> partial(size_t(tokens) * S, cgh);
        sycl::local_accessor<float, 1> squares(size_t(tokens) * (S / 32), cgh);
        cgh.parallel_for(sycl::nd_range<1>{H * threads, threads},
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(width)]] {
                const auto sg = it.get_sub_group();
                const int id = it.get_local_linear_id(), head = it.get_group_linear_id();
                const int lane = sg.get_local_linear_id(), rg = lane / cols, c = lane % cols;
                const int col = sg.get_group_linear_id() * cols + c;
                const float* st0 = state + ((size_t(rg * kTreeDfsRPG) * H + head) * S + col);
                float st[kTreeDfsRPG];
                float st_s0[kTreeDfsRPG];
                float st_s1[kTreeDfsRPG];
#pragma unroll
                for (int r = 0; r < kTreeDfsRPG; ++r) st[r] = st0[r * H * S];
                const int op0 = d_dfs_ops[0];
                const bool wide_ops = ((op0 >> 17) & 1) != 0;
                const float inv_sqrt_s = sycl::rsqrt(float(S));
                for (int step = 0; step < tokens; ++step) {
                    const int op = d_dfs_ops[step];
                    const int u = wide_ops ? (op & 31) : (op & 15);
                    const int rslot = wide_ops ? (((op >> 5) & 15) - 1) : (((op >> 4) & 15) - 1);
                    const int sslot = wide_ops ? (((op >> 9) & 15) - 1) : (((op >> 8) & 15) - 1);
                    if (rslot == 0) {
#pragma unroll
                        for (int r = 0; r < kTreeDfsRPG; ++r) st[r] = st_s0[r];
                    } else if (rslot == 1) {
#pragma unroll
                        for (int r = 0; r < kTreeDfsRPG; ++r) st[r] = st_s1[r];
                    }
                    const float* qrow = h + size_t(u) * C + (head % K) * S + rg * kTreeDfsRPG;
                    const float* krow = qrow + K * S;
                    const float g = sycl::native::exp(gate[size_t(u) * H + head]);
                    const float b = beta[size_t(u) * H + head];
                    sycl::float8 keys[kTreeDfsRPG / 8], queries[kTreeDfsRPG / 8];
#pragma unroll
                    for (int i = 0; i < kTreeDfsRPG / 8; ++i) {
                        keys[i] = reinterpret_cast<const sycl::float8*>(krow)[i];
                        queries[i] = reinterpret_cast<const sycl::float8*>(qrow)[i];
                    }
                    float kv = 0.f, out = 0.f;
#pragma unroll
                    for (int r = 0; r < kTreeDfsRPG; ++r)
                        kv = sycl::fma(st[r], keys[r / 8][r % 8], kv);
                    const float v = h[size_t(u) * C + (2 * K + head) * S + col];
                    const float kv_col = sycl::select_from_group(sg, gdn_tree_ordered_row_sum16(sg, kv), c);
                    const float delta = (v - g * kv_col) * b;
#pragma unroll
                    for (int r = 0; r < kTreeDfsRPG; ++r) {
                        st[r] = sycl::fma(g, st[r], keys[r / 8][r % 8] * delta);
                        out = sycl::fma(st[r], queries[r / 8][r % 8], out);
                    }
                    const float oc = gdn_tree_ordered_row_sum16(sg, out) * inv_sqrt_s;
                    if (rg == 0) partial[size_t(u) * S + col] = oc;
                    if (sslot == 0) {
#pragma unroll
                        for (int r = 0; r < kTreeDfsRPG; ++r) st_s0[r] = st[r];
                    } else if (sslot == 1) {
#pragma unroll
                        for (int r = 0; r < kTreeDfsRPG; ++r) st_s1[r] = st[r];
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int pair_i = id; pair_i < tokens * (S / 2); pair_i += threads) {
                    const int t = pair_i / (S / 2), warp = (pair_i / width) % (S / 32), l = pair_i % width;
                    const float u_v = partial[size_t(t) * S + warp * 32 + l];
                    const float v_v = partial[size_t(t) * S + warp * 32 + l + width];
                    float sq = sycl::fma(u_v, u_v, 0.f) + sycl::fma(v_v, v_v, 0.f);
#pragma unroll
                    for (int off = width / 2; off; off /= 2)
                        sq += sycl::permute_group_by_xor(sg, sq, off);
                    if (l == 0) squares[size_t(t) * (S / 32) + warp] = sq;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if constexpr (Quantize) {
                    for (int pair = id; pair < tokens * S / 2; pair += threads) {
                        const int t = pair / (S / 2);
                        const int warp = (pair / width) % (S / 32), l = pair % width;
                        const int ccol = warp * 32 + l, b_idx = t * (S / 32);
                        const float ss = squares[b_idx] + squares[b_idx + 1] + squares[b_idx + 2] + squares[b_idx + 3];
                        const float scale = sycl::rsqrt(ss / float(S) + eps);
                        const size_t index = (size_t(t) * H + head) * S + ccol;
                        auto norm = [&](int offset) {
                            return partial[size_t(t) * S + ccol + offset] * scale * gamma[ccol + offset] *
                                   (1.0f / (1.0f + sycl::native::exp(-z[index + offset])));
                        };
                        const float lo = norm(0), hi = norm(width);
                        y[index] = lo;
                        y[index + width] = hi;
                        {
#pragma clang fp contract(off)
                            float amax = sycl::fmax(sycl::fabs(lo), sycl::fabs(hi)), sum = lo + hi;
#pragma unroll
                            for (int off = width / 2; off; off /= 2) {
                                amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, off));
                                sum += sycl::permute_group_by_xor(sg, sum, off);
                            }
                            const float d = q8_1_finite(amax / 127.0f);
                            auto& block = xq[index / 32];
                            block.qs[l] = q8_1_quant(lo, d, amax);
                            block.qs[l + width] = q8_1_quant(hi, d, amax);
                            if (l == 0) block.ds = q8_1_ds(d, sum);
                        }
                    }
                } else {
                    for (int pos = id; pos < tokens * S; pos += threads) {
                        const int t = pos / S, d = pos % S;
                        const int b_idx = t * (S / 32);
                        const float ss = squares[b_idx] + squares[b_idx + 1] + squares[b_idx + 2] + squares[b_idx + 3];
                        const float scale = sycl::rsqrt(ss / float(S) + eps);
                        const size_t index = (size_t(t) * H + head) * S + d;
                        y[index] = partial[pos] * scale * gamma[d] *
                                   (1.0f / (1.0f + sycl::native::exp(-z[index])));
                    }
                }
            });
    });
}

__dpct_inline__ void tree_q8_1_store(TreeGdnQ81* xq, size_t idx, float xi) {
    float amax = sycl::fabs(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = sycl::fmax(amax, sg_shfl_xor(amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += sg_shfl_xor(sum, o);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    xq[idx / 32].qs[idx % 32] = q;
    if (idx % 32 == 0) xq[idx / 32].ds = q8_1_ds(d, sum);
}

template <bool Q>
__dpct_inline__ void gdn_tree_out_norm_body(
    float* __restrict__ y, const float* __restrict__ z, const float* __restrict__ gamma,
    float eps, int h_v, TreeGdnQ81* __restrict__ xq, sycl::nd_item<3> item) {
    auto& wsum = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[S / 32]>(item.get_group());
    const int head = (int) item.get_group(2);
    const int t = (int) item.get_group(1);
    const int col = (int) item.get_local_id(2);
    const float gval = gamma[col];

    const int value_dim = S * h_v;
    const size_t idx = (size_t) t * value_dim + head * S + col;

    const float oc = y[idx];
    float sq = oc * oc;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += sg_shfl_xor(sq, o);
    if ((col & 31) == 0) wsum[col >> 5] = sq;
    item.barrier(sycl::access::fence_space::local_space);

    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = sycl::rsqrt(ss / (float) S + eps);
    const float zz = z[idx];
    const float yv = oc * scale * gval * (1.0f / (1.0f + sycl::native::exp(-zz)));
    y[idx] = yv;
    if constexpr (Q) tree_q8_1_store(xq, idx, yv);
}

// ============================================================================
// 3. QSA Tree Ancestor Selection / Remap / Append
// ============================================================================
__dpct_inline__ void qsa_tree_fill_sel_steps_body(
    const int32_t* __restrict__ step_in, int32_t* __restrict__ step_attn,
    const uint32_t* __restrict__ d_anc_mask, int T, int32_t idx_block, int32_t w_max,
    sycl::nd_item<3> item) {
    const int u = (int) item.get_local_id(2);
    if (u >= T) return;
    const int32_t pos0 = step_in[kStepPos];
    const int32_t depth = sycl::popcount(d_anc_mask[u]);
    const int32_t pos_u = pos0 + depth;
    const int32_t n_kv = pos_u + 1;
    const int32_t n_bid = n_kv / idx_block;
    const int32_t width = (n_kv < w_max) ? n_kv : w_max;
    int32_t* st_out = step_attn + u * kStepCount;
    st_out[kStepPos]   = pos_u;
    st_out[kStepNKv]   = n_kv;
    st_out[kStepNBid]  = n_bid;
    st_out[kStepWidth] = width;
}

__dpct_inline__ void qsa_tree_remap_sel_ids_body(
    int32_t* __restrict__ sel, const int32_t* __restrict__ step_in,
    const int32_t* __restrict__ step_attn, const uint32_t* __restrict__ d_anc_mask,
    int64_t cap, sycl::nd_item<3> item) {
    auto& s_anc = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[32]>(item.get_group());
    const int u = (int) item.get_group(2);
    const int tid = (int) item.get_local_id(2);
    const int32_t pos0 = step_in[kStepPos];
    const int32_t width = step_attn[u * kStepCount + kStepWidth];
    const uint32_t inc = d_anc_mask[u] | (1u << u);
    if (tid < 32) {
        if ((inc >> tid) & 1u) {
            const int ord = sycl::popcount(inc & ((1u << tid) - 1u));
            s_anc[ord] = tid;
        }
    }
    item.barrier(sycl::access::fence_space::local_space);
    int32_t* row = sel + (size_t) u * cap;
    for (int j = tid; j < width; j += 256) {
        const int32_t c = row[j];
        if (c >= pos0) {
            const int d = c - pos0;
            if (d < 32) row[j] = pos0 + s_anc[d];
        }
    }
}

__dpct_inline__ void qsa_tree_append_ancestors_body(
    int32_t* __restrict__ sel, const int32_t* __restrict__ step_in, int32_t* __restrict__ step_attn,
    const uint32_t* __restrict__ d_anc_mask, int64_t cap, sycl::nd_item<3> item) {
    const int u = (int) item.get_group(2);
    const int T_grid = (int) item.get_group_range(2);
    const int lane = (int) item.get_local_id(2);
    const int32_t pos0 = step_in[kStepPos];
    const int32_t* st_in = step_in + u * kStepCount;
    int32_t* st_out = step_attn + u * kStepCount;
    const int32_t w_hist = st_in[kStepWidth];
    const uint32_t inc = d_anc_mask[u] | (1u << u);

    if (lane < T_grid && ((inc >> lane) & 1u)) {
        const int ord = sycl::popcount(inc & ((1u << lane) - 1u));
        const int dst = w_hist + ord;
        if (dst < (int) cap) sel[(size_t) u * cap + dst] = pos0 + lane;
    }
    if (lane == 0) {
        const int n_inc = sycl::popcount(inc);
        const int w_tot = (w_hist + n_inc <= (int) cap) ? (w_hist + n_inc) : (int) cap;
        st_out[kStepPos] = st_in[kStepPos];
        st_out[kStepNKv] = st_in[kStepNKv];
        st_out[kStepNBid] = st_in[kStepNBid];
        st_out[kStepWidth] = w_tot;
    }
}

// ============================================================================
// 4. Batched GDN Tree Commit (Conv + State along path[0..n_keep-1])
// ============================================================================
constexpr int kCommitCols = 32;
constexpr int kCommitRG = 4;
constexpr int kCommitRPG = S / kCommitRG;

__dpct_inline__ void gdn_tree_conv_commit_layers_body(
    float* __restrict__ state_base, int64_t state_layer_stride, int64_t conv_offset,
    const float* __restrict__ qkv_base, int64_t qkv_layer_stride, int C,
    const int32_t* __restrict__ d_tc, sycl::nd_item<3> item) {
    const int c = (int) (item.get_group(2) * item.get_local_range(2) + item.get_local_id(2));
    const int layer = (int) item.get_group(1);
    if (c >= C) return;
    const int n = d_tc[0];
    if (n <= 0) return;

    float* hist = state_base + (size_t) layer * state_layer_stride + conv_offset;
    const float* qkv = qkv_base + (size_t) layer * qkv_layer_stride;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;
        if (src < 3) {
            seq[j] = hist[c * 3 + src];
        } else {
            const int node = d_tc[2 + (src - 3)];
            seq[j] = qkv[(size_t) node * C + c];
        }
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

__dpct_inline__ void gdn_tree_state_commit_layers_body(
    float* __restrict__ state_base, int64_t state_layer_stride,
    const float* __restrict__ h_base, int64_t h_layer_stride,
    const float* __restrict__ gate_base, const float* __restrict__ beta_base, int64_t gb_layer_stride,
    int C, int h_k, int h_v, const int32_t* __restrict__ d_tc, sycl::nd_item<3> item) {
    const int n = d_tc[0];
    if (n <= 0) return;
    const int head = (int) item.get_group(2);
    const int col_blk = (int) item.get_group(1);
    const int layer = (int) item.get_group(0);
    const int col_local = (int) item.get_local_id(2);
    const int rg = (int) item.get_local_id(1);
    const int tid = rg * kCommitCols + col_local;
    const int col = col_blk * kCommitCols + col_local;

    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;

    float* state = state_base + (size_t) layer * state_layer_stride;
    const float* hbuf = h_base + (size_t) layer * h_layer_stride;
    const float* gate = gate_base + (size_t) layer * gb_layer_stride;
    const float* beta = beta_base + (size_t) layer * gb_layer_stride;

    auto& sk = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[S]>(item.get_group());
    auto& red = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kCommitRG][kCommitCols]>(
        item.get_group());

    float s[kCommitRPG];
    float* base = state + ((size_t) (rg * kCommitRPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < kCommitRPG; ++r) s[r] = base[r * row_stride];

    for (int k = 0; k < n; ++k) {
        const int node = d_tc[2 + k];
        const float* ht = hbuf + (size_t) node * C;
        item.barrier(sycl::access::fence_space::local_space);
        sk[tid] = ht[qk + qh * S + tid];
        item.barrier(sycl::access::fence_space::local_space);
        const float g = sycl::native::exp(gate[(size_t) node * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < kCommitRPG; ++r) kv = sycl::fma(s[r], sk[rg * kCommitRPG + r], kv);
        red[rg][col_local] = kv;
        item.barrier(sycl::access::fence_space::local_space);
        const float kv_col = red[0][col_local] + red[1][col_local] + red[2][col_local] + red[3][col_local];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) node * h_v + head];
#pragma unroll
        for (int r = 0; r < kCommitRPG; ++r) s[r] = sycl::fma(g, s[r], sk[rg * kCommitRPG + r] * delta);
    }
#pragma unroll
    for (int r = 0; r < kCommitRPG; ++r) base[r * row_stride] = s[r];
}

// ============================================================================
// 5. In-Place QSA KV / Indexer / Tap Compaction (safe since path[k] >= k)
//    Note: Level Zero limits kernel args to 2048 B, so pass one layer's
//    compact descriptor (<= 160 B) per launch inside the commit graph.
// ============================================================================
struct QsaTreeKvOneLayer {
    uint16_t* k_pool = nullptr;
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    uint8_t* k_q4 = nullptr;
    uint8_t* v_q4 = nullptr;
    const int32_t* page_table = nullptr;
    KvHostPools host{};
    int mode = 0;
};

__dpct_inline__ void qsa_tree_compact_kv_one_body(
    QsaTreeKvOneLayer lay, int kv_heads, int head_dim, int page_size,
    const int32_t* __restrict__ d_tc, sycl::nd_item<3> item) {
    const int n_keep = d_tc[0];
    if (n_keep <= 1) return;
    const int h = (int) item.get_group(2);
    const int d = (int) item.get_local_id(2);
    const int32_t pos0 = d_tc[1];
    const int mode = lay.mode;
    const int32_t* table = lay.page_table;

    if (mode == 0) {
        uint16_t* kp = lay.k_pool;
        uint16_t* vp = lay.v_pool;
        uint16_t* hkp = lay.host.k_pool;
        uint16_t* hvp = lay.host.v_pool;
        for (int k = 1; k < n_keep; ++k) {
            const int src_node = d_tc[2 + k];
            if (src_node != k) {
                const int32_t p_src = pos0 + src_node, p_dst = pos0 + k;
                const int32_t sb = p_src / page_size, so = p_src % page_size;
                const int32_t db = p_dst / page_size, doff = p_dst % page_size;
                const long long pg_s = (long long) table[sb], pg_d = (long long) table[db];
                if (pg_s >= 0 && pg_d >= 0) {
                    const long long rs = (pg_s * kv_heads + h) * page_size + so;
                    const long long rd = (pg_d * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) {
                        kp[rd * head_dim + i] = kp[rs * head_dim + i];
                        vp[rd * head_dim + i] = vp[rs * head_dim + i];
                    }
                }
                if (hkp != nullptr) {
                    const long long hrs = ((long long) sb * kv_heads + h) * page_size + so;
                    const long long hrd = ((long long) db * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) {
                        hkp[hrd * head_dim + i] = hkp[hrs * head_dim + i];
                        hvp[hrd * head_dim + i] = hvp[hrs * head_dim + i];
                    }
                }
            }
            item.barrier();
        }
    } else if (mode == 1) {
        const int groups = head_dim / KV_Q8_GROUP;
        int8_t* kq = lay.k_q;
        int8_t* vq = lay.v_q;
        uint16_t* ks = lay.k_scale;
        uint16_t* vs = lay.v_scale;
        int8_t* hkq = lay.host.k_q;
        int8_t* hvq = lay.host.v_q;
        uint16_t* hks = lay.host.k_scale;
        uint16_t* hvs = lay.host.v_scale;
        for (int k = 1; k < n_keep; ++k) {
            const int src_node = d_tc[2 + k];
            if (src_node != k) {
                const int32_t p_src = pos0 + src_node, p_dst = pos0 + k;
                const int32_t sb = p_src / page_size, so = p_src % page_size;
                const int32_t db = p_dst / page_size, doff = p_dst % page_size;
                const long long pg_s = (long long) table[sb], pg_d = (long long) table[db];
                if (pg_s >= 0 && pg_d >= 0) {
                    const long long rs = (pg_s * kv_heads + h) * page_size + so;
                    const long long rd = (pg_d * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) {
                        kq[rd * head_dim + i] = kq[rs * head_dim + i];
                        vq[rd * head_dim + i] = vq[rs * head_dim + i];
                    }
                    if (d < groups) {
                        ks[rd * groups + d] = ks[rs * groups + d];
                        vs[rd * groups + d] = vs[rs * groups + d];
                    }
                }
                if (hkq != nullptr) {
                    const long long hrs = ((long long) sb * kv_heads + h) * page_size + so;
                    const long long hrd = ((long long) db * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) {
                        hkq[hrd * head_dim + i] = hkq[hrs * head_dim + i];
                        hvq[hrd * head_dim + i] = hvq[hrs * head_dim + i];
                    }
                    if (d < groups) {
                        hks[hrd * groups + d] = hks[hrs * groups + d];
                        hvs[hrd * groups + d] = hvs[hrs * groups + d];
                    }
                }
            }
            item.barrier();
        }
    } else if (mode == 2) {
        const int q4_bytes = (head_dim / 32) * 18;
        uint8_t* kq4 = lay.k_q4;
        uint8_t* vq4 = lay.v_q4;
        uint8_t* hkq4 = lay.host.k_q4;
        uint8_t* hvq4 = lay.host.v_q4;
        for (int k = 1; k < n_keep; ++k) {
            const int src_node = d_tc[2 + k];
            if (src_node != k) {
                const int32_t p_src = pos0 + src_node, p_dst = pos0 + k;
                const int32_t sb = p_src / page_size, so = p_src % page_size;
                const int32_t db = p_dst / page_size, doff = p_dst % page_size;
                const long long pg_s = (long long) table[sb], pg_d = (long long) table[db];
                if (pg_s >= 0 && pg_d >= 0) {
                    const long long rs = (pg_s * kv_heads + h) * page_size + so;
                    const long long rd = (pg_d * kv_heads + h) * page_size + doff;
                    for (int i = d; i < q4_bytes; i += 256) {
                        kq4[rd * q4_bytes + i] = kq4[rs * q4_bytes + i];
                        vq4[rd * q4_bytes + i] = vq4[rs * q4_bytes + i];
                    }
                }
                if (hkq4 != nullptr) {
                    const long long hrs = ((long long) sb * kv_heads + h) * page_size + so;
                    const long long hrd = ((long long) db * kv_heads + h) * page_size + doff;
                    for (int i = d; i < q4_bytes; i += 256) {
                        hkq4[hrd * q4_bytes + i] = hkq4[hrs * q4_bytes + i];
                        hvq4[hrd * q4_bytes + i] = hvq4[hrs * q4_bytes + i];
                    }
                }
            }
            item.barrier();
        }
    } else if (mode == 3) {
        const int groups = head_dim / KV_Q8_GROUP;
        const int q4_bytes = (head_dim / 32) * 18;
        int8_t* kq = lay.k_q;
        uint16_t* ks = lay.k_scale;
        uint8_t* vq4 = lay.v_q4;
        int8_t* hkq = lay.host.k_q;
        uint16_t* hks = lay.host.k_scale;
        uint8_t* hvq4 = lay.host.v_q4;
        for (int k = 1; k < n_keep; ++k) {
            const int src_node = d_tc[2 + k];
            if (src_node != k) {
                const int32_t p_src = pos0 + src_node, p_dst = pos0 + k;
                const int32_t sb = p_src / page_size, so = p_src % page_size;
                const int32_t db = p_dst / page_size, doff = p_dst % page_size;
                const long long pg_s = (long long) table[sb], pg_d = (long long) table[db];
                if (pg_s >= 0 && pg_d >= 0) {
                    const long long rs = (pg_s * kv_heads + h) * page_size + so;
                    const long long rd = (pg_d * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) kq[rd * head_dim + i] = kq[rs * head_dim + i];
                    if (d < groups) ks[rd * groups + d] = ks[rs * groups + d];
                    for (int i = d; i < q4_bytes; i += 256) vq4[rd * q4_bytes + i] = vq4[rs * q4_bytes + i];
                }
                const long long hrs = ((long long) sb * kv_heads + h) * page_size + so;
                const long long hrd = ((long long) db * kv_heads + h) * page_size + doff;
                if (hkq != nullptr) {
                    for (int i = d; i < head_dim; i += 256) hkq[hrd * head_dim + i] = hkq[hrs * head_dim + i];
                    if (d < groups) hks[hrd * groups + d] = hks[hrs * groups + d];
                }
                if (hvq4 != nullptr) {
                    for (int i = d; i < q4_bytes; i += 256) hvq4[hrd * q4_bytes + i] = hvq4[hrs * q4_bytes + i];
                }
            }
            item.barrier();
        }
    }
}

// ============================================================================
// 6. Fast 64-CTA 2-Stage Exact Top-4 + Softmax Probability Extractor
// ============================================================================
struct MtpTop4Part {
    float   val[4];
    int32_t idx[4];
    float   lmax;
    float   lsum;
    float   pad[2];
};

__dpct_inline__ void mtp_top4_stage1_body(
    const float* __restrict__ logits, int n_vocab, MtpTop4Part* __restrict__ parts,
    sycl::nd_item<3> item) {
    auto& s_val = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8][4]>(item.get_group());
    auto& s_idx = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[8][4]>(item.get_group());
    auto& s_max = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(item.get_group());
    auto& s_sum = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(item.get_group());

    const int bid = (int) item.get_group(2);
    const int nblk = (int) item.get_group_range(2);
    const int tid = (int) item.get_local_id(2);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk = (n_vocab + nblk - 1) / nblk;
    const int beg = bid * chunk;
    const int end = (beg + chunk < n_vocab) ? (beg + chunk) : n_vocab;

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    float tmax = -1e30f;
    float tsum = 0.0f;

    for (int i = beg + tid; i < end; i += 256) {
        const float v = logits[i];
        if (v > tmax) {
            tsum = (tmax > -1e29f) ? (tsum * sycl::native::exp(tmax - v) + 1.0f) : 1.0f;
            tmax = v;
        } else {
            tsum += sycl::native::exp(v - tmax);
        }
        if (v > v3) {
            if (v > v0)      { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = i; }
            else if (v > v1) { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = i; }
            else if (v > v2) { v3 = v2; i3 = i2; v2 = v; i2 = i; }
            else             { v3 = v; i3 = i; }
        }
    }

    float wm = tmax, ws = tsum;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = sg_shfl_xor(wm, off);
        const float os = sg_shfl_xor(ws, off);
        if (om > wm) {
            ws = ws * sycl::native::exp(wm - om) + os;
            wm = om;
        } else if (om > -1e29f) {
            ws += os * sycl::native::exp(om - wm);
        }
    }

    float wv[4];
    int32_t wi[4];
    float cur_v = v0; int32_t cur_i = i0; int taken = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float bv = cur_v;
        int32_t bi = cur_i;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = sg_shfl_xor(bv, off);
            const int32_t oi = sg_shfl_xor_i32(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        wv[k] = bv; wi[k] = bi;
        if (cur_i == bi && bi >= 0) {
            ++taken;
            if (taken == 1)      { cur_v = v1; cur_i = i1; }
            else if (taken == 2) { cur_v = v2; cur_i = i2; }
            else if (taken == 3) { cur_v = v3; cur_i = i3; }
            else                 { cur_v = -1e30f; cur_i = -1; }
        }
    }
    if (lane == 0) {
        s_max[warp] = wm;
        s_sum[warp] = ws;
#pragma unroll
        for (int k = 0; k < 4; ++k) { s_val[warp][k] = wv[k]; s_idx[warp][k] = wi[k]; }
    }
    item.barrier(sycl::access::fence_space::local_space);

    if (tid == 0) {
        float bm = -1e30f, bs = 0.0f;
        float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t bi[4] = {-1, -1, -1, -1};
        for (int w = 0; w < 8; ++w) {
            const float om = s_max[w];
            const float os = s_sum[w];
            if (om > bm) {
                bs = (bm > -1e29f) ? (bs * sycl::native::exp(bm - om) + os) : os;
                bm = om;
            } else if (om > -1e29f) {
                bs += os * sycl::native::exp(om - bm);
            }
            for (int k = 0; k < 4; ++k) {
                const float v = s_val[w][k];
                const int32_t idx = s_idx[w][k];
                if (idx < 0) continue;
                if (v > bv[3] || (v == bv[3] && idx < bi[3])) {
                    if (v > bv[0] || (v == bv[0] && idx < bi[0]))      { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=bv[0]; bi[1]=bi[0]; bv[0]=v; bi[0]=idx; }
                    else if (v > bv[1] || (v == bv[1] && idx < bi[1])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=v; bi[1]=idx; }
                    else if (v > bv[2] || (v == bv[2] && idx < bi[2])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=v; bi[2]=idx; }
                    else                                               { bv[3]=v; bi[3]=idx; }
                }
            }
        }
        MtpTop4Part out;
#pragma unroll
        for (int k = 0; k < 4; ++k) { out.val[k] = bv[k]; out.idx[k] = bi[k]; }
        out.lmax = bm;
        out.lsum = bs;
        out.pad[0] = 0.0f; out.pad[1] = 0.0f;
        parts[bid] = out;
    }
}

__dpct_inline__ void mtp_top4_stage2_body(
    const MtpTop4Part* __restrict__ parts, int nblk, const int32_t* __restrict__ dvocab,
    int32_t* __restrict__ out_tok4, float* __restrict__ out_prob4,
    int32_t* __restrict__ out_top1_id, float* __restrict__ out_top1_prob, sycl::nd_item<3> item) {
    auto& s_val = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][4]>(item.get_group());
    auto& s_idx = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[2][4]>(item.get_group());
    auto& s_max = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2]>(item.get_group());
    auto& s_sum = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2]>(item.get_group());

    const int tid = (int) item.get_local_id(2);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    float wm = -1e30f, ws = 0.0f;
    if (tid < nblk) {
        const MtpTop4Part p = parts[tid];
        v0 = p.val[0]; v1 = p.val[1]; v2 = p.val[2]; v3 = p.val[3];
        i0 = p.idx[0]; i1 = p.idx[1]; i2 = p.idx[2]; i3 = p.idx[3];
        wm = p.lmax; ws = p.lsum;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = sg_shfl_xor(wm, off);
        const float os = sg_shfl_xor(ws, off);
        if (om > wm) {
            ws = ws * sycl::native::exp(wm - om) + os;
            wm = om;
        } else if (om > -1e29f) {
            ws += os * sycl::native::exp(om - wm);
        }
    }

    float wv[4]; int32_t wi[4];
    float cur_v = v0; int32_t cur_i = i0; int taken = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float bv = cur_v; int32_t bi = cur_i;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = sg_shfl_xor(bv, off);
            const int32_t oi = sg_shfl_xor_i32(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        wv[k] = bv; wi[k] = bi;
        if (cur_i == bi && bi >= 0) {
            ++taken;
            if (taken == 1)      { cur_v = v1; cur_i = i1; }
            else if (taken == 2) { cur_v = v2; cur_i = i2; }
            else if (taken == 3) { cur_v = v3; cur_i = i3; }
            else                 { cur_v = -1e30f; cur_i = -1; }
        }
    }
    if (lane == 0) {
        s_max[warp] = wm; s_sum[warp] = ws;
#pragma unroll
        for (int k = 0; k < 4; ++k) { s_val[warp][k] = wv[k]; s_idx[warp][k] = wi[k]; }
    }
    item.barrier(sycl::access::fence_space::local_space);

    if (tid == 0) {
        float gm = s_max[0], gs = s_sum[0];
        if (s_max[1] > gm) { gs = gs * sycl::native::exp(gm - s_max[1]) + s_sum[1]; gm = s_max[1]; }
        else if (s_max[1] > -1e29f) { gs += s_sum[1] * sycl::native::exp(s_max[1] - gm); }

        float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t bi[4] = {0, 0, 0, 0};
        for (int w = 0; w < 2; ++w) {
            for (int k = 0; k < 4; ++k) {
                const float v = s_val[w][k];
                const int32_t idx = s_idx[w][k];
                if (idx < 0) continue;
                if (v > bv[3] || (v == bv[3] && idx < bi[3])) {
                    if (v > bv[0] || (v == bv[0] && idx < bi[0]))      { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=bv[0]; bi[1]=bi[0]; bv[0]=v; bi[0]=idx; }
                    else if (v > bv[1] || (v == bv[1] && idx < bi[1])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=v; bi[1]=idx; }
                    else if (v > bv[2] || (v == bv[2] && idx < bi[2])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=v; bi[2]=idx; }
                    else                                               { bv[3]=v; bi[3]=idx; }
                }
            }
        }
        const float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int32_t tk = (dvocab != nullptr) ? dvocab[bi[k]] : bi[k];
            const float pk = sycl::native::exp(bv[k] - gm) * inv;
            out_tok4[k] = tk;
            out_prob4[k] = pk;
            if (k == 0) {
                if (out_top1_id != nullptr) out_top1_id[0] = tk;
                if (out_top1_prob != nullptr) out_top1_prob[0] = pk;
            }
        }
    }
}

}  // namespace

void df2_logits_tail_sink(const float*, int, const float*, int, float*, void*, float*) {
    throw std::runtime_error("df2_logits_tail_sink: not implemented in SYCL");
}

void df2_select_tree(const float*, const float*, const int32_t*, const uint16_t*, const uint16_t*,
                     int, int, const int32_t*, int32_t*, int32_t*, int32_t*, uint32_t*, float*,
                     int32_t*, float*, void*, bool, const float*) {
    throw std::runtime_error("df2_select_tree: not implemented in SYCL");
}

void gdn_conv_l2_tree(const float* hist, const float* qkv, const float* w, float* h,
                      int C, int qk_heads, float eps, int T, const int32_t* d_parent, void* stream) {
    if (T < 1 || T > 32) throw std::invalid_argument("gdn_conv_l2_tree: T out of range [1, 32]");
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    const size_t n_blocks = (size_t) (C / S);
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
        ->template parallel_for<dpct_kernel_name<class gdn_conv_l2_tree_k>>(
            sycl::nd_range<3>(sycl::range<3>(1, (size_t) T, n_blocks * S),
                              sycl::range<3>(1, 1, S)),
            exp_props, [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(32)]] {
                gdn_conv_l2_tree_body(hist, qkv, w, h, C, qk_heads, eps, d_parent, item);
            });
}

void gdn_tree_wy_norm(const float* state, const float* hbuf, int C, const float* gate,
                      const float* beta, const float* z, const float* gamma, float eps,
                      float* y, int h_k, int h_v, int T, const int32_t* d_parent,
                      const uint32_t* d_anc_mask, void* stream, void* xq_q8_1,
                      const int32_t* d_dfs_ops) {
    (void) d_parent;
    (void) d_anc_mask;
    if (T < 1 || T > 32) throw std::invalid_argument("gdn_tree_wy_norm: T out of range [1, 32]");
    if (d_dfs_ops == nullptr) throw std::invalid_argument("gdn_tree_wy_norm: d_dfs_ops required");
    auto* xq = static_cast<TreeGdnQ81*>(xq_q8_1);
    if (T <= 14 && h_k == 16 && h_v == 32 && C == 8192 &&
        reinterpret_cast<uintptr_t>(hbuf) % alignof(sycl::float8) == 0) {
        auto& q = *strata::q_of(stream);
        if (xq != nullptr)
            gdn_qwen4_tree_readonly_norm<true>(q, state, hbuf, gate, beta, z, gamma, eps, y, T, d_dfs_ops, xq);
        else
            gdn_qwen4_tree_readonly_norm<false>(q, state, hbuf, gate, beta, z, gamma, eps, y, T, d_dfs_ops, nullptr);
        return;
    }
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    const size_t n_col_blk = (size_t) (S / kTreeDfsCols);
    if (T <= 14) {
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class gdn_tree_dfs_s2_k>>(
                sycl::nd_range<3>(sycl::range<3>(1, n_col_blk, (size_t) h_v * 32),
                                  sycl::range<3>(1, 1, 32)),
                exp_props, [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(32)]] {
                    gdn_tree_dfs_split8_body<2>(state, hbuf, C, gate, beta, y, h_k, h_v, T, d_dfs_ops, item);
                });
    } else {
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class gdn_tree_dfs_s3_k>>(
                sycl::nd_range<3>(sycl::range<3>(1, n_col_blk, (size_t) h_v * 32),
                                  sycl::range<3>(1, 1, 32)),
                exp_props, [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(32)]] {
                    gdn_tree_dfs_split8_body<3>(state, hbuf, C, gate, beta, y, h_k, h_v, T, d_dfs_ops, item);
                });
    }
    if (xq != nullptr) {
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class gdn_tree_out_norm_q8_k>>(
                sycl::nd_range<3>(sycl::range<3>(1, (size_t) T, (size_t) h_v * S),
                                  sycl::range<3>(1, 1, S)),
                exp_props, [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(32)]] {
                    gdn_tree_out_norm_body<true>(y, z, gamma, eps, h_v, xq, item);
                });
    } else {
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class gdn_tree_out_norm_fp_k>>(
                sycl::nd_range<3>(sycl::range<3>(1, (size_t) T, (size_t) h_v * S),
                                  sycl::range<3>(1, 1, S)),
                exp_props, [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(32)]] {
                    gdn_tree_out_norm_body<false>(y, z, gamma, eps, h_v, nullptr, item);
                });
    }
}

void qsa_tree_fill_sel_steps(const int32_t* step_in, int32_t* step_attn,
                             const uint32_t* d_anc_mask, int T, const QsaShapes& s, void* stream) {
    if (T < 1 || T > 32) throw std::invalid_argument("qsa_tree_fill_sel_steps: T out of range [1, 32]");
    const int32_t w_max = (int32_t) (s.idx_top_k + s.idx_block - 1);
    const int32_t idx_block = (int32_t) s.idx_block;
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
        ->template parallel_for<dpct_kernel_name<class qsa_tree_fill_sel_steps_k>>(
            sycl::nd_range<3>(sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
            exp_props, [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(32)]] {
                qsa_tree_fill_sel_steps_body(step_in, step_attn, d_anc_mask, T, idx_block, w_max, item);
            });
}

void qsa_tree_remap_sel_ids(int32_t* sel, const int32_t* step_in, const int32_t* step_attn,
                            const uint32_t* d_anc_mask, int T, int64_t cap, void* stream) {
    if (T < 1 || T > 32) throw std::invalid_argument("qsa_tree_remap_sel_ids: T out of range [1, 32]");
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
        ->template parallel_for<dpct_kernel_name<class qsa_tree_remap_sel_ids_k>>(
            sycl::nd_range<3>(sycl::range<3>(1, 1, (size_t) T * 256), sycl::range<3>(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item) {
                qsa_tree_remap_sel_ids_body(sel, step_in, step_attn, d_anc_mask, cap, item);
            });
}

void qsa_tree_append_ancestors(int32_t* sel, const int32_t* step_in, int32_t* step_attn,
                               const uint32_t* d_anc_mask, int T, int64_t cap, void* stream) {
    if (T < 1 || T > 32) throw std::invalid_argument("qsa_tree_append_ancestors: T out of range [1, 32]");
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
        ->template parallel_for<dpct_kernel_name<class qsa_tree_append_ancestors_k>>(
            sycl::nd_range<3>(sycl::range<3>(1, 1, (size_t) T * 32), sycl::range<3>(1, 1, 32)),
            exp_props, [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(32)]] {
                qsa_tree_append_ancestors_body(sel, step_in, step_attn, d_anc_mask, cap, item);
            });
}

void gdn_tree_commit_layers(float* state_base, int64_t state_layer_stride, int64_t conv_offset,
                            const float* qkv_base, int64_t qkv_layer_stride,
                            const float* h_base, int64_t h_layer_stride,
                            const float* gate_base, const float* beta_base, int64_t gb_layer_stride,
                            int C, int h_k, int h_v, int n_layers, const int32_t* d_tree_commit,
                            void* stream) {
    if (n_layers <= 0) return;
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    const size_t c_blocks = (size_t) ((C + 255) / 256);
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
        ->template parallel_for<dpct_kernel_name<class gdn_tree_conv_commit_layers_k>>(
            sycl::nd_range<3>(sycl::range<3>(1, (size_t) n_layers, c_blocks * 256),
                              sycl::range<3>(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item) {
                gdn_tree_conv_commit_layers_body(state_base, state_layer_stride, conv_offset,
                                                 qkv_base, qkv_layer_stride, C, d_tree_commit, item);
            });
    const size_t col_blks = (size_t) (S / kCommitCols);
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
        ->template parallel_for<dpct_kernel_name<class gdn_tree_state_commit_layers_k>>(
            sycl::nd_range<3>(sycl::range<3>((size_t) n_layers, col_blks * kCommitRG, (size_t) h_v * kCommitCols),
                              sycl::range<3>(1, kCommitRG, kCommitCols)),
            exp_props, [=](sycl::nd_item<3> item) {
                gdn_tree_state_commit_layers_body(state_base, state_layer_stride, h_base, h_layer_stride,
                                                  gate_base, beta_base, gb_layer_stride, C, h_k, h_v,
                                                  d_tree_commit, item);
            });
}

void qsa_tree_compact_kv_layers(const QsaTreeKvLayers& layers, int n_layers, const QsaShapes& s,
                                const int32_t* d_tree_commit, void* stream) {
    if (n_layers <= 0) return;
    const int kv_heads = (int) s.n_head_kv;
    const int head_dim = (int) s.head_dim;
    const int page_size = (int) s.page_size;
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    for (int qi = 0; qi < n_layers; ++qi) {
        QsaTreeKvOneLayer lay;
        lay.k_pool = layers.k_pool[qi]; lay.v_pool = layers.v_pool[qi];
        lay.k_q = layers.k_q[qi]; lay.v_q = layers.v_q[qi];
        lay.k_scale = layers.k_scale[qi]; lay.v_scale = layers.v_scale[qi];
        lay.k_q4 = layers.k_q4[qi]; lay.v_q4 = layers.v_q4[qi];
        lay.page_table = layers.page_table[qi];
        lay.host = layers.host[qi];
        lay.mode = layers.mode[qi];
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<class qsa_tree_compact_kv_one_k>>(
                sycl::nd_range<3>(sycl::range<3>(1, 1, (size_t) kv_heads * 256),
                                  sycl::range<3>(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item) {
                    qsa_tree_compact_kv_one_body(lay, kv_heads, head_dim, page_size, d_tree_commit, item);
                });
    }
}

void qsa_tree_compact_idx_raw_layers(float* idx_raw_base, int64_t layer_stride, int id_dim,
                                     int n_layers, const int32_t* d_tree_commit, void* stream) {
    if (n_layers <= 0) return;
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
        ->template parallel_for<dpct_kernel_name<class qsa_tree_compact_idx_raw_layers_k>>(
            sycl::nd_range<3>(sycl::range<3>(1, 1, (size_t) n_layers * 128), sycl::range<3>(1, 1, 128)),
            exp_props, [=](sycl::nd_item<3> item) {
                const int n_keep = d_tree_commit[0];
                if (n_keep <= 1) return;
                const int qi = (int) item.get_group(2);
                const int d = (int) item.get_local_id(2);
                float* layer = idx_raw_base + (size_t) qi * layer_stride;
                for (int k = 1; k < n_keep; ++k) {
                    const int src_node = d_tree_commit[2 + k];
                    if (src_node != k && d < id_dim)
                        layer[(size_t) k * id_dim + d] = layer[(size_t) src_node * id_dim + d];
                    item.barrier();
                }
            });
}

void tap_tree_compact(float* tap_dev, int64_t row_floats, const int32_t* d_tree_commit, void* stream) {
    if (tap_dev == nullptr || row_floats <= 0) return;
    const size_t blocks = (size_t) ((row_floats + 255) / 256);
    auto exp_props = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
        ->template parallel_for<dpct_kernel_name<class tap_tree_compact_k>>(
            sycl::nd_range<3>(sycl::range<3>(1, 1, blocks * 256), sycl::range<3>(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item) {
                const int n_keep = d_tree_commit[0];
                if (n_keep <= 1) return;
                const int64_t idx = (int64_t) item.get_group(2) * 256 + (int64_t) item.get_local_id(2);
                for (int k = 1; k < n_keep; ++k) {
                    const int src_node = d_tree_commit[2 + k];
                    if (src_node != k && idx < row_floats)
                        tap_dev[(size_t) k * row_floats + idx] = tap_dev[(size_t) src_node * row_floats + idx];
                    item.barrier();
                }
            });
}

void mtp_top4_prob_sel(const float* logits, int n_vocab, const int32_t* dvocab,
                       int32_t* out_tok4, float* out_prob4, int32_t* out_top1_id, float* out_top1_prob,
                       void* stream, void* scratch) {
    if (!scratch) throw std::invalid_argument("mtp_top4_prob_sel: the SYCL version needs a scratch buffer");
    if (!logits || n_vocab <= 0 || !out_tok4 || !out_prob4) return;
    auto* parts = static_cast<MtpTop4Part*>(scratch);
    const int nblk = (n_vocab >= 4096) ? 64 : 16;
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
        ->template parallel_for<dpct_kernel_name<class mtp_top4_stage1_k>>(
            sycl::nd_range<3>(sycl::range<3>(1, 1, (size_t) nblk * 256), sycl::range<3>(1, 1, 256)),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(32)]] {
                mtp_top4_stage1_body(logits, n_vocab, parts, item);
            });
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
        ->template parallel_for<dpct_kernel_name<class mtp_top4_stage2_k>>(
            sycl::nd_range<3>(sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(32)]] {
                mtp_top4_stage2_body(parts, nblk, dvocab, out_tok4, out_prob4, out_top1_id, out_top1_prob, item);
            });
}

void mtp_top4_prob(const float* logits, int n_vocab, const int32_t* dvocab,
                   int32_t* out_tok4, float* out_prob4, void* stream, void* scratch) {
    mtp_top4_prob_sel(logits, n_vocab, dvocab, out_tok4, out_prob4, nullptr, nullptr, stream, scratch);
}

void mtp_b2_window_ids(int32_t* steps, int window, int branch_step, int32_t* ids, int64_t ids_stride, void* stream) {
    auto exp_props = sycl::ext::oneapi::experimental::properties{};
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
        ->template parallel_for<dpct_kernel_name<class mtp_b2_window_ids_k>>(
            sycl::nd_range<3>(sycl::range<3>(1, 2, 8) * sycl::range<3>(1, 1, 256),
                              sycl::range<3>(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item) {
                const int q = (int) item.get_group(1);
                int32_t* st0 = steps;
                int32_t* stq = steps + q * 4;
                const int n_kv = st0[1];
                const int start = (window > 0 && n_kv > window) ? (n_kv - window) : 0;
                const int width = n_kv - start;
                const int cell1_base = stq[0] - branch_step + 1;
                const int cut = width - branch_step;
                const int idx0 = (int) item.get_group(2) * 256 + (int) item.get_local_id(2);
                const int step_g = (int) item.get_group_range(2) * 256;
                for (int k = idx0; k < width; k += step_g) {
                    ids[(int64_t) q * ids_stride + k] = (q == 1 && k >= cut) ? (cell1_base + (k - cut)) : (start + k);
                }
                if (item.get_group(2) == 0 && item.get_local_id(2) == 0) stq[3] = width;
            });
}

void mtp_seed_b2(float* Rin, int64_t R_stride, int32_t* tok, const int32_t* m_top4_tok, void* stream) {
    const size_t n = (size_t) R_stride;
    const size_t blocks = (n + 255) / 256;
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
        ->template parallel_for<dpct_kernel_name<class mtp_seed_b2_k>>(
            sycl::nd_range<1>(blocks * 256, 256), [=](sycl::nd_item<1> item) {
                const size_t i = item.get_global_id(0);
                if (i < n) Rin[n + i] = Rin[i];
                if (i == 0) tok[1] = m_top4_tok[1];
            });
}

void mtp_select_b2(const float* R_src, int64_t R_stride, const int32_t* out_ids, const float* probs,
                   float* R_dst, int32_t* tok_dst, int32_t* m_out0, float* m_prob0,
                   int32_t* m_out1, float* m_prob1, int j, void* stream) {
    const size_t n2 = (size_t) (2 * R_stride);
    const size_t blocks = (n2 + 255) / 256;
    strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
        ->template parallel_for<dpct_kernel_name<class mtp_select_b2_k>>(
            sycl::nd_range<1>(blocks * 256, 256), [=](sycl::nd_item<1> item) {
                const size_t i = item.get_global_id(0);
                if (i < n2) R_dst[i] = R_src[i];
                if (i == 0) {
                    const int32_t t0 = out_ids[0], t1 = out_ids[1];
                    const float p0 = probs[0], p1 = probs[1];
                    tok_dst[0] = t0; tok_dst[1] = t1;
                    m_prob0[j] = p0; m_out0[j] = t0;
                    m_prob1[j] = p1; m_out1[j] = t1;
                }
            });
}

}  // namespace strata::kernels
