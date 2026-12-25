// a770_xmx_esimd.dp.cpp - Pure-ESIMD Alchemist Xe-HPG (DG2 / Arc A770) INT8 XMX (`dpas<8, 8, int32_t>`, exec_size=8)
// kernels for Q8_0 dense projections and Q6_K planar LM Head (with Compact Active-Row BAN_SKIP support).
// 0-ULP bit-exact to Wide32Q8 and native_mmvq_q6k_planar_kernel, ZERO extra VRAM.
// Opt-in: STRATA_A770_Q6_XMX=N (planar Q6_K head) and STRATA_A770_Q8_XMX=N (dense Q8_0), N = the smallest window that uses them.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/kprof.hpp"

#include <cstdint>
#include <cstdlib>

#if defined(STRATA_XMX_SG16) || defined(STRATA_NO_DG2_XMX)
// ahead-of-time builds for Xe2 or Xe-HPC only: their compiler has no 8-lane dpas, the callers fall back to the other kernels
namespace strata::kernels {
bool a770_q8_xmx_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool a770_q6k_planar_xmx_mmvq(const uint8_t*, const uint8_t*, const uint8_t*, const void*, const void*, float*, int, int, int, const int32_t*, int, void*) { return false; }
}  // namespace strata::kernels
#else
namespace strata::kernels {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

struct Q81BlockRaw {
    uint16_t ds[2];
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockRaw) == 36);

// Alchemist Xe-HPG (DG2): exec_size = 8, sdepth = 8, rcount = 8 -> 8 rows x 8 repeat vectors x 32 int8 MACs per instruction.
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<int32_t, 64> a770_dpas_s8(es::simd<uint32_t, 64> bw, es::simd<int32_t, 64> aw) {
    es::simd<int32_t, 64> bi = bw.template bit_cast_view<int32_t>();
    return xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t,
                     xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
        es::simd<int32_t, 64>(0), bi, aw);
}

#define A770_COMBINE_HI_LO_8(LO, HI) \
    es::bfn<(es::bfn_t::x | es::bfn_t::y)>(es::simd<uint32_t, 8>((LO) >> 16), es::simd<uint32_t, 8>((HI) << 16), (LO))

// =========================================================================
// 1. Q8_0 Dense / Shared / HC MMVQ (Alchemist Xe-HPG XMX exec_size=8)
// =========================================================================
template <int NT> class A770Q8XmxKernel;
template <int NT>
void launch_a770_q8_xmx(const uint8_t* weights, const Q81BlockRaw* acts, float* y,
                        int KB, int N, int ncols, sycl::queue* q) {
    static_assert(NT == 8 || NT == 16);
    constexpr int WG = 16;
    const uint32_t RB = uint32_t(KB) * 34u;
    const size_t t_tiles = (size_t) ((ncols + NT - 1) / NT);
    const size_t n_tiles = (size_t) ((N + 7) / 8);
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->template parallel_for<A770Q8XmxKernel<NT>>(
        sycl::nd_range<2>({t_tiles, n_tiles * WG}, {1, WG}),
        [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
            es::slm_init<32 * NT * 8 * 4>();
            const int t0 = (int) it.get_group(0) * NT;
            const int T_tile = (t0 + NT <= ncols) ? NT : (ncols - t0);
            const int base = (int) it.get_group(1) * 8;
            const int sid = (int) it.get_local_id(1);
            const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(weights);
            es::simd<uint32_t, 8> row(base, 1);
            auto valid = row < uint32_t(N);
            es::simd<uint32_t, 8> safe_row = row;
            safe_row.merge(uint32_t(N - 1), !valid);
            es::simd<uint32_t, 8> row_off = safe_row * RB;
            es::simd<float, 8> acc[2][NT];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int e = 0; e < NT; ++e) acc[half][e] = 0.f;
            }
            const bool odd_lane = (sid & 1) != 0;
            for (int kb = sid; kb < KB; kb += 16) {
                const uint32_t blk_off = uint32_t(kb) * 34u;
                es::simd<float, 8> d;
                es::simd<uint32_t, 64> bw;
                if (!odd_lane) {
                    es::simd<uint32_t, 8> wv[9];
#pragma unroll
                    for (int k = 0; k < 9; ++k)
                        wv[k] = es::gather<uint32_t, 8>(w_u32, row_off + (blk_off + uint32_t(k * 4)));
                    es::simd<uint16_t, 8> dh = wv[0] & 0xffffu;
                    d = dh.template bit_cast_view<sycl::half>().read();
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        bw.template select<8, 1>(k * 8) = A770_COMBINE_HI_LO_8(wv[k], wv[k + 1]);
                } else {
                    auto dw0 = es::gather<uint32_t, 8>(w_u32, row_off + (blk_off - 2u));
                    es::simd<uint16_t, 8> dh = dw0 >> 16;
                    d = dh.template bit_cast_view<sycl::half>().read();
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        bw.template select<8, 1>(k * 8) =
                            es::gather<uint32_t, 8>(w_u32, row_off + (blk_off + 2u + uint32_t(k * 4)));
                }
#pragma unroll
                for (int e0 = 0; e0 < NT; e0 += 4) {
                    es::simd<int32_t, 64> aw = 0;
                    float act_scale[4] = {};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if (e0 + e < T_tile) {
                            const uint8_t* raw = reinterpret_cast<const uint8_t*>(acts + (size_t) (t0 + e0 + e) * KB + kb);
                            es::simd<uint32_t, 8> offsets(4, 4);
                            auto u = es::gather<int32_t, 8>(reinterpret_cast<const int32_t*>(raw), offsets);
                            aw.template select<4, 1>(e * 16) = u.template select<4, 1>(0);
                            aw.template select<4, 1>(e * 16 + 12) = u.template select<4, 1>(4);
                            es::simd<uint16_t, 1> dsbits = reinterpret_cast<const uint16_t*>(raw)[0];
                            es::simd<float, 1> dsval = dsbits.template bit_cast_view<sycl::half>().read();
                            act_scale[e] = dsval[0];
                        }
                    }
                    es::simd<int32_t, 64> dots = a770_dpas_s8(bw, aw);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const es::simd<float, 8> factor = d * act_scale[e];
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            es::simd<int32_t, 8> ci = dots.template select<8, 1>(e * 16 + half * 8);
                            es::simd<float, 8> dot = ci;
                            const es::simd<float, 8> next = acc[half][e0 + e] + factor * dot;
                            acc[half][e0 + e].merge(next, valid);
                        }
                    }
                }
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int e = 0; e < NT; ++e)
                    es::slm_block_store<float, 8>(((sid * 2 + half) * NT + e) * 32, acc[half][e]);
            }
            es::barrier();
            if (sid < T_tile) {
                es::simd<float, 8> p[16];
#pragma unroll
                for (int v = 0; v < 16; ++v)
                    p[v] = es::slm_block_load<float, 8>((v * NT + sid) * 32) +
                           es::slm_block_load<float, 8>(((v + 16) * NT + sid) * 32);
#pragma unroll
                for (int off = 8; off; off >>= 1) {
#pragma unroll
                    for (int v = 0; v < off; ++v) p[v] += p[v + off];
                }
                float* yt = y + (size_t) (t0 + sid) * (size_t) N;
                es::scatter<float, 8>(yt, row * 4u, p[0], valid);
            }
        });
}

// =========================================================================
// 2. Q6_K Planar LM Head MMVQ (Alchemist Xe-HPG XMX exec_size=8 + Active-Row Skip)
// =========================================================================
template <int NT> class A770Q6KPlanarXmxKernel;
template <int NT>
void launch_a770_q6k_planar_xmx(const uint8_t* qlp, const uint8_t* qhp, const uint8_t* scp, const void* dp,
                                int n_in, int N, const Q81BlockRaw* acts, float* y, int ncols,
                                const int32_t* active_rows, int n_active, sycl::queue* q) {
#pragma clang fp contract(off)
    static_assert(NT == 8 || NT == 16);
    constexpr int WG = 32;
    const int blocks_per_row = n_in / 256;
    const int x_stride = blocks_per_row * 8;
    const uint32_t* ql_u32 = reinterpret_cast<const uint32_t*>(qlp);
    const uint32_t* qh_u32 = reinterpret_cast<const uint32_t*>(qhp);
    const uint32_t* sc_u32 = reinterpret_cast<const uint32_t*>(scp);
    const uint32_t* dp_u32 = reinterpret_cast<const uint32_t*>(dp);
    const bool compact = (active_rows != nullptr && n_active > 0);
    const int n_eff = compact ? n_active : N;
    const size_t t_tiles = (size_t) ((ncols + NT - 1) / NT);
    const size_t n_tiles = (size_t) ((n_eff + 7) / 8);
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->template parallel_for<A770Q6KPlanarXmxKernel<NT>>(
        sycl::nd_range<2>({t_tiles, n_tiles * WG}, {1, WG}),
        [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
            es::slm_init<32 * NT * 8 * 4>();
            const int t0 = (int) it.get_group(0) * NT;
            const int T_tile = (t0 + NT <= ncols) ? NT : (ncols - t0);
            const int base = (int) it.get_group(1) * 8;
            const int lane = (int) it.get_local_id(1);
            const int g = lane & 7;
            const int sub = lane >> 3;
            const int vh_shift = 2 * ((g & 3) >> 1);
            const int qh4_idx = 2 * (g >> 2) + (g & 1);
            const int bq8_offset = 4 * (g >> 2) + ((g & 3) >> 1);
            const int u_int4 = g & 1;
            es::simd<uint32_t, 8> idx(base, 1);
            auto valid = idx < uint32_t(n_eff);
            es::simd<uint32_t, 8> safe_idx = idx;
            safe_idx.merge(uint32_t(n_eff - 1), !valid);
            es::simd<uint32_t, 8> row = compact
                ? es::gather<uint32_t, 8>(reinterpret_cast<const uint32_t*>(active_rows), safe_idx * 4u)
                : safe_idx;
            es::simd<uint32_t, 8> row_bi = row * uint32_t(blocks_per_row);
            es::simd<float, 8> acc[NT];
#pragma unroll
            for (int e = 0; e < NT; ++e) acc[e] = 0.f;
            for (int kbx = sub; kbx < blocks_per_row; kbx += 4) {
                const int kby = kbx * 8;
                es::simd<uint32_t, 8> bi = row_bi + uint32_t(kbx);
                es::simd<uint32_t, 8> ql_base = bi * 128u + uint32_t(16 * g);
                es::simd<uint32_t, 8> qh_base = bi * 64u + uint32_t(16 * qh4_idx);
                es::simd<uint32_t, 64> bw;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    auto vl = es::gather<uint32_t, 8>(ql_u32, ql_base + uint32_t(4 * p));
                    auto vh = es::gather<uint32_t, 8>(qh_u32, qh_base + uint32_t(4 * p)) >> vh_shift;
                    es::simd<uint32_t, 8> r0 = (vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u);
                    es::simd<uint32_t, 8> r1 = ((vl >> 4) & 0x0f0f0f0fu) | (((vh >> 4) << 4) & 0x30303030u);
                    es::simd<int8_t, 32> b0 = r0.template bit_cast_view<int8_t>() - int8_t(32);
                    es::simd<int8_t, 32> b1 = r1.template bit_cast_view<int8_t>() - int8_t(32);
                    bw.template select<8, 1>(p * 8) = b0.template bit_cast_view<uint32_t>();
                    bw.template select<8, 1>((4 + p) * 8) = b1.template bit_cast_view<uint32_t>();
                }
                es::simd<uint32_t, 8> d_boff = bi * 2u;
                auto dw = es::gather<uint32_t, 8>(dp_u32, d_boff & ~3u);
                es::simd<uint16_t, 8> dh = (dw >> ((d_boff & 2u) * 8u)) & 0xffffu;
                es::simd<float, 8> d = dh.template bit_cast_view<sycl::half>().read();
                const uint32_t sc_g_off = uint32_t(2 * g);
                auto sw = es::gather<uint32_t, 8>(sc_u32, bi * 16u + (sc_g_off & ~3u));
                es::simd<uint32_t, 8> s2 = (sw >> ((sc_g_off & 2u) * 8u)) & 0xffffu;
                es::simd<int32_t, 8> sc0_i = es::simd<int32_t, 8>((s2 & 0xffu) ^ 0x80u) - 128;
                es::simd<int32_t, 8> sc1_i = es::simd<int32_t, 8>(((s2 >> 8) & 0xffu) ^ 0x80u) - 128;
                es::simd<float, 8> dsc0 = d * es::simd<float, 8>(sc0_i);
                es::simd<float, 8> dsc1 = d * es::simd<float, 8>(sc1_i);

#pragma unroll
                for (int e0 = 0; e0 < NT; e0 += 4) {
                    es::simd<int32_t, 64> aw = 0;
                    float ds0[4] = {}, ds1[4] = {};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if (e0 + e < T_tile) {
                            const Q81BlockRaw* xb = acts + (size_t) (t0 + e0 + e) * x_stride + kby + bq8_offset;
                            const uint8_t* raw0 = reinterpret_cast<const uint8_t*>(&xb[0]);
                            const uint8_t* raw1 = reinterpret_cast<const uint8_t*>(&xb[2]);
                            es::simd<uint32_t, 4> off4(uint32_t(4 + 16 * u_int4), 4);
                            aw.template select<4, 1>(e * 16) =
                                es::gather<int32_t, 4>(reinterpret_cast<const int32_t*>(raw0), off4);
                            aw.template select<4, 1>(e * 16 + 12) =
                                es::gather<int32_t, 4>(reinterpret_cast<const int32_t*>(raw1), off4);
                            es::simd<uint16_t, 1> d0b = reinterpret_cast<const uint16_t*>(raw0)[0];
                            es::simd<uint16_t, 1> d1b = reinterpret_cast<const uint16_t*>(raw1)[0];
                            es::simd<float, 1> d0f = d0b.template bit_cast_view<sycl::half>().read();
                            es::simd<float, 1> d1f = d1b.template bit_cast_view<sycl::half>().read();
                            ds0[e] = d0f[0];
                            ds1[e] = d1f[0];
                        }
                    }
                    es::simd<int32_t, 64> dots = a770_dpas_s8(bw, aw);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const es::simd<float, 8> s0 = dots.template select<8, 1>(e * 16);
                        const es::simd<float, 8> s1 = dots.template select<8, 1>(e * 16 + 8);
                        const es::simd<float, 8> p0 = (dsc0 * ds0[e]) * s0;
                        const es::simd<float, 8> p1 = (dsc1 * ds1[e]) * s1;
                        es::simd<float, 8> term = p0 + p1;
                        term.merge(0.f, !valid);
                        const es::simd<float, 8> next = acc[e0 + e] + term;
                        acc[e0 + e].merge(next, valid);
                    }
                }
            }
#pragma unroll
            for (int e = 0; e < NT; ++e)
                es::slm_block_store<float, 8>((lane * NT + e) * 32, acc[e]);
            es::barrier();
            if (lane < T_tile) {
                es::simd<float, 8> p[16];
#pragma unroll
                for (int v = 0; v < 16; ++v)
                    p[v] = es::slm_block_load<float, 8>((v * NT + lane) * 32) +
                           es::slm_block_load<float, 8>(((v + 16) * NT + lane) * 32);
#pragma unroll
                for (int off = 8; off; off >>= 1) {
#pragma unroll
                    for (int v = 0; v < off; ++v) p[v] += p[v + off];
                }
                float* yt = y + (size_t) (t0 + lane) * (size_t) N;
                es::scatter<float, 8>(yt, row * 4u, p[0], valid);
            }
        });
}

// 8-lane dpas exists on Alchemist only
bool alchemist(void* stream) { return strata::intel_gpu_gen(strata::q_of(stream)->get_device()) == strata::IntelGpuGen::Alchemist; }

}  // namespace

bool a770_q8_xmx_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!alchemist(stream)) return false;
    if (ncols < 1 || n_in <= 0 || (n_in % 512) != 0 || n_out <= 0) return false;
    const int KB = n_in / 32;
    if (uint64_t(n_out) * uint64_t(KB) * 34ull >= (1ull << 31)) return false;
    auto* q = strata::q_of(stream);
    if (ncols <= 8) launch_a770_q8_xmx<8>(static_cast<const uint8_t*>(weights), static_cast<const Q81BlockRaw*>(x_q8_1), y, KB, n_out, ncols, q);
    else launch_a770_q8_xmx<16>(static_cast<const uint8_t*>(weights), static_cast<const Q81BlockRaw*>(x_q8_1), y, KB, n_out, ncols, q);
    return true;
}

bool a770_q6k_planar_xmx_mmvq(const uint8_t* ql, const uint8_t* qh, const uint8_t* sc, const void* d_half,
                              const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                              const int32_t* active_rows, int n_active, void* stream) {
    if (!alchemist(stream)) return false;
    if (ncols < 1 || n_in <= 0 || (n_in % 256) != 0 || n_out <= 0) return false;
    const int blocks_per_row = n_in / 256;
    if (uint64_t(n_out) * uint64_t(blocks_per_row) * 128ull >= (1ull << 31)) return false;
    auto* q = strata::q_of(stream);
    if (ncols <= 8) launch_a770_q6k_planar_xmx<8>(ql, qh, sc, d_half, n_in, n_out, static_cast<const Q81BlockRaw*>(x_q8_1), y, ncols, active_rows, n_active, q);
    else launch_a770_q6k_planar_xmx<16>(ql, qh, sc, d_half, n_in, n_out, static_cast<const Q81BlockRaw*>(x_q8_1), y, ncols, active_rows, n_active, q);
    return true;
}

}  // namespace strata::kernels
#endif
