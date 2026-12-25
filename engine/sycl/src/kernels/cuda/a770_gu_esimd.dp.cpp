// a770_gu_esimd.dp.cpp - Arc A770 (Alchemist, DG2): the Q4_K (12) / Q5_K (13) gate/up rows of the grouped experts
// (n_embd 2048, n_ff 512), hand-written (ESIMD). Opt-in: STRATA_A770_GU_ESIMD=1, decode windows only (at most 128 entries).
//
// Why: a770q4k::gu (iq_kernels.dp.cpp) is bound by its weight reads, not by its arithmetic - one SIMD16 sub-group per row
// fetches the row with 33 gathers of 16 scattered dwords (measured, gu_bench: 268-293 GB/s; the same reads
// without any arithmetic 354-370 GB/s; contiguous block loads 400-410 GB/s). Here one hardware thread takes one row and
// reads it with contiguous block loads; the activations come from a table packed once per call (a770_gu_esimd_pack):
// per entry 640 dwords - for each Q4_K block b of the row the qs of the q8_1 blocks 8b+0,2,4,6 (the sub-blocks that sit in
// the low nibbles) and then of 8b+1,3,5,7 (high nibbles); at 512 the 64 d8 as floats and at 576 the 64 sums of the qs,
// both in the order [4b+m] = block 8b+2m, [32+4b+m] = block 8b+2m+1.
//
// The bits are those of a770q4k::gu: the same integer dot products (integer sums are exact in any order), the same float
// chain per (block, half) "lane" - sd = d8*f, then fma three times, v = fma(d, sd, -(dmin*sm)) - and the same reduction
// over the 16 lanes (halves: l + l+8, then +4, +2, +1, which is what reduce_over_group compiles to there).
// gu_bench (variants 0 and 8) checks it: equal checksums of the outputs.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include "strata/kprof.hpp"
#include "strata/core/geometry.hpp"

#include <cstdint>
#include <cstdlib>
#include <functional>

namespace strata::kernels {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

struct Q81Raw {   // block_q8_1
    sycl::half ds[2];
    int8_t qs[32];
};
static_assert(sizeof(Q81Raw) == 36);

constexpr int kTab = 640;   // dwords per entry

#define A770_GU_HINT es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>}
#define A770_GU_WHINT es::properties{es::cache_hint_L1<es::cache_hint::streaming>, es::cache_hint_L2<es::cache_hint::uncached>}

class A770GuPack;
class A770GuPackTok;
template <int TG, int MODE, bool TOK_IDX = false> class A770GuEsimd;
template <int TG, bool TOK_IDX> class A770GuEsimdStream;

// MODE 5: Streaming block-by-block low-register kernel (8 GRFs for lo/hi instead of 64 GRFs, L1/L2 streaming weights,
// L1/L2 cached activations; bit-identical to MODE 0..4).
template <int TG, bool TOK_IDX>
void rows_stream(unsigned groups, sycl::queue* s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_tok, const int32_t* tab, int64_t ff, size_t up_off,
                 float* gate, float* up) {
    constexpr int BB = TG == 12 ? 144 : 176;
    constexpr int QD = TG == 12 ? 4 : 12;
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<A770GuEsimdStream<TG, TOK_IDX>>(
        sycl::range<2>((size_t) groups, (size_t) (2 * ff)), [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
            const int ng = *n_groups;
            if ((int) id[0] >= ng) return;
            const int row = (int) id[1];
            const bool is_up = row >= ff;
            const int r = is_up ? row - (int) ff : row;
            float* out = (is_up ? up : gate) + r;
            const es::simd<int, 8> sh8({0, 16, 0, 16, 8, 24, 8, 24});
            const es::simd<int, 16> z(0);
            for (int g = (int) id[0]; g < ng; g += (int) groups) {
                const uint8_t* rowp = (const uint8_t*) grp_ptr[g] + (is_up ? up_off : 0) + (size_t) r * (8 * BB);
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int eb = e0; eb < e1; eb += 4) {
                    const int nc = (e1 - eb) < 4 ? (e1 - eb) : 4;
                    es::simd<float, 16> V0(0.0f), V1(0.0f), V2(0.0f), V3(0.0f);
#pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        const int* bp = (const int*) (rowp + BB * b);
                        es::simd<int, 4> H;
                        es::simd<int, 32> Q;
                        es::simd<int, 8> QH;
                        if (b < 7) {
                            es::simd<int, 64> A = es::block_load<int, 64>(bp, A770_GU_WHINT);
                            H = A.select<4, 1>(0);
                            Q = A.select<32, 1>(QD);
                            if constexpr (TG == 13) QH = A.select<8, 1>(4);
                        } else {
                            es::simd<int, 16> A = es::block_load<int, 16>(bp, A770_GU_WHINT);
                            H = A.select<4, 1>(0);
                            Q = es::block_load<int, 32>(bp + QD, A770_GU_WHINT);
                            if constexpr (TG == 13) QH = A.select<8, 1>(4);
                        }
                        es::simd<int, 32> lo = Q & 0x0F0F0F0F, hi = (Q >> 4) & 0x0F0F0F0F;
                        if constexpr (TG == 13) {
                            const es::simd<int, 32> shE({0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2,
                                                         4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6});
                            es::simd<int, 32> q4;
                            q4.select<8, 1>(0) = QH; q4.select<8, 1>(8) = QH;
                            q4.select<8, 1>(16) = QH; q4.select<8, 1>(24) = QH;
                            lo |= ((q4 >> shE) << 4) & 0x10101010;
                            hi |= ((q4 >> (shE + 1)) << 4) & 0x10101010;
                        }
                        const int h0 = H[0], h1 = H[1], h2 = H[2], h3 = H[3];
                        es::simd<int, 1> d0i(h0);
                        es::simd<sycl::half, 2> d0h = d0i.bit_cast_view<sycl::half>();
                        const es::simd<float, 2> d0f = es::convert<float>(d0h);
                        const es::simd<float, 2> d2(d0f[0]), dm2(d0f[1]);
                        const es::simd<int, 8> a0 = es::simd<int, 8>(h1) >> sh8;
                        const es::simd<int, 8> a1 = es::simd<int, 8>(h2) >> sh8;
                        const es::simd<int, 8> a2 = es::simd<int, 8>(h3) >> sh8;
                        es::simd<int, 8> scl = a0 & 63, sch = (a2 & 15) | (((a0 >> 6) & 3) << 4);
                        es::simd<int, 8> mnl = a1 & 63, mnh = ((a2 >> 4) & 15) | (((a1 >> 6) & 3) << 4);
                        es::simd<int, 4> scE, scO, mnE, mnO;
                        scE.select<2, 1>(0) = scl.select<2, 1>(0); scE.select<2, 1>(2) = sch.select<2, 1>(2);
                        scO.select<2, 1>(0) = scl.select<2, 1>(4); scO.select<2, 1>(2) = sch.select<2, 1>(6);
                        mnE.select<2, 1>(0) = mnl.select<2, 1>(0); mnE.select<2, 1>(2) = mnh.select<2, 1>(2);
                        mnO.select<2, 1>(0) = mnl.select<2, 1>(4); mnO.select<2, 1>(2) = mnh.select<2, 1>(6);
                        const es::simd<int, 16> w0 = lo.select<16, 2>(0), w1 = lo.select<16, 2>(1);
                        const es::simd<int, 16> x0 = hi.select<16, 2>(0), x1 = hi.select<16, 2>(1);
                        for (int c = 0; c < nc; ++c) {
                            const int e = eb + c;
                            const int32_t* tb = tab + (size_t) (TOK_IDX ? ent_tok[e] : e) * kTab;
                            es::simd<int, 64> U = es::block_load<int, 64>(tb + 64 * b, A770_GU_HINT);
                            const es::simd<int, 16> u0 = U.select<16, 2>(0), u1 = U.select<16, 2>(1);
                            const es::simd<int, 16> y0 = U.select<16, 2>(32), y1 = U.select<16, 2>(33);
                            es::simd<int, 16> aE = es::dp4a<int>(es::dp4a<int>(z, w0, u0), w1, u1);
                            es::simd<int, 16> aO = es::dp4a<int>(es::dp4a<int>(z, x0, y0), x1, y1);
                            es::simd<int, 8> e8 = aE.select<8, 2>(0) + aE.select<8, 2>(1);
                            es::simd<int, 8> o8 = aO.select<8, 2>(0) + aO.select<8, 2>(1);
                            const es::simd<int, 4> dotE = e8.select<4, 2>(0) + e8.select<4, 2>(1);
                            const es::simd<int, 4> dotO = o8.select<4, 2>(0) + o8.select<4, 2>(1);
                            es::simd<float, 4> d8E = es::block_load<float, 4>((const float*) (tb + 512) + 4 * b, A770_GU_HINT);
                            es::simd<float, 4> d8O = es::block_load<float, 4>((const float*) (tb + 512 + 32) + 4 * b, A770_GU_HINT);
                            const es::simd<int, 4> suE = es::block_load<int, 4>(tb + 576 + 4 * b, A770_GU_HINT);
                            const es::simd<int, 4> suO = es::block_load<int, 4>(tb + 576 + 32 + 4 * b, A770_GU_HINT);
                            es::simd<float, 4> fE = es::convert<float>(dotE * scE);
                            es::simd<float, 4> fO = es::convert<float>(dotO * scO);
                            es::simd<float, 4> gE = es::convert<float>(suE * mnE);
                            es::simd<float, 4> gO = es::convert<float>(suO * mnO);
                            const es::simd<float, 2> k0 = d8E.select<2, 2>(0), k1 = d8O.select<2, 2>(0);
                            const es::simd<float, 2> k2 = d8E.select<2, 2>(1), k3 = d8O.select<2, 2>(1);
                            const es::simd<float, 2> f0 = fE.select<2, 2>(0), f1 = fO.select<2, 2>(0);
                            const es::simd<float, 2> f2 = fE.select<2, 2>(1), f3 = fO.select<2, 2>(1);
                            const es::simd<float, 2> g0 = gE.select<2, 2>(0), g1 = gO.select<2, 2>(0);
                            const es::simd<float, 2> g2 = gE.select<2, 2>(1), g3 = gO.select<2, 2>(1);
                            es::simd<float, 2> sd = k0 * f0, sm = k0 * g0;
                            sd = esx::fma(k1, f1, sd); sd = esx::fma(k2, f2, sd); sd = esx::fma(k3, f3, sd);
                            sm = esx::fma(k1, g1, sm); sm = esx::fma(k2, g2, sm); sm = esx::fma(k3, g3, sm);
                            const es::simd<float, 2> t = dm2 * sm;
                            const es::simd<float, 2> v2 = esx::fma(d2, sd, es::simd<float, 2>(-t));
                            if (c == 0) V0.select<2, 1>(2 * b) = v2;
                            else if (c == 1) V1.select<2, 1>(2 * b) = v2;
                            else if (c == 2) V2.select<2, 1>(2 * b) = v2;
                            else V3.select<2, 1>(2 * b) = v2;
                        }
                    }
                    out[(size_t) (eb + 0) * ff] = es::reduce<float>(V0, std::plus<>());
                    if (nc > 1) out[(size_t) (eb + 1) * ff] = es::reduce<float>(V1, std::plus<>());
                    if (nc > 2) out[(size_t) (eb + 2) * ff] = es::reduce<float>(V2, std::plus<>());
                    if (nc > 3) out[(size_t) (eb + 3) * ff] = es::reduce<float>(V3, std::plus<>());
                }
            }
        });
}

// MODE (STRATA_A770_GU_ESIMD_MODE, a measuring aid): 0 loads block by block as it decodes | 1 all block loads first | 2 the row in 5 / 6
// loads of 64 dwords first | 3 two loads per block (16 + 32 dwords) | 4 one load of 64 dwords per block (the last block as in 3)
template <int TG, int MODE, bool TOK_IDX = false>
void rows(unsigned groups, sycl::queue* s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
          const int32_t* ent_tok, const int32_t* tab, int64_t ff, size_t up_off, float* gate, float* up) {
    constexpr int BB = TG == 12 ? 144 : 176;   // block bytes: d, dmin, scales[12], (Q5_K: qh[32],) qs[128]
    constexpr int QD = TG == 12 ? 4 : 12;      // dword offset of qs in the block
    constexpr int BD = BB / 4, RD = 8 * BD;    // dwords per block and per row (288 / 352 = 4 / 5 * 64 + 32)
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<A770GuEsimd<TG, MODE, TOK_IDX>>(sycl::range<2>((size_t) groups, (size_t) (2 * ff)), [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
        const int ng = *n_groups;
        if ((int) id[0] >= ng) return;
        const int row = (int) id[1];
        const bool is_up = row >= ff;
        const int r = is_up ? row - (int) ff : row;
        float* out = (is_up ? up : gate) + r;
        const es::simd<int, 8> sh8({0, 16, 0, 16, 8, 24, 8, 24});
        const es::simd<int, 16> z(0);
        for (int g = (int) id[0]; g < ng; g += (int) groups) {
            const uint8_t* rowp = (const uint8_t*) grp_ptr[g] + (is_up ? up_off : 0) + (size_t) r * (8 * BB);
            es::simd<int, 256> LO, HI;              // [32b + 8m + k] = dword k of sub-block 2m (LO) / 2m+1 (HI) of block b
            es::simd<int, 32> scE, scO, mnE, mnO;   // [4b + m] = scale / min of sub-block 2m (E) / 2m+1 (O) of block b
            es::simd<int, 8> DD;                    // the d | dmin halves of the 8 blocks
            es::simd<int, 4> Hb[8];
            es::simd<int, 8> QHb[8];
            es::simd<int, 32> Qb[8];
            if constexpr (MODE == 2 || MODE == 6) {
                es::simd<int, RD> W;
                const int* rp = (const int*) rowp;
#pragma unroll
                for (int i = 0; i < RD / 64; ++i) {
                    if constexpr (MODE == 6) W.template select<64, 1>(64 * i) = es::block_load<int, 64>(rp + 64 * i, A770_GU_WHINT);
                    else W.template select<64, 1>(64 * i) = es::block_load<int, 64>(rp + 64 * i, A770_GU_HINT);
                }
                if constexpr (MODE == 6) W.template select<32, 1>(RD - 32) = es::block_load<int, 32>(rp + RD - 32, A770_GU_WHINT);
                else W.template select<32, 1>(RD - 32) = es::block_load<int, 32>(rp + RD - 32);
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    Hb[b] = W.template select<4, 1>(BD * b);
                    Qb[b] = W.template select<32, 1>(BD * b + QD);
                    if constexpr (TG == 13) QHb[b] = W.template select<8, 1>(BD * b + 4);
                }
            } else if constexpr (MODE == 1) {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int* bp = (const int*) (rowp + BB * b);
                    Hb[b] = es::block_load<int, 4>(bp);
                    Qb[b] = es::block_load<int, 32>(bp + QD);
                    if constexpr (TG == 13) QHb[b] = es::block_load<int, 8>(bp + 4);
                }
            } else if constexpr (MODE == 3 || MODE == 4) {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int* bp = (const int*) (rowp + BB * b);
                    if (MODE == 4 && b < 7) {   // one load of 64 dwords: reads on into the next block of the same row
                        es::simd<int, 64> A = es::block_load<int, 64>(bp, A770_GU_HINT);
                        Hb[b] = A.select<4, 1>(0);
                        Qb[b] = A.select<32, 1>(QD);
                        if constexpr (TG == 13) QHb[b] = A.select<8, 1>(4);
                    } else {                    // two loads: the first 16 dwords (d, dmin, scales, Q5_K: qh), then qs
                        es::simd<int, 16> A = es::block_load<int, 16>(bp);
                        Hb[b] = A.select<4, 1>(0);
                        Qb[b] = es::block_load<int, 32>(bp + QD);
                        if constexpr (TG == 13) QHb[b] = A.select<8, 1>(4);
                    }
                }
            }
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                if constexpr (MODE == 0) {
                    const int* bp = (const int*) (rowp + BB * b);
                    Hb[b] = es::block_load<int, 4>(bp);
                    Qb[b] = es::block_load<int, 32>(bp + QD);
                    if constexpr (TG == 13) QHb[b] = es::block_load<int, 8>(bp + 4);
                }
                const es::simd<int, 4> H = Hb[b];
                const es::simd<int, 32> Q = Qb[b];
                es::simd<int, 32> lo = Q & 0x0F0F0F0F, hi = (Q >> 4) & 0x0F0F0F0F;
                if constexpr (TG == 13) {   // bit j of qh[t] is the 5th bit of value t of sub-block j
                    const es::simd<int, 8> QH = QHb[b];
                    const es::simd<int, 32> shE({0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6});
                    es::simd<int, 32> q4;
                    q4.select<8, 1>(0) = QH; q4.select<8, 1>(8) = QH; q4.select<8, 1>(16) = QH; q4.select<8, 1>(24) = QH;
                    lo |= ((q4 >> shE) << 4) & 0x10101010;
                    hi |= ((q4 >> (shE + 1)) << 4) & 0x10101010;
                }
                LO.select<32, 1>(32 * b) = lo;
                HI.select<32, 1>(32 * b) = hi;
                const int h0 = H[0], h1 = H[1], h2 = H[2], h3 = H[3];
                DD[b] = h0;
                // ggml get_scale_min_k4 for the sub-blocks 0, 2, 4, 6, 1, 3, 5, 7: the low form holds for 0..3, the high one for 4..7
                const es::simd<int, 8> a0 = es::simd<int, 8>(h1) >> sh8, a1 = es::simd<int, 8>(h2) >> sh8, a2 = es::simd<int, 8>(h3) >> sh8;
                es::simd<int, 8> scl = a0 & 63, sch = (a2 & 15) | (((a0 >> 6) & 3) << 4);
                es::simd<int, 8> mnl = a1 & 63, mnh = ((a2 >> 4) & 15) | (((a1 >> 6) & 3) << 4);
                { const es::simd<int, 2> t0 = scl.select<2, 1>(0), t1 = sch.select<2, 1>(2), t2 = scl.select<2, 1>(4), t3 = sch.select<2, 1>(6);
                  scE.select<2, 1>(4 * b) = t0; scE.select<2, 1>(4 * b + 2) = t1; scO.select<2, 1>(4 * b) = t2; scO.select<2, 1>(4 * b + 2) = t3; }
                { const es::simd<int, 2> t0 = mnl.select<2, 1>(0), t1 = mnh.select<2, 1>(2), t2 = mnl.select<2, 1>(4), t3 = mnh.select<2, 1>(6);
                  mnE.select<2, 1>(4 * b) = t0; mnE.select<2, 1>(4 * b + 2) = t1; mnO.select<2, 1>(4 * b) = t2; mnO.select<2, 1>(4 * b + 2) = t3; }
            }
            es::simd<sycl::half, 16> hh = DD.bit_cast_view<sycl::half>();
            es::simd<float, 16> dmf = es::convert<float>(hh);   // d0, dmin0, d1, dmin1, ...
            es::simd<float, 16> d16, dm16;                       // lane 2b + h: d / dmin of block b
            { const es::simd<float, 8> dv = dmf.select<8, 2>(0), mv = dmf.select<8, 2>(1);
              d16.select<8, 2>(0) = dv; d16.select<8, 2>(1) = dv; dm16.select<8, 2>(0) = mv; dm16.select<8, 2>(1) = mv; }
            const int e0 = grp_start[g], e1 = grp_start[g + 1];
            for (int e = e0; e < e1; ++e) {
                const int32_t* tb = tab + (size_t) (TOK_IDX ? ent_tok[e] : e) * kTab;
                es::simd<int, 32> dotE, dotO;
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    es::simd<int, 64> U = es::block_load<int, 64>(tb + 64 * b, A770_GU_HINT);
                    const es::simd<int, 16> w0 = LO.select<16, 2>(32 * b), w1 = LO.select<16, 2>(32 * b + 1), u0 = U.select<16, 2>(0), u1 = U.select<16, 2>(1);
                    es::simd<int, 16> aE = es::dp4a<int>(es::dp4a<int>(z, w0, u0), w1, u1);   // [k] = dwords 2k, 2k+1: 4 per sub-block
                    const es::simd<int, 16> x0 = HI.select<16, 2>(32 * b), x1 = HI.select<16, 2>(32 * b + 1), y0 = U.select<16, 2>(32), y1 = U.select<16, 2>(33);
                    es::simd<int, 16> aO = es::dp4a<int>(es::dp4a<int>(z, x0, y0), x1, y1);
                    es::simd<int, 8> e8 = aE.select<8, 2>(0) + aE.select<8, 2>(1), o8 = aO.select<8, 2>(0) + aO.select<8, 2>(1);
                    const es::simd<int, 4> e4 = e8.select<4, 2>(0) + e8.select<4, 2>(1), o4 = o8.select<4, 2>(0) + o8.select<4, 2>(1);
                    dotE.select<4, 1>(4 * b) = e4;
                    dotO.select<4, 1>(4 * b) = o4;
                }
                es::simd<float, 64> d8 = es::block_load<float, 64>((const float*) (tb + 512), A770_GU_HINT);
                es::simd<int, 64> sums = es::block_load<int, 64>(tb + 576, A770_GU_HINT);
                const es::simd<int, 32> suE = sums.select<32, 1>(0), suO = sums.select<32, 1>(32);
                const es::simd<int, 32> iE = dotE * scE, iO = dotO * scO, jE = suE * mnE, jO = suO * mnO;
                es::simd<float, 32> fE = es::convert<float>(iE), fO = es::convert<float>(iO), gE = es::convert<float>(jE), gO = es::convert<float>(jO);
                // lane 2b + h, step i: sub-block 4h + i = E[2h] (i 0), O[2h] (1), E[2h+1] (2), O[2h+1] (3); d8 the same way
                const es::simd<float, 16> k0 = d8.select<16, 2>(0), k1 = d8.select<16, 2>(32), k2 = d8.select<16, 2>(1), k3 = d8.select<16, 2>(33);
                const es::simd<float, 16> f0 = fE.select<16, 2>(0), f1 = fO.select<16, 2>(0), f2 = fE.select<16, 2>(1), f3 = fO.select<16, 2>(1);
                const es::simd<float, 16> g0 = gE.select<16, 2>(0), g1 = gO.select<16, 2>(0), g2 = gE.select<16, 2>(1), g3 = gO.select<16, 2>(1);
                es::simd<float, 16> sd = k0 * f0, sm = k0 * g0;
                sd = esx::fma(k1, f1, sd); sd = esx::fma(k2, f2, sd); sd = esx::fma(k3, f3, sd);
                sm = esx::fma(k1, g1, sm); sm = esx::fma(k2, g2, sm); sm = esx::fma(k3, g3, sm);
                const es::simd<float, 16> t = dm16 * sm;
                const es::simd<float, 16> v = esx::fma(d16, sd, es::simd<float, 16>(-t));
                out[(size_t) e * ff] = es::reduce<float>(v, std::plus<>());
            }
        }
    });
}

}  // namespace

// the activation table of the call's own entries [grp_start[0], grp_start[*n_groups]); cap_entries rows of 640 dwords
void a770_gu_esimd_pack(sycl::queue* s, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                        const void* x_q8_1, int32_t* tab, int cap_entries) {
    const Q81Raw* X = (const Q81Raw*) x_q8_1;
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<A770GuPack>(sycl::range<1>((size_t) cap_entries * 64), [=](sycl::id<1> id) {
        const int e = (int) (id[0] >> 6), xbk = (int) (id[0] & 63), b = xbk >> 3, j = xbk & 7, m = j >> 1, par = j & 1;
        if (e < grp_start[0] || e >= grp_start[*n_groups]) return;
        const Q81Raw& a = X[(size_t) ent_tok[e] * 64 + xbk];
        int32_t* base = tab + (size_t) e * kTab;
        const int* u = (const int*) a.qs;
        int sum = 0;
        for (int k = 0; k < 8; ++k) base[b * 64 + par * 32 + m * 8 + k] = u[k];
        for (int k = 0; k < 32; ++k) sum += a.qs[k];
        ((float*) base)[512 + par * 32 + 4 * b + m] = (float) a.ds[0];
        base[576 + par * 32 + 4 * b + m] = sum;
    });
}

// Token-indexed pack: only n_tok (<= 8) token rows instead of up to 64 duplicate entry copies (20 KB fits in L1!).
void a770_gu_esimd_pack_tok(sycl::queue* s, const void* x_q8_1, int32_t* tab, int n_tok) {
    const Q81Raw* X = (const Q81Raw*) x_q8_1;
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<A770GuPackTok>(sycl::range<1>((size_t) n_tok * 64), [=](sycl::id<1> id) {
        const int tok = (int) (id[0] >> 6), xbk = (int) (id[0] & 63), b = xbk >> 3, j = xbk & 7, m = j >> 1, par = j & 1;
        const Q81Raw& a = X[(size_t) tok * 64 + xbk];
        int32_t* base = tab + (size_t) tok * kTab;
        const int* u = (const int*) a.qs;
        int sum = 0;
        for (int k = 0; k < 8; ++k) base[b * 64 + par * 32 + m * 8 + k] = u[k];
        for (int k = 0; k < 32; ++k) sum += a.qs[k];
        ((float*) base)[512 + par * 32 + 4 * b + m] = (float) a.ds[0];
        base[576 + par * 32 + 4 * b + m] = sum;
    });
}

// false while the entries of a call are not a whole window of tokens x 8 experts (experts split over two GPUs)
thread_local bool g_a770_gu_whole_window = true;

// tg 12 / 13 only; tab holds cap_entries * 640 dwords on the device of the queue
void a770_gu_esimd(int tg, unsigned groups, void* stream, const unsigned long long* grp_ptr, const int32_t* grp_start,
                   const int32_t* n_groups, const int32_t* ent_tok, const void* x_q8_1, int64_t n_ff, int64_t up_off,
                   int32_t* tab, int cap_entries, float* gate, float* up) {
    sycl::queue* s = (sycl::queue*) stream;
    static const bool tok_pack = [] { const char* e = std::getenv("STRATA_A770_GU_TOK_PACK"); return e && e[0] == '1'; }();
    // measured (gu_bench, 20 experts / 4 tokens, 128 registers): Q4_K 88.0 us with STRATA_A770_Q4K alone, modes 0..4: 75.1 76.6 70.4 79.7 80.1;
    // Q5_K 100.9 us with it, modes 0..4: 96.9 96.5 97.8 103.2 91.2
    static const int env_mode = [] { const char* e = std::getenv("STRATA_A770_GU_ESIMD_MODE"); return e ? std::atoi(e) : -1; }();
    const int mode = env_mode >= 0 ? env_mode : (tg == 12 ? 2 : 4);
    if (tok_pack && g_a770_gu_whole_window && strata::core::kCompiledGeometry.n_expert_used == 8 && (cap_entries % 8 == 0)) {
        const int n_tok = cap_entries / 8;
        a770_gu_esimd_pack_tok(s, x_q8_1, tab, n_tok);
        if (mode == 5) {
            if (tg == 12) rows_stream<12, true>(groups, s, grp_ptr, grp_start, n_groups, ent_tok, tab, n_ff, (size_t) up_off, gate, up);
            else rows_stream<13, true>(groups, s, grp_ptr, grp_start, n_groups, ent_tok, tab, n_ff, (size_t) up_off, gate, up);
            return;
        }
#define A770_GU_ROWS_TOK(T, M) rows<T, M, true>(groups, s, grp_ptr, grp_start, n_groups, ent_tok, tab, n_ff, (size_t) up_off, gate, up)
#define A770_GU_PICK_TOK(T) switch (mode) { case 1: A770_GU_ROWS_TOK(T, 1); break; case 2: A770_GU_ROWS_TOK(T, 2); break; case 3: A770_GU_ROWS_TOK(T, 3); break; \
                                            case 4: A770_GU_ROWS_TOK(T, 4); break; case 6: A770_GU_ROWS_TOK(T, 6); break; default: A770_GU_ROWS_TOK(T, 0); }
        if (tg == 12) A770_GU_PICK_TOK(12) else A770_GU_PICK_TOK(13)
#undef A770_GU_PICK_TOK
#undef A770_GU_ROWS_TOK
        return;
    }
    a770_gu_esimd_pack(s, grp_start, n_groups, ent_tok, x_q8_1, tab, cap_entries);
    if (mode == 5) {
        if (tg == 12) rows_stream<12, false>(groups, s, grp_ptr, grp_start, n_groups, ent_tok, tab, n_ff, (size_t) up_off, gate, up);
        else rows_stream<13, false>(groups, s, grp_ptr, grp_start, n_groups, ent_tok, tab, n_ff, (size_t) up_off, gate, up);
        return;
    }
#define A770_GU_ROWS(T, M) rows<T, M, false>(groups, s, grp_ptr, grp_start, n_groups, ent_tok, tab, n_ff, (size_t) up_off, gate, up)
#define A770_GU_PICK(T) switch (mode) { case 1: A770_GU_ROWS(T, 1); break; case 2: A770_GU_ROWS(T, 2); break; case 3: A770_GU_ROWS(T, 3); break; \
                                 case 4: A770_GU_ROWS(T, 4); break; case 6: A770_GU_ROWS(T, 6); break; default: A770_GU_ROWS(T, 0); }
    if (tg == 12) A770_GU_PICK(12) else A770_GU_PICK(13)
#undef A770_GU_PICK
#undef A770_GU_ROWS
}

namespace {

template <int T, bool PAIR> class A770Q8Esimd;
template <int T> class A770Q40Esimd;

template <int T, bool PAIR>
void launch_a770_q8_esimd(sycl::queue* s, const uint32_t* w1, const uint32_t* w2,
                          const uint32_t* x_u32, float* y1, float* y2, int KB, int n_out) {
    const int n_chunks = KB / 8;
    const size_t row_dw = (size_t) (KB / 2) * 17u;
    const size_t total_rows = PAIR ? (size_t) n_out * 2u : (size_t) n_out;
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<A770Q8Esimd<T, PAIR>>(
        sycl::range<1>(total_rows), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int gid = (int) id[0];
            const bool second = PAIR && (gid >= n_out);
            const int row = second ? (gid - n_out) : gid;
            const uint32_t* wbase = (second ? w2 : w1) + (size_t) row * row_dw;
            float* yout = second ? y2 : y1;
            const es::simd<int, 32> z32(0);
            float acc[T];
#pragma unroll
            for (int c = 0; c < T; ++c) acc[c] = 0.0f;
            for (int ch = 0; ch < n_chunks; ++ch) {
                const uint32_t* wp = wbase + (size_t) ch * 68u;
                es::simd<uint32_t, 68> W;
                W.template select<64, 1>(0) = es::block_load<uint32_t, 64>(wp, A770_GU_HINT);
                W.template select<4, 1>(64) = es::block_load<uint32_t, 4>(wp + 64, A770_GU_HINT);
                es::simd<int, 64> WQ;
                es::simd<uint16_t, 8> dw_u16;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int o = 17 * p;
                    dw_u16[2 * p] = (uint16_t) (W[o] & 0xFFFFu);
                    dw_u16[2 * p + 1] = (uint16_t) (W[o + 8] >> 16);
                    const es::simd<uint32_t, 8> lo = W.template select<8, 1>(o);
                    const es::simd<uint32_t, 8> hi = W.template select<8, 1>(o + 1);
                    es::simd<uint32_t, 8> qe = (lo >> 16) | (hi << 16);
                    es::simd<uint32_t, 8> qo = W.template select<8, 1>(o + 9);
                    WQ.template select<8, 1>(16 * p) = qe.template bit_cast_view<int>();
                    WQ.template select<8, 1>(16 * p + 8) = qo.template bit_cast_view<int>();
                }
                const es::simd<sycl::half, 8> dwh = dw_u16.template bit_cast_view<sycl::half>();
                const es::simd<float, 8> dw = es::convert<float>(dwh);
                const es::simd<int, 32> w0 = WQ.template select<32, 2>(0);
                const es::simd<int, 32> w1v = WQ.template select<32, 2>(1);
#pragma unroll
                for (int c = 0; c < T; ++c) {
                    const uint32_t* xp = x_u32 + ((size_t) c * (size_t) KB + (size_t) ch * 8u) * 9u;
                    es::simd<uint32_t, 72> U;
                    U.template select<64, 1>(0) = es::block_load<uint32_t, 64>(xp, A770_GU_HINT);
                    U.template select<8, 1>(64) = es::block_load<uint32_t, 8>(xp + 64, A770_GU_HINT);
                    es::simd<int, 64> XQ;
                    es::simd<uint16_t, 8> dx_u16;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dx_u16[j] = (uint16_t) (U[9 * j] & 0xFFFFu);
                        es::simd<uint32_t, 8> xu = U.template select<8, 1>(9 * j + 1);
                        XQ.template select<8, 1>(8 * j) = xu.template bit_cast_view<int>();
                    }
                    const es::simd<sycl::half, 8> dxh = dx_u16.template bit_cast_view<sycl::half>();
                    const es::simd<float, 8> dx = es::convert<float>(dxh);
                    const es::simd<int, 32> x0 = XQ.template select<32, 2>(0);
                    const es::simd<int, 32> x1 = XQ.template select<32, 2>(1);
                    es::simd<int, 32> d32 = es::dp4a<int>(es::dp4a<int>(z32, w0, x0), w1v, x1);
                    es::simd<int, 16> d16 = d32.template select<16, 2>(0) + d32.template select<16, 2>(1);
                    const es::simd<int, 8> dot8 = d16.template select<8, 2>(0) + d16.template select<8, 2>(1);
                    acc[c] += es::reduce<float>(dw * dx * es::convert<float>(dot8), std::plus<>());
                }
            }
#pragma unroll
            for (int c = 0; c < T; ++c) yout[(size_t) c * (size_t) n_out + (size_t) row] = acc[c];
        });
}

template <int T>
void launch_a770_q4_0_esimd(sycl::queue* s, const uint32_t* w_u32,
                            const uint32_t* x_u32, float* y, int KB, int n_out) {
    const int n_chunks = KB / 8;
    const size_t row_dw = (size_t) (KB / 2) * 9u;
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<A770Q40Esimd<T>>(
        sycl::range<1>((size_t) n_out), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int row = (int) id[0];
            const uint32_t* wbase = w_u32 + (size_t) row * row_dw;
            const es::simd<int, 32> z32(0);
            float acc[T];
#pragma unroll
            for (int c = 0; c < T; ++c) acc[c] = 0.0f;
            if (KB == 64) {
                es::simd<uint32_t, 288> Wall;
                Wall.template select<64, 1>(0) = es::block_load<uint32_t, 64>(wbase, A770_GU_HINT);
                Wall.template select<64, 1>(64) = es::block_load<uint32_t, 64>(wbase + 64, A770_GU_HINT);
                Wall.template select<64, 1>(128) = es::block_load<uint32_t, 64>(wbase + 128, A770_GU_HINT);
                Wall.template select<64, 1>(192) = es::block_load<uint32_t, 64>(wbase + 192, A770_GU_HINT);
                Wall.template select<32, 1>(256) = es::block_load<uint32_t, 32>(wbase + 256, A770_GU_HINT);
#pragma unroll
                for (int ch = 0; ch < 8; ++ch) {
                    const int boff = ch * 36;
                    es::simd<int, 32> WLO, WHI;
                    es::simd<uint16_t, 8> dw_u16;
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int o = boff + 9 * p;
                        dw_u16[2 * p] = (uint16_t) (Wall[o] & 0xFFFFu);
                        dw_u16[2 * p + 1] = (uint16_t) (Wall[o + 4] >> 16);
                        const es::simd<uint32_t, 4> lo = Wall.template select<4, 1>(o);
                        const es::simd<uint32_t, 4> hi = Wall.template select<4, 1>(o + 1);
                        const es::simd<uint32_t, 4> q0 = (lo >> 16) | (hi << 16);
                        const es::simd<uint32_t, 4> q1 = Wall.template select<4, 1>(o + 5);
                        es::simd<uint32_t, 4> q0l = q0 & 0x0F0F0F0Fu, q0h = (q0 >> 4) & 0x0F0F0F0Fu;
                        es::simd<uint32_t, 4> q1l = q1 & 0x0F0F0F0Fu, q1h = (q1 >> 4) & 0x0F0F0F0Fu;
                        WLO.template select<4, 1>(8 * p) = q0l.template bit_cast_view<int>();
                        WHI.template select<4, 1>(8 * p) = q0h.template bit_cast_view<int>();
                        WLO.template select<4, 1>(8 * p + 4) = q1l.template bit_cast_view<int>();
                        WHI.template select<4, 1>(8 * p + 4) = q1h.template bit_cast_view<int>();
                    }
                    const es::simd<sycl::half, 8> dwh = dw_u16.template bit_cast_view<sycl::half>();
                    const es::simd<float, 8> dw = es::convert<float>(dwh);
#pragma unroll
                    for (int c = 0; c < T; ++c) {
                        const uint32_t* xp = x_u32 + ((size_t) c * 64u + (size_t) ch * 8u) * 9u;
                        es::simd<uint32_t, 72> U;
                        U.template select<64, 1>(0) = es::block_load<uint32_t, 64>(xp, A770_GU_HINT);
                        U.template select<8, 1>(64) = es::block_load<uint32_t, 8>(xp + 64, A770_GU_HINT);
                        es::simd<int, 32> XLO, XHI;
                        es::simd<uint16_t, 8> dx_u16, sx_u16;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const uint32_t ds = U[9 * j];
                            dx_u16[j] = (uint16_t) (ds & 0xFFFFu);
                            sx_u16[j] = (uint16_t) (ds >> 16);
                            es::simd<uint32_t, 4> ul = U.template select<4, 1>(9 * j + 1);
                            es::simd<uint32_t, 4> uh = U.template select<4, 1>(9 * j + 5);
                            XLO.template select<4, 1>(4 * j) = ul.template bit_cast_view<int>();
                            XHI.template select<4, 1>(4 * j) = uh.template bit_cast_view<int>();
                        }
                        const es::simd<sycl::half, 8> dxh = dx_u16.template bit_cast_view<sycl::half>();
                        const es::simd<sycl::half, 8> sxh = sx_u16.template bit_cast_view<sycl::half>();
                        const es::simd<float, 8> dx = es::convert<float>(dxh);
                        const es::simd<float, 8> sx = es::convert<float>(sxh);
                        es::simd<int, 32> d32 = es::dp4a<int>(es::dp4a<int>(z32, WLO, XLO), WHI, XHI);
                        es::simd<int, 16> d16 = d32.template select<16, 2>(0) + d32.template select<16, 2>(1);
                        const es::simd<int, 8> dot8 = d16.template select<8, 2>(0) + d16.template select<8, 2>(1);
                        acc[c] += es::reduce<float>(dw * (es::convert<float>(dot8) * dx - 8.0f * sx), std::plus<>());
                    }
                }
            } else {
            for (int ch = 0; ch < n_chunks; ++ch) {
                const uint32_t* wp = wbase + (size_t) ch * 36u;
                es::simd<uint32_t, 36> W;
                W.template select<32, 1>(0) = es::block_load<uint32_t, 32>(wp, A770_GU_HINT);
                W.template select<4, 1>(32) = es::block_load<uint32_t, 4>(wp + 32, A770_GU_HINT);
                es::simd<int, 32> WLO, WHI;
                es::simd<uint16_t, 8> dw_u16;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int o = 9 * p;
                    dw_u16[2 * p] = (uint16_t) (W[o] & 0xFFFFu);
                    dw_u16[2 * p + 1] = (uint16_t) (W[o + 4] >> 16);
                    const es::simd<uint32_t, 4> lo = W.template select<4, 1>(o);
                    const es::simd<uint32_t, 4> hi = W.template select<4, 1>(o + 1);
                    const es::simd<uint32_t, 4> q0 = (lo >> 16) | (hi << 16);
                    const es::simd<uint32_t, 4> q1 = W.template select<4, 1>(o + 5);
                    es::simd<uint32_t, 4> q0l = q0 & 0x0F0F0F0Fu, q0h = (q0 >> 4) & 0x0F0F0F0Fu;
                    es::simd<uint32_t, 4> q1l = q1 & 0x0F0F0F0Fu, q1h = (q1 >> 4) & 0x0F0F0F0Fu;
                    WLO.template select<4, 1>(8 * p) = q0l.template bit_cast_view<int>();
                    WHI.template select<4, 1>(8 * p) = q0h.template bit_cast_view<int>();
                    WLO.template select<4, 1>(8 * p + 4) = q1l.template bit_cast_view<int>();
                    WHI.template select<4, 1>(8 * p + 4) = q1h.template bit_cast_view<int>();
                }
                const es::simd<sycl::half, 8> dwh = dw_u16.template bit_cast_view<sycl::half>();
                const es::simd<float, 8> dw = es::convert<float>(dwh);
#pragma unroll
                for (int c = 0; c < T; ++c) {
                    const uint32_t* xp = x_u32 + ((size_t) c * (size_t) KB + (size_t) ch * 8u) * 9u;
                    es::simd<uint32_t, 72> U;
                    U.template select<64, 1>(0) = es::block_load<uint32_t, 64>(xp, A770_GU_HINT);
                    U.template select<8, 1>(64) = es::block_load<uint32_t, 8>(xp + 64, A770_GU_HINT);
                    es::simd<int, 32> XLO, XHI;
                    es::simd<uint16_t, 8> dx_u16, sx_u16;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t ds = U[9 * j];
                        dx_u16[j] = (uint16_t) (ds & 0xFFFFu);
                        sx_u16[j] = (uint16_t) (ds >> 16);
                        es::simd<uint32_t, 4> ul = U.template select<4, 1>(9 * j + 1);
                        es::simd<uint32_t, 4> uh = U.template select<4, 1>(9 * j + 5);
                        XLO.template select<4, 1>(4 * j) = ul.template bit_cast_view<int>();
                        XHI.template select<4, 1>(4 * j) = uh.template bit_cast_view<int>();
                    }
                    const es::simd<sycl::half, 8> dxh = dx_u16.template bit_cast_view<sycl::half>();
                    const es::simd<sycl::half, 8> sxh = sx_u16.template bit_cast_view<sycl::half>();
                    const es::simd<float, 8> dx = es::convert<float>(dxh);
                    const es::simd<float, 8> sx = es::convert<float>(sxh);
                    es::simd<int, 32> d32 = es::dp4a<int>(es::dp4a<int>(z32, WLO, XLO), WHI, XHI);
                    es::simd<int, 16> d16 = d32.template select<16, 2>(0) + d32.template select<16, 2>(1);
                    const es::simd<int, 8> dot8 = d16.template select<8, 2>(0) + d16.template select<8, 2>(1);
                    acc[c] += es::reduce<float>(dw * (es::convert<float>(dot8) * dx - 8.0f * sx), std::plus<>());
                }
            }
            }
#pragma unroll
            for (int c = 0; c < T; ++c) y[(size_t) c * (size_t) n_out + (size_t) row] = acc[c];
        });
}

}  // namespace

bool a770_q8_esimd_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols < 1 || ncols > 16 || n_out <= 0 || n_in <= 0 || (n_in % 256) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 3u) != 0 || (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0) return false;
    auto* s = (sycl::queue*) stream;
    const auto* w = static_cast<const uint32_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const int KB = n_in / 32;
    switch (ncols) {
        case 1: launch_a770_q8_esimd<1, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        case 2: launch_a770_q8_esimd<2, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        case 3: launch_a770_q8_esimd<3, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        case 4: launch_a770_q8_esimd<4, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        case 5: launch_a770_q8_esimd<5, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        case 6: launch_a770_q8_esimd<6, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        case 7: launch_a770_q8_esimd<7, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        case 8: launch_a770_q8_esimd<8, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        case 9: launch_a770_q8_esimd<9, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        case 10: launch_a770_q8_esimd<10, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        case 11: launch_a770_q8_esimd<11, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        case 12: launch_a770_q8_esimd<12, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        case 13: launch_a770_q8_esimd<13, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        case 14: launch_a770_q8_esimd<14, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        case 15: launch_a770_q8_esimd<15, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
        default: launch_a770_q8_esimd<16, false>(s, w, nullptr, x, y, nullptr, KB, n_out); break;
    }
    return true;
}

bool a770_q8_esimd_pair(const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int n_in, int n_out, int ncols, void* stream) {
    if (ncols < 2 || ncols > 8 || n_out <= 0 || n_in <= 0 || (n_in % 256) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(w1) & 3u) != 0 || (reinterpret_cast<uintptr_t>(w2) & 3u) != 0 || (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0) return false;
    auto* s = (sycl::queue*) stream;
    const auto* a = static_cast<const uint32_t*>(w1);
    const auto* b = static_cast<const uint32_t*>(w2);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const int KB = n_in / 32;
    switch (ncols) {
        case 2: launch_a770_q8_esimd<2, true>(s, a, b, x, y1, y2, KB, n_out); break;
        case 3: launch_a770_q8_esimd<3, true>(s, a, b, x, y1, y2, KB, n_out); break;
        case 4: launch_a770_q8_esimd<4, true>(s, a, b, x, y1, y2, KB, n_out); break;
        case 5: launch_a770_q8_esimd<5, true>(s, a, b, x, y1, y2, KB, n_out); break;
        case 6: launch_a770_q8_esimd<6, true>(s, a, b, x, y1, y2, KB, n_out); break;
        case 7: launch_a770_q8_esimd<7, true>(s, a, b, x, y1, y2, KB, n_out); break;
        default: launch_a770_q8_esimd<8, true>(s, a, b, x, y1, y2, KB, n_out); break;
    }
    return true;
}

bool a770_q4_0_esimd_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols < 1 || ncols > 8 || n_out <= 0 || n_in <= 0 || (n_in % 256) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 3u) != 0 || (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0) return false;
    auto* s = (sycl::queue*) stream;
    const auto* w = static_cast<const uint32_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const int KB = n_in / 32;
    switch (ncols) {
        case 1: launch_a770_q4_0_esimd<1>(s, w, x, y, KB, n_out); break;
        case 2: launch_a770_q4_0_esimd<2>(s, w, x, y, KB, n_out); break;
        case 3: launch_a770_q4_0_esimd<3>(s, w, x, y, KB, n_out); break;
        case 4: launch_a770_q4_0_esimd<4>(s, w, x, y, KB, n_out); break;
        case 5: launch_a770_q4_0_esimd<5>(s, w, x, y, KB, n_out); break;
        case 6: launch_a770_q4_0_esimd<6>(s, w, x, y, KB, n_out); break;
        case 7: launch_a770_q4_0_esimd<7>(s, w, x, y, KB, n_out); break;
        default: launch_a770_q4_0_esimd<8>(s, w, x, y, KB, n_out); break;
    }
    return true;
}

namespace {

template <int L>
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<int, L> a770_iq4nl_lut(es::simd<uint32_t, L> q) {
    constexpr uint32_t table[16] = {
        0x81818181u, 0x98989898u, 0xadadadadu, 0xbfbfbfbfu,
        0xcfcfcfcfu, 0xddddddddu, 0xeaeaeaeau, 0xf6f6f6f6u,
        0x01010101u, 0x0d0d0d0du, 0x19191919u, 0x26262626u,
        0x35353535u, 0x45454545u, 0x59595959u, 0x71717171u};
    constexpr auto sel = (es::bfn_t::x & ~es::bfn_t::z) | (es::bfn_t::y & es::bfn_t::z);
    es::simd<uint32_t, L> mask[4], a[8], b[4], c[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        es::simd<uint32_t, L> bit = (q >> i) & 0x01010101u;
        mask[i] = (bit << 8) - bit;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        a[i] = es::bfn<sel>(es::simd<uint32_t, L>(table[2 * i]), es::simd<uint32_t, L>(table[2 * i + 1]), mask[0]);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = es::bfn<sel>(a[2 * i], a[2 * i + 1], mask[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i) c[i] = es::bfn<sel>(b[2 * i], b[2 * i + 1], mask[2]);
    es::simd<uint32_t, L> r = es::bfn<sel>(c[0], c[1], mask[3]);
    return r.template bit_cast_view<int>();
}

class A770Iq4nlGuEsimd;
class A770Iq4nlDownEsimd;

}  // namespace

// A770 ESIMD IQ4_NL grouped expert Gate+Up (n_embd=2048 -> 64 blocks = 288 dwords/row; opt-in STRATA_A770_IQ4NL_ESIMD=1).
void a770_iq4nl_gu_esimd(unsigned groups, void* stream, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_tok, const void* x_q8_1,
                         int64_t n_ff, int64_t up_off, float* gate, float* up) {
    sycl::queue* s = (sycl::queue*) stream;
    const auto* x_u32 = static_cast<const uint32_t*>(x_q8_1);
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<A770Iq4nlGuEsimd>(
        sycl::range<2>((size_t) groups, (size_t) (2 * n_ff)), [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
            const int ng = *n_groups;
            if ((int) id[0] >= ng) return;
            const int row = (int) id[1];
            const bool is_up = row >= n_ff;
            const int r = is_up ? row - (int) n_ff : row;
            float* out = (is_up ? up : gate) + r;
            const es::simd<int, 32> z32(0);
            for (int g = (int) id[0]; g < ng; g += (int) groups) {
                const uint32_t* rowp = reinterpret_cast<const uint32_t*>(
                    reinterpret_cast<const uint8_t*>(grp_ptr[g]) + (is_up ? (size_t) up_off : 0u) + (size_t) r * 1152u);
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int eb = e0; eb < e1; eb += 4) {
                    const int nc = (e1 - eb) < 4 ? (e1 - eb) : 4;
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int ch = 0; ch < 8; ++ch) {
                        const uint32_t* wp = rowp + ch * 36;
                        es::simd<uint32_t, 36> W;
                        W.select<32, 1>(0) = es::block_load<uint32_t, 32>(wp, A770_GU_HINT);
                        W.select<4, 1>(32) = es::block_load<uint32_t, 4>(wp + 32, A770_GU_HINT);
                        es::simd<uint32_t, 32> QLO, QHI;
                        es::simd<uint16_t, 8> dw_u16;
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int o = 9 * p;
                            dw_u16[2 * p] = (uint16_t) (W[o] & 0xFFFFu);
                            dw_u16[2 * p + 1] = (uint16_t) (W[o + 4] >> 16);
                            const es::simd<uint32_t, 4> lo = W.select<4, 1>(o);
                            const es::simd<uint32_t, 4> hi = W.select<4, 1>(o + 1);
                            const es::simd<uint32_t, 4> q0 = (lo >> 16) | (hi << 16);
                            const es::simd<uint32_t, 4> q1 = W.select<4, 1>(o + 5);
                            QLO.select<4, 1>(8 * p) = q0 & 0x0F0F0F0Fu;
                            QHI.select<4, 1>(8 * p) = (q0 >> 4) & 0x0F0F0F0Fu;
                            QLO.select<4, 1>(8 * p + 4) = q1 & 0x0F0F0F0Fu;
                            QHI.select<4, 1>(8 * p + 4) = (q1 >> 4) & 0x0F0F0F0Fu;
                        }
                        const es::simd<int, 32> WLO = a770_iq4nl_lut<32>(QLO);
                        const es::simd<int, 32> WHI = a770_iq4nl_lut<32>(QHI);
                        const es::simd<sycl::half, 8> dwh = dw_u16.bit_cast_view<sycl::half>();
                        const es::simd<float, 8> dw = es::convert<float>(dwh);
                        for (int c = 0; c < nc; ++c) {
                            const int tok = ent_tok[eb + c];
                            const uint32_t* xp = x_u32 + ((size_t) tok * 64u + (size_t) ch * 8u) * 9u;
                            es::simd<uint32_t, 72> U;
                            U.select<64, 1>(0) = es::block_load<uint32_t, 64>(xp, A770_GU_HINT);
                            U.select<8, 1>(64) = es::block_load<uint32_t, 8>(xp + 64, A770_GU_HINT);
                            es::simd<int, 32> XLO, XHI;
                            es::simd<uint16_t, 8> dx_u16;
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                dx_u16[j] = (uint16_t) (U[9 * j] & 0xFFFFu);
                                es::simd<uint32_t, 4> ul = U.select<4, 1>(9 * j + 1);
                                es::simd<uint32_t, 4> uh = U.select<4, 1>(9 * j + 5);
                                XLO.select<4, 1>(4 * j) = ul.bit_cast_view<int>();
                                XHI.select<4, 1>(4 * j) = uh.bit_cast_view<int>();
                            }
                            const es::simd<sycl::half, 8> dxh = dx_u16.bit_cast_view<sycl::half>();
                            const es::simd<float, 8> dx = es::convert<float>(dxh);
                            es::simd<int, 32> d32 = es::dp4a<int>(es::dp4a<int>(z32, WLO, XLO), WHI, XHI);
                            es::simd<int, 16> d16 = d32.select<16, 2>(0) + d32.select<16, 2>(1);
                            const es::simd<int, 8> dot8 = d16.select<8, 2>(0) + d16.select<8, 2>(1);
                            acc[c] += es::reduce<float>(dw * dx * es::convert<float>(dot8), std::plus<>());
                        }
                    }
                    for (int c = 0; c < nc; ++c) out[(size_t) (eb + c) * (size_t) n_ff] = acc[c];
                }
            }
        });
}

// A770 ESIMD IQ4_NL grouped expert Down (n_ff=512 -> 16 blocks = 72 dwords/row; opt-in STRATA_A770_IQ4NL_ESIMD=1).
void a770_iq4nl_down_esimd(unsigned groups, void* stream, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const void* hq,
                           int64_t n_embd, int64_t down_off, float* out) {
    sycl::queue* s = (sycl::queue*) stream;
    const auto* h_u32 = static_cast<const uint32_t*>(hq);
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<A770Iq4nlDownEsimd>(
        sycl::range<2>((size_t) groups, (size_t) n_embd), [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
            const int ng = *n_groups;
            if ((int) id[0] >= ng) return;
            const int r = (int) id[1];
            const es::simd<int, 32> z32(0);
            for (int g = (int) id[0]; g < ng; g += (int) groups) {
                const uint32_t* rowp = reinterpret_cast<const uint32_t*>(
                    reinterpret_cast<const uint8_t*>(grp_ptr[g]) + (size_t) down_off + (size_t) r * 288u);
                es::simd<uint32_t, 72> W;
                W.select<64, 1>(0) = es::block_load<uint32_t, 64>(rowp, A770_GU_HINT);
                W.select<8, 1>(64) = es::block_load<uint32_t, 8>(rowp + 64, A770_GU_HINT);
                es::simd<uint32_t, 32> QLO0, QHI0, QLO1, QHI1;
                es::simd<uint16_t, 16> dw_u16;
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int o = 9 * p;
                    dw_u16[2 * p] = (uint16_t) (W[o] & 0xFFFFu);
                    dw_u16[2 * p + 1] = (uint16_t) (W[o + 4] >> 16);
                    const es::simd<uint32_t, 4> lo = W.select<4, 1>(o);
                    const es::simd<uint32_t, 4> hi = W.select<4, 1>(o + 1);
                    const es::simd<uint32_t, 4> q0 = (lo >> 16) | (hi << 16);
                    const es::simd<uint32_t, 4> q1 = W.select<4, 1>(o + 5);
                    if (p < 4) {
                        QLO0.select<4, 1>(8 * p) = q0 & 0x0F0F0F0Fu;
                        QHI0.select<4, 1>(8 * p) = (q0 >> 4) & 0x0F0F0F0Fu;
                        QLO0.select<4, 1>(8 * p + 4) = q1 & 0x0F0F0F0Fu;
                        QHI0.select<4, 1>(8 * p + 4) = (q1 >> 4) & 0x0F0F0F0Fu;
                    } else {
                        const int q = p - 4;
                        QLO1.select<4, 1>(8 * q) = q0 & 0x0F0F0F0Fu;
                        QHI1.select<4, 1>(8 * q) = (q0 >> 4) & 0x0F0F0F0Fu;
                        QLO1.select<4, 1>(8 * q + 4) = q1 & 0x0F0F0F0Fu;
                        QHI1.select<4, 1>(8 * q + 4) = (q1 >> 4) & 0x0F0F0F0Fu;
                    }
                }
                const es::simd<int, 32> WLO0 = a770_iq4nl_lut<32>(QLO0);
                const es::simd<int, 32> WHI0 = a770_iq4nl_lut<32>(QHI0);
                const es::simd<int, 32> WLO1 = a770_iq4nl_lut<32>(QLO1);
                const es::simd<int, 32> WHI1 = a770_iq4nl_lut<32>(QHI1);
                const es::simd<sycl::half, 16> dwh = dw_u16.bit_cast_view<sycl::half>();
                es::simd<float, 16> dw = es::convert<float>(dwh);
                const es::simd<float, 8> dw0 = dw.select<8, 1>(0), dw1 = dw.select<8, 1>(8);
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; ++e) {
                    const uint32_t* xp = h_u32 + (size_t) e * 144u;
                    es::simd<uint32_t, 72> U0, U1;
                    U0.select<64, 1>(0) = es::block_load<uint32_t, 64>(xp, A770_GU_HINT);
                    U0.select<8, 1>(64) = es::block_load<uint32_t, 8>(xp + 64, A770_GU_HINT);
                    U1.select<64, 1>(0) = es::block_load<uint32_t, 64>(xp + 72, A770_GU_HINT);
                    U1.select<8, 1>(64) = es::block_load<uint32_t, 8>(xp + 136, A770_GU_HINT);
                    es::simd<int, 32> XLO0, XHI0, XLO1, XHI1;
                    es::simd<uint16_t, 16> dx_u16;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dx_u16[j] = (uint16_t) (U0[9 * j] & 0xFFFFu);
                        dx_u16[8 + j] = (uint16_t) (U1[9 * j] & 0xFFFFu);
                        es::simd<uint32_t, 4> u0l = U0.select<4, 1>(9 * j + 1);
                        es::simd<uint32_t, 4> u0h = U0.select<4, 1>(9 * j + 5);
                        es::simd<uint32_t, 4> u1l = U1.select<4, 1>(9 * j + 1);
                        es::simd<uint32_t, 4> u1h = U1.select<4, 1>(9 * j + 5);
                        XLO0.select<4, 1>(4 * j) = u0l.bit_cast_view<int>();
                        XHI0.select<4, 1>(4 * j) = u0h.bit_cast_view<int>();
                        XLO1.select<4, 1>(4 * j) = u1l.bit_cast_view<int>();
                        XHI1.select<4, 1>(4 * j) = u1h.bit_cast_view<int>();
                    }
                    const es::simd<sycl::half, 16> dxh = dx_u16.bit_cast_view<sycl::half>();
                    es::simd<float, 16> dx = es::convert<float>(dxh);
                    es::simd<int, 32> a0 = es::dp4a<int>(es::dp4a<int>(z32, WLO0, XLO0), WHI0, XHI0);
                    es::simd<int, 32> a1 = es::dp4a<int>(es::dp4a<int>(z32, WLO1, XLO1), WHI1, XHI1);
                    es::simd<int, 16> b0 = a0.select<16, 2>(0) + a0.select<16, 2>(1);
                    es::simd<int, 16> b1 = a1.select<16, 2>(0) + a1.select<16, 2>(1);
                    const es::simd<int, 8> dot0 = b0.select<8, 2>(0) + b0.select<8, 2>(1);
                    const es::simd<int, 8> dot1 = b1.select<8, 2>(0) + b1.select<8, 2>(1);
                    const es::simd<float, 8> s8 = dw0 * dx.select<8, 1>(0) * es::convert<float>(dot0) +
                                                  dw1 * dx.select<8, 1>(8) * es::convert<float>(dot1);
                    out[(size_t) ent_dst[e] * (size_t) n_embd + (size_t) r] = es::reduce<float>(s8, std::plus<>());
                }
            }
        });
}

}  // namespace strata::kernels
