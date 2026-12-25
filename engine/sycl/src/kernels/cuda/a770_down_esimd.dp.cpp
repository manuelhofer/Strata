// a770_down_esimd.dp.cpp - Arc A770 (Alchemist, DG2): the Q5_K (13) / Q6_K (14) down rows of the grouped experts
// (n_embd 2048 rows of n_ff 512 values: two 176- / 210-byte blocks per row), hand-written (ESIMD).
// Opt-in: STRATA_A770_DOWN_ESIMD=1, decode windows only (at most 128 entries).
//
// Why: a770q4k::down / down6 (iq_kernels.dp.cpp) take one SIMD16 sub-group per row; every lane fetches its 8 weight dwords
// (Q6_K: 18 dwords) with gathers of 16 scattered dwords, and for EVERY row every entry's activation sums are computed again
// with dp4a(0x01010101, u, sum) although they depend on the entry only (kprof: down6 + down 4.35 ms per round
// for ~0.9 GB of rows = ~207 GB/s; the card reads 400-410 GB/s with contiguous block loads). Here one hardware thread takes
// one row, reads it with two contiguous block loads and decodes it once; the activations, their d8 and their sums come from
// a table packed once per call (a770_down_esimd_pack): per entry 192 dwords - [8l + k] dword k of the qs of block l of the
// entry's 16 q8_1 blocks, [128 + l] d8 as float, [144 + 2l + h] the sum of qs[16h .. 16h + 16).
//
// The bits are meant to be those of a770q4k::down / down6: the same integer dot products (integer sums are exact in any
// order, also mod 2^32), the same float expression per lane - Q6_K: d * (d8 * float(...)); Q5_K: d * (d8 * float(dot * sc))
// - dmin * (d8 * float(sum * mn)), whose contraction is the FORM below - and the same reduction over the 16 lanes.
// down_bench checks it against copies of the engine's kernels: equal checksums of the outputs.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include "strata/kprof.hpp"

#include <cstdint>
#include <cstdlib>
#include <functional>

namespace strata::kernels {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

struct Q81RawD {   // block_q8_1
    sycl::half ds[2];
    int8_t qs[32];
};
static_assert(sizeof(Q81RawD) == 36);

constexpr int kDTab = 192;   // dwords per entry

#define A770_DOWN_HINT es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>}
#define A770_DOWN_WHINT es::properties{es::cache_hint_L1<es::cache_hint::streaming>, es::cache_hint_L2<es::cache_hint::uncached>}

class A770DownPack;
template <int TD, int FORM, bool WSTREAM = false> class A770DownEsimd;

// FORM (Q5_K only; STRATA_A770_DOWN_ESIMD_FORM, a measuring aid): how d * X - dmin * Y is rounded:
// 0 = fma(d, X, -(dmin * Y)) | 1 = fma(-dmin, Y, d * X) | 2 = both products rounded, then the difference
template <int TD, int FORM, bool WSTREAM = false>
void drows(unsigned groups, sycl::queue* s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
           const int32_t* ent_dst, const int32_t* tab, int64_t H, size_t down_off, float* out) {
    constexpr int RB = TD == 14 ? 420 : 352;   // row bytes: two blocks of 210 (Q6_K) / 176 (Q5_K)
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<A770DownEsimd<TD, FORM, WSTREAM>>(sycl::range<2>((size_t) groups, (size_t) H), [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
        const int ng = *n_groups;
        if ((int) id[0] >= ng) return;
        const int r = (int) id[1];
        const es::simd<int, 16> z(0);
        for (int g = (int) id[0]; g < ng; g += (int) groups) {
            const int* rp = (const int*) ((const uint8_t*) grp_ptr[g] + down_off + (size_t) r * RB);
            es::simd<int, 128> Wd;            // [8l + k] = dword k of lane l's 32 values (bytes 0..63 / 0..31), lane l = 8 * block + part
            es::simd<float, 16> d16, dm16;    // d (Q5_K: and dmin) of lane l's block
            es::simd<int, 32> SC;             // Q6_K: [2l + h] = scale of values 16h .. 16h + 16 of lane l
            es::simd<int, 16> sc16, mn16;     // Q5_K: scale / min of lane l
            if constexpr (TD == 14) {
                // 210-byte blocks: ql[128], qh[64], int8 scales[16], half d. The row starts on a dword, block 1 two bytes
                // past one: the row is read as 105 dwords (two loads, overlapping) and taken apart as 16-bit words.
                es::simd<int, 106> W;
                if constexpr (WSTREAM) {
                    W.template select<64, 1>(0) = es::block_load<int, 64>(rp, A770_DOWN_WHINT);
                    W.template select<64, 1>(41) = es::block_load<int, 64>(rp + 41, A770_DOWN_WHINT);
                } else {
                    W.template select<64, 1>(0) = es::block_load<int, 64>(rp, A770_DOWN_HINT);
                    W.template select<64, 1>(41) = es::block_load<int, 64>(rp + 41, A770_DOWN_HINT);
                }
                es::simd<uint16_t, 212> W16 = W.template bit_cast_view<uint16_t>();
                es::simd<uint16_t, 2> dh;
#pragma unroll
                for (int b = 0; b < 2; ++b) {
#pragma unroll
                    for (int nh = 0; nh < 2; ++nh) {
                        es::simd<uint16_t, 32> ql16 = W16.template select<32, 1>(105 * b + 32 * nh);
                        es::simd<uint16_t, 16> qh16 = W16.template select<16, 1>(105 * b + 64 + 16 * nh);
                        es::simd<int, 16> QL = ql16.template bit_cast_view<int>();
                        es::simd<int, 8> QH = qh16.template bit_cast_view<int>();
#pragma unroll
                        for (int qd = 0; qd < 4; ++qd) {
                            const es::simd<int, 8> q = QL.template select<8, 1>(8 * (qd & 1));
                            const es::simd<int, 8> lo = (q >> (4 * (qd >> 1))) & 0x0F0F0F0F;
                            const es::simd<int, 8> hi = ((QH >> (2 * qd)) & 0x03030303) << 4;
                            Wd.template select<8, 1>(8 * (8 * b + 4 * nh + qd)) = lo | hi;   // 0..63 per byte
                        }
                    }
                    es::simd<uint16_t, 8> s16 = W16.template select<8, 1>(105 * b + 96);
                    es::simd<int8_t, 16> s8 = s16.template bit_cast_view<int8_t>();
                    SC.template select<16, 1>(16 * b) = es::convert<int>(s8);   // scs[8nh + 2qd + h] = scs[2 * part + h]
                    const uint16_t dw = W16[105 * b + 104];
                    dh[b] = dw;
                }
                es::simd<sycl::half, 2> hh = dh.template bit_cast_view<sycl::half>();
                const es::simd<float, 2> df = es::convert<float>(hh);
                const float d0 = df[0], d1 = df[1];
                d16.template select<8, 1>(0) = es::simd<float, 8>(d0);
                d16.template select<8, 1>(8) = es::simd<float, 8>(d1);
            } else {
                // 176-byte blocks: d, dmin (halves), scales[12], qh[32], qs[128]: 88 dwords per row
                es::simd<int, 88> W;
                if constexpr (WSTREAM) {
                    W.template select<64, 1>(0) = es::block_load<int, 64>(rp, A770_DOWN_WHINT);
                    W.template select<32, 1>(56) = es::block_load<int, 32>(rp + 56, A770_DOWN_WHINT);
                } else {
                    W.template select<64, 1>(0) = es::block_load<int, 64>(rp, A770_DOWN_HINT);
                    W.template select<32, 1>(56) = es::block_load<int, 32>(rp + 56);
                }
                es::simd<int, 2> DD;
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    es::simd<int, 4> H4 = W.template select<4, 1>(44 * b);
                    const es::simd<int, 8> QH = W.template select<8, 1>(44 * b + 4);
                    es::simd<int, 32> Q = W.template select<32, 1>(44 * b + 12);
#pragma unroll
                    for (int m = 0; m < 4; ++m) {   // bytes [32m, 32m + 32) of qs: sub-block 2m in the low nibbles, 2m + 1 in the high ones
                        const es::simd<int, 8> q = Q.template select<8, 1>(8 * m);
                        Wd.template select<8, 1>(8 * (8 * b + 2 * m)) = (q & 0x0F0F0F0F) | (((QH >> (2 * m)) << 4) & 0x10101010);
                        Wd.template select<8, 1>(8 * (8 * b + 2 * m + 1)) = ((q >> 4) & 0x0F0F0F0F) | (((QH >> (2 * m + 1)) << 4) & 0x10101010);
                    }
                    const int h0 = H4[0];
                    DD[b] = h0;
                    // ggml get_scale_min_k4, sub-blocks 0..3 (low form) and 4..7 (high form), from the 12 bytes after d, dmin
                    es::simd<uint8_t, 16> hb = H4.template bit_cast_view<uint8_t>();
                    es::simd<int, 16> hi = es::convert<int>(hb);
                    const es::simd<int, 4> q03 = hi.template select<4, 1>(4), q47 = hi.template select<4, 1>(8), q8b = hi.template select<4, 1>(12);
                    const es::simd<int, 4> scl = q03 & 63, mnl = q47 & 63;
                    const es::simd<int, 4> sch = (q8b & 15) | ((q03 >> 6) << 4), mnh = (q8b >> 4) | ((q47 >> 6) << 4);
                    sc16.template select<4, 1>(8 * b) = scl; sc16.template select<4, 1>(8 * b + 4) = sch;
                    mn16.template select<4, 1>(8 * b) = mnl; mn16.template select<4, 1>(8 * b + 4) = mnh;
                }
                es::simd<sycl::half, 4> hh = DD.template bit_cast_view<sycl::half>();
                const es::simd<float, 4> df = es::convert<float>(hh);   // d0, dmin0, d1, dmin1
                const float d0 = df[0], m0 = df[1], d1 = df[2], m1 = df[3];
                d16.template select<8, 1>(0) = es::simd<float, 8>(d0); d16.template select<8, 1>(8) = es::simd<float, 8>(d1);
                dm16.template select<8, 1>(0) = es::simd<float, 8>(m0); dm16.template select<8, 1>(8) = es::simd<float, 8>(m1);
            }
            const int e0 = grp_start[g], e1 = grp_start[g + 1];
            for (int e = e0; e < e1; ++e) {
                const int32_t* tb = tab + (size_t) e * kDTab;
                es::simd<int, 128> U;
                U.template select<64, 1>(0) = es::block_load<int, 64>(tb, A770_DOWN_HINT);
                U.template select<64, 1>(64) = es::block_load<int, 64>(tb + 64, A770_DOWN_HINT);
                es::simd<int, 64> X = es::block_load<int, 64>(tb + 128, A770_DOWN_HINT);
                es::simd<int, 16> d8i = X.template select<16, 1>(0);
                const es::simd<float, 16> d8 = d8i.template bit_cast_view<float>();
                const es::simd<int, 32> S = X.template select<32, 1>(16);   // [2l + h]
                es::simd<int, 32> DOT;                                       // [2l + h] = the dot of dwords 4h .. 4h + 4 of lane l
#pragma unroll
                for (int c = 0; c < 8; ++c) {   // 16 dwords: lanes 2c and 2c + 1
                    const es::simd<int, 16> w = Wd.template select<16, 1>(16 * c), u = U.template select<16, 1>(16 * c);
                    es::simd<int, 16> a = es::dp4a<int>(z, w, u);
                    es::simd<int, 8> a8 = a.template select<8, 2>(0) + a.template select<8, 2>(1);
                    const es::simd<int, 4> a4 = a8.template select<4, 2>(0) + a8.template select<4, 2>(1);
                    DOT.template select<4, 1>(4 * c) = a4;
                }
                es::simd<float, 16> v;
                if constexpr (TD == 14) {
                    // (d0 - 32 s0) * sc0 + (d1 - 32 s1) * sc1 per lane
                    es::simd<int, 32> T = (DOT - S * 32) * SC;
                    const es::simd<int, 16> I = T.template select<16, 2>(0) + T.template select<16, 2>(1);
                    const es::simd<float, 16> F = es::convert<float>(I);
                    const es::simd<float, 16> t = d8 * F;
                    v = d16 * t;
                } else {
                    es::simd<int, 32> D2 = DOT, S2 = S;
                    const es::simd<int, 16> dot = D2.template select<16, 2>(0) + D2.template select<16, 2>(1);
                    const es::simd<int, 16> sum = S2.template select<16, 2>(0) + S2.template select<16, 2>(1);
                    const es::simd<int, 16> i1 = dot * sc16, i2 = sum * mn16;
                    const es::simd<float, 16> f1 = es::convert<float>(i1), f2 = es::convert<float>(i2);
                    const es::simd<float, 16> x = d8 * f1, y = d8 * f2;
                    if constexpr (FORM == 0) {
                        const es::simd<float, 16> t = dm16 * y;
                        v = esx::fma(d16, x, es::simd<float, 16>(-t));
                    } else if constexpr (FORM == 1) {
                        const es::simd<float, 16> t = d16 * x;
                        v = esx::fma(es::simd<float, 16>(-dm16), y, t);
                    } else {
                        const es::simd<float, 16> t1 = d16 * x, t2 = dm16 * y;
                        v = t1 - t2;
                    }
                }
                out[(size_t) ent_dst[e] * H + r] = es::reduce<float>(v, std::plus<>());
            }
        }
    });
}

}  // namespace

// the activation table of the call's own entries [grp_start[0], grp_start[*n_groups]); cap_entries rows of 192 dwords.
// hq: 16 block_q8_1 per entry (n_ff / 32), entry e's at hq[16 e].
void a770_down_esimd_pack(sycl::queue* s, const int32_t* grp_start, const int32_t* n_groups, const void* hq, int32_t* tab, int cap_entries) {
    const Q81RawD* X = (const Q81RawD*) hq;
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<A770DownPack>(sycl::range<1>((size_t) cap_entries * 16), [=](sycl::id<1> id) {
        const int e = (int) (id[0] >> 4), l = (int) (id[0] & 15);
        if (e < grp_start[0] || e >= grp_start[*n_groups]) return;
        const Q81RawD& a = X[(size_t) e * 16 + l];
        int32_t* base = tab + (size_t) e * kDTab;
        const int* u = (const int*) a.qs;
        int s0 = 0, s1 = 0;
        for (int k = 0; k < 8; ++k) base[8 * l + k] = u[k];
        for (int k = 0; k < 16; ++k) { s0 += a.qs[k]; s1 += a.qs[16 + k]; }
        ((float*) base)[128 + l] = (float) a.ds[0];
        base[144 + 2 * l] = s0;
        base[144 + 2 * l + 1] = s1;
    });
}

void a770_down_esimd_rows_only(int td, unsigned groups, void* stream, const unsigned long long* grp_ptr, const int32_t* grp_start,
                               const int32_t* n_groups, const int32_t* ent_dst, int64_t n_embd, int64_t down_off,
                               int32_t* tab, float* out) {
    sycl::queue* s = (sycl::queue*) stream;
    static const int env_form = [] { const char* e = std::getenv("STRATA_A770_DOWN_ESIMD_FORM"); return e ? std::atoi(e) : -1; }();
    static const bool wstream = [] { const char* e = std::getenv("STRATA_A770_DOWN_STREAM"); return e && e[0] == '1'; }();
    const int form = env_form >= 0 ? env_form : 0;
#define A770_DOWN_ROWS(T, F) do { if (wstream) drows<T, F, true>(groups, s, grp_ptr, grp_start, n_groups, ent_dst, tab, n_embd, (size_t) down_off, out); \
                                  else drows<T, F, false>(groups, s, grp_ptr, grp_start, n_groups, ent_dst, tab, n_embd, (size_t) down_off, out); } while (0)
    if (td == 14) A770_DOWN_ROWS(14, 0);
    else if (form == 1) A770_DOWN_ROWS(13, 1);
    else if (form == 2) A770_DOWN_ROWS(13, 2);
    else A770_DOWN_ROWS(13, 0);
#undef A770_DOWN_ROWS
}

// td 13 / 14 only; tab holds cap_entries * 192 dwords on the device of the queue; the rows start on a dword (down_off % 4 == 0)
void a770_down_esimd(int td, unsigned groups, void* stream, const unsigned long long* grp_ptr, const int32_t* grp_start,
                     const int32_t* n_groups, const int32_t* ent_dst, const void* hq, int64_t n_embd, int64_t down_off,
                     int32_t* tab, int cap_entries, float* out) {
    sycl::queue* s = (sycl::queue*) stream;
    a770_down_esimd_pack(s, grp_start, n_groups, hq, tab, cap_entries);
    a770_down_esimd_rows_only(td, groups, stream, grp_ptr, grp_start, n_groups, ent_dst, n_embd, down_off, tab, out);
}

}  // namespace strata::kernels
