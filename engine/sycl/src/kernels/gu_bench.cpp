// gu_bench [experts] [tokens] [tg] [reps]: the A770 gate/up kernel of Q4_K (tg 12) / Q5_K (tg 13) experts (a770q4k::gu in
// iq_kernels.dp.cpp) alone, on synthetic blobs with the real layout (n_embd 2048, n_ff 512).  Variants:
//   0 = the kernel as it is in the engine (sum of the activations with dp4a(0x01010101, u, sum))
//   1 = the same, but the 0x01010101 is a kernel argument (the compiler cannot fold it; does it emit dp4a then?)
//   2 = the activation sums come from a table computed once per token by a small kernel before (timed with it)
//   3 = reads the same weight bytes and writes the same outputs, no arithmetic: the memory bound
//   4 = no activation sums at all: the min term takes the float block sum the quantizer already stores in ds[1]
//       (not the same bits: sum of the unrounded values instead of d * sum of the rounded ones)
//   5 / 6 / 7 = hand-written (ESIMD) memory bound: one hardware thread per GU_RPI rows reads the row with contiguous block
//       loads of 16 / 32 / 64 dwords (7: LSC load with cache hints) instead of 33 SIMD16 gathers
//   8-11 = the hand-written (ESIMD) kernel for Q4_K, meant to give the bits of variant 0: one hardware thread per row, the
//       weights by contiguous block loads, the activations from a table packed once per call (pack_tab, timed with it).
//       8 = reduce by halves, 9 = reduce by adjacent pairs; 10 / 11 = the same with the other form of the final fma
//   GU_VARS=0,3,8: only these variants
// Prints the median time of a call and a checksum of the exact output bits; variants 0, 1 and 2 must print the same sum.
#define GU_ESIMD64 1
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <functional>
#include <dpct/dpct.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct bq8 {   // block_q8_1: d, s (halves), 32 int8
    sycl::half ds[2];
    int8_t qs[32];
};
static_assert(sizeof(bq8) == 36);

inline void scale_min(const uint8_t* q, int j, int& sc, int& m) {   // ggml get_scale_min_k4
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
constexpr int ROWS = 16;
namespace strata::kernels {   // the engine's kernel (a770_gu_esimd.dp.cpp): variant 12
void a770_gu_esimd(int tg, unsigned groups, void* stream, const unsigned long long* grp_ptr, const int32_t* grp_start,
                   const int32_t* n_groups, const int32_t* ent_tok, const void* x_q8_1, int64_t n_ff, int64_t up_off,
                   int32_t* tab, int cap_entries, float* gate, float* up);
}

template <int TG, int VAR>
sycl::event gu(sycl::queue& s, unsigned groups, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
               const int32_t* ent_tok, const bq8* X, int64_t ff, size_t up_off, size_t gu_row, int xb, float* gate, float* up,
               int ones, const int32_t* bsum) {
    constexpr int BB = TG == 12 ? 144 : 176, QS = TG == 12 ? 16 : 48;
    const unsigned gx = (unsigned) ((2 * ff + ROWS - 1) / ROWS);
    return s.parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, groups, (size_t) gx * 256), sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const int ng = *n_groups;
            if ((int) it.get_group(1) >= ng) return;
            const auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            const int row = (int) it.get_group(2) * ROWS + (int) sg.get_group_linear_id();
            if (row >= 2 * ff) return;
            const bool is_up = row >= ff;
            const int r = is_up ? row - (int) ff : row;
            const int b = lane >> 1, h = lane & 1;
            for (int g = (int) it.get_group(1); g < ng; g += (int) it.get_group_range(1)) {
                const uint8_t* blk = (const uint8_t*) grp_ptr[g] + (is_up ? up_off : 0) + (size_t) r * gu_row + (size_t) b * BB;
                const sycl::half2 dm = *(const sycl::half2*) blk;
                const float d = (float) dm[0], dmin = (float) dm[1];
                int sc[4], mn[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) scale_min(blk + 4, 4 * h + i, sc[i], mn[i]);
                const sycl::vec<int, 4>* qv = (const sycl::vec<int, 4>*) (blk + QS + 64 * h);
                int q[16], qh[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int i = 0; i < 4; ++i) { const sycl::vec<int, 4> v = qv[i]; q[4 * i] = v[0]; q[4 * i + 1] = v[1]; q[4 * i + 2] = v[2]; q[4 * i + 3] = v[3]; }
                if constexpr (TG == 13) {
                    const sycl::vec<int, 4>* hv = (const sycl::vec<int, 4>*) (blk + 16);
#pragma unroll
                    for (int i = 0; i < 2; ++i) { const sycl::vec<int, 4> v = hv[i]; qh[4 * i] = v[0]; qh[4 * i + 1] = v[1]; qh[4 * i + 2] = v[2]; qh[4 * i + 3] = v[3]; }
                }
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; ++e) {
                    if constexpr (VAR == 3) {   // memory bound: every loaded byte goes into the result, nothing else
                        int x = sc[0] ^ mn[0] ^ sc[1] ^ mn[1] ^ sc[2] ^ mn[2] ^ sc[3] ^ mn[3];
#pragma unroll
                        for (int k = 0; k < 16; ++k) x ^= q[k];
#pragma unroll
                        for (int k = 0; k < 8; ++k) x ^= qh[k];
                        const float v = sycl::reduce_over_group(sg, d * (float) (x & 0xffff) - dmin, sycl::plus<float>());
                        if (lane == 0) (is_up ? up : gate)[(size_t) e * ff + r] = v;
                    } else {
                        const bq8* xq = X + (size_t) ent_tok[e] * xb + 8 * b + 4 * h;
                        const int32_t* bs = bsum + (size_t) ent_tok[e] * xb + 8 * b + 4 * h;
                        float sd = 0.0f, sm = 0.0f;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const bq8& a = xq[i];
                            const int* u = (const int*) a.qs;
                            const int sh = 4 * (i & 1);
                            const int* qq = q + 8 * (i >> 1);
                            int dot = 0, sum = 0;
#pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                int w = (qq[k] >> sh) & 0x0F0F0F0F;
                                if constexpr (TG == 13) w |= ((qh[k] >> (4 * h + i)) << 4) & 0x10101010;
                                dot = dpct::dp4a(w, u[k], dot);
                                if constexpr (VAR == 0) sum = dpct::dp4a(0x01010101, u[k], sum);
                                if constexpr (VAR == 1) sum = dpct::dp4a(ones, u[k], sum);
                            }
                            if constexpr (VAR == 2) sum = bs[i];
                            const float d8 = (float) a.ds[0];
                            sd += d8 * (float) (dot * sc[i]);
                            if constexpr (VAR == 4) sm += (float) a.ds[1] * (float) mn[i];
                            else sm += d8 * (float) (sum * mn[i]);
                        }
                        const float v = sycl::reduce_over_group(sg, d * sd - dmin * sm, sycl::plus<float>());
                        if (lane == 0) (is_up ? up : gate)[(size_t) e * ff + r] = v;
                    }
                }
            }
        });
}

template <int TG, int CH>
sycl::event gu_esimd_mem(sycl::queue& s, int ng, int rpi, const unsigned long long* grp_ptr, const int32_t* grp_start, int64_t ff,
                         size_t up_off, float* gate, float* up) {
    namespace es = sycl::ext::intel::esimd;
    constexpr int ND = (TG == 12 ? 144 : 176) * 8 / 4;   // dwords per row: 288 / 352
    return s.parallel_for(sycl::range<2>((size_t) ng, (size_t) (2 * ff / rpi)), [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
        const int g = (int) id[0];
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int row = (int) id[1] * rpi, rend = row + rpi; row < rend; ++row) {
            const bool is_up = row >= ff;
            const int r = is_up ? row - (int) ff : row;
            const int* p = (const int*) ((const uint8_t*) grp_ptr[g] + (is_up ? up_off : 0) + (size_t) r * (ND * 4));
            es::simd<int, 16> acc(0);
            int o = 0;
#ifdef GU_ESIMD64
            if constexpr (CH == 64) {
                for (; o + 64 <= ND; o += 64) {
                    es::simd<int, 64> v = es::block_load<int, 64>(
                        p + o, es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
                    es::simd<int, 16> a = v.template select<16, 1>(0), b = v.template select<16, 1>(16), c = v.template select<16, 1>(32),
                                      d = v.template select<16, 1>(48);
                    acc += (a + b) + (c + d);
                }
            }
#endif
            if constexpr (CH == 32) {
                for (; o + 32 <= ND; o += 32) {
                    es::simd<int, 32> v = es::block_load<int, 32>(p + o);
                    es::simd<int, 16> a = v.template select<16, 1>(0), b = v.template select<16, 1>(16);
                    acc += a + b;
                }
            }
            for (; o + 16 <= ND; o += 16) acc += es::block_load<int, 16>(p + o);
            const int x = es::reduce<int>(acc, std::plus<>());
            const float v = (float) (x & 0xffff);
            float* out = is_up ? up : gate;
            for (int e = e0; e < e1; ++e) out[(size_t) e * ff + r] = v;
        }
    });
}

#define GU_HINT es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>}
// per token 640 dwords: for each Q4_K block b of the row 64 dwords of activations - the qs of the q8_1 blocks 8b+0,2,4,6
// (the sub-blocks in the low nibbles) and then of 8b+1,3,5,7 (high nibbles); at 512 the 64 d8 as floats, at 576 the 64
// sums of the qs, both in the order [4b+m] = block 8b+2m and [32+4b+m] = block 8b+2m+1
sycl::event pack_tab(sycl::queue& s, const bq8* X, int32_t* tab, int T) {
    return s.parallel_for(sycl::range<1>((size_t) T * 64), [=](sycl::id<1> id) {
        const int t = (int) id[0] / 64, xbk = (int) id[0] % 64, b = xbk >> 3, j = xbk & 7, m = j >> 1, par = j & 1;
        const bq8& a = X[(size_t) t * 64 + xbk];
        int32_t* base = tab + (size_t) t * 640;
        const int* u = (const int*) a.qs;
        int sum = 0;
        for (int k = 0; k < 8; ++k) base[b * 64 + par * 32 + m * 8 + k] = u[k];
        for (int k = 0; k < 32; ++k) sum += a.qs[k];
        ((float*) base)[512 + par * 32 + 4 * b + m] = (float) a.ds[0];
        base[576 + par * 32 + 4 * b + m] = sum;
    });
}

template <int RED, int FIN>
sycl::event gu_esimd12(sycl::queue& s, int ng, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* ent_tok,
                       const int32_t* tab, int64_t ff, size_t up_off, float* gate, float* up) {
    namespace es = sycl::ext::intel::esimd;
    namespace esx = sycl::ext::intel::experimental::esimd;
    return s.parallel_for(sycl::range<2>((size_t) ng, (size_t) (2 * ff)), [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
        const int g = (int) id[0], row = (int) id[1];
        const bool is_up = row >= ff;
        const int r = is_up ? row - (int) ff : row;
        const uint8_t* rowp = (const uint8_t*) grp_ptr[g] + (is_up ? up_off : 0) + (size_t) r * 1152;
        es::simd<int, 256> LO, HI;                // the nibbles of the 8 blocks: [32b + 8m + k] = dword k of sub-block 2m (LO) / 2m+1 (HI)
        es::simd<int, 32> scE, scO, mnE, mnO;     // [4b + m] = scale / min of sub-block 2m (E) / 2m+1 (O) of block b
        es::simd<int, 8> DD;                      // d | dmin halves of the 8 blocks
        const es::simd<int, 8> sh8({0, 16, 0, 16, 8, 24, 8, 24});
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int* bp = (const int*) (rowp + 144 * b);
            const es::simd<int, 4> H = es::block_load<int, 4>(bp);
            const es::simd<int, 32> Q = es::block_load<int, 32>(bp + 4);
            LO.select<32, 1>(32 * b) = Q & 0x0F0F0F0F;
            HI.select<32, 1>(32 * b) = (Q >> 4) & 0x0F0F0F0F;
            const int h0 = H[0], h1 = H[1], h2 = H[2], h3 = H[3];
            DD[b] = h0;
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
        float* out = (is_up ? up : gate) + r;
        const es::simd<int, 16> z(0);
        for (int e = e0; e < e1; ++e) {
            const int32_t* tb = tab + (size_t) ent_tok[e] * 640;
            es::simd<int, 32> dotE, dotO;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                es::simd<int, 64> U = es::block_load<int, 64>(tb + 64 * b, GU_HINT);
                const es::simd<int, 16> w0 = LO.select<16, 2>(32 * b), w1 = LO.select<16, 2>(32 * b + 1), u0 = U.select<16, 2>(0), u1 = U.select<16, 2>(1);
                es::simd<int, 16> aE = es::dp4a<int>(es::dp4a<int>(z, w0, u0), w1, u1);   // [k] = dwords 2k, 2k+1: 4 per sub-block
                const es::simd<int, 16> x0 = HI.select<16, 2>(32 * b), x1 = HI.select<16, 2>(32 * b + 1), y0 = U.select<16, 2>(32), y1 = U.select<16, 2>(33);
                es::simd<int, 16> aO = es::dp4a<int>(es::dp4a<int>(z, x0, y0), x1, y1);
                es::simd<int, 8> e8 = aE.select<8, 2>(0) + aE.select<8, 2>(1), o8 = aO.select<8, 2>(0) + aO.select<8, 2>(1);
                const es::simd<int, 4> e4 = e8.select<4, 2>(0) + e8.select<4, 2>(1), o4 = o8.select<4, 2>(0) + o8.select<4, 2>(1);
                dotE.select<4, 1>(4 * b) = e4;
                dotO.select<4, 1>(4 * b) = o4;
            }
            es::simd<float, 64> d8 = es::block_load<float, 64>((const float*) (tb + 512), GU_HINT);
            es::simd<int, 64> sums = es::block_load<int, 64>(tb + 576, GU_HINT);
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
            es::simd<float, 16> v;
            if constexpr (FIN == 0) { const es::simd<float, 16> t = dm16 * sm; v = esx::fma(d16, sd, es::simd<float, 16>(-t)); }
            else { const es::simd<float, 16> t = d16 * sd; v = esx::fma(es::simd<float, 16>(-dm16), sm, t); }
            float val;
            if constexpr (RED == 0) val = es::reduce<float>(v, std::plus<>());
            else {
                es::simd<float, 8> p8 = v.select<8, 2>(0) + v.select<8, 2>(1);
                es::simd<float, 4> p4 = p8.select<4, 2>(0) + p8.select<4, 2>(1);
                const es::simd<float, 2> p2 = p4.select<2, 2>(0) + p4.select<2, 2>(1);
                val = p2[0] + p2[1];
            }
            out[(size_t) e * ff] = val;
        }
    });
}

// the activation sums of all blocks of all tokens: one int per block_q8_1
sycl::event block_sums(sycl::queue& s, const bq8* X, int32_t* bsum, size_t nblk) {
    return s.parallel_for(sycl::range<1>(nblk), [=](sycl::id<1> i) {
        const int8_t* q = X[i].qs;
        int t = 0;
#pragma unroll
        for (int k = 0; k < 32; ++k) t += q[k];
        bsum[i] = t;
    });
}

template <int TG>
int run(int NG, int T, int reps) {
    sycl::queue& s = dpct::get_in_order_queue();
    const int64_t ff = 512, n_embd = 2048;
    constexpr int BB = TG == 12 ? 144 : 176;
    const size_t gu_row = (size_t) (n_embd / 256) * BB, up_off = (size_t) ff * gu_row, blob = 2 * up_off;
    const int xb = (int) (n_embd / 32), E = T * 8;
    std::vector<uint8_t> hw((size_t) NG * blob);
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = (uint8_t) ((i * 2654435761u) >> 13);
    static const uint16_t hd[4] = {0x2800, 0x2a00, 0x2c00, 0x2600}, hm[4] = {0x2000, 0x2200, 0x1e00, 0x2400};   // small valid halves
    // GU_DATA=simple: the first data set (d, dmin, d8 with one or two mantissa bits: nearly every product is exact, so it cannot tell
    // where an fma sits). The default: full 10-bit mantissas, every product rounds.
    const bool simple = std::getenv("GU_DATA") && std::string(std::getenv("GU_DATA")) == "simple";
    for (size_t b = 0; b < hw.size() / BB; ++b) {
        uint16_t d = hd[b & 3], m = hm[(b >> 2) & 3];
        if (!simple) { d = (uint16_t) (0x2400 + ((b * 2246822519u >> 11) & 0x7ff)); m = (uint16_t) (0x1c00 + ((b * 3266489917u >> 9) & 0x7ff)); }
        std::memcpy(&hw[b * BB], &d, 2); std::memcpy(&hw[b * BB + 2], &m, 2);
    }
    uint8_t* w = sycl::malloc_device<uint8_t>(hw.size(), s);
    s.memcpy(w, hw.data(), hw.size()).wait();
    std::vector<unsigned long long> hp(NG);
    for (int g = 0; g < NG; ++g) hp[g] = (unsigned long long) (w + (size_t) g * blob);
    std::vector<int32_t> hs(NG + 1), ht(E);
    hs[0] = 0;
    for (int g = 0; g < NG; ++g) hs[g + 1] = hs[g] + E / NG + (g < E % NG);
    for (int e = 0; e < E; ++e) ht[e] = (e * 5 + 1) % T;
    std::vector<bq8> hx((size_t) T * xb);
    static const uint16_t xd[4] = {0x3000, 0x2e00, 0x3200, 0x2c00};
    for (size_t i = 0; i < hx.size(); ++i) {
        uint16_t x0 = xd[i & 3];
        if (!simple) x0 = (uint16_t) (0x2c00 + ((i * 668265263u >> 10) & 0x7ff));
        std::memcpy(&hx[i].ds[0], &x0, 2); std::memcpy(&hx[i].ds[1], &xd[(i + 1) & 3], 2);
        for (int k = 0; k < 32; ++k) hx[i].qs[k] = (int8_t) (((i * 32 + k) * 40503u >> 7) & 0xff);
    }
    auto* gp = sycl::malloc_device<unsigned long long>(NG, s);
    auto* gs = sycl::malloc_device<int32_t>(NG + 1, s);
    auto* nn = sycl::malloc_device<int32_t>(1, s);
    auto* et = sycl::malloc_device<int32_t>(E, s);
    auto* X = sycl::malloc_device<bq8>(hx.size(), s);
    auto* bsum = sycl::malloc_device<int32_t>(hx.size(), s);
    float* gate = sycl::malloc_device<float>((size_t) E * ff, s);
    float* up = sycl::malloc_device<float>((size_t) E * ff, s);
    s.memcpy(gp, hp.data(), NG * 8); s.memcpy(gs, hs.data(), (NG + 1) * 4); s.memcpy(nn, &NG, 4); s.memcpy(et, ht.data(), E * 4);
    s.memcpy(X, hx.data(), hx.size() * sizeof(bq8)); s.wait();
    const int ones = std::atoi(std::getenv("GU_ONES") ? std::getenv("GU_ONES") : "16843009");   // 0x01010101, not known to the compiler
    std::printf("tg %d: %d experts (%.1f MiB of gate/up rows), %d tokens, %d entries, %d calls per round\n", TG, NG, (double) NG * blob / 1048576.0, T, E, reps);
    const int rpi = std::atoi(std::getenv("GU_RPI") ? std::getenv("GU_RPI") : "1");   // rows per hardware thread of the ESIMD variants: 1, 2, 4, 8
    const int nvar = 13;   // 8..11: Q4_K only
    auto* tab = sycl::malloc_device<int32_t>((size_t) E * 640, s);
    const char* only = std::getenv("GU_VARS");
    for (int var = 0; var < nvar; ++var) {
        if (only) { char key[8]; std::snprintf(key, sizeof key, ",%d,", var); if (!std::strstr((std::string(",") + only + ",").c_str(), key)) continue; }
        auto call = [&] {
            if (var == 0) gu<TG, 0>(s, NG, gp, gs, nn, et, X, ff, up_off, gu_row, xb, gate, up, ones, bsum);
            if (var == 1) gu<TG, 1>(s, NG, gp, gs, nn, et, X, ff, up_off, gu_row, xb, gate, up, ones, bsum);
            if (var == 2) { block_sums(s, X, bsum, hx.size()); gu<TG, 2>(s, NG, gp, gs, nn, et, X, ff, up_off, gu_row, xb, gate, up, ones, bsum); }
            if (var == 3) gu<TG, 3>(s, NG, gp, gs, nn, et, X, ff, up_off, gu_row, xb, gate, up, ones, bsum);
            if (var == 4) gu<TG, 4>(s, NG, gp, gs, nn, et, X, ff, up_off, gu_row, xb, gate, up, ones, bsum);
            if (var == 5) gu_esimd_mem<TG, 16>(s, NG, rpi, gp, gs, ff, up_off, gate, up);
            if (var == 6) gu_esimd_mem<TG, 32>(s, NG, rpi, gp, gs, ff, up_off, gate, up);
            if (var == 7) gu_esimd_mem<TG, 64>(s, NG, rpi, gp, gs, ff, up_off, gate, up);
            if (var == 12) strata::kernels::a770_gu_esimd(TG, NG, &s, gp, gs, nn, et, X, ff, (int64_t) up_off, tab, E, gate, up);
            if (var >= 8 && var < 12 && TG == 12) {
                pack_tab(s, X, tab, T);
                if (var == 8) gu_esimd12<0, 0>(s, NG, gp, gs, et, tab, ff, up_off, gate, up);
                if (var == 9) gu_esimd12<1, 0>(s, NG, gp, gs, et, tab, ff, up_off, gate, up);
                if (var == 10) gu_esimd12<0, 1>(s, NG, gp, gs, et, tab, ff, up_off, gate, up);
                if (var == 11) gu_esimd12<1, 1>(s, NG, gp, gs, et, tab, ff, up_off, gate, up);
            }
        };
        if (TG != 12 && var >= 8 && var < 12) continue;
        s.fill(gate, 0.0f, (size_t) E * ff); s.fill(up, 0.0f, (size_t) E * ff);
        for (int i = 0; i < reps; ++i) call();
        s.wait();
        std::vector<double> t;
        for (int r = 0; r < 7; ++r) {
            const auto a = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) call();
            s.wait();
            t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / reps);
        }
        std::sort(t.begin(), t.end());
        std::vector<float> hy((size_t) 2 * E * ff);
        s.memcpy(hy.data(), gate, (size_t) E * ff * 4); s.memcpy(hy.data() + (size_t) E * ff, up, (size_t) E * ff * 4); s.wait();
        unsigned long long h = 1469598103934665603ull;
        for (float v : hy) { uint32_t u; std::memcpy(&u, &v, 4); h = (h ^ u) * 1099511628211ull; }
        std::printf("tg %d var %d  %8.1f us (%.1f-%.1f)  %6.0f GB/s  sum %016llx\n", TG, var, t[3], t[0], t[6], (double) NG * blob / t[3] / 1000.0, h);
        std::fflush(stdout);
    }
    sycl::free(w, s); sycl::free(gp, s); sycl::free(gs, s); sycl::free(nn, s); sycl::free(et, s); sycl::free(X, s); sycl::free(bsum, s); sycl::free(tab, s); sycl::free(gate, s); sycl::free(up, s);
    return 0;
}

int main(int argc, char** argv) {
    const int NG = argc > 1 ? std::atoi(argv[1]) : 20, T = argc > 2 ? std::atoi(argv[2]) : 4, tg = argc > 3 ? std::atoi(argv[3]) : 0, reps = argc > 4 ? std::atoi(argv[4]) : 100;
    if (tg == 0 || tg == 12) run<12>(NG, T, reps);
    if (tg == 0 || tg == 13) run<13>(NG, T, reps);
    return 0;
}
