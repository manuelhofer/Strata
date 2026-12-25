// down_bench [experts] [tokens] [td] [reps]: the A770 down kernels of Q5_K (td 13) / Q6_K (td 14) experts (a770q4k::down /
// down6 in iq_kernels.dp.cpp) alone, on synthetic blobs with the real layout (n_embd 2048 rows of n_ff 512 values).  Variants:
//   0 = the kernel as it is in the engine (one SIMD16 sub-group per row; copies of a770q4k::down<13> and down6)
//   1 = the hand-written (ESIMD) kernel of a770_down_esimd.dp.cpp (table pack timed with it); must print the sum of variant 0
//   2 = variant 0 with ONE float product bracketed differently ((d * d8) * float instead of d * (d8 * float)): must print
//       ANOTHER sum - the proof that the checksum sees a rounding difference
//   3 = hand-written memory bound: reads every row with the same block loads and writes the same outputs, no arithmetic
//   DOWN_VARS=0,1: only these variants.  DOWN_OFF=<bytes>: where the down rows start in the blob (default 1179648, as in the pack)
// Prints the median time of a call and a checksum of the exact output bits.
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
namespace strata::kernels {   // the engine's kernel (a770_down_esimd.dp.cpp): variant 1
void a770_down_esimd(int td, unsigned groups, void* stream, const unsigned long long* grp_ptr, const int32_t* grp_start,
                     const int32_t* n_groups, const int32_t* ent_dst, const void* hq, int64_t n_embd, int64_t down_off,
                     int32_t* tab, int cap_entries, float* out);
}

// a770q4k::down<13>, copied (VAR 2: the first product bracketed differently)
template <int VAR>
void down5(sycl::queue& s, unsigned groups, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
           const int32_t* ent_dst, const bq8* hq, int64_t H, size_t down_off, size_t d_row, int hb, float* out) {
    constexpr int BB = 176, QS = 48;
    const unsigned gx = (unsigned) ((H + ROWS - 1) / ROWS);
    s.parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, groups, (size_t) gx * 256), sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const int ng = *n_groups;
            if ((int) it.get_group(1) >= ng) return;
            const auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            const int r = (int) it.get_group(2) * ROWS + (int) sg.get_group_linear_id();
            if (r >= H) return;
            const int b = lane >> 3, j = lane & 7;
            for (int g = (int) it.get_group(1); g < ng; g += (int) it.get_group_range(1)) {
                const uint8_t* blk = (const uint8_t*) grp_ptr[g] + down_off + (size_t) r * d_row + (size_t) b * BB;
                const sycl::half2 dm = *(const sycl::half2*) blk;
                const float d = (float) dm[0], dmin = (float) dm[1];
                int sc, mn;
                scale_min(blk + 4, j, sc, mn);
                const sycl::vec<int, 4>* qv = (const sycl::vec<int, 4>*) (blk + QS + 32 * (j >> 1));
                int v[8];
                const int sh = 4 * (j & 1);
                const sycl::vec<int, 4>* hv = (const sycl::vec<int, 4>*) (blk + 16);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const sycl::vec<int, 4> q = qv[i], hh = hv[i];
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        v[4 * i + k] = ((q[k] >> sh) & 0x0F0F0F0F) | (((hh[k] >> j) << 4) & 0x10101010);
                }
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; ++e) {
                    const bq8& a = hq[(size_t) e * hb + 8 * b + j];
                    const int* u = (const int*) a.qs;
                    int dot = 0, sum = 0;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        dot = dpct::dp4a(v[k], u[k], dot);
                        sum = dpct::dp4a(0x01010101, u[k], sum);
                    }
                    const float d8 = (float) a.ds[0];
                    float part;
                    if constexpr (VAR == 2) part = (d * d8) * (float) (dot * sc) - dmin * (d8 * (float) (sum * mn));
                    else part = d * (d8 * (float) (dot * sc)) - dmin * (d8 * (float) (sum * mn));
                    const float val = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                    if (lane == 0) out[(size_t) ent_dst[e] * H + r] = val;
                }
            }
        });
}

// a770q4k::down6, copied (the STRATA_A770_Q6_U16 path; VAR 2 as above)
template <int VAR>
void down6(sycl::queue& s, unsigned groups, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
           const int32_t* ent_dst, const bq8* hq, int64_t H, size_t down_off, size_t d_row, int hb, float* out) {
    const unsigned gx = (unsigned) ((H + ROWS - 1) / ROWS);
    s.parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, groups, (size_t) gx * 256), sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const int ng = *n_groups;
            if ((int) it.get_group(1) >= ng) return;
            const auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            const int r = (int) it.get_group(2) * ROWS + (int) sg.get_group_linear_id();
            if (r >= H) return;
            const int b = lane >> 3, part = lane & 7, nh = part >> 2, qd = part & 3;
            for (int g = (int) it.get_group(1); g < ng; g += (int) it.get_group_range(1)) {
                const uint8_t* blk = (const uint8_t*) grp_ptr[g] + down_off + (size_t) r * d_row + (size_t) b * 210;
                const float d = (float) *(const sycl::half*) (blk + 208);
                const int8_t* scs = (const int8_t*) (blk + 192);
                const int sc0 = scs[8 * nh + 2 * qd], sc1 = scs[8 * nh + 2 * qd + 1];
                const uint8_t* ql = blk + 64 * nh + 32 * (qd & 1);
                const uint8_t* qh = blk + 128 + 32 * nh;
                const int lsh = 4 * (qd >> 1), hsh = 2 * qd;
                int w[8];
                const uintptr_t pl = reinterpret_cast<uintptr_t>(ql), ph = reinterpret_cast<uintptr_t>(qh);
                const uint32_t* al = reinterpret_cast<const uint32_t*>(pl & ~uintptr_t(3));
                const uint32_t* ah = reinterpret_cast<const uint32_t*>(ph & ~uintptr_t(3));
                const bool sl = (pl & 3) != 0, shf = (ph & 3) != 0;
                uint32_t vl[9], vh[9];
#pragma unroll
                for (int k = 0; k < 9; ++k) { vl[k] = al[k]; vh[k] = ah[k]; }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t lo = sl ? (vl[k] >> 16) | (vl[k + 1] << 16) : vl[k];
                    const uint32_t hi = shf ? (vh[k] >> 16) | (vh[k + 1] << 16) : vh[k];
                    w[k] = (int) (((lo >> lsh) & 0x0F0F0F0Fu) | (((hi >> hsh) & 0x03030303u) << 4));
                }
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; ++e) {
                    const bq8& a = hq[(size_t) e * hb + 8 * b + 4 * nh + qd];
                    const int* u = (const int*) a.qs;
                    int d0 = 0, d1 = 0, s0 = 0, s1 = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        d0 = dpct::dp4a(w[k], u[k], d0);
                        s0 = dpct::dp4a(0x01010101, u[k], s0);
                        d1 = dpct::dp4a(w[k + 4], u[k + 4], d1);
                        s1 = dpct::dp4a(0x01010101, u[k + 4], s1);
                    }
                    const float d8 = (float) a.ds[0];
                    float part_v;
                    if constexpr (VAR == 2) part_v = (d * d8) * (float) ((d0 - 32 * s0) * sc0 + (d1 - 32 * s1) * sc1);
                    else part_v = d * (d8 * (float) ((d0 - 32 * s0) * sc0 + (d1 - 32 * s1) * sc1));
                    const float val = sycl::reduce_over_group(sg, part_v, sycl::plus<float>());
                    if (lane == 0) out[(size_t) ent_dst[e] * H + r] = val;
                }
            }
        });
}

// the memory bound of a hand-written kernel: one hardware thread per row, the row by contiguous block loads, one float per entry
namespace es = sycl::ext::intel::esimd;
template <int TD> class DownMem;
#define DOWN_HINT es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>}
template <int TD>
void down_mem(sycl::queue& s, unsigned groups, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
              const int32_t* ent_dst, int64_t H, size_t down_off, float* out) {
    constexpr int RB = TD == 14 ? 420 : 352, RD = RB / 4;
    s.parallel_for<DownMem<TD>>(sycl::range<2>((size_t) groups, (size_t) H), [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
        const int ng = *n_groups;
        if ((int) id[0] >= ng) return;
        const int r = (int) id[1];
        for (int g = (int) id[0]; g < ng; g += (int) groups) {
            const int* rp = (const int*) ((const uint8_t*) grp_ptr[g] + down_off + (size_t) r * RB);
            es::simd<int, 64> A = es::block_load<int, 64>(rp, DOWN_HINT);
            es::simd<int, 64> B = es::block_load<int, 64>(rp + RD - 64, DOWN_HINT);
            es::simd<int, 64> C = A ^ B;
            const es::simd<int, 16> c0 = C.select<16, 1>(0), c1 = C.select<16, 1>(16), c2 = C.select<16, 1>(32), c3 = C.select<16, 1>(48);
            es::simd<int, 16> c = c0 ^ c1 ^ c2 ^ c3;
            const float v = (float) es::reduce<int>(c, std::plus<>());
            const int e0 = grp_start[g], e1 = grp_start[g + 1];
            for (int e = e0; e < e1; ++e) out[(size_t) ent_dst[e] * H + r] = v;
        }
    });
}

template <int TD>
int run(int NG, int T, int reps) {
    sycl::queue& s = dpct::get_in_order_queue();
    const int64_t ff = 512, H = 2048;
    constexpr int BB = TD == 14 ? 210 : 176;
    const size_t d_row = 2 * (size_t) BB;
    const size_t down_off = std::getenv("DOWN_OFF") ? (size_t) std::atoll(std::getenv("DOWN_OFF")) : (size_t) 1179648;   // 2 * 512 rows * 1152 bytes
    const size_t blob = down_off + (size_t) H * d_row;
    const int hb = (int) (ff / 32), E = T * 8;
    std::vector<uint8_t> hw((size_t) NG * blob);
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = (uint8_t) ((i * 2654435761u) >> 13);
    // d (and dmin) of every block: valid halves with full 10-bit mantissas, so that every float product rounds
    for (int g = 0; g < NG; ++g)
        for (size_t b = 0; b < (size_t) H * 2; ++b) {
            const size_t n = (size_t) g * H * 2 + b;
            uint8_t* p = &hw[(size_t) g * blob + down_off + b * BB];
            const uint16_t d = (uint16_t) (0x2400 + ((n * 2246822519u >> 11) & 0x7ff)), m = (uint16_t) (0x1c00 + ((n * 3266489917u >> 9) & 0x7ff));
            if (TD == 14) std::memcpy(p + 208, &d, 2);
            else { std::memcpy(p, &d, 2); std::memcpy(p + 2, &m, 2); }
        }
    uint8_t* w = sycl::malloc_device<uint8_t>(hw.size(), s);
    s.memcpy(w, hw.data(), hw.size()).wait();
    std::vector<unsigned long long> hp(NG);
    for (int g = 0; g < NG; ++g) hp[g] = (unsigned long long) (w + (size_t) g * blob);
    std::vector<int32_t> hs(NG + 1), hd(E);
    hs[0] = 0;
    for (int g = 0; g < NG; ++g) hs[g + 1] = hs[g] + E / NG + (g < E % NG);
    for (int e = 0; e < E; ++e) hd[e] = E - 1 - e;   // every entry its own output row
    std::vector<bq8> hx((size_t) E * hb);
    for (size_t i = 0; i < hx.size(); ++i) {
        const uint16_t x0 = (uint16_t) (0x2c00 + ((i * 668265263u >> 10) & 0x7ff)), x1 = 0x3000;
        std::memcpy(&hx[i].ds[0], &x0, 2); std::memcpy(&hx[i].ds[1], &x1, 2);
        for (int k = 0; k < 32; ++k) hx[i].qs[k] = (int8_t) (((i * 32 + k) * 40503u >> 7) & 0xff);
    }
    auto* gp = sycl::malloc_device<unsigned long long>(NG, s);
    auto* gs = sycl::malloc_device<int32_t>(NG + 1, s);
    auto* nn = sycl::malloc_device<int32_t>(1, s);
    auto* ed = sycl::malloc_device<int32_t>(E, s);
    auto* X = sycl::malloc_device<bq8>(hx.size(), s);
    auto* tab = sycl::malloc_device<int32_t>((size_t) E * 192, s);
    float* out = sycl::malloc_device<float>((size_t) E * H, s);
    s.memcpy(gp, hp.data(), NG * 8); s.memcpy(gs, hs.data(), (NG + 1) * 4); s.memcpy(nn, &NG, 4); s.memcpy(ed, hd.data(), E * 4);
    s.memcpy(X, hx.data(), hx.size() * sizeof(bq8)); s.wait();
    const double mib = (double) NG * H * d_row / 1048576.0;
    std::printf("td %d: %d experts (%.1f MiB of down rows), %d tokens, %d entries, %d calls per round\n", TD, NG, mib, T, E, reps);
    const char* only = std::getenv("DOWN_VARS");
    for (int var = 0; var < 4; ++var) {
        if (only) { char key[8]; std::snprintf(key, sizeof key, ",%d,", var); if (!std::strstr((std::string(",") + only + ",").c_str(), key)) continue; }
        auto call = [&] {
            if constexpr (TD == 14) {
                if (var == 0) down6<0>(s, NG, gp, gs, nn, ed, X, H, down_off, d_row, hb, out);
                if (var == 2) down6<2>(s, NG, gp, gs, nn, ed, X, H, down_off, d_row, hb, out);
            } else {
                if (var == 0) down5<0>(s, NG, gp, gs, nn, ed, X, H, down_off, d_row, hb, out);
                if (var == 2) down5<2>(s, NG, gp, gs, nn, ed, X, H, down_off, d_row, hb, out);
            }
            if (var == 1) strata::kernels::a770_down_esimd(TD, NG, &s, gp, gs, nn, ed, X, H, (int64_t) down_off, tab, E, out);
            if (var == 3) down_mem<TD>(s, NG, gp, gs, nn, ed, H, down_off, out);
        };
        s.fill(out, 0.0f, (size_t) E * H);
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
        std::vector<float> hy((size_t) E * H);
        s.memcpy(hy.data(), out, (size_t) E * H * 4).wait();
        unsigned long long h = 1469598103934665603ull;
        size_t zeros = 0;
        for (float v : hy) { uint32_t u; std::memcpy(&u, &v, 4); h = (h ^ u) * 1099511628211ull; zeros += u == 0; }
        std::printf("td %d var %d  %8.1f us (%.1f-%.1f)  %6.0f GB/s  sum %016llx  (%zu zeros, out[0] %.9g out[last] %.9g)\n", TD, var, t[3], t[0], t[6],
                    (double) NG * H * d_row / t[3] / 1000.0, h, zeros, (double) hy[0], (double) hy.back());
        std::fflush(stdout);
    }
    sycl::free(w, s); sycl::free(gp, s); sycl::free(gs, s); sycl::free(nn, s); sycl::free(ed, s); sycl::free(X, s); sycl::free(tab, s); sycl::free(out, s);
    return 0;
}

int main(int argc, char** argv) {
    const int NG = argc > 1 ? std::atoi(argv[1]) : 20, T = argc > 2 ? std::atoi(argv[2]) : 4, td = argc > 3 ? std::atoi(argv[3]) : 0, reps = argc > 4 ? std::atoi(argv[4]) : 100;
    if (td == 0 || td == 14) run<14>(NG, T, reps);
    if (td == 0 || td == 13) run<13>(NG, T, reps);
    return 0;
}
