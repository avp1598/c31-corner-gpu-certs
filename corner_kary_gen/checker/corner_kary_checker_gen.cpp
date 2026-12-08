// Completely independent C++17 exact-integer verifier for `.kcert` certificates of `corner-kary`
// (`k in {2, 3, 4}`, 1-step Balanced-Band Corner Automaton with `sh - sv in {0, 1}`).
//
// Reads a `.kcert` file via read-only `mmap` (zero extra RAM!), independently implements:
//   - Scalar LCS DP row step (no Myers bit-parallel tricks!)
//   - S_k x Z_2 + two-sided Lead1s canonicalization
//   - Direct binary search lookup in per-bucket sorted `str_ranks` (no Elias-Fano!)
//   - Exact 128-bit integer verification that:
//       (1) `str_ranks` are strictly increasing inside every arm bucket (no duplicates).
//       (2) Every canonical start state (x, y, 0, 0) is present in the certificate.
//       (3) Every stored state has `0 <= U(s) <= K_bound`.
//       (4) Every stored state has at least one move (DOWN or RIGHT) whose `k` canonicalized
//           successors ALL exist in the certificate AND satisfy:
//               k * (U(s) + R) <= k * S * rew + sum_{b=0}^{k-1} U(succ(s, b))
//
// Build: g++ -O3 -march=native -fopenmp -std=c++17 -o corner_kary_checker corner_kary_checker.cpp
// Usage: ./corner_kary_checker CERT_FILE
#include <bits/stdc++.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <omp.h>
using namespace std;

static constexpr uint64_t CERT_MAGIC = 0x4b43524e43525431ULL; // "KCRNCRT1"
static constexpr uint64_t CERT2_MAGIC = 0x4b43524e43525432ULL; // "KCRNCRT2" (u64 str_rank)

struct ArmInfo {
    uint16_t dv, dh;
    uint8_t sv, diff, lx, ly, off_idx;
};

struct IndepGeo {
    uint32_t k, w, mask, m_arms;
    vector<ArmInfo> arms;
    vector<uint32_t> arm_rank_tbl;
    vector<uint8_t> pop, lead1s;

    IndepGeo(uint32_t k_, uint32_t w_)
        : k(k_), w(w_), mask((1u << w_) - 1u), pop(1u << w_), lead1s(1u << w_) {
        uint32_t n = 1u << w;
        vector<vector<uint16_t>> by_pop(w + 1);
        for (uint32_t d = 0; d < n; d++) {
            uint32_t p = (uint32_t)__builtin_popcount(d);
            pop[d] = (uint8_t)p;
            uint32_t l = 0;
            while (l < w && ((d >> l) & 1u)) l++;
            lead1s[d] = (uint8_t)l;
            by_pop[p].push_back((uint16_t)d);
        }
        arm_rank_tbl.assign((size_t)n * n, UINT32_MAX);
        for (uint32_t sv = 0; sv <= w; sv++) {
            for (uint16_t dv : by_pop[sv]) {
                for (uint16_t dh : by_pop[sv]) {
                    uint32_t ar = (uint32_t)arms.size();
                    arm_rank_tbl[((size_t)dv << w) | dh] = ar;
                    arms.push_back({dv, dh, (uint8_t)sv, 0, lead1s[dv], lead1s[dh], (uint8_t)(2 * sv)});
                }
            }
            if (sv < w) {
                for (uint16_t dv : by_pop[sv]) {
                    for (uint16_t dh : by_pop[sv + 1]) {
                        uint32_t ar = (uint32_t)arms.size();
                        arm_rank_tbl[((size_t)dv << w) | dh] = ar;
                        arms.push_back({dv, dh, (uint8_t)sv, 1, lead1s[dv], lead1s[dh], (uint8_t)(2 * sv + 1)});
                    }
                }
            }
        }
        m_arms = (uint32_t)arms.size();
    }

    // Independent scalar LCS DP row step (no bit-parallel formula!)
    inline pair<uint32_t, uint32_t> row_step_scalar(uint32_t letter, const uint8_t *t, uint32_t d) const {
        int Tp = 0, Rp = 0;
        uint32_t nd = 0;
        for (uint32_t j = 0; j < w; j++) {
            int dj = (int)((d >> j) & 1u);
            int Tc = Tp + dj;
            int Rc = Rp;
            if (Tc > Rc) Rc = Tc;
            int diag = Tp + ((uint32_t)t[j] == letter ? 1 : 0);
            if (diag > Rc) Rc = diag;
            if (Rc > Rp) nd |= (1u << j);
            Tp = Tc;
            Rp = Rc;
        }
        return {nd, (uint32_t)(Rp - Tp)};
    }

    inline uint64_t canon_str_rank(const uint8_t *x, const uint8_t *y, uint32_t lx, uint32_t ly) const {
        int mp[16] = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
        int nxt = 0;
        uint64_t val = 0;
        bool first = true;
        for (uint32_t i = lx; i < w; i++) {
            int m = mp[x[i]];
            if (m < 0) m = mp[x[i]] = nxt++;
            if (first) first = false;
            else val = val * k + (uint64_t)m;
        }
        for (uint32_t j = ly; j < w; j++) {
            int m = mp[y[j]];
            if (m < 0) m = mp[y[j]] = nxt++;
            if (first) first = false;
            else val = val * k + (uint64_t)m;
        }
        return val;
    }

    inline pair<uint32_t, uint64_t> pack_canon(const uint8_t *x, const uint8_t *y, uint32_t dv, uint32_t dh) const {
        uint8_t sv = pop[dv], sh = pop[dh];
        if (sv < sh) {
            uint32_t ar = arm_rank_tbl[((size_t)dv << w) | dh];
            return {ar, canon_str_rank(x, y, lead1s[dv], lead1s[dh])};
        } else if (sv > sh) {
            uint32_t ar = arm_rank_tbl[((size_t)dh << w) | dv];
            return {ar, canon_str_rank(y, x, lead1s[dh], lead1s[dv])};
        } else {
            uint32_t arA = arm_rank_tbl[((size_t)dv << w) | dh];
            uint64_t srA = canon_str_rank(x, y, lead1s[dv], lead1s[dh]);
            uint64_t kA = ((uint64_t)arA << 48) | srA;

            uint32_t arB = arm_rank_tbl[((size_t)dh << w) | dv];
            uint64_t srB = canon_str_rank(y, x, lead1s[dh], lead1s[dv]);
            uint64_t kB = ((uint64_t)arB << 48) | srB;

            return kA <= kB ? make_pair(arA, srA) : make_pair(arB, srB);
        }
    }

    inline void unpack_str(uint64_t sr, uint32_t lx, uint32_t ly, uint8_t *x, uint8_t *y) const {
        for (uint32_t i = 0; i < w; i++) { x[i] = 0; y[i] = 0; }
        uint32_t m = (w - lx) + (w - ly);
        if (m <= 1) return;
        uint64_t rem = sr;
        uint32_t left = m - 1;
        for (int j = (int)w - 1; j >= (int)ly && left > 0; j--) {
            y[j] = (uint8_t)(rem % k);
            rem /= k;
            left--;
        }
        for (int i = (int)w - 1; i >= (int)lx && left > 0; i--) {
            x[i] = (uint8_t)(rem % k);
            rem /= k;
            left--;
        }
    }
};

static inline uint64_t read_u64(const uint8_t *p) {
    uint64_t v; memcpy(&v, p, 8); return v;
}
static inline int64_t read_i64(const uint8_t *p) {
    int64_t v; memcpy(&v, p, 8); return v;
}
static inline uint32_t read_u32(const uint8_t *p) {
    uint32_t v; memcpy(&v, p, 4); return v;
}

static inline uint64_t get_packed_val(const uint8_t *vals, size_t val_bytes, uint32_t vbits, uint64_t mask, uint64_t idx) {
    if (vbits == 24) {
        const uint8_t *p = vals + idx * 3;
        return (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16);
    }
    uint64_t bit = idx * vbits;
    size_t byte_off = (size_t)(bit >> 3);
    uint64_t word = 0;
    if (byte_off + 8 <= val_bytes) {
        memcpy(&word, vals + byte_off, 8);
    } else if (byte_off < val_bytes) {
        memcpy(&word, vals + byte_off, val_bytes - byte_off);
    }
    return (word >> (bit & 7)) & mask;
}

static string fmt_rate_trunc(int64_t R, int64_t S) {
    __int128 q = ((__int128)(R < 0 ? -R : R) * 1000000000LL) / (__int128)S;
    uint64_t ip = (uint64_t)(q / 1000000000LL);
    uint64_t fp = (uint64_t)(q % 1000000000LL);
    char buf[64];
    snprintf(buf, sizeof(buf), "%s%llu.%09llu", R < 0 ? "-" : "",
             (unsigned long long)ip, (unsigned long long)fp);
    return string(buf);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s CERT_FILE\n", argv[0]);
        return 1;
    }
    double t0 = omp_get_wtime();
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); close(fd); return 1; }
    if (!S_ISREG(st.st_mode) || st.st_size < 64) {
        close(fd);
        fprintf(stderr, "FAIL: certificate file too small or not a regular file\n");
        return 1;
    }
    size_t fsize = (size_t)st.st_size;
    const uint8_t *base = (const uint8_t *)mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) { perror("mmap"); return 1; }
    madvise((void *)base, fsize, MADV_RANDOM);

    size_t pos = 0;
    auto need = [&](size_t n) {
        if (n > fsize - pos) {
            fprintf(stderr, "FAIL: truncated certificate file!\n");
            exit(1);
        }
    };
    need(64);
    uint64_t magic = read_u64(base + pos); pos += 8;
    if (magic != CERT_MAGIC && magic != CERT2_MAGIC) { fprintf(stderr, "FAIL: bad magic\n"); return 1; }
    uint32_t k = read_u32(base + pos); pos += 4;
    uint32_t w = read_u32(base + pos); pos += 4;
    uint32_t vbits = read_u32(base + pos); pos += 4;
    uint32_t m_arms = read_u32(base + pos); pos += 4;
    uint64_t n_states = read_u64(base + pos); pos += 8;
    int64_t S = read_i64(base + pos); pos += 8;
    int64_t R = read_i64(base + pos); pos += 8;
    int64_t K_bound = read_i64(base + pos); pos += 8;
    int64_t pot_m = read_i64(base + pos); pos += 8;

    bool w_ok = (w >= 1) && w <= 12;
    if (w_ok && k >= 2 && k <= 16) { double lim = 1; for (uint32_t i = 0; i + 1 < 2 * w; i++) lim *= k; if (lim > 281474976710656.0 || (lim > 4294967296.0 && magic != CERT2_MAGIC)) w_ok = false; }
    if (k < 2 || k > 16 || !w_ok || vbits < 16 || vbits > 32 || n_states == 0 || S <= 0 || R < 0 || K_bound < 0) {
        fprintf(stderr, "FAIL: invalid header parameters\n");
        return 1;
    }
    IndepGeo g(k, w);
    if (m_arms != g.m_arms) {
        fprintf(stderr, "FAIL: m_arms mismatch (%u vs %u)\n", m_arms, g.m_arms);
        return 1;
    }
    uint32_t noff = 2 * w + 1;
    need((size_t)noff * 8);
    vector<int64_t> pot_off(noff);
    for (uint32_t i = 0; i < noff; i++) {
        pot_off[i] = read_i64(base + pos); pos += 8;
    }
    need(((size_t)m_arms + 1) * 8);
    const uint8_t *bucket_off_bytes = base + pos;
    auto bucket_off_at = [&](size_t idx) -> uint64_t { return read_u64(bucket_off_bytes + idx * 8); };
    pos += ((size_t)m_arms + 1) * 8;
    if (bucket_off_at(0) != 0 || bucket_off_at(m_arms) != n_states) {
        fprintf(stderr, "FAIL: bad bucket_off endpoints\n");
        return 1;
    }
    const size_t srw = (magic == CERT2_MAGIC) ? 8 : 4;
    if (n_states > (uint64_t)((fsize - pos) / srw)) {
        fprintf(stderr, "FAIL: n_states overflows file size\n");
        return 1;
    }
    need((size_t)n_states * srw);
    const uint8_t *str_ranks_bytes = base + pos;
    auto str_rank_at = [&](uint64_t idx) -> uint64_t { return srw == 8 ? read_u64(str_ranks_bytes + (size_t)idx * 8) : (uint64_t)read_u32(str_ranks_bytes + (size_t)idx * 4); };
    pos += (size_t)n_states * srw;
    size_t val_bytes = (size_t)(((unsigned __int128)n_states * vbits + 7) / 8);
    need(val_bytes);
    const uint8_t *vals_packed = base + pos;
    pos += val_bytes;
    if (pos != fsize) {
        fprintf(stderr, "FAIL: trailing bytes in certificate (%zu vs %zu)\n", pos, fsize);
        return 1;
    }

    uint64_t vmask = (vbits == 32) ? 0xFFFFFFFFULL : ((1ULL << vbits) - 1ULL);

    auto find_state = [&](uint32_t ar, uint64_t sr) -> int64_t {
        if (ar >= m_arms) return -1;
        uint64_t lo = bucket_off_at(ar), hi = bucket_off_at(ar + 1);
        while (lo < hi) {
            uint64_t mid = lo + ((hi - lo) >> 1);
            uint64_t v = str_rank_at(mid);
            if (v == sr) return (int64_t)mid;
            if (v < sr) lo = mid + 1;
            else hi = mid;
        }
        return -1;
    };

    // (1) Check strict monotonicity of bucket_off and str_ranks
    atomic<uint64_t> bad_order{0};
    #pragma omp parallel for schedule(dynamic, 64)
    for (uint32_t ar = 0; ar < m_arms; ar++) {
        uint64_t a = bucket_off_at(ar), b = bucket_off_at(ar + 1);
        if (a > b || b > n_states) { bad_order++; continue; }
        for (uint64_t i = a + 1; i < b; i++) {
            if (str_rank_at(i - 1) >= str_rank_at(i)) { bad_order++; break; }
        }
    }
    if (bad_order.load() > 0) {
        fprintf(stderr, "FAIL: str_ranks not strictly sorted!\n");
        return 1;
    }

    // (2) Check all start states (x, y, 0, 0) for all x, y in {0..k-1}^w
    // Enumerate canonicalized x (under S_k) and all y in {0..k-1}^w
    vector<array<uint8_t, 12>> x_list;
    {
        array<uint8_t, 12> cur{};
        function<void(uint32_t, uint32_t)> dfs = [&](uint32_t idx, uint32_t used) {
            if (idx == w) { x_list.push_back(cur); return; }
            uint32_t lim = min(used + 1, k);
            for (uint32_t c = 0; c < lim; c++) {
                cur[idx] = (uint8_t)c;
                dfs(idx + 1, max(used, c + 1));
            }
        };
        dfs(0, 0);
    }
    uint64_t y_tot = 1;
    for (uint32_t j = 0; j < w; j++) y_tot *= k;
    atomic<uint64_t> missing_starts{0};
    #pragma omp parallel for schedule(dynamic, 16)
    for (size_t xi = 0; xi < x_list.size(); xi++) {
        uint8_t y[12];
        for (uint64_t yi = 0; yi < y_tot; yi++) {
            uint64_t tmp = yi;
            for (uint32_t j = 0; j < w; j++) { y[j] = (uint8_t)(tmp % k); tmp /= k; }
            auto [ar, sr] = g.pack_canon(x_list[xi].data(), y, 0, 0);
            if (find_state(ar, sr) < 0) missing_starts++;
        }
    }
    if (missing_starts.load() > 0) {
        fprintf(stderr, "FAIL: %llu missing start states!\n", (unsigned long long)missing_starts.load());
        return 1;
    }

    // (3) & (4) Verify 0 <= U(s) <= K_bound and exact 128-bit step inequality for every state
    atomic<uint64_t> bad_bound{0}, bad_canon{0}, bad_step{0};
    __int128 k128 = (__int128)k;
    __int128 S128 = (__int128)S;
    __int128 R128 = (__int128)R;

    #pragma omp parallel for schedule(dynamic, 16)
    for (uint32_t ar = 0; ar < m_arms; ar++) {
        uint64_t a = bucket_off_at(ar), b = bucket_off_at(ar + 1);
        if (a == b) continue;
        const ArmInfo &info = g.arms[ar];
        uint32_t dv = info.dv, dh = info.dh;
        int64_t off = pot_off[info.off_idx];
        uint8_t x[12], y[12], nx[12], ny[12];

        for (uint64_t slot = a; slot < b; slot++) {
            uint64_t sr = str_rank_at(slot);
            g.unpack_str(sr, info.lx, info.ly, x, y);
            // Verify strict canonicality
            auto [car, csr] = g.pack_canon(x, y, dv, dh);
            if (car != ar || csr != sr) { bad_canon++; continue; }

            uint64_t raw = get_packed_val(vals_packed, val_bytes, vbits, vmask, slot);
            __int128 U = (__int128)off + (__int128)pot_m * (__int128)raw;
            if (U < 0 || U > (__int128)K_bound) { bad_bound++; continue; }

            __int128 lhs = k128 * (U + R128);
            bool ok = false;

            // Try RIGHT (always valid)
            {
                uint32_t rew = dh & 1u;
                __int128 rhs = k128 * S128 * (__int128)rew;
                bool all_ok = true;
                for (uint32_t j = 0; j + 1 < w; j++) ny[j] = y[j + 1];
                for (uint32_t c = 0; c < k; c++) {
                    ny[w - 1] = (uint8_t)c;
                    auto [ndv, dc] = g.row_step_scalar(c, x, dv);
                    uint32_t ndh = (dh >> 1) | (dc << (w - 1));
                    auto [nar, nsr] = g.pack_canon(x, ny, ndv, ndh);
                    int64_t nslot = find_state(nar, nsr);
                    if (nslot < 0) { all_ok = false; break; }
                    uint64_t nraw = get_packed_val(vals_packed, val_bytes, vbits, vmask, (uint64_t)nslot);
                    __int128 nU = (__int128)pot_off[g.arms[nar].off_idx] + (__int128)pot_m * (__int128)nraw;
                    rhs += nU;
                }
                if (all_ok && lhs <= rhs) ok = true;
            }
            // Try DOWN (valid when sv == sh, i.e., info.diff == 0)
            if (!ok && info.diff == 0) {
                uint32_t rew = dv & 1u;
                __int128 rhs = k128 * S128 * (__int128)rew;
                bool all_ok = true;
                for (uint32_t i = 0; i + 1 < w; i++) nx[i] = x[i + 1];
                for (uint32_t c = 0; c < k; c++) {
                    nx[w - 1] = (uint8_t)c;
                    auto [ndh, dc] = g.row_step_scalar(c, y, dh);
                    uint32_t ndv = (dv >> 1) | (dc << (w - 1));
                    auto [nar, nsr] = g.pack_canon(nx, y, ndv, ndh);
                    int64_t nslot = find_state(nar, nsr);
                    if (nslot < 0) { all_ok = false; break; }
                    uint64_t nraw = get_packed_val(vals_packed, val_bytes, vbits, vmask, (uint64_t)nslot);
                    __int128 nU = (__int128)pot_off[g.arms[nar].off_idx] + (__int128)pot_m * (__int128)nraw;
                    rhs += nU;
                }
                if (all_ok && lhs <= rhs) ok = true;
            }
            if (!ok) bad_step++;
        }
    }

    double dt = omp_get_wtime() - t0;
    if (bad_bound.load() || bad_canon.load() || bad_step.load()) {
        fprintf(stderr, "FAIL: bad_bound=%llu bad_canon=%llu bad_step=%llu (%.2fs)\n",
                (unsigned long long)bad_bound.load(),
                (unsigned long long)bad_canon.load(),
                (unsigned long long)bad_step.load(), dt);
        return 1;
    }
    printf("PASS k=%u w=%u (W=%u) states=%llu S=%lld R=%lld K=%lld gamma_%u >= %s (%.2fs)\n",
           k, w, 2 * w, (unsigned long long)n_states,
           (long long)S, (long long)R, (long long)K_bound,
           k, fmt_rate_trunc(R, S).c_str(), dt);
    return 0;
}
