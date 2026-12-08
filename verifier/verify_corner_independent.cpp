// verify_corner_independent.cpp -- independent exact-integer verifier for KCRNCRT1 certificates
// (balanced k-ary corner automaton, k = 2..8).  No code shared with Frazier's checker.
//
// Build:  g++ -O3 -march=native -fopenmp -std=c++17 -pthread -o verify_corner_independent verify_corner_independent.cpp
// Usage:  verify_corner_independent CERT [--threads N] [--no-sha] [--full-slack] [--brute N]
//                                        [--list-tight N [--slack-le X]] [--quiet]
// Decision path is pure integer arithmetic (__int128); no floating point is used to accept/reject.
#include "corner_core.hpp"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <omp.h>
#include <immintrin.h>
#include <atomic>
#include <thread>
#include <string>
#include <random>
#include <chrono>
#include <functional>
using namespace cc;
using std::string; using std::vector;
typedef __int128 i128;

// ------------------------------------------------------------------ SHA-256 (own implementation)

// SHA-NI accelerated compression of nblocks 64-byte blocks (state order a..h in st[8]).
__attribute__((target("sha,sse4.1,ssse3"))) static void sha256_ni_blocks(uint32_t st[8], const uint8_t *data, size_t nblocks, const uint32_t *Kc) {
    const __m128i MASK = _mm_set_epi64x(0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL);
    __m128i TMP = _mm_loadu_si128((const __m128i *)&st[0]);
    __m128i STATE1 = _mm_loadu_si128((const __m128i *)&st[4]);
    TMP = _mm_shuffle_epi32(TMP, 0xB1); STATE1 = _mm_shuffle_epi32(STATE1, 0x1B);
    __m128i STATE0 = _mm_alignr_epi8(TMP, STATE1, 8); STATE1 = _mm_blend_epi16(STATE1, TMP, 0xF0);
    while (nblocks--) {
        __m128i A0 = STATE0, A1 = STATE1, MSG, M[4];
        for (int i = 0; i < 4; i++) M[i] = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(data + 16 * i)), MASK);
        for (int r = 0; r < 16; r++) {
            __m128i cur = M[r & 3];
            MSG = _mm_add_epi32(cur, _mm_loadu_si128((const __m128i *)(Kc + 4 * r)));
            STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
            MSG = _mm_shuffle_epi32(MSG, 0x0E);
            STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, MSG);
            if (r < 12) {   // schedule W[16+4r .. ] into M[r&3]
                __m128i m1 = M[(r + 1) & 3], m2 = M[(r + 2) & 3], m3 = M[(r + 3) & 3];
                __m128i t = _mm_sha256msg1_epu32(cur, m1);
                t = _mm_add_epi32(t, _mm_alignr_epi8(m3, m2, 4));
                M[r & 3] = _mm_sha256msg2_epu32(t, m3);
            }
        }
        STATE0 = _mm_add_epi32(STATE0, A0); STATE1 = _mm_add_epi32(STATE1, A1);
        data += 64;
    }
    TMP = _mm_shuffle_epi32(STATE0, 0x1B); STATE1 = _mm_shuffle_epi32(STATE1, 0xB1);
    STATE0 = _mm_blend_epi16(TMP, STATE1, 0xF0); STATE1 = _mm_alignr_epi8(STATE1, TMP, 8);
    _mm_storeu_si128((__m128i *)&st[0], STATE0); _mm_storeu_si128((__m128i *)&st[4], STATE1);
}
struct Sha256 {
    bool ni = __builtin_cpu_supports("sha") && __builtin_cpu_supports("sse4.1");
    uint32_t h[8]; uint64_t len = 0; uint8_t buf[64]; size_t bl = 0;
    static inline uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    Sha256() { static const uint32_t i[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19}; memcpy(h, i, 32); }
    static const uint32_t *Ktab() { static const uint32_t K[64] = {
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2}; return K; }
    void blocks(const uint8_t *p, size_t n) { if (ni) sha256_ni_blocks(h, p, n, Ktab()); else for (size_t i = 0; i < n; i++) block(p + 64 * i); }
    void block(const uint8_t *p) {
        const uint32_t *K = Ktab();
        uint32_t W[64];
        for (int i = 0; i < 16; i++) W[i] = (uint32_t)p[4*i] << 24 | (uint32_t)p[4*i+1] << 16 | (uint32_t)p[4*i+2] << 8 | p[4*i+3];
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = ror(W[i-15],7) ^ ror(W[i-15],18) ^ (W[i-15] >> 3), s1 = ror(W[i-2],17) ^ ror(W[i-2],19) ^ (W[i-2] >> 10);
            W[i] = W[i-16] + s0 + W[i-7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = ror(e,6)^ror(e,11)^ror(e,25), ch = (e&f)^(~e&g), t1 = hh+S1+ch+K[i]+W[i];
            uint32_t S0 = ror(a,2)^ror(a,13)^ror(a,22), mj = (a&b)^(a&c)^(b&c), t2 = S0+mj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=hh;
    }
    void update(const uint8_t *p, size_t n) {
        len += n;
        if (bl) { size_t t = std::min(n, 64 - bl); memcpy(buf + bl, p, t); bl += t; p += t; n -= t; if (bl == 64) { blocks(buf, 1); bl = 0; } }
        if (n >= 64) { size_t nb = n / 64; blocks(p, nb); p += nb * 64; n -= nb * 64; }
        if (n) { memcpy(buf, p, n); bl = n; }
    }
    string hex() {
        uint64_t bits = len * 8; uint8_t pad[72] = {0x80}; size_t pl = (bl < 56) ? 56 - bl : 120 - bl;
        uint8_t lenb[8]; for (int i = 0; i < 8; i++) lenb[i] = (uint8_t)(bits >> (56 - 8 * i));
        update(pad, pl); update(lenb, 8);
        char o[65]; for (int i = 0; i < 8; i++) snprintf(o + 8 * i, 9, "%08x", h[i]);
        return string(o);
    }
};

static inline uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline int64_t ri64(const uint8_t *p) { int64_t v; memcpy(&v, p, 8); return v; }
static inline uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

static string i128s(i128 v) {
    if (v == 0) return "0";
    bool neg = v < 0; unsigned __int128 u = neg ? -(unsigned __int128)v : (unsigned __int128)v;
    string s; while (u) { s.push_back('0' + (int)(u % 10)); u /= 10; }
    if (neg) s.push_back('-');
    std::reverse(s.begin(), s.end()); return s;
}

struct Cert {
    const uint8_t *base = nullptr; size_t fsize = 0;
    uint32_t k, w, vbits, m_arms; uint64_t n; int64_t S, R, K, pot_m;
    vector<int64_t> pot_off; vector<uint64_t> boff;
    bool wide = false; const uint8_t *sr_bytes, *val_bytes; size_t val_nbytes; uint64_t vmask;
    inline uint64_t sr_at(uint64_t i) const { return wide ? rd64(sr_bytes + i * 8) : (uint64_t)rd32(sr_bytes + i * 4); }
    inline uint64_t raw_at(uint64_t i) const {
        uint64_t bit = i * vbits; size_t bo = (size_t)(bit >> 3); uint64_t word = 0;
        size_t avail = val_nbytes - bo; memcpy(&word, val_bytes + bo, avail >= 8 ? 8 : avail);
        return (word >> (bit & 7)) & vmask;
    }
    // interpolation search inside bucket [lo,hi) for exact value sr; -1 if absent
    inline int64_t find(uint32_t arm, uint64_t sr) const {
        if (arm >= m_arms) return -1;
        uint64_t lo = boff[arm], hi = boff[arm + 1];     // search window [lo, hi)
        int iters = 0;
        while (lo < hi) {
            uint64_t mid;
            if (hi - lo > 8 && iters < 6) {
                uint64_t a = sr_at(lo), b = sr_at(hi - 1);
                if (sr < a || sr > b) return -1;
                if (b == a) mid = lo;
                else mid = lo + (uint64_t)(((unsigned __int128)(sr - a) * (hi - 1 - lo)) / (b - a));
                iters++;
            } else mid = lo + ((hi - lo) >> 1);
            uint64_t v = sr_at(mid);
            if (v == sr) return (int64_t)mid;
            if (v < sr) lo = mid + 1; else hi = mid;
        }
        return -1;
    }
    inline i128 pot(const Geo &g, uint32_t arm, uint64_t slot) const {
        return (i128)pot_off[g.arms[arm].off_idx] + (i128)pot_m * (i128)raw_at(slot);
    }
};

struct MoveEval { bool ok; i128 slack; int64_t succ[MAXK]; };

// evaluate one move from stored state (cfg, U); ok = all k successors exist
static inline MoveEval eval_move(const Geo &g, const Cert &c, const Cfg &s, i128 U, int mv) {
    MoveEval r; r.ok = true;
    i128 rhs = (i128)c.k * (i128)c.S * (i128)(mv == RIGHT ? (s.dh & 1) : (s.dv & 1));
    Cfg t;
    for (uint32_t b = 0; b < c.k; b++) {
        apply_move(g, s, mv, (uint8_t)b, t);
        Key kk = canon(g, t);
        int64_t slot = c.find(kk.arm, kk.sr);
        r.succ[b] = slot;
        if (slot < 0) { r.ok = false; return r; }
        rhs += c.pot(g, kk.arm, (uint64_t)slot);
    }
    r.slack = rhs - (i128)c.k * (U + (i128)c.R);
    return r;
}

static void usage() { fprintf(stderr, "Usage: verify_corner_independent CERT [--threads N] [--no-sha] [--full-slack] [--brute N] [--list-tight N [--slack-le X]] [--quiet]\n"); }

int main(int argc, char **argv) {
    if (argc < 2) { usage(); return 2; }
    string path = argv[1];
    int threads = 16; bool do_sha = true, full_slack = false, quiet = false; long brute_n = 0, list_tight = 0; long long slack_le = 0;
    if (const char *e = getenv("OMP_NUM_THREADS")) { int t = atoi(e); if (t > 0) threads = t; }
    for (int i = 2; i < argc; i++) {
        string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
        else if (a == "--no-sha") do_sha = false;
        else if (a == "--full-slack") full_slack = true;
        else if (a == "--brute" && i + 1 < argc) brute_n = atol(argv[++i]);
        else if (a == "--list-tight" && i + 1 < argc) list_tight = atol(argv[++i]);
        else if (a == "--slack-le" && i + 1 < argc) slack_le = atoll(argv[++i]);
        else if (a == "--quiet") quiet = true;
        else { usage(); return 2; }
    }
    if (threads < 1) threads = 1;
    auto T0 = std::chrono::steady_clock::now();
    auto wall = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count(); };
    auto FAIL = [&](const string &m) { printf("FAIL: %s\n", m.c_str()); fflush(stdout); exit(1); };

    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { perror("open"); return 2; }
    struct stat st; fstat(fd, &st);
    Cert C; C.fsize = (size_t)st.st_size;
    if (!S_ISREG(st.st_mode) || C.fsize < 64) FAIL("file too small / not regular");
    C.base = (const uint8_t *)mmap(nullptr, C.fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (C.base == MAP_FAILED) { perror("mmap"); return 2; }
    madvise((void *)C.base, C.fsize, MADV_RANDOM);

    // ---- header
    const uint8_t *p = C.base; size_t pos = 0;
    uint64_t magic = rd64(p);
    if (magic != 0x4b43524e43525431ULL && magic != 0x4b43524e43525432ULL) FAIL("bad magic");
    C.wide = (magic == 0x4b43524e43525432ULL);
    C.k = rd32(p + 8); C.w = rd32(p + 12); C.vbits = rd32(p + 16); C.m_arms = rd32(p + 20);
    C.n = rd64(p + 24); C.S = ri64(p + 32); C.R = ri64(p + 40); C.K = ri64(p + 48); C.pot_m = ri64(p + 56);
    pos = 64;
    Geo g; string err;
    if (C.k < 2 || C.k > 16 || C.w < 1) FAIL("bad k/w in header");
    {   // CRT1: str_rank is u32, needs k^(2w-1) <= 2^32;  CRT2: u64 entries, we require k^(2w-1) <= 2^62
        unsigned __int128 lim = 1; for (uint32_t i = 0; i < 2 * C.w - 1; i++) lim *= C.k;
        if (!C.wide && lim > ((unsigned __int128)1 << 32)) FAIL("CRT1 file but k^(2w-1) exceeds u32 str_rank range");
        if (C.wide && lim > ((unsigned __int128)1 << 62)) FAIL("k^(2w-1) too large");
    }
    if (C.w > MAXW || !g.init(C.k, C.w, &err)) FAIL("geometry init: " + err);
    if (!g.selftest_ranks()) FAIL("internal arm-rank self test failed");
    if (C.m_arms != g.m_arms) FAIL("m_arms mismatch: file " + std::to_string(C.m_arms) + " vs mine " + std::to_string(g.m_arms));
    if (C.vbits < 1 || C.vbits > 32 || C.n == 0 || C.S <= 0 || C.R < 0 || C.K < 0) FAIL("invalid header parameters");
    uint32_t noff = 2 * C.w + 1;
    if (C.fsize < pos + (size_t)noff * 8 + ((size_t)C.m_arms + 1) * 8) FAIL("truncated header tables");
    C.pot_off.resize(noff);
    for (uint32_t i = 0; i < noff; i++) C.pot_off[i] = ri64(p + pos + 8 * i);
    pos += (size_t)noff * 8;
    C.boff.resize(C.m_arms + 1);
    for (uint32_t i = 0; i <= C.m_arms; i++) C.boff[i] = rd64(p + pos + 8 * i);
    pos += ((size_t)C.m_arms + 1) * 8;
    if (C.boff[0] != 0 || C.boff[C.m_arms] != C.n) FAIL("bucket_off endpoints wrong");
    for (uint32_t i = 0; i < C.m_arms; i++) if (C.boff[i] > C.boff[i + 1]) FAIL("bucket_off not monotone");
    size_t srw = C.wide ? 8 : 4;
    if (C.n > (C.fsize - pos) / srw) FAIL("n_states overflows file");
    C.sr_bytes = p + pos; pos += (size_t)C.n * srw;
    C.val_nbytes = (size_t)(((unsigned __int128)C.n * C.vbits + 7) / 8);
    if (C.fsize - pos != C.val_nbytes) FAIL("file size != header-implied size (trailing/missing bytes)");
    C.val_bytes = p + pos;
    C.vmask = (C.vbits == 32) ? 0xFFFFFFFFull : ((1ull << C.vbits) - 1);

    // ---- SHA-256 of whole file in a side thread
    string sha_hex = "(skipped)"; double sha_secs = 0;
    std::thread sha_thr;
    if (do_sha) sha_thr = std::thread([&]() {
        Sha256 s; const size_t CH = 1 << 24;
        for (size_t o = 0; o < C.fsize; o += CH) s.update(C.base + o, std::min(CH, C.fsize - o));
        sha_hex = s.hex(); sha_secs = wall();
    });
    int nth = (do_sha && threads > 1) ? threads - 1 : threads;
    omp_set_num_threads(nth);

    // ---- (1) strict ordering of str_ranks inside every bucket, and range of each str_rank
    std::atomic<uint64_t> bad_order{0}, bad_range{0};
    #pragma omp parallel for schedule(dynamic, 16)
    for (uint32_t ar = 0; ar < C.m_arms; ar++) {
        uint64_t a = C.boff[ar], b = C.boff[ar + 1];
        for (uint64_t i = a + 1; i < b; i++) if (C.sr_at(i - 1) >= C.sr_at(i)) { bad_order++; break; }
        if (b > a) {
            const ArmInfo &A = g.arms[ar]; int m = (C.w - A.lx) + (C.w - A.ly);
            uint64_t lim = 1; for (int i = 0; i < m - 1; i++) lim *= C.k;
            if (m == 0) lim = 1;
            if ((uint64_t)C.sr_at(b - 1) >= lim) bad_range++;
        }
    }
    if (bad_order) FAIL("str_ranks not strictly increasing in " + std::to_string(bad_order.load()) + " buckets");
    if (bad_range) FAIL("str_rank out of range for arm in " + std::to_string(bad_range.load()) + " buckets");

    // ---- (2) every canonical start state (x,y,0,0): enumerate all first-appearance sequences z of length 2w
    std::atomic<uint64_t> missing_starts{0}, n_starts{0};
    {
        int L = 2 * C.w, PD = std::min(L, 7);
        vector<std::pair<vector<uint8_t>, int>> prefixes;     // (prefix, letters used)
        {
            vector<uint8_t> cur;
            std::function<void(int, int)> rec = [&](int idx, int used) {
                if (idx == PD) { prefixes.push_back({cur, used}); return; }
                for (int c = 0; c < std::min(used + 1, (int)C.k); c++) { cur.push_back((uint8_t)c); rec(idx + 1, std::max(used, c + 1)); cur.pop_back(); }
            };
            rec(0, 0);
        }
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t pi = 0; pi < prefixes.size(); pi++) {
            uint8_t z[2 * MAXW]; int n0 = PD;
            for (int i = 0; i < PD; i++) z[i] = prefixes[pi].first[i];
            uint64_t miss = 0, cnt = 0;
            std::function<void(int, int)> rec = [&](int idx, int used) {
                if (idx == L) {
                    cnt++;
                    Key kk = canon(g, z, z + C.w, 0, 0);
                    if (C.find(kk.arm, kk.sr) < 0) miss++;
                    return;
                }
                for (int c = 0; c < std::min(used + 1, (int)C.k); c++) { z[idx] = (uint8_t)c; rec(idx + 1, std::max(used, c + 1)); }
            };
            rec(n0, prefixes[pi].second);
            missing_starts += miss; n_starts += cnt;
        }
    }
    if (missing_starts) FAIL(std::to_string(missing_starts.load()) + " of " + std::to_string(n_starts.load()) + " start-state classes missing");

    // ---- (3)+(4) per-state checks
    struct Task { uint32_t arm; uint64_t a, b; };
    vector<Task> tasks;
    for (uint32_t ar = 0; ar < C.m_arms; ar++) for (uint64_t a = C.boff[ar]; a < C.boff[ar + 1]; a += (1u << 20)) tasks.push_back({ar, a, std::min<uint64_t>(C.boff[ar + 1], a + (1u << 20))});
    std::atomic<uint64_t> bad_bound{0}, bad_canon{0}, bad_step{0}, tight{0}, done{0};
    std::atomic<int> sample_prints{0};
    i128 min_slack = -1; bool have_min = false;       // over states with a feasible move
    i128 maxU = 0, minU = 0; bool have_u = false;
    uint64_t right_used = 0, down_used = 0;
    std::atomic<long> tight_listed{0};
    vector<string> tight_lines;
    #pragma omp parallel
    {
        i128 lmin = 0, lmaxU = 0, lminU = 0; bool lhave = false, lhu = false; uint64_t lr = 0, ld = 0;
        vector<string> ltl;
        #pragma omp for schedule(dynamic, 1)
        for (size_t ti = 0; ti < tasks.size(); ti++) {
            const Task &T = tasks[ti]; Cfg s;
            for (uint64_t slot = T.a; slot < T.b; slot++) {
                uint64_t sr = C.sr_at(slot);
                if (!unpack(g, T.arm, sr, s)) { bad_canon++; continue; }
                Key kk = canon(g, s);
                if (kk.arm != T.arm || kk.sr != sr) { bad_canon++; continue; }
                i128 U = C.pot(g, T.arm, slot);
                if (U < 0 || U > (i128)C.K) { bad_bound++; continue; }
                if (!lhu) { lhu = true; lmaxU = lminU = U; } else { if (U > lmaxU) lmaxU = U; if (U < lminU) lminU = U; }
                bool feas = false; i128 best = 0; int bestmv = -1; MoveEval bestE{};
                MoveEval er = eval_move(g, C, s, U, RIGHT);
                if (er.ok) { feas = true; best = er.slack; bestmv = RIGHT; bestE = er; }
                if (g.arms[T.arm].diff == 0 && (full_slack || list_tight || !er.ok || er.slack <= 0)) {
                    MoveEval ed = eval_move(g, C, s, U, DOWN);
                    if (ed.ok && (!feas || ed.slack > best)) { feas = true; best = ed.slack; bestmv = DOWN; bestE = ed; }
                }
                if (!feas || best < 0) { bad_step++;
                    if (sample_prints.fetch_add(1) < 5) { fprintf(stderr, "  step violation: arm=%u slot=%llu sr=%llu feasible=%d slack=%s\n", T.arm, (unsigned long long)slot, (unsigned long long)sr, (int)feas, feas ? i128s(best).c_str() : "n/a"); }
                    continue; }
                if (bestmv == RIGHT) lr++; else ld++;
                if (!lhave || best < lmin) { lmin = best; lhave = true; }
                if (best == 0) tight++;
                if (best <= (i128)slack_le) {
                    if (list_tight && tight_listed.fetch_add(1) < list_tight) {
                        char bufl[256]; int off = snprintf(bufl, sizeof bufl, "TIGHT slot=%llu slack=%lld move=%c succ=", (unsigned long long)slot, (long long)best, bestmv == RIGHT ? 'R' : 'D');
                        for (uint32_t b = 0; b < C.k; b++) off += snprintf(bufl + off, sizeof bufl - off, "%s%lld", b ? "," : "", (long long)bestE.succ[b]);
                        ltl.push_back(bufl);
                    }
                }
                if ((slot & 0xFFFF) == 0 && omp_get_thread_num() == 0 && !quiet) {
                    static thread_local double last = 0; double now = wall();
                    if (now - last > 60) { last = now; fprintf(stderr, "  [%.0fs] progress: task %zu/%zu\n", now, ti, tasks.size()); }
                }
            }
            done += T.b - T.a;
        }
        #pragma omp critical
        {
            if (lhave && (!have_min || lmin < min_slack)) { min_slack = lmin; have_min = true; }
            if (lhu) { if (!have_u) { maxU = lmaxU; minU = lminU; have_u = true; } else { if (lmaxU > maxU) maxU = lmaxU; if (lminU < minU) minU = lminU; } }
            right_used += lr; down_used += ld;
            for (auto &l : ltl) tight_lines.push_back(l);
        }
    }

    // ---- optional sampled brute-force cross-check
    uint64_t brute_bad = 0, brute_done = 0;
    if (brute_n > 0) {
        std::mt19937_64 rng(12345);
        for (long i = 0; i < brute_n; i++) {
            uint64_t slot = rng() % C.n;
            uint32_t arm = (uint32_t)(std::upper_bound(C.boff.begin(), C.boff.end(), slot) - C.boff.begin() - 1);
            Cfg s; if (!unpack(g, arm, C.sr_at(slot), s)) { brute_bad++; continue; }
            if (!brute_feasible(g, s)) continue;
            Key kb = canon_brute(g, s);
            if (kb.arm != arm || kb.sr != C.sr_at(slot)) brute_bad++;
            // symmetric images must give the same stored key; successor keys: fast vs brute
            for (int mv = 0; mv < 2; mv++) for (uint32_t b = 0; b < C.k; b++) {
                Cfg t, t2; uint32_t r1 = apply_move(g, s, mv, (uint8_t)b, t), r2 = apply_move(g, s, mv, (uint8_t)b, t2, true);
                if (r1 != r2 || t.dv != t2.dv || t.dh != t2.dh || memcmp(t.x, t2.x, C.w) || memcmp(t.y, t2.y, C.w)) brute_bad++;
                if (g.pc[s.dh] - g.pc[s.dv] == 0 || mv == RIGHT) {
                    if (!brute_feasible(g, t)) continue;
                    Key a1 = canon(g, t), a2 = canon_brute(g, t);
                    if (a1 != a2) brute_bad++;
                }
            }
            brute_done++;
        }
    }

    if (sha_thr.joinable()) sha_thr.join();
    double dt = wall();
    uint64_t bb = bad_bound, bc = bad_canon, bs = bad_step;
    for (auto &l : tight_lines) printf("%s\n", l.c_str());
    // rational + truncated decimal (integer arithmetic only)
    auto gcd128 = [](unsigned __int128 a, unsigned __int128 b) { while (b) { unsigned __int128 t = a % b; a = b; b = t; } return a; };
    unsigned __int128 gg = gcd128((unsigned __int128)C.R, (unsigned __int128)C.S); if (gg == 0) gg = 1;
    i128 q = ((i128)C.R * 1000000000LL) / (i128)C.S;
    char dec[64]; snprintf(dec, sizeof dec, "%llu.%09llu", (unsigned long long)(q / 1000000000LL), (unsigned long long)(q % 1000000000LL));
    bool pass = !bb && !bc && !bs && !brute_bad;
    printf("%s %s k=%u w=%u (W=%u) n_states=%llu S=%lld R=%lld K=%lld pot_m=%lld\n", pass ? "PASS" : "FAIL", C.wide ? "[KCRNCRT2]" : "[KCRNCRT1]", C.k, C.w, 2 * C.w,
           (unsigned long long)C.n, (long long)C.S, (long long)C.R, (long long)C.K, (long long)C.pot_m);
    printf("  gamma_%u >= R/S = %lld/%lld = %s/%s  (truncated to 9 decimals: %s)\n", C.k, (long long)C.R, (long long)C.S,
           i128s((i128)((unsigned __int128)C.R / gg)).c_str(), i128s((i128)((unsigned __int128)C.S / gg)).c_str(), dec);
    printf("  start-state classes checked: %llu (all present: %s)\n", (unsigned long long)n_starts.load(), missing_starts ? "NO" : "yes");
    printf("  violations: bound=%llu canon=%llu step=%llu%s\n", (unsigned long long)bb, (unsigned long long)bc, (unsigned long long)bs,
           brute_n ? (string(" brute=") + std::to_string(brute_bad)).c_str() : "");
    if (brute_n) printf("  brute-force canonicalisation cross-check: %llu sampled states, %llu discrepancies\n", (unsigned long long)brute_done, (unsigned long long)brute_bad);
    printf("  tight states (best slack 0): %llu%s\n", (unsigned long long)tight.load(), full_slack ? "" : "  [exact]");
    if (have_min) printf("  minimum slack (best move per state, exact integer): %s%s\n", i128s(min_slack).c_str(), full_slack ? "" : (min_slack == 0 ? "" : "  [lower bound: DOWN skipped when RIGHT slack>0; use --full-slack]"));
    if (have_u) printf("  potential range seen: [%s, %s] (K=%lld); best move RIGHT=%llu DOWN=%llu\n", i128s(minU).c_str(), i128s(maxU).c_str(), (long long)C.K, (unsigned long long)right_used, (unsigned long long)down_used);
    printf("  sha256 (own implementation, whole file) = %s  [done at %.1fs]\n", sha_hex.c_str(), sha_secs);
    printf("  threads=%d (verification %d%s) wall=%.2fs\n", threads, nth, do_sha ? " + 1 sha thread" : "", dt);
    return pass ? 0 : 1;
}
