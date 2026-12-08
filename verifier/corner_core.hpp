// corner_core.hpp -- independent re-implementation of the balanced k-ary corner automaton
// semantics (geometry, row step, canonical keys).  Shares NO code with Frazier's solver/checker.
//
//  * arms are ranked with a combinatorial (colex) ranking, not by enumeration
//  * the row step is the textbook LCS recurrence on an explicit 2-row absolute table
//    (the paper's max-of-three form is provided only as a cross-check)
//  * canonicalisation = first-appearance relabelling of live letters; a slow brute-force
//    canonicaliser (min over all k! permutations x 2 arm swaps) is provided as a cross-check
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>

namespace cc {

constexpr int MAXK = 16;
constexpr int MAXW = 16;

struct Key {
    uint32_t arm; uint64_t sr;
    bool operator==(const Key &o) const { return arm == o.arm && sr == o.sr; }
    bool operator!=(const Key &o) const { return !(*this == o); }
    bool operator<(const Key &o) const { return arm != o.arm ? arm < o.arm : sr < o.sr; }
};

struct ArmInfo {
    uint32_t dv, dh;
    uint8_t sv, diff, lx, ly, off_idx;
};

// A raw (un-quotiented) configuration: explicit windows + the two difference strips.
struct Cfg {
    uint8_t x[MAXW], y[MAXW];
    uint32_t dv, dh;
};

struct Geo {
    int k = 0, w = 0;
    uint64_t C[40][40];
    std::vector<uint8_t> pc, lead;
    std::vector<uint32_t> rk;                     // colex rank of d among masks of equal popcount
    std::vector<std::vector<uint32_t>> unr;       // unr[p][r] -> mask (combinatorial unranking)
    std::vector<uint64_t> base;                   // base[2*sv+diff] = first arm index of the block
    std::vector<ArmInfo> arms;
    uint32_t m_arms = 0;

    bool init(int k_, int w_, std::string *err = nullptr) {
        k = k_; w = w_;
        if (k < 2 || k > MAXK || w < 1 || w > MAXW) { if (err) *err = "k/w out of range"; return false; }
        memset(C, 0, sizeof C);
        for (int n = 0; n < 40; n++) { C[n][0] = 1; for (int r = 1; r <= n; r++) C[n][r] = C[n - 1][r - 1] + (r <= n - 1 ? C[n - 1][r] : 0); }
        uint32_t n = 1u << w;
        pc.resize(n); lead.resize(n); rk.resize(n);
        for (uint32_t d = 0; d < n; d++) {
            pc[d] = (uint8_t)__builtin_popcount(d);
            int l = 0; while (l < w && ((d >> l) & 1)) l++;
            lead[d] = (uint8_t)l;
            // colex rank: sum over set bits (i-th smallest, 1-based) of C(pos, i)
            uint64_t r = 0; int i = 0;
            for (int p = 0; p < w; p++) if ((d >> p) & 1) { i++; r += C[p][i]; }
            rk[d] = (uint32_t)r;
        }
        unr.assign(w + 1, {});
        for (int p = 0; p <= w; p++) {
            uint64_t cnt = C[w][p];
            unr[p].resize(cnt);
            for (uint64_t r = 0; r < cnt; r++) {
                uint64_t rem = r; uint32_t d = 0;
                for (int i = p; i >= 1; i--) {
                    int c = i - 1;                 // largest c with C(c,i) <= rem
                    while (c + 1 < w && C[c + 1][i] <= rem) c++;
                    d |= 1u << c; rem -= C[c][i];
                }
                unr[p][r] = d;
            }
        }
        base.assign(2 * w + 2, 0);
        uint64_t acc = 0;
        for (int sv = 0; sv <= w; sv++) {
            base[2 * sv] = acc; acc += C[w][sv] * C[w][sv];
            base[2 * sv + 1] = acc; if (sv < w) acc += C[w][sv] * C[w][sv + 1];
        }
        base[2 * w + 1] = acc;
        if (acc > (1u << 27)) { if (err) *err = "too many arms"; return false; }
        m_arms = (uint32_t)acc;
        arms.resize(m_arms);
        for (int off = 0; off <= 2 * w; off++) {
            int sv = off / 2, diff = off & 1;
            if (diff && sv == w) continue;
            uint64_t a = base[off], b = (off + 1 <= 2 * w + 1) ? base[off + 1] : acc;
            int sh = sv + diff;
            uint64_t ch = C[w][sh];
            for (uint64_t i = a; i < b; i++) {
                uint64_t q = i - a;
                uint32_t dv = unr[sv][q / ch], dh = unr[sh][q % ch];
                arms[i] = {dv, dh, (uint8_t)sv, (uint8_t)diff, lead[dv], lead[dh], (uint8_t)off};
            }
        }
        return true;
    }

    // arm index of an ordered pair of strips (-1 if not in the band sh-sv in {0,1})
    inline int64_t arm_index(uint32_t dv, uint32_t dh) const {
        int sv = pc[dv], sh = pc[dh], diff = sh - sv;
        if (diff != 0 && diff != 1) return -1;
        return (int64_t)(base[2 * sv + diff] + (uint64_t)rk[dv] * C[w][sh] + rk[dh]);
    }

    // self test: ranking/unranking round trip, equals enumeration order of numeric masks per popcount
    bool selftest_ranks() const {
        std::vector<uint32_t> cnt(w + 1, 0);
        for (uint32_t d = 0; d < (1u << w); d++) {
            int p = pc[d];
            if (rk[d] != cnt[p]++) return false;       // numeric order within popcount class == colex rank
            if (unr[p][rk[d]] != d) return false;
        }
        for (uint32_t a = 0; a < m_arms; a++) {
            const ArmInfo &A = arms[a];
            if (arm_index(A.dv, A.dh) != (int64_t)a) return false;
            if (pc[A.dh] - pc[A.dv] != A.diff) return false;
        }
        return true;
    }
};

// ---------------------------------------------------------------- row step
// Textbook LCS recurrence on explicit absolute rows.  T = old row (from strip d), N = new row.
// N_j = T_{j-1}+1 if letters match, else max(T_j, N_{j-1}).  Strip bits = increments of N; carry = N_w - T_w.
inline void step_textbook(int w, const uint8_t *t, uint32_t d, uint8_t b, uint32_t &nd, uint32_t &carry) {
    int T[MAXW + 1], N[MAXW + 1];
    T[0] = 0; N[0] = 0;
    for (int j = 1; j <= w; j++) T[j] = T[j - 1] + (int)((d >> (j - 1)) & 1);
    nd = 0;
    for (int j = 1; j <= w; j++) {
        N[j] = (t[j - 1] == b) ? T[j - 1] + 1 : std::max(T[j], N[j - 1]);
        nd |= (uint32_t)(N[j] - N[j - 1]) << (j - 1);
    }
    nd &= (1u << w) - 1; carry = (uint32_t)(N[w] - T[w]) & 1u;   // masks only matter if the step were buggy
}
// Paper's Definition (max of three), cross-check only.
inline void step_paper(int w, const uint8_t *t, uint32_t d, uint8_t b, uint32_t &nd, uint32_t &carry) {
    int Tp = 0, Np = 0; nd = 0;
    for (int j = 1; j <= w; j++) {
        int Tj = Tp + (int)((d >> (j - 1)) & 1);
        int Nj = std::max(std::max(Np, Tj), Tp + (t[j - 1] == b ? 1 : 0));
        nd |= (uint32_t)(Nj - Np) << (j - 1);
        Tp = Tj; Np = Nj;
    }
    carry = (uint32_t)(Np - Tp);
}

// ---------------------------------------------------------------- canonical key
// digits: live letters of x (from lx) then of y (from ly), relabelled by first appearance;
// the (always 0) first digit is dropped, the rest is a big-endian base-k number.
inline uint64_t str_rank(int k, int w, const uint8_t *a, int la, const uint8_t *b, int lb) {
    uint8_t lab[MAXK]; for (int i = 0; i < k; i++) lab[i] = 0xFF;
    int nx = 0; uint64_t v = 0; bool first = true;
    for (int i = la; i < w; i++) {
        uint8_t &L = lab[a[i]]; if (L == 0xFF) L = (uint8_t)nx++;
        if (first) first = false; else v = v * k + L;
    }
    for (int i = lb; i < w; i++) {
        uint8_t &L = lab[b[i]]; if (L == 0xFF) L = (uint8_t)nx++;
        if (first) first = false; else v = v * k + L;
    }
    return v;
}

inline Key canon(const Geo &g, const uint8_t *x, const uint8_t *y, uint32_t dv, uint32_t dh) {
    int sv = g.pc[dv], sh = g.pc[dh];
    if (sv < sh) return {(uint32_t)g.arm_index(dv, dh), str_rank(g.k, g.w, x, g.lead[dv], y, g.lead[dh])};
    if (sv > sh) return {(uint32_t)g.arm_index(dh, dv), str_rank(g.k, g.w, y, g.lead[dh], x, g.lead[dv])};
    Key A{(uint32_t)g.arm_index(dv, dh), str_rank(g.k, g.w, x, g.lead[dv], y, g.lead[dh])};
    Key B{(uint32_t)g.arm_index(dh, dv), str_rank(g.k, g.w, y, g.lead[dh], x, g.lead[dv])};
    return (B < A) ? B : A;
}
inline Key canon(const Geo &g, const Cfg &c) { return canon(g, c.x, c.y, c.dv, c.dh); }

// inverse of str_rank for a given arm: x,y filled with the labelled letters, dead letters = 0.
// returns false if sr is out of range for the arm.
inline bool unpack(const Geo &g, uint32_t arm, uint64_t sr, Cfg &c) {
    const ArmInfo &A = g.arms[arm];
    int w = g.w, k = g.k;
    memset(c.x, 0, sizeof c.x); memset(c.y, 0, sizeof c.y);
    c.dv = A.dv; c.dh = A.dh;
    int m = (w - A.lx) + (w - A.ly);
    uint8_t dig[2 * MAXW + 2];
    if (m > 0) dig[0] = 0;
    uint64_t rem = sr;
    for (int i = m - 1; i >= 1; i--) { dig[i] = (uint8_t)(rem % k); rem /= k; }
    if (rem != 0) return false;
    int q = 0;
    for (int i = A.lx; i < w; i++) c.x[i] = dig[q++];
    for (int j = A.ly; j < w; j++) c.y[j] = dig[q++];
    return true;
}

// ---------------------------------------------------------------- moves on raw configurations
enum { DOWN = 0, RIGHT = 1 };
// returns reward; out = successor raw configuration for fresh letter b
inline uint32_t apply_move(const Geo &g, const Cfg &s, int mv, uint8_t b, Cfg &out, bool paper = false) {
    int w = g.w; uint32_t nd, cy;
    if (mv == DOWN) {
        if (paper) step_paper(w, s.y, s.dh, b, nd, cy); else step_textbook(w, s.y, s.dh, b, nd, cy);
        for (int i = 0; i + 1 < w; i++) out.x[i] = s.x[i + 1];
        out.x[w - 1] = b;
        memcpy(out.y, s.y, sizeof out.y);
        out.dv = (s.dv >> 1) | (cy << (w - 1)); out.dh = nd;
        return s.dv & 1;
    } else {
        if (paper) step_paper(w, s.x, s.dv, b, nd, cy); else step_textbook(w, s.x, s.dv, b, nd, cy);
        for (int j = 0; j + 1 < w; j++) out.y[j] = s.y[j + 1];
        out.y[w - 1] = b;
        memcpy(out.x, s.x, sizeof out.x);
        out.dh = (s.dh >> 1) | (cy << (w - 1)); out.dv = nd;
        return s.dh & 1;
    }
}

// ---------------------------------------------------------------- brute force canonicaliser
// min over all k! letter permutations x {identity, arm swap} of the key (arm, full digit sequence),
// restricted to orientations whose arms lie in the band.  Dead letters are erased AFTER the
// symmetry image is formed (they do not enter the key at all).
// feasible when the number of distinct letters present is <= 8 (we enumerate all bijections onto 0..m-1,
// which is equivalent to min over all k! permutations because the minimum uses the smallest labels).
inline bool brute_feasible(const Geo &g, const Cfg &c) {
    bool seen[MAXK] = {false}; int m = 0;
    for (int i = 0; i < g.w; i++) { if (!seen[c.x[i]]) { seen[c.x[i]] = true; m++; } if (!seen[c.y[i]]) { seen[c.y[i]] = true; m++; } }
    return m <= 8;
}
inline Key canon_brute(const Geo &g, const Cfg &c) {
    int k = g.k, w = g.w;
    int letters[MAXK], m = 0; bool seen[MAXK] = {false};
    for (int i = 0; i < w; i++) { if (!seen[c.x[i]]) { seen[c.x[i]] = true; letters[m++] = c.x[i]; } if (!seen[c.y[i]]) { seen[c.y[i]] = true; letters[m++] = c.y[i]; } }
    (void)k;
    std::vector<int> perm(m); std::iota(perm.begin(), perm.end(), 0);   // perm[i] = new label of letters[i]
    int lab[MAXK];
    bool have = false; uint32_t bestArm = 0; std::vector<uint8_t> bestSeq;
    do {
        for (int i = 0; i < m; i++) lab[letters[i]] = perm[i];
        for (int sw = 0; sw < 2; sw++) {
            const uint8_t *a = sw ? c.y : c.x; const uint8_t *b = sw ? c.x : c.y;
            uint32_t da = sw ? c.dh : c.dv, db = sw ? c.dv : c.dh;
            int64_t ar = g.arm_index(da, db);
            if (ar < 0) continue;
            std::vector<uint8_t> seq;
            for (int i = g.lead[da]; i < w; i++) seq.push_back((uint8_t)lab[a[i]]);
            for (int j = g.lead[db]; j < w; j++) seq.push_back((uint8_t)lab[b[j]]);
            if (!have || (uint32_t)ar < bestArm || ((uint32_t)ar == bestArm && seq < bestSeq)) {
                have = true; bestArm = (uint32_t)ar; bestSeq = seq;
            }
        }
    } while (std::next_permutation(perm.begin(), perm.end()));
    if (!have) return {0xFFFFFFFFu, 0};
    uint64_t v = 0;
    for (size_t i = 1; i < bestSeq.size(); i++) v = v * g.k + bestSeq[i];
    return {bestArm, v};
}

} // namespace cc
