// raw_transition_audit.cpp -- audit of the corner-automaton semantics on RAW (un-quotiented) configurations,
// against a full explicit LCS dynamic programme on explicit strings.  Independent of Frazier's code.
//
// Build: g++ -O3 -march=native -fopenmp -std=c++17 -o raw_transition_audit raw_transition_audit.cpp
// Usage: raw_transition_audit [--samples N=1000000] [--walk-steps M=300000] [--seed S] [--threads T=8]
//
// Mode T (true configurations): random strings A,B (random sub-alphabets, repeats) and random windows x,y;
//   the strips dv,dh are READ OFF the explicit LCS table of (A x, B y).  Only band configurations
//   (|s_h - s_v| <= 1, the ones the certificate can contain up to swap) are kept.  For every legal move
//   (gap 0: DOWN,RIGHT; gap +1: RIGHT; gap -1: DOWN -- the mirror image of RIGHT) and every fresh letter:
//     (i)   reward == true banked increment;  successor strips == strips of the true table when the table's
//           boundary increment is 0 (the step is exact then), otherwise the successor staircase is a valid
//           lower bound (c + V_i <= L, c + H_j <= L, corners compatible), as in the paper's soundness theorem;
//           the textbook-table step also equals the paper's max-of-three step.
//     (ii)  randomising dead letters (x_i, i<lead1(dv); y_j, j<lead1(dh)) never changes the canonical key of the
//           state, the reward, nor the canonical key of any successor; the same holds along a random path.
//     (iii) every permutation of the alphabet (all k! if k<=4, else a random sample) and the arm swap
//           (DOWN<->RIGHT) maps to the same canonical key, the same reward and the same successor keys.
//     (iv)  fast canonicaliser == brute-force canonicaliser (min over all k! x 2 images), sampled.
// Mode W (walks): random paths of the automaton from a random start state, explicit strings grow, and the
//   automaton state must stay a valid staircase under the true LCS table at every step; dead-letter
//   randomisation and a symmetric image are tracked in parallel and must keep the same canonical key.
#include "corner_core.hpp"
#include <omp.h>
#include <random>
#include <mutex>
#include <chrono>
using namespace cc;
using std::vector;

enum { B_REWARD, B_EXACT, B_VALID, B_TRUE, B_DEAD, B_SYM, B_BRUTE, B_STEP, B_WALK, NBAD };
static const char *bad_name[NBAD] = {"reward", "exact-successor(boundary delta 0)", "staircase-validity", "true-state-equality/compat",
                                    "dead-letter", "S_k x swap symmetry", "brute-force canon", "textbook!=paper step/band", "walk-validity"};

struct Stats {
    uint64_t cfgs = 0, moves = 0, exact_checks = 0, lower_checks = 0, band_rejects = 0, dead_checks = 0, sym_checks = 0, brute_checks = 0, walk_steps = 0, nontrivial_dead = 0;
    uint64_t bad[NBAD] = {0};
    void add(const Stats &o) {
        cfgs += o.cfgs; moves += o.moves; exact_checks += o.exact_checks; lower_checks += o.lower_checks; band_rejects += o.band_rejects;
        dead_checks += o.dead_checks; sym_checks += o.sym_checks; brute_checks += o.brute_checks; walk_steps += o.walk_steps; nontrivial_dead += o.nontrivial_dead;
        for (int i = 0; i < NBAD; i++) bad[i] += o.bad[i];
    }
};
static std::mutex gmu; static std::string first_cex[NBAD];

static std::string cfg_str(const Geo &g, const Cfg &c) {
    std::string s = "x="; for (int i = 0; i < g.w; i++) s += char('0' + c.x[i]);
    s += " y="; for (int i = 0; i < g.w; i++) s += char('0' + c.y[i]);
    s += " dv="; for (int i = 0; i < g.w; i++) s += char('0' + ((c.dv >> i) & 1));
    s += " dh="; for (int i = 0; i < g.w; i++) s += char('0' + ((c.dh >> i) & 1));
    return s;
}
static void report(Stats &st, int cat, const std::string &msg) {
    st.bad[cat]++;
    std::lock_guard<std::mutex> lk(gmu);
    if (first_cex[cat].empty()) first_cex[cat] = msg;
}

// ---- explicit full LCS table
struct Table {
    int n = 0, m = 0; vector<int> L;
    inline int &at(int i, int j) { return L[(size_t)i * (m + 1) + j]; }
    inline int at(int i, int j) const { return L[(size_t)i * (m + 1) + j]; }
    void build(const vector<uint8_t> &P, const vector<uint8_t> &Q) {
        n = (int)P.size(); m = (int)Q.size(); L.assign((size_t)(n + 1) * (m + 1), 0);
        for (int i = 1; i <= n; i++) for (int j = 1; j <= m; j++)
            at(i, j) = (P[i - 1] == Q[j - 1]) ? at(i - 1, j - 1) + 1 : std::max(at(i - 1, j), at(i, j - 1));
    }
};
// strips of the true table for the corner whose x-window starts after row ra and y-window after column cb
static void true_strips(const Table &T, int w, int ra, int cb, uint32_t &dv, uint32_t &dh) {
    dv = dh = 0;
    for (int i = 0; i < w; i++) dv |= (uint32_t)(T.at(ra + i + 1, cb + w) - T.at(ra + i, cb + w)) << i;
    for (int j = 0; j < w; j++) dh |= (uint32_t)(T.at(ra + w, cb + j + 1) - T.at(ra + w, cb + j)) << j;
}
// validity of (dv,dh) with leg bases cv,ch; eq => equality required.   0 ok, 1 vertical leg, 2 horizontal leg, 3 compat
static int check_valid(const Table &T, int w, int ra, int cb, int cv, int ch, uint32_t dv, uint32_t dh, bool eq) {
    int V = 0, H = 0;
    for (int i = 0; i <= w; i++) {
        if (i > 0) V += (dv >> (i - 1)) & 1;
        int t = T.at(ra + i, cb + w);
        if (cv + V > t || (eq && cv + V != t)) return 1;
    }
    for (int j = 0; j <= w; j++) {
        if (j > 0) H += (dh >> (j - 1)) & 1;
        int t = T.at(ra + w, cb + j);
        if (ch + H > t || (eq && ch + H != t)) return 2;
    }
    if (cv + V != ch + H) return 3;
    return 0;
}

static void randomize_dead(const Geo &g, Cfg &c, std::mt19937_64 &rng) {
    for (uint32_t i = 0; i < g.lead[c.dv]; i++) c.x[i] = (uint8_t)(rng() % g.k);
    for (uint32_t j = 0; j < g.lead[c.dh]; j++) c.y[j] = (uint8_t)(rng() % g.k);
}
static Cfg image(const Geo &g, const Cfg &c, const vector<int> &perm, int sw) {
    Cfg r; memset(&r, 0, sizeof r);
    const uint8_t *a = sw ? c.y : c.x, *b = sw ? c.x : c.y;
    for (int i = 0; i < g.w; i++) { r.x[i] = (uint8_t)perm[a[i]]; r.y[i] = (uint8_t)perm[b[i]]; }
    r.dv = sw ? c.dh : c.dv; r.dh = sw ? c.dv : c.dh;
    return r;
}
static int legal_mask(const Geo &g, const Cfg &c) {      // bit0 DOWN, bit1 RIGHT  (cert rule, mirrored for gap -1)
    int gap = (int)g.pc[c.dh] - (int)g.pc[c.dv];
    if (gap == 0) return 3; if (gap == 1) return 2; if (gap == -1) return 1; return 0;
}
static vector<vector<int>> pick_perms(int k, std::mt19937_64 &rng) {
    vector<vector<int>> out; vector<int> p(k); std::iota(p.begin(), p.end(), 0);
    if (k <= 4) { do out.push_back(p); while (std::next_permutation(p.begin(), p.end())); }
    else for (int i = 0; i < 12; i++) { std::shuffle(p.begin(), p.end(), rng); out.push_back(p); }
    return out;
}

// ------------------------------------------------------------------ Mode T
static void run_T_chunk(const Geo &g, uint64_t nsamples, uint64_t seed, Stats &st, int brute_every) {
    std::mt19937_64 rng(seed); int k = g.k, w = g.w;
    vector<uint8_t> P, Q; Table T;
    for (uint64_t smp = 0; smp < nsamples;) {
        // random strings over a random sub-alphabet, sometimes with repeated blocks
        int a = (int)(rng() % 12), b = (int)(rng() % 12);
        auto gen = [&](vector<uint8_t> &S, int len) {
            int r = 1 + (int)(rng() % k); vector<uint8_t> al(k); std::iota(al.begin(), al.end(), 0); std::shuffle(al.begin(), al.end(), rng);
            S.assign(len, 0); for (int i = 0; i < len; i++) S[i] = al[(rng() % 4 == 0 && i) ? 0 : rng() % r];
            if (len > 3 && rng() % 3 == 0) for (int i = len / 2; i < len; i++) S[i] = S[i - len / 2];
        };
        vector<uint8_t> A, B, X, Y; gen(A, a); gen(B, b); gen(X, w); gen(Y, w);
        if (rng() % 3 == 0) { Y = X; if (rng() % 2) std::rotate(Y.begin(), Y.begin() + 1, Y.end()); }
        Cfg s; memset(&s, 0, sizeof s);
        for (int i = 0; i < w; i++) { s.x[i] = X[i]; s.y[i] = Y[i]; }
        int ia = a, jb = b, iP = a + w, jQ = b + w;
        // strips from letter-independent part of the table
        P = A; P.insert(P.end(), X.begin(), X.end()); Q = B; Q.insert(Q.end(), Y.begin(), Y.end());
        T.build(P, Q); true_strips(T, w, ia, jb, s.dv, s.dh);
        int gap = (int)g.pc[s.dh] - (int)g.pc[s.dv];
        if (gap < -1 || gap > 1) { st.band_rejects++; continue; }
        smp++; st.cfgs++;
        int cv = T.at(ia, jQ), ch = T.at(iP, jb);
        {   int vr = check_valid(T, w, ia, jb, cv, ch, s.dv, s.dh, true);
            if (vr) report(st, B_TRUE, "true state not exactly valid code " + std::to_string(vr) + " " + cfg_str(g, s)); }
        Key key0 = canon(g, s);
        int lm = legal_mask(g, s);
        // (iv) brute canon
        if (brute_every && (st.cfgs % brute_every) == 0 && brute_feasible(g, s)) {
            st.brute_checks++; Key kb = canon_brute(g, s);
            if (kb != key0) report(st, B_BRUTE, "canon!=brute " + cfg_str(g, s));
        }
        // dead-letter randomised copy and symmetric images
        Cfg sd = s; randomize_dead(g, sd, rng);
        for (int i = 0; i < w; i++) if (sd.x[i] != s.x[i] || sd.y[i] != s.y[i]) { st.nontrivial_dead++; break; }
        st.dead_checks++;
        if (canon(g, sd) != key0) report(st, B_DEAD, "canon changed by dead randomisation " + cfg_str(g, s) + " -> " + cfg_str(g, sd));
        auto perms = pick_perms(k, rng);
        for (auto &pm : perms) for (int sw = 0; sw < 2; sw++) {
            st.sym_checks++;
            Cfg im = image(g, s, pm, sw);
            if (canon(g, im) != key0) report(st, B_SYM, "canon differs under perm/swap " + cfg_str(g, s) + " -> " + cfg_str(g, im));
        }
        // moves
        for (int t = 0; t < k; t++) {
            P.resize(iP); Q.resize(jQ); P.push_back((uint8_t)t); Q.push_back((uint8_t)t);
            T.build(P, Q);
            for (int mv = 0; mv < 2; mv++) {
                if (!(lm & (1 << mv))) continue;
                st.moves++;
                Cfg nxt, nxp; uint32_t rw = apply_move(g, s, mv, (uint8_t)t, nxt), rwp = apply_move(g, s, mv, (uint8_t)t, nxp, true);
                if (rw != rwp || nxt.dv != nxp.dv || nxt.dh != nxp.dh || memcmp(nxt.x, nxp.x, w) || memcmp(nxt.y, nxp.y, w)) report(st, B_STEP, "textbook!=paper " + cfg_str(g, s));
                int gap2 = (int)g.pc[nxt.dh] - (int)g.pc[nxt.dv];
                if (gap2 < -1 || gap2 > 1) report(st, B_STEP, "successor left the band " + cfg_str(g, s));
                // true expectations
                int ra2, cb2, cv2 = cv, ch2 = ch, delta; uint32_t rew_true;
                if (mv == DOWN) { ra2 = ia + 1; cb2 = jb; rew_true = (uint32_t)(T.at(ia + 1, jQ) - T.at(ia, jQ)); cv2 = cv + (int)rew_true; delta = T.at(iP + 1, jb) - T.at(iP, jb); }
                else { ra2 = ia; cb2 = jb + 1; rew_true = (uint32_t)(T.at(iP, jb + 1) - T.at(iP, jb)); ch2 = ch + (int)rew_true; delta = T.at(ia, jQ + 1) - T.at(ia, jQ); }
                if (rw != rew_true) report(st, B_REWARD, "reward mismatch " + cfg_str(g, s));
                uint32_t tdv, tdh; true_strips(T, w, ra2, cb2, tdv, tdh);
                if (delta == 0) {
                    st.exact_checks++;
                    if (tdv != nxt.dv || tdh != nxt.dh) report(st, B_EXACT, std::string("exact successor mismatch (mv=") + (mv ? "R" : "D") + ") " + cfg_str(g, s) + " letter " + std::to_string(t));
                } else st.lower_checks++;
                int vr = check_valid(T, w, ra2, cb2, cv2, ch2, nxt.dv, nxt.dh, false);
                if (vr) report(st, B_VALID, "successor staircase invalid code " + std::to_string(vr) + " " + cfg_str(g, s) + " mv " + (mv ? "R" : "D") + " letter " + std::to_string(t));
                // (ii) dead letters
                Cfg nd; uint32_t rwd = apply_move(g, sd, mv, (uint8_t)t, nd);
                if (rwd != rw || canon(g, nd) != canon(g, nxt)) report(st, B_DEAD, "successor/reward changed by dead randomisation " + cfg_str(g, s) + " vs " + cfg_str(g, sd));
                // (iii) symmetries
                Key kn = canon(g, nxt);
                for (auto &pm : perms) for (int sw = 0; sw < 2; sw++) {
                    Cfg im = image(g, s, pm, sw), ni; int mv2 = sw ? 1 - mv : mv;
                    uint32_t rwi = apply_move(g, im, mv2, (uint8_t)pm[t], ni);
                    st.sym_checks++;
                    if (rwi != rw || canon(g, ni) != kn) report(st, B_SYM, "successor key differs under perm/swap " + cfg_str(g, s));
                }
                if (brute_every && (st.moves % brute_every) == 0 && brute_feasible(g, nxt)) {
                    st.brute_checks++; if (canon_brute(g, nxt) != kn) report(st, B_BRUTE, "succ canon!=brute " + cfg_str(g, nxt));
                }
            }
        }
    }
}

// ------------------------------------------------------------------ Mode W
static void run_W_chunk(const Geo &g, uint64_t nwalks, int len, uint64_t seed, Stats &st) {
    std::mt19937_64 rng(seed); int k = g.k, w = g.w;
    for (uint64_t wk = 0; wk < nwalks; wk++) {
        vector<uint8_t> P(w), Q(w); int r = 1 + (int)(rng() % k);
        for (int i = 0; i < w; i++) { P[i] = (uint8_t)(rng() % r); Q[i] = (uint8_t)(rng() % k); }
        Cfg s; memset(&s, 0, sizeof s); for (int i = 0; i < w; i++) { s.x[i] = P[i]; s.y[i] = Q[i]; }
        Cfg sd = s, si; int cv = 0, ch = 0; Table T;
        vector<int> pm(k); std::iota(pm.begin(), pm.end(), 0); std::shuffle(pm.begin(), pm.end(), rng); int sw = (int)(rng() & 1);
        si = image(g, s, pm, sw);
        for (int step = 0; step < len; step++) {
            T.build(P, Q); st.walk_steps++;
            int ra = (int)P.size() - w, cb = (int)Q.size() - w;
            if (check_valid(T, w, ra, cb, cv, ch, s.dv, s.dh, false)) report(st, B_WALK, "walk state not a valid staircase " + cfg_str(g, s));
            for (int i = 0; i < w; i++) if (s.x[i] != P[ra + i] || s.y[i] != Q[cb + i]) report(st, B_WALK, "window desync");
            Key ks = canon(g, s);
            if (canon(g, sd) != ks || canon(g, si) != ks) report(st, B_WALK, "walk: canonical key diverged (dead/sym) " + cfg_str(g, s));
            int lm = legal_mask(g, s); if (!lm) { report(st, B_STEP, "walk left band"); break; }
            int mv = (lm == 3) ? (int)(rng() & 1) : (lm == 1 ? DOWN : RIGHT);
            uint8_t t = (uint8_t)(rng() % k);
            Cfg n1, n2, n3; uint32_t rw = apply_move(g, s, mv, t, n1);
            randomize_dead(g, sd, rng);
            uint32_t rw2 = apply_move(g, sd, mv, t, n2), rw3 = apply_move(g, si, sw ? 1 - mv : mv, (uint8_t)pm[t], n3);
            if (rw2 != rw || rw3 != rw) report(st, B_WALK, "walk reward diverged");
            if (mv == DOWN) { cv += (int)rw; P.push_back(t); } else { ch += (int)rw; Q.push_back(t); }
            s = n1; sd = n2; si = n3;
        }
    }
}

int main(int argc, char **argv) {
    uint64_t samples = 1000000, walk_steps = 300000, seed = 20240607; int threads = 8;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--samples" && i + 1 < argc) samples = strtoull(argv[++i], 0, 10);
        else if (a == "--walk-steps" && i + 1 < argc) walk_steps = strtoull(argv[++i], 0, 10);
        else if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], 0, 10);
        else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
        else { fprintf(stderr, "usage: raw_transition_audit [--samples N] [--walk-steps M] [--seed S] [--threads T]\n"); return 2; }
    }
    omp_set_num_threads(threads);
    struct KW { int k, w; };
    vector<KW> cfgs = {{2,3},{2,5},{2,6},{3,3},{3,4},{3,5},{4,3},{4,4},{4,5},{5,3},{5,4},{6,3},{7,3},{8,3},{8,2},{3,6},{9,3},{10,2},{11,3},{12,3},{13,2},{16,2},{16,3}};
    auto t0 = std::chrono::steady_clock::now();
    const uint64_t CH = 2000;
    Stats total; std::vector<std::pair<KW, Stats>> per;
    for (auto &kw : cfgs) {
        Geo g; std::string err;
        if (!g.init(kw.k, kw.w, &err) || !g.selftest_ranks()) { printf("geometry self-test FAILED for k=%d w=%d\n", kw.k, kw.w); return 1; }
        uint64_t ns = samples / cfgs.size(), nch = (ns + CH - 1) / CH;
        int brute_every = kw.k <= 4 ? 7 : (kw.k == 5 ? 13 : (kw.k == 6 ? 120 : (kw.k <= 8 ? 600 : 300)));
        Stats cs;
        #pragma omp parallel
        {
            Stats loc;
            #pragma omp for schedule(dynamic, 1)
            for (uint64_t c = 0; c < nch; c++) {
                uint64_t n = std::min<uint64_t>(CH, ns - c * CH);
                run_T_chunk(g, n, seed * 1000003ULL + (uint64_t)kw.k * 7919 + (uint64_t)kw.w * 104729 + c, loc, brute_every);
            }
            uint64_t nw = std::max<uint64_t>(1, walk_steps / cfgs.size() / 100 / 1);
            #pragma omp for schedule(dynamic, 1)
            for (int c = 0; c < 64; c++) run_W_chunk(g, std::max<uint64_t>(1, nw / 64), 100, seed * 7 + c + kw.k * 31 + kw.w * 1009, loc);
            #pragma omp critical
            cs.add(loc);
        }
        per.push_back({kw, cs}); total.add(cs);
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("raw transition audit: seed=%llu threads=%d wall=%.1fs\n", (unsigned long long)seed, threads, dt);
    printf("%-6s %-10s %-10s %-10s %-10s %-10s %-10s\n", "k,w", "raw cfgs", "moves", "exact-chk", "lower-chk", "walk-steps", "discrep.");
    for (auto &pr : per) { uint64_t d = 0; for (int i = 0; i < NBAD; i++) d += pr.second.bad[i];
        printf("%d,%-4d %-10llu %-10llu %-10llu %-10llu %-10llu %-10llu\n", pr.first.k, pr.first.w, (unsigned long long)pr.second.cfgs, (unsigned long long)pr.second.moves,
               (unsigned long long)pr.second.exact_checks, (unsigned long long)pr.second.lower_checks, (unsigned long long)pr.second.walk_steps, (unsigned long long)d); }
    printf("TOTAL raw configurations (true, band): %llu  (+ %llu walk-step configurations)\n", (unsigned long long)total.cfgs, (unsigned long long)total.walk_steps);
    printf("  moves checked vs explicit LCS: %llu (exact-successor checks %llu, lower-bound validity checks %llu)\n", (unsigned long long)total.moves, (unsigned long long)total.exact_checks, (unsigned long long)total.lower_checks);
    printf("  dead-letter randomisations: %llu (%llu actually changed a letter); symmetry image checks: %llu; brute-force canon checks: %llu; non-band resamples: %llu\n",
           (unsigned long long)total.dead_checks, (unsigned long long)total.nontrivial_dead, (unsigned long long)total.sym_checks, (unsigned long long)total.brute_checks, (unsigned long long)total.band_rejects);
    uint64_t disc = 0; for (int i = 0; i < NBAD; i++) { disc += total.bad[i]; if (total.bad[i]) printf("  DISCREPANCY [%s]: %llu, first: %s\n", bad_name[i], (unsigned long long)total.bad[i], first_cex[i].c_str()); }
    printf("%s: %llu discrepancies\n", disc ? "FAIL" : "PASS", (unsigned long long)disc);
    return disc ? 1 : 0;
}
