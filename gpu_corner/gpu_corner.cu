// Independent GPU solver for the k-ary balanced corner automaton (Frazier-style single-step band).
// Written from the definitions in the paper; shares no code with the Rust solver.
//   state (x,y,dv,dh): windows of length w over k letters, arms dv,dh in {0,1}^w (bit i = position i+1)
//   band sh-sv in {0,1} after arm-swap normalisation; S_k x Z_2 canonical form + two-sided Lead1s erasure.
//   certificate:  k*(U(s)+R) <= k*S*rew + sum_b U(succ(s,b)),  0<=U<=K,   gamma_k >= R/S.
// Build: see build.py   Run: gpu_corner K WHALF [options]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>
#include <string>
#include <parallel/algorithm>
#include <omp.h>
#include <cuda_runtime.h>

#define HD __host__ __device__ inline
typedef unsigned long long ull;
typedef __int128 i128;
static const int MAXW = 8;
struct Cfg { int k, w, b; int fmt; const uint16_t *adv, *adh, *arank; };  // fmt 0 = A (bit-packed letters), 1 = B (arm_rank<<48 | base-k str_rank, == Rust slot order)

// ------------------------------------------------------------------ shared (BFS + GPU) state logic
HD int lead1(uint32_t d) { int r = 0; while ((d >> r) & 1u) r++; return r; }
HD int popc32(uint32_t v) { int c = 0; while (v) { v &= v - 1; c++; } return c; }

// encode one orientation: relabel live letters by first appearance (x then y), dead -> 0.
HD uint64_t enc_one_B(const Cfg& c, const uint8_t* x, const uint8_t* y, uint32_t dv, uint32_t dh) {
  int w = c.w;
  uint8_t mp[16];
  for (int i = 0; i < 16; i++) mp[i] = 0xFF;
  int nxt = 0; bool first = true; uint64_t val = 0;
  int lx = lead1(dv), ly = lead1(dh);
  for (int i = lx; i < w; i++) {
    int l = x[i]; if (mp[l] == 0xFF) mp[l] = (uint8_t)nxt++;
    if (first) first = false; else val = val * (uint64_t)c.k + mp[l];
  }
  for (int j = ly; j < w; j++) {
    int l = y[j]; if (mp[l] == 0xFF) mp[l] = (uint8_t)nxt++;
    if (first) first = false; else val = val * (uint64_t)c.k + mp[l];
  }
  return ((uint64_t)c.arank[(dv << w) | dh] << 48) | val;
}
HD uint64_t enc_one(const Cfg& c, const uint8_t* x, const uint8_t* y, uint32_t dv, uint32_t dh) {
  if (c.fmt) return enc_one_B(c, x, y, dv, dh);
  int w = c.w, b = c.b;
  uint8_t mp[16];
  for (int i = 0; i < 16; i++) mp[i] = 0xFF;
  int nxt = 0;
  int lx = lead1(dv), ly = lead1(dh);
  uint64_t xc = 0, yc = 0;
  for (int i = lx; i < w; i++) {
    int l = x[i];
    if (mp[l] == 0xFF) mp[l] = (uint8_t)nxt++;
    xc |= (uint64_t)mp[l] << (i * b);
  }
  for (int j = ly; j < w; j++) {
    int l = y[j];
    if (mp[l] == 0xFF) mp[l] = (uint8_t)nxt++;
    yc |= (uint64_t)mp[l] << (j * b);
  }
  uint64_t arms = ((uint64_t)dv << w) | dh;
  return (arms << (2 * w * b)) | (xc << (w * b)) | yc;
}
HD uint64_t canon_key(const Cfg& c, const uint8_t* x, const uint8_t* y, uint32_t dv, uint32_t dh) {
  int sv = popc32(dv), sh = popc32(dh);
  if (sv < sh) return enc_one(c, x, y, dv, dh);
  if (sv > sh) return enc_one(c, y, x, dh, dv);
  uint64_t a = enc_one(c, x, y, dv, dh), bb = enc_one(c, y, x, dh, dv);
  return a < bb ? a : bb;
}
HD void decode_key_B(const Cfg& c, uint64_t key, uint8_t* x, uint8_t* y, uint32_t& dv, uint32_t& dh) {
  int w = c.w; uint32_t ar = (uint32_t)(key >> 48); uint64_t rem = key & ((1ull << 48) - 1);
  dv = c.adv[ar]; dh = c.adh[ar];
  for (int i = 0; i < w; i++) { x[i] = 0; y[i] = 0; }
  int lx = lead1(dv), ly = lead1(dh); int m = (w - lx) + (w - ly);
  int left = m > 0 ? m - 1 : 0; uint64_t k = (uint64_t)c.k;
  for (int j = w - 1; j >= ly && left > 0; j--) { uint64_t q = rem / k; y[j] = (uint8_t)(rem - q * k); rem = q; left--; }
  for (int i = w - 1; i >= lx && left > 0; i--) { uint64_t q = rem / k; x[i] = (uint8_t)(rem - q * k); rem = q; left--; }
}
HD void decode_key(const Cfg& c, uint64_t key, uint8_t* x, uint8_t* y, uint32_t& dv, uint32_t& dh) {
  if (c.fmt) { decode_key_B(c, key, x, y, dv, dh); return; }
  int w = c.w, b = c.b;
  uint64_t lm = (1ull << b) - 1, wm = (1u << w) - 1;
  uint64_t arms = key >> (2 * w * b);
  dv = (uint32_t)((arms >> w) & wm); dh = (uint32_t)(arms & wm);
  for (int i = 0; i < w; i++) {
    y[i] = (uint8_t)((key >> (i * b)) & lm);
    x[i] = (uint8_t)((key >> (w * b + i * b)) & lm);
  }
}
// row update of Definition (rowstep): window t, arm d, fresh letter f -> new arm, carry
HD uint32_t row_step(int w, const uint8_t* t, uint32_t d, int f, int& kappa) {
  int Tp = 0, Np = 0; uint32_t nd = 0;
  for (int j = 0; j < w; j++) {
    int Tj = Tp + ((d >> j) & 1);
    int m = Tp + (t[j] == f ? 1 : 0);
    int Nj = Np; if (Tj > Nj) Nj = Tj; if (m > Nj) Nj = m;
    nd |= (uint32_t)(Nj - Np) << j;
    Tp = Tj; Np = Nj;
  }
  kappa = Np - Tp;
  return nd;
}
// successor key of move mv (0=DOWN,1=RIGHT) on fresh letter f from decoded state
HD uint64_t succ_key(const Cfg& c, const uint8_t* x, const uint8_t* y, uint32_t dv, uint32_t dh, int mv, int f) {
  int w = c.w; uint8_t nx[MAXW], ny[MAXW]; int kap;
  if (mv == 0) {
    uint32_t ndh = row_step(w, y, dh, f, kap);
    uint32_t ndv = (dv >> 1) | ((uint32_t)kap << (w - 1));
    for (int i = 0; i + 1 < w; i++) nx[i] = x[i + 1];
    nx[w - 1] = (uint8_t)f;
    return canon_key(c, nx, y, ndv, ndh);
  } else {
    uint32_t ndv = row_step(w, x, dv, f, kap);
    uint32_t ndh = (dh >> 1) | ((uint32_t)kap << (w - 1));
    for (int i = 0; i + 1 < w; i++) ny[i] = y[i + 1];
    ny[w - 1] = (uint8_t)f;
    return canon_key(c, x, ny, ndv, ndh);
  }
}

// ------------------------------------------------------------------ host: enumeration + BFS
static void gen_starts(const Cfg& c, std::vector<uint64_t>& out) {
  // all orbits of (x,y) under S_k : restricted-growth words of length 2w over <=k symbols
  int L = 2 * c.w; std::vector<std::vector<uint8_t>> words; words.push_back({});
  std::vector<int> used; used.push_back(0);
  for (int p = 0; p < L; p++) {
    std::vector<std::vector<uint8_t>> nw; std::vector<int> nu;
    for (size_t i = 0; i < words.size(); i++) {
      int lim = std::min(used[i] + 1, c.k);
      for (int l = 0; l < lim; l++) { auto v = words[i]; v.push_back((uint8_t)l); nw.push_back(std::move(v)); nu.push_back(std::max(used[i], l + 1)); }
    }
    words.swap(nw); used.swap(nu);
  }
  out.resize(words.size());
  #pragma omp parallel for schedule(static)
  for (long i = 0; i < (long)words.size(); i++) out[i] = canon_key(c, words[i].data(), words[i].data() + c.w, 0, 0);
  __gnu_parallel::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
}

static void bfs_enumerate(const Cfg& c, std::vector<uint64_t>& visited, FILE* lg) {
  gen_starts(c, visited);
  std::vector<uint64_t> frontier = visited;
  const size_t CH = 1u << 21; int level = 0;
  int nt = omp_get_max_threads();
  while (!frontier.empty()) {
    std::vector<uint64_t> pending;
    for (size_t s0 = 0; s0 < frontier.size(); s0 += CH) {
      size_t s1 = std::min(frontier.size(), s0 + CH);
      std::vector<std::vector<uint64_t>> loc(nt);
      #pragma omp parallel
      {
        auto& L = loc[omp_get_thread_num()];
        #pragma omp for schedule(static)
        for (long i = (long)s0; i < (long)s1; i++) {
          uint8_t x[MAXW], y[MAXW]; uint32_t dv, dh; decode_key(c, frontier[i], x, y, dv, dh);
          int gap = popc32(dh) - popc32(dv);
          for (int mv = (gap == 0 ? 0 : 1); mv < 2; mv++)
            for (int f = 0; f < c.k; f++) L.push_back(succ_key(c, x, y, dv, dh, mv, f));
        }
        std::sort(L.begin(), L.end()); L.erase(std::unique(L.begin(), L.end()), L.end());
        // filter against visited
        size_t o = 0;
        for (size_t i = 0; i < L.size(); i++) if (!std::binary_search(visited.begin(), visited.end(), L[i])) L[o++] = L[i];
        L.resize(o);
      }
      for (auto& L : loc) { pending.insert(pending.end(), L.begin(), L.end()); std::vector<uint64_t>().swap(L); }
    }
    __gnu_parallel::sort(pending.begin(), pending.end());
    pending.erase(std::unique(pending.begin(), pending.end()), pending.end());
    frontier.swap(pending);
    std::vector<uint64_t> merged(visited.size() + frontier.size());
    std::merge(visited.begin(), visited.end(), frontier.begin(), frontier.end(), merged.begin());
    visited.swap(merged);
    level++;
    fprintf(lg, "  bfs level %d: new %zu total %zu\n", level, frontier.size(), visited.size()); fflush(lg);
  }
}

// ------------------------------------------------------------------ device
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(3);} } while (0)

__device__ inline ull enc_d(double d) { ull u = (ull)__double_as_longlong(d); return (u >> 63) ? ~u : (u | 0x8000000000000000ull); }
__device__ inline double dec_d(ull e) { ull u = (e >> 63) ? (e & 0x7FFFFFFFFFFFFFFFull) : ~e; return __longlong_as_double((long long)u); }

static inline ull enc_d_host(double d) { ull u; memcpy(&u, &d, 8); return (u >> 63) ? ~u : (u | 0x8000000000000000ull); }
static inline double dec_d_host(ull e) { ull u = (e >> 63) ? (e & 0x7FFFFFFFFFFFFFFFull) : ~e; double d; memcpy(&d, &u, 8); return d; }
__device__ inline uint32_t find_idx(const uint64_t* keys, uint32_t n, uint64_t key) {
  uint32_t lo = 0, hi = n;
  while (lo < hi) { uint32_t mid = (lo + hi) >> 1; if (keys[mid] < key) lo = mid + 1; else hi = mid; }
  return (lo < n && keys[lo] == key) ? lo : 0xFFFFFFFEu;
}

// build CSR-like table tab[i*2k + mv*k + f]; err counts missing successors
__global__ void build_tab(Cfg c, uint32_t N, const uint64_t* keys, uint32_t* tab, unsigned* err) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= N) return;
  uint8_t x[MAXW], y[MAXW]; uint32_t dv, dh; decode_key(c, keys[i], x, y, dv, dh);
  int gap = popc32(dh) - popc32(dv);
  for (int mv = 0; mv < 2; mv++)
    for (int f = 0; f < c.k; f++) {
      uint32_t r = 0xFFFFFFFFu;
      if (mv == 1 || gap == 0) { r = find_idx(keys, N, succ_key(c, x, y, dv, dh, mv, f)); if (r == 0xFFFFFFFEu) atomicAdd(err, 1u); }
      tab[(size_t)i * 2 * c.k + mv * c.k + f] = r;
    }
}

template <bool TAB>
__global__ void __launch_bounds__(256) sweep(Cfg c, uint32_t N, const uint64_t* keys, const uint32_t* tab,
                                             const double* hin, double* hout, double tau, const double* gest,
                                             ull* lo, ull* hi) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  double dmin = 1e300, dmax = -1e300;
  if (i < N) {
    uint64_t key = keys[i];
    uint8_t x[MAXW], y[MAXW]; uint32_t dv, dh; decode_key(c, key, x, y, dv, dh);
    int gap = popc32(dh) - popc32(dv);
    double best = -1e300; double invk = 1.0 / c.k;
    for (int mv = (gap == 0 ? 0 : 1); mv < 2; mv++) {
      double s = 0.0;
      for (int f = 0; f < c.k; f++) {
        uint32_t j;
        if (TAB) j = tab[(size_t)i * 2 * c.k + mv * c.k + f];
        else j = find_idx(keys, N, succ_key(c, x, y, dv, dh, mv, f));
        s += hin[j];
      }
      double q = (double)(mv == 0 ? (dv & 1) : (dh & 1)) + s * invk;
      best = q > best ? q : best;
    }
    double h = hin[i], delta = best - h;
    hout[i] = h + tau * (delta - *gest);
    dmin = dmax = delta;
  }
  for (int o = 16; o > 0; o >>= 1) {
    dmin = fmin(dmin, __shfl_down_sync(0xffffffffu, dmin, o));
    dmax = fmax(dmax, __shfl_down_sync(0xffffffffu, dmax, o));
  }
  if ((threadIdx.x & 31) == 0) { atomicMin(lo, enc_d(dmin)); atomicMax(hi, enc_d(dmax)); }
}
__global__ void finish_sweep(ull* lo, ull* hi, double* gest, double* hist, int idx) {
  double l = dec_d(*lo), h = dec_d(*hi);
  *gest = 0.5 * (l + h); hist[2 * idx] = l; hist[2 * idx + 1] = h;
  *lo = enc_d(1e300); *hi = enc_d(-1e300);
}
__global__ void reduce_min(const double* h, uint64_t N, ull* out) {
  uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; double m = 1e300;
  for (; i < N; i += (uint64_t)gridDim.x * blockDim.x) m = fmin(m, h[i]);
  for (int o = 16; o > 0; o >>= 1) m = fmin(m, __shfl_down_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) atomicMin(out, enc_d(m));
}
__global__ void init_stats(ull* lo, ull* hi, double* gest, double g0) { *lo = enc_d(1e300); *hi = enc_d(-1e300); *gest = g0; }

// ------------------------------------------------------------------ independent CPU verifier (exact __int128)
// Deliberately written differently from the shared code above: vector based, std::map relabelling,
// scalar LCS row with explicit T/N arrays, own key packing derived from the documented layout.
namespace ver {
struct S { std::vector<int> x, y; std::vector<int> dv, dh; };  // dv,dh: arrays of 0/1 per position
static int bits_per_letter(int k) { int b = 1; while ((1 << b) < k) b++; return b; }
static uint64_t pack(int k, int w, const S& s) {   // canonical key
  int b = bits_per_letter(k);
  auto one = [&](const std::vector<int>& X, const std::vector<int>& Y, const std::vector<int>& DV, const std::vector<int>& DH) {
    int lx = 0; while (lx < w && DV[lx] == 1) lx++;
    int ly = 0; while (ly < w && DH[ly] == 1) ly++;
    std::vector<int> relabel(k, -1); int next = 0;
    std::vector<int> X2(w, 0), Y2(w, 0);
    for (int i = lx; i < w; i++) { if (relabel[X[i]] < 0) relabel[X[i]] = next++; X2[i] = relabel[X[i]]; }
    for (int i = ly; i < w; i++) { if (relabel[Y[i]] < 0) relabel[Y[i]] = next++; Y2[i] = relabel[Y[i]]; }
    unsigned __int128 acc = 0;
    // fields from most significant: dv (w bits, position1 = lsb), dh, x letters, y letters (position1 = lowest)
    uint64_t dvv = 0, dhh = 0; for (int i = 0; i < w; i++) { dvv |= (uint64_t)DV[i] << i; dhh |= (uint64_t)DH[i] << i; }
    acc = dvv; acc = (acc << w) | dhh;
    for (int i = w - 1; i >= 0; i--) acc = (acc << b) | (unsigned)X2[i];
    for (int i = w - 1; i >= 0; i--) acc = (acc << b) | (unsigned)Y2[i];
    return (uint64_t)acc;
  };
  int sv = 0, sh = 0; for (int i = 0; i < w; i++) { sv += s.dv[i]; sh += s.dh[i]; }
  if (sv < sh) return one(s.x, s.y, s.dv, s.dh);
  if (sv > sh) return one(s.y, s.x, s.dh, s.dv);
  return std::min(one(s.x, s.y, s.dv, s.dh), one(s.y, s.x, s.dh, s.dv));
}
static S unpack(int k, int w, uint64_t key) {
  int b = bits_per_letter(k); S s; s.x.assign(w, 0); s.y.assign(w, 0); s.dv.assign(w, 0); s.dh.assign(w, 0);
  uint64_t p = key;
  for (int i = 0; i < w; i++) { s.y[i] = (int)(p & ((1u << b) - 1)); p >>= b; }
  for (int i = 0; i < w; i++) { s.x[i] = (int)(p & ((1u << b) - 1)); p >>= b; }
  for (int i = 0; i < w; i++) { s.dh[i] = (int)(p & 1); p >>= 1; }
  for (int i = 0; i < w; i++) { s.dv[i] = (int)(p & 1); p >>= 1; }
  return s;
}
// returns reward and the successor (un-canonicalised)
static void move(int w, const S& s, int mv, int f, S& out) {
  const std::vector<int>& t = (mv == 0) ? s.y : s.x;
  const std::vector<int>& d = (mv == 0) ? s.dh : s.dv;
  std::vector<int> T(w + 1, 0), N(w + 1, 0), g(w, 0);
  for (int j = 1; j <= w; j++) {
    T[j] = T[j - 1] + d[j - 1];
    N[j] = std::max(N[j - 1], std::max(T[j], T[j - 1] + (f == t[j - 1] ? 1 : 0)));
    g[j - 1] = N[j] - N[j - 1];
  }
  int kappa = N[w] - T[w];
  out = s;
  if (mv == 0) {
    out.dh = g;
    out.dv.assign(s.dv.begin() + 1, s.dv.end()); out.dv.push_back(kappa);
    out.x.assign(s.x.begin() + 1, s.x.end()); out.x.push_back(f);
  } else {
    out.dv = g;
    out.dh.assign(s.dh.begin() + 1, s.dh.end()); out.dh.push_back(kappa);
    out.y.assign(s.y.begin() + 1, s.y.end()); out.y.push_back(f);
  }
}
}  // namespace ver

struct VerRes { bool ok; long long R; long long K; long long umin; unsigned long long missing_succ, noncanon, missing_start, bad_u; long long argmin_state; };

static VerRes verify_exact(int k, int w, const std::vector<uint64_t>& keys, const std::vector<int64_t>& U, int64_t S) {
  VerRes r{}; r.R = INT64_MAX; r.K = 0; r.umin = INT64_MAX;
  size_t N = keys.size();
  long long Rmin = INT64_MAX, argm = -1; unsigned long long miss = 0, nc = 0, bad = 0;
  long long Kmax = 0, Umin = INT64_MAX;
  #pragma omp parallel
  {
    long long lR = INT64_MAX, la = -1, lK = 0, lU = INT64_MAX; unsigned long long lm = 0, ln = 0, lb = 0;
    #pragma omp for schedule(dynamic, 4096)
    for (long i = 0; i < (long)N; i++) {
      ver::S s = ver::unpack(k, w, keys[i]);
      if (ver::pack(k, w, s) != keys[i]) ln++;
      if (U[i] < 0) lb++;
      lK = std::max<long long>(lK, U[i]); lU = std::min<long long>(lU, U[i]);
      int sv = 0, sh = 0; for (int q = 0; q < w; q++) { sv += s.dv[q]; sh += s.dh[q]; }
      if (sh - sv != 0 && sh - sv != 1) { ln++; continue; }
      bool have = false; i128 bestq = 0;
      for (int mv = (sh == sv ? 0 : 1); mv < 2; mv++) {
        int rew = (mv == 0) ? s.dv[0] : s.dh[0];
        i128 q = (i128)k * S * rew; bool ok = true;
        for (int f = 0; f < k; f++) {
          ver::S t; ver::move(w, s, mv, f, t);
          uint64_t kk = ver::pack(k, w, t);
          auto it = std::lower_bound(keys.begin(), keys.end(), kk);
          if (it == keys.end() || *it != kk) { lm++; ok = false; break; }
          q += U[it - keys.begin()];
        }
        if (!ok) continue;
        if (!have || q > bestq) { bestq = q; have = true; }
      }
      if (!have) continue;
      i128 num = bestq - (i128)k * U[i];          // R <= floor(num / k)
      i128 fl = num / k; if (num % k != 0 && num < 0) fl -= 1;
      if (fl < lR) { lR = (long long)fl; la = i; }
    }
    #pragma omp critical
    { if (lR < Rmin) { Rmin = lR; argm = la; } miss += lm; nc += ln; bad += lb; Kmax = std::max(Kmax, lK); Umin = std::min(Umin, lU); }
  }
  // start states
  unsigned long long ms = 0;
  {
    int L = 2 * w; std::vector<std::vector<int>> words{{}}; std::vector<int> used{0};
    for (int p = 0; p < L; p++) {
      std::vector<std::vector<int>> nw; std::vector<int> nu;
      for (size_t i = 0; i < words.size(); i++) { int lim = std::min(used[i] + 1, k); for (int l = 0; l < lim; l++) { auto v = words[i]; v.push_back(l); nw.push_back(std::move(v)); nu.push_back(std::max(used[i], l + 1)); } }
      words.swap(nw); used.swap(nu);
    }
    #pragma omp parallel for reduction(+:ms)
    for (long i = 0; i < (long)words.size(); i++) {
      ver::S s; s.x.assign(words[i].begin(), words[i].begin() + w); s.y.assign(words[i].begin() + w, words[i].end());
      s.dv.assign(w, 0); s.dh.assign(w, 0);
      uint64_t kk = ver::pack(k, w, s);
      if (!std::binary_search(keys.begin(), keys.end(), kk)) ms++;
    }
  }
  r.R = Rmin; r.K = Kmax; r.umin = Umin; r.missing_succ = miss; r.noncanon = nc; r.missing_start = ms; r.bad_u = bad; r.argmin_state = argm;
  r.ok = (miss == 0 && nc == 0 && ms == 0 && bad == 0 && Rmin >= 0);
  return r;
}

// ------------------------------------------------------------------ arm tables (format B; same order as the Rust generator's Geo::new)
static void build_arm_tables(int w, std::vector<uint16_t>& adv, std::vector<uint16_t>& adh, std::vector<uint16_t>& arank) {
  int n = 1 << w; std::vector<std::vector<int>> by(w + 1);
  for (int d = 0; d < n; d++) by[popc32(d)].push_back(d);
  arank.assign((size_t)n * n, 0xFFFF); adv.clear(); adh.clear();
  for (int sv = 0; sv <= w; sv++) {
    for (int dv : by[sv]) for (int dh : by[sv]) { arank[((size_t)dv << w) | dh] = (uint16_t)adv.size(); adv.push_back(dv); adh.push_back(dh); }
    if (sv < w) for (int dv : by[sv]) for (int dh : by[sv + 1]) { arank[((size_t)dv << w) | dh] = (uint16_t)adv.size(); adv.push_back(dv); adh.push_back(dh); }
  }
}

// ------------------------------------------------------------------ main
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void gpu_mem(size_t& freeb, size_t& totb) { CK(cudaMemGetInfo(&freeb, &totb)); }

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s K WHALF [--log2s 30] [--tol 1e-9] [--maxsweeps 20000] [--tau 0.5] [--inplace 0|1] [--count-only] [--force-otf] [--keys-cache file] [--maxsec 3600] [--threads 16] [--cap-gib 4]\n", argv[0]); return 1; }
  Cfg c; c.fmt = 0; c.adv = c.adh = c.arank = nullptr; c.k = atoi(argv[1]); c.w = atoi(argv[2]); c.b = 1; while ((1 << c.b) < c.k) c.b++;
  int log2s = 30; double reserve_gib = 2.0; double tol = 1e-9, tau = 0.5, maxsec = 3600, capgib = 4; long maxsweeps = 20000; int inplace = 1, threads = 16; bool count_only = false, force_otf = false;
  std::string kcache, keys_in, u_out, fmtopt = "A"; bool no_verify = false;
  for (int i = 3; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--log2s") log2s = atoi(nx().c_str()); else if (a == "--tol") tol = atof(nx().c_str());
    else if (a == "--maxsweeps") maxsweeps = atol(nx().c_str()); else if (a == "--tau") tau = atof(nx().c_str());
    else if (a == "--inplace") inplace = atoi(nx().c_str()); else if (a == "--count-only") count_only = true;
    else if (a == "--force-otf") force_otf = true; else if (a == "--keys-cache") kcache = nx();
    else if (a == "--maxsec") maxsec = atof(nx().c_str()); else if (a == "--threads") threads = atoi(nx().c_str());
    else if (a == "--cap-gib") capgib = atof(nx().c_str());
    else if (a == "--reserve-gib") reserve_gib = atof(nx().c_str());
    else if (a == "--fmt") fmtopt = nx();
    else if (a == "--keys-in") keys_in = nx(); else if (a == "--u-out") u_out = nx(); else if (a == "--no-verify") no_verify = true;
  }
  c.fmt = (fmtopt == "B");
  if (!c.fmt && c.w >= 1 && 2 * c.w * (c.b + 1) > 64) { c.fmt = 1; printf("key format A needs >64 bits: switching to format B\n"); }
  if (c.fmt) no_verify = true;   // independent exact check is only implemented for format A; use the KCRNCRT checkers
  if (c.k < 2 || c.k > 16 || c.w < 1 || c.w > MAXW || (c.fmt && c.k > 16) || (!c.fmt && 2 * c.w * (c.b + 1) > 64)) { fprintf(stderr, "unsupported k=%d w=%d (key needs 2w(b+1)<=64 bits)\n", c.k, c.w); return 1; }
  omp_set_num_threads(threads);
  std::vector<uint16_t> H_adv, H_adh, H_arank;
  if (c.fmt) { build_arm_tables(c.w, H_adv, H_adh, H_arank); c.adv = H_adv.data(); c.adh = H_adh.data(); c.arank = H_arank.data(); }
  double T0 = now();
  printf("== k=%d  w=%d (W=%d)  b=%d bits/letter  key bits=%d  threads=%d\n", c.k, c.w, 2 * c.w, c.b, 2 * c.w * (c.b + 1), threads);

  std::vector<uint64_t> keys;
  bool loaded = false;
  std::vector<uint32_t> perm;   // perm[i] = input index of sorted key i (only with --keys-in)
  if (!keys_in.empty()) {
    FILE* f = fopen(keys_in.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", keys_in.c_str()); return 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint64_t> raw(sz / 8);
    if (fread(raw.data(), 8, raw.size(), f) != raw.size()) { fprintf(stderr, "short read\n"); return 1; } fclose(f);
    if (raw.size() >= 0xFFFFFFF0ull) { fprintf(stderr, "too many keys for u32 perm\n"); return 1; }
    if (c.fmt) {   // format B keys are slot ordered == numerically sorted: no permutation needed
      for (size_t i = 1; i < raw.size(); i++) if (raw[i] <= raw[i - 1]) { fprintf(stderr, "format B keys not strictly increasing at %zu\n", i); return 1; }
      keys.swap(raw); loaded = true; printf("keys-in (fmt B): %zu keys, already sorted\n", keys.size()); goto keys_done;
    }
    perm.resize(raw.size());
    #pragma omp parallel for
    for (long i = 0; i < (long)raw.size(); i++) perm[i] = (uint32_t)i;
    __gnu_parallel::sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) { return raw[a] < raw[b]; });
    keys.resize(raw.size());
    #pragma omp parallel for
    for (long i = 0; i < (long)raw.size(); i++) keys[i] = raw[perm[i]];
    for (size_t i = 1; i < keys.size(); i++) if (keys[i] == keys[i - 1]) { fprintf(stderr, "duplicate key in --keys-in\n"); return 1; }
    loaded = true;
    printf("keys-in: loaded %zu keys from %s and sorted\n", keys.size(), keys_in.c_str());
  }
  keys_done:
  if (!kcache.empty() && !loaded) { FILE* f = fopen(kcache.c_str(), "rb"); if (f) { fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET); keys.resize(sz / 8); if (fread(keys.data(), 8, keys.size(), f) != keys.size()) keys.clear(); else loaded = true; fclose(f); } }
  double tb = now();
  if (!loaded) {
    bfs_enumerate(c, keys, stdout);
    if (!kcache.empty()) { FILE* f = fopen(kcache.c_str(), "wb"); fwrite(keys.data(), 8, keys.size(), f); fclose(f); }
  }
  double t_bfs = now() - tb;
  size_t N = keys.size();
  printf("states=%zu  bfs_wall=%.2fs%s\n", N, t_bfs, loaded ? " (cached keys)" : "");
  fflush(stdout);
  if (count_only) return 0;
  if (N >= 0xFFFFFFF0ull) { fprintf(stderr, "too many states for u32 indices\n"); return 2; }

  // ---- GPU memory plan
  size_t freeb, totb; gpu_mem(freeb, totb);
  double cap = std::min(capgib * 1073741824.0, (double)freeb - reserve_gib * 1073741824.0);
  size_t need_base = N * 8 /*keys*/ + N * 8 * (inplace ? 1 : 2) + (1 << 20);
  size_t need_tab = N * (size_t)2 * c.k * 4;
  bool use_tab = !force_otf && (need_base + need_tab) <= cap;
  printf("gpu free=%.2f GiB total=%.2f GiB cap=%.2f GiB  need_base=%.3f GiB need_tab=%.3f GiB -> %s\n", freeb / 1073741824.0, totb / 1073741824.0, cap / 1073741824.0, need_base / 1073741824.0, need_tab / 1073741824.0, use_tab ? "TABLE mode" : "ON-THE-FLY mode");
  if (cap <= 0 || need_base > cap) { fprintf(stderr, "insufficient GPU memory under cap; aborting gracefully\n"); return 4; }
  size_t vram = 0;
  uint64_t* d_keys = nullptr; uint32_t* d_tab = nullptr; double *d_h0 = nullptr, *d_h1 = nullptr, *d_g = nullptr, *d_hist = nullptr; ull *d_lo = nullptr, *d_hi = nullptr; unsigned* d_err = nullptr;
  auto dmal = [&](void** p, size_t b) { cudaError_t e = cudaMalloc(p, b); if (e != cudaSuccess) { fprintf(stderr, "cudaMalloc(%zu) failed: %s -- aborting (no retry)\n", b, cudaGetErrorString(e)); exit(4); } vram += b; };
  dmal((void**)&d_keys, N * 8); dmal((void**)&d_h0, N * 8); if (!inplace) dmal((void**)&d_h1, N * 8); else d_h1 = d_h0;
  long histcap = maxsweeps + 8;
  dmal((void**)&d_g, 8); dmal((void**)&d_hist, histcap * 16); dmal((void**)&d_lo, 8); dmal((void**)&d_hi, 8); dmal((void**)&d_err, 4);
  if (use_tab) dmal((void**)&d_tab, need_tab);
  Cfg cd = c;
  if (c.fmt) {
    uint16_t *a1, *a2, *a3; dmal((void**)&a1, H_adv.size() * 2); dmal((void**)&a2, H_adh.size() * 2); dmal((void**)&a3, H_arank.size() * 2);
    CK(cudaMemcpy(a1, H_adv.data(), H_adv.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(a2, H_adh.data(), H_adh.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(a3, H_arank.data(), H_arank.size() * 2, cudaMemcpyHostToDevice));
    cd.adv = a1; cd.adh = a2; cd.arank = a3;
  }
  CK(cudaMemcpy(d_keys, keys.data(), N * 8, cudaMemcpyHostToDevice));
  if (no_verify) { std::vector<uint64_t>().swap(keys); }
  CK(cudaMemset(d_h0, 0, N * 8)); CK(cudaMemset(d_err, 0, 4));
  int TPB = 256; unsigned grid = (unsigned)((N + TPB - 1) / TPB);
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  if (use_tab) {
    cudaEventRecord(e0);
    build_tab<<<grid, TPB>>>(cd, (uint32_t)N, d_keys, d_tab, d_err);
    cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms, e0, e1);
    unsigned herr; CK(cudaMemcpy(&herr, d_err, 4, cudaMemcpyDeviceToHost));
    printf("table built in %.3fs, missing successors=%u\n", ms / 1e3, herr);
    if (herr) { fprintf(stderr, "closure violated on GPU\n"); return 5; }
  }
  init_stats<<<1, 1>>>(d_lo, d_hi, d_g, 0.5);
  // ---- value iteration
  double tvi = now(); long sweeps = 0; double lo = 0, hi = 1; float gpu_ms_total = 0; bool conv = false;
  double* hin = d_h0; double* hout = inplace ? d_h0 : d_h1;
  const long CHUNK = 25;
  std::vector<double> hist(2 * histcap);
  while (sweeps < maxsweeps) {
    cudaEventRecord(e0);
    long todo = std::min<long>(CHUNK, maxsweeps - sweeps);
    for (long t = 0; t < todo; t++) {
      if (use_tab) sweep<true><<<grid, TPB>>>(cd, (uint32_t)N, d_keys, d_tab, hin, hout, tau, d_g, d_lo, d_hi);
      else sweep<false><<<grid, TPB>>>(cd, (uint32_t)N, d_keys, d_tab, hin, hout, tau, d_g, d_lo, d_hi);
      finish_sweep<<<1, 1>>>(d_lo, d_hi, d_g, d_hist, (int)(sweeps + t));
      if (!inplace) std::swap(hin, hout);
    }
    cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms, e0, e1); gpu_ms_total += ms;
    sweeps += todo;
    double h2[2]; CK(cudaMemcpy(h2, d_hist + 2 * (sweeps - 1), 16, cudaMemcpyDeviceToHost));
    lo = h2[0]; hi = h2[1];
    if (sweeps % 200 == 0 || hi - lo < tol) { printf("  sweep %ld  lo=%.12f hi=%.12f span=%.3e  gpu_ms/sweep=%.3f wall=%.1fs\n", sweeps, lo, hi, hi - lo, ms / todo, now() - tvi); fflush(stdout); }
    if (hi - lo < tol) { conv = true; break; }
    if (now() - tvi > maxsec) { printf("  time limit reached\n"); break; }
  }
  double t_vi = now() - tvi;
  printf("VI %s after %ld sweeps: lo=%.12f hi=%.12f  gpu_time/sweep=%.3f ms  vi_wall=%.2fs\n", conv ? "converged" : "STOPPED", sweeps, lo, hi, gpu_ms_total / std::max(1L, sweeps), t_vi);
  if (no_verify && perm.empty()) {   // streaming extraction: never holds more than a chunk on the host
    ull* d_mn; CK(cudaMalloc(&d_mn, 8)); ull init = enc_d_host(1e300); CK(cudaMemcpy(d_mn, &init, 8, cudaMemcpyHostToDevice));
    reduce_min<<<4096, 256>>>(hin, N, d_mn); ull emn; CK(cudaMemcpy(&emn, d_mn, 8, cudaMemcpyDeviceToHost));
    double hmin_ = dec_d_host(emn); int64_t S_ = 1ll << log2s;
    if (!u_out.empty()) {
      FILE* f = fopen(u_out.c_str(), "wb"); const size_t CHN = 1u << 26; std::vector<double> hb(CHN); std::vector<int64_t> ub(CHN);
      for (size_t o = 0; o < N; o += CHN) {
        size_t n = std::min(CHN, N - o); CK(cudaMemcpy(hb.data(), hin + o, n * 8, cudaMemcpyDeviceToHost));
        #pragma omp parallel for
        for (long i = 0; i < (long)n; i++) ub[i] = (int64_t)llround((hb[i] - hmin_) * (double)S_);
        fwrite(ub.data(), 8, n, f);
      }
      fclose(f);
      FILE* m = fopen((u_out + ".meta").c_str(), "w"); fprintf(m, "lo=%.12f\nhi=%.12f\nstates=%zu\n", lo, hi, N); fclose(m);
      printf("u-out: streamed %zu potentials to %s\n", N, u_out.c_str());
    }
    printf("SUMMARY k=%d W=%d states=%zu fmt=%s mode=%s sweeps=%ld gpu_ms_per_sweep=%.3f vi_wall=%.1fs total_wall=%.1fs vram_MiB=%.0f converged=%d lo=%.12f (verify skipped)\n", c.k, 2*c.w, N, c.fmt ? "B" : "A", use_tab ? "table" : "otf", sweeps, gpu_ms_total / std::max(1L, sweeps), t_vi, now() - T0, vram / 1048576.0, (int)conv, lo);
    return 0;
  }
  std::vector<double> h(N); CK(cudaMemcpy(h.data(), hin, N * 8, cudaMemcpyDeviceToHost));
  size_t vram_peak_free_used = vram;
  cudaFree(d_keys); cudaFree(d_h0); if (!inplace) cudaFree(d_h1); if (d_tab) cudaFree(d_tab);
  // ---- integer extraction + exact verification
  int64_t S = 1ll << log2s; double hmin = 1e300; for (size_t i = 0; i < N; i++) hmin = std::min(hmin, h[i]);
  std::vector<int64_t> U(N);
  #pragma omp parallel for
  for (long i = 0; i < (long)N; i++) U[i] = (int64_t)llround((h[i] - hmin) * (double)S);
  if (!u_out.empty()) {
    std::vector<int64_t> Uin(N);
    if (perm.empty()) Uin = U; else {
      #pragma omp parallel for
      for (long i = 0; i < (long)N; i++) Uin[perm[i]] = U[i];
    }
    FILE* f = fopen(u_out.c_str(), "wb"); fwrite(Uin.data(), 8, N, f); fclose(f);
    FILE* m = fopen((u_out + ".meta").c_str(), "w"); fprintf(m, "lo=%.12f\nhi=%.12f\nstates=%zu\n", lo, hi, N); fclose(m);
    printf("u-out: wrote %zu potentials (input order) to %s\n", N, u_out.c_str());
  }
  if (no_verify) { printf("SUMMARY k=%d W=%d states=%zu mode=%s sweeps=%ld gpu_ms_per_sweep=%.3f vi_wall=%.1fs total_wall=%.1fs vram_MiB=%.0f converged=%d lo=%.12f (verify skipped)\n", c.k, 2*c.w, N, use_tab ? "table" : "otf", sweeps, gpu_ms_total / std::max(1L, sweeps), t_vi, now() - T0, vram_peak_free_used / 1048576.0, (int)conv, lo); return 0; }
  double tv = now();
  VerRes vr = verify_exact(c.k, c.w, keys, U, S);
  double t_ver = now() - tv;
  double rate = (double)vr.R / (double)S;
  printf("CERT k=%d W=%d states=%zu S=2^%d R=%lld K=%lld  R/S=%.12f  trunc9=%.9f  verify=%s (missing_succ=%llu noncanon=%llu missing_start=%llu bad_u=%llu) exact __int128 CPU verify wall=%.1fs\n",
         c.k, 2 * c.w, N, log2s, vr.R, vr.K, rate, floor(rate * 1e9) / 1e9, vr.ok ? "PASS" : "FAIL", vr.missing_succ, vr.noncanon, vr.missing_start, vr.bad_u, t_ver);
  printf("SUMMARY k=%d W=%d states=%zu mode=%s sweeps=%ld gpu_ms_per_sweep=%.3f vi_wall=%.1fs bfs_wall=%.1fs total_wall=%.1fs vram_MiB=%.0f converged=%d lo=%.12f\n",
         c.k, 2 * c.w, N, use_tab ? "table" : "otf", sweeps, gpu_ms_total / std::max(1L, sweeps), t_vi, t_bfs, now() - T0, vram_peak_free_used / 1048576.0, (int)conv, lo);
  return vr.ok ? 0 : 6;
}
