//! Copyright 2026 Zachary Frazier. Licensed under the Apache License 2.0 (see LICENSE).
//! NOTICE: this file is a MODIFIED copy of scripts/corner_automaton/corner-kary/src/main.rs
//! from https://github.com/zfrzr/chvatal-sankoff (vendored in this repo). Modifications: letters are
//! stored as up to 4 bitplanes (`Pl = [u32; 4]`) so that k in 2..=16 is supported; generic Myers
//! equality over the planes, generic canonicalization / unpack for any k, enumerate_starts for any k,
//! (k, w) asserts guaranteeing k^(2w-1) < 2^32 (KCRNCRT1 str_rank is u32), a wider SELFTEST, and
//! default partition counts for larger k. Also ports the optional precomputed successor table (env SUCC=1)
//! from targets/31_corner/corner_kary_csr (a copy of Frazier's solver with that speedup). The algorithm and the KCRNCRT1 format are unchanged.
//!
//! 1-step Balanced-Band Corner Automaton (`|sv - sh| <= 1`) low-memory solver for
//! k-ary Chvatal-Sankoff lower bounds (`k in 2..=16`, subject to `k^(2w-1) < 2^32`).
//!
//! State: canonical L-corner `(x, y, dv, dh)` of half-width `w` (total width `W = 2*w`)
//! with `sh - sv in {0, 1}`, canonicalized under `S_k x Z_2` (all alphabet permutations
//! and arm swap) plus two-sided `Lead1s` dead-letter erasure.
//!
//! Moves (all weight 1, branching factor strictly `k`):
//!   * If `sv == sh`: choice of `DOWN` (reward `dv0`) or `RIGHT` (reward `dh0`).
//!   * If `sh == sv + 1`: forced `RIGHT` (reward `dh0`), keeping `sh' - sv' = 1 - dh0 in {0, 1}`.
//!
//! Every certificate is a literal 1-step `CornerCert`: for every state `s` in the set,
//!   `k * (u(s) + R) <= k * S * rew + sum_{b=0}^{k-1} u(succ(s, b))`
//! with `0 <= u(s) <= K`, which directly certifies `gamma_k >= R / S` (no factor of 2).
//!
//! Storage (`~4.6 B / state` at `VBITS = 24`):
//!   * Bucket key = `arm_rank(dv, dh)` in `0..C(2w+1, w)` (<= 92,378 buckets for w <= 9).
//!   * Inside each bucket, items are base-`k` ranks of the active (non-dead) letters after
//!     `S_k` first-appearance canonicalization (first active letter is always 0 and omitted).
//!   * Per-bucket Elias-Fano index (`~1.5-1.8 B/state`, O(1) lookup).
//!   * Bit-packed `VBITS`-bit potentials (`3.0 B/state` at `VBITS = 24`) with per-`(sv, diff)` offsets.
//!
//! Usage:
//!   corner-kary K W_HALF [LOG2_S=30] [TOL=1e-8]
//!
//! Env vars:
//!   THREADS=n      thread count (default: all)
//!   VBITS=w        value bits, 16..=32 (default: 24)
//!   MAXIT=n        max sweeps per invocation (default: 400)
//!   WORK_DIR=dir   scratch directory for partitioned BFS (default: /tmp/ckary_bfs_k{k}_w{w})
//!   PARTS=p        power-of-two BFS partitions (default: auto)
//!   INDEX=file     load/save Elias-Fano index
//!   CKPT=file      resume/save potential checkpoint
//!   CERT=file      write compact self-contained `.kcert` for independent `corner_kary_checker`
//!   COUNT_ONLY=1   stop after BFS + building index
//!   SELFTEST=1     run built-in unit tests and exit

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const INDEX_MAGIC: u64 = 0x4b43524e_49445831; // "KCRNIDX1"
const CKPT_MAGIC: u64  = 0x4b43524e_434b5031; // "KCRNCKP1"
const CERT_MAGIC: u64  = 0x4b43524e_43525431; // "KCRNCRT1" (u32 str_rank)
const CERT2_MAGIC: u64 = 0x4b43524e_43525432; // "KCRNCRT2" (u64 str_rank)
/// Internal state key = (arm_rank << SR_BITS) | str_rank.  str_rank < 2^SR_BITS, arm_rank < 2^16.
const SR_BITS: u32 = 48;
const SR_MASK: u64 = (1u64 << SR_BITS) - 1;

fn threads() -> usize {
    std::env::var("THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
        .max(1)
}

fn par_chunks<T: Send>(n: usize, grain: usize, f: impl Fn(usize, usize) -> T + Sync) -> Vec<T> {
    let nt = threads();
    let chunk = grain.max(1);
    let next = AtomicU64::new(0);
    thread::scope(|s| {
        let mut hs = Vec::with_capacity(nt);
        for _ in 0..nt {
            let next = &next;
            let f = &f;
            hs.push(s.spawn(move || {
                let mut out = Vec::new();
                loop {
                    let lo = next.fetch_add(chunk as u64, Relaxed) as usize;
                    if lo >= n { break; }
                    let hi = (lo + chunk).min(n);
                    out.push(f(lo, hi));
                }
                out
            }));
        }
        let mut all = Vec::new();
        for h in hs { all.extend(h.join().unwrap()); }
        all
    })
}

fn peak_rss_kb() -> u64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
        })
        .unwrap_or(0)
}

/// Truncated decimal string of `R / S` (9 decimal places).
fn rate_str(r: i64, s: i64) -> String {
    let sign = if r < 0 { "-" } else { "" };
    let q = (r.unsigned_abs() as u128 * 1_000_000_000u128) / (s as u128);
    format!("{sign}{}.{:09}", q / 1_000_000_000, q % 1_000_000_000)
}

fn write_atomic(path: &str, body: impl FnOnce(&mut BufWriter<File>)) {
    let tmp = format!("{path}.tmp");
    let mut f = BufWriter::with_capacity(1 << 22, File::create(&tmp).unwrap());
    body(&mut f);
    f.flush().unwrap();
    f.into_inner().unwrap().sync_all().unwrap();
    fs::rename(&tmp, path).unwrap();
}

// ============================================================================
// Geometry, Bit-Parallel k-ary LCS, S_k x Z_2 + Lead1s Canonicalization
// ============================================================================

struct ArmInfo {
    dv: u16,
    dh: u16,
    diff: u8, // sh - sv in {0, 1}
    lx: u8,   // leading 1s count in dv
    ly: u8,   // leading 1s count in dh
    off_idx: u8, // 2*sv + diff in 0..=2w
}

/// Letter bitplanes: plane `p` holds bit `p` of every letter (position i at bit i).
type Pl = [u32; 4];

struct Geo {
    k: u32,
    sr_wide: bool,
    np: u32, // number of bitplanes needed for k letters
    w: u32,
    mask: u32,
    m_arms: u32,
    arms: Vec<ArmInfo>,
    // Lookup arm_rank from (dv, dh) with sh - sv in {0, 1}
    // arm_rank_tbl[(dv << w) | dh] = rank or u32::MAX
    arm_rank_tbl: Vec<u32>,
    lead1s: Vec<u8>,
    pop: Vec<u8>,
}

impl Geo {
    fn new(k: u32, w: u32) -> Self {
        assert!((2..=16).contains(&k), "k must be in 2..=16");
        assert!((2..=12).contains(&w), "w must be in 2..=12");
        // KCRNCRT1 stores str_rank as u32: base-k number with 2w-1 digits must fit.
        let mut lim: u64 = 1;
        for _ in 0..(2 * w - 1) { lim = lim.saturating_mul(k as u64); }
        assert!(lim <= (1u64 << SR_BITS), "k^(2w-1) = {lim} exceeds 2^{SR_BITS}: (k={k}, w={w}) not supported");
        let sr_wide = lim > (1u64 << 32); // needs KCRNCRT2 (u64 str_rank) certificates
        let np = 32 - (k - 1).leading_zeros();
        let n = 1usize << w;
        let mask = (1u32 << w) - 1;
        let mut pop = vec![0u8; n];
        let mut lead1s = vec![0u8; n];
        let mut by_pop = vec![Vec::<u16>::new(); (w + 1) as usize];
        for d in 0..n {
            let p = d.count_ones() as usize;
            pop[d] = p as u8;
            let inv = (!(d as u32)) & (mask | (mask + 1));
            lead1s[d] = inv.trailing_zeros() as u8;
            by_pop[p].push(d as u16);
        }
        let mut arms = Vec::new();
        let mut arm_rank_tbl = vec![u32::MAX; n * n];
        // Group by (sv, diff) so bucket indices are nicely ordered
        for sv in 0..=(w as usize) {
            // diff = 0 (sv == sh)
            for &dv in &by_pop[sv] {
                for &dh in &by_pop[sv] {
                    let ar = arms.len() as u32;
                    arm_rank_tbl[((dv as usize) << w) | (dh as usize)] = ar;
                    arms.push(ArmInfo {
                        dv,
                        dh,
                        diff: 0,
                        lx: lead1s[dv as usize],
                        ly: lead1s[dh as usize],
                        off_idx: (2 * sv) as u8,
                    });
                }
            }
            // diff = 1 (sh == sv + 1)
            if sv < w as usize {
                for &dv in &by_pop[sv] {
                    for &dh in &by_pop[sv + 1] {
                        let ar = arms.len() as u32;
                        arm_rank_tbl[((dv as usize) << w) | (dh as usize)] = ar;
                        arms.push(ArmInfo {
                            dv,
                            dh,
                            diff: 1,
                            lx: lead1s[dv as usize],
                            ly: lead1s[dh as usize],
                            off_idx: (2 * sv + 1) as u8,
                        });
                    }
                }
            }
        }
        let m_arms = arms.len() as u32;
        assert!(m_arms < (1u32 << 16), "too many arm buckets for 16-bit arm_rank in key");
        Geo { k, sr_wide, np, w, mask, m_arms, arms, arm_rank_tbl, lead1s, pop }
    }

    #[inline(always)]
    fn arm_rank(&self, dv: u32, dh: u32) -> u32 {
        unsafe { *self.arm_rank_tbl.get_unchecked(((dv as usize) << self.w) | (dh as usize)) }
    }

    /// Bit-parallel Myers LCS DP row update for 2-bitplane word `(t_lo, t_hi)`.
    /// Letter `b in 0..k` has bit 0 = `b & 1`, bit 1 = `(b >> 1) & 1`.
    #[inline(always)]
    fn row_step(&self, letter: u32, t: &Pl, d: u32) -> (u32, u32) {
        let mut eq = self.mask;
        for p in 0..self.np as usize {
            eq &= if ((letter >> p) & 1) != 0 { t[p] } else { !t[p] };
        }
        let v = (!d) & self.mask;
        let x = v & eq;
        let y = v + x;
        let new_v = (y | (v - x)) & self.mask;
        let new_d = (!new_v) & self.mask;
        let dc = (y >> self.w) & 1;
        (new_d, dc)
    }

    /// Canonicalize active letters of `(x, y)` bitplanes given `(lx, ly)` under `S_k`
    /// and encode in base `k` (omitting the first active letter, which is always 0).
    #[inline(always)]
    fn canon_str_rank(&self, x: &Pl, y: &Pl, lx: u32, ly: u32) -> u64 {
        let w = self.w;
        let k = self.k;
        let np = self.np as usize;
        let mut map = [255u32; 16];
        let mut nxt = 0u32;
        let mut val = 0u64;
        let mut first = true;
        for i in lx..w {
            let mut c = 0u32;
            for p in 0..np { c |= ((x[p] >> i) & 1) << p; }
            let mut m = unsafe { *map.get_unchecked(c as usize) };
            if m == 255 {
                m = nxt;
                unsafe { *map.get_unchecked_mut(c as usize) = m; }
                nxt += 1;
            }
            if first {
                first = false;
            } else {
                val = val * (k as u64) + (m as u64);
            }
        }
        for j in ly..w {
            let mut c = 0u32;
            for p in 0..np { c |= ((y[p] >> j) & 1) << p; }
            let mut m = unsafe { *map.get_unchecked(c as usize) };
            if m == 255 {
                m = nxt;
                unsafe { *map.get_unchecked_mut(c as usize) = m; }
                nxt += 1;
            }
            if first {
                first = false;
            } else {
                val = val * (k as u64) + (m as u64);
            }
        }
        val
    }

    /// Canonical `(arm_rank, str_rank)` under `S_k x Z_2` + two-sided `Lead1s`,
    /// assuming `|pop(dv) - pop(dh)| <= 1`.
    #[inline(always)]
    fn pack_canon(&self, x: &Pl, y: &Pl, dv: u32, dh: u32) -> (u32, u64) {
        let sv = unsafe { *self.pop.get_unchecked(dv as usize) };
        let sh = unsafe { *self.pop.get_unchecked(dh as usize) };
        if sv < sh {
            let ar = self.arm_rank(dv, dh);
            let lx = unsafe { *self.lead1s.get_unchecked(dv as usize) } as u32;
            let ly = unsafe { *self.lead1s.get_unchecked(dh as usize) } as u32;
            let sr = self.canon_str_rank(x, y, lx, ly);
            (ar, sr)
        } else if sv > sh {
            let ar = self.arm_rank(dh, dv);
            let lx = unsafe { *self.lead1s.get_unchecked(dh as usize) } as u32;
            let ly = unsafe { *self.lead1s.get_unchecked(dv as usize) } as u32;
            let sr = self.canon_str_rank(y, x, lx, ly);
            (ar, sr)
        } else {
            let ar_a = self.arm_rank(dv, dh);
            let lx_a = unsafe { *self.lead1s.get_unchecked(dv as usize) } as u32;
            let ly_a = unsafe { *self.lead1s.get_unchecked(dh as usize) } as u32;
            let sr_a = self.canon_str_rank(x, y, lx_a, ly_a);
            let ka = ((ar_a as u64) << SR_BITS) | sr_a;

            let ar_b = self.arm_rank(dh, dv);
            let sr_b = self.canon_str_rank(y, x, ly_a, lx_a);
            let kb = ((ar_b as u64) << SR_BITS) | sr_b;

            if ka <= kb { (ar_a, sr_a) } else { (ar_b, sr_b) }
        }
    }

    /// Unpack `str_rank` for bucket `ar` into bitplanes `(x, y)`.
    #[inline(always)]
    fn unpack_str(&self, sr: u64, lx: u32, ly: u32) -> (Pl, Pl) {
        let w = self.w;
        let k = self.k;
        let np = self.np as usize;
        let nx = w - lx;
        let ny = w - ly;
        let m = nx + ny;
        let mut x: Pl = [0; 4];
        let mut y: Pl = [0; 4];
        if m == 0 {
            return (x, y);
        }
        let mut rem = sr;
        // Digits were pushed in order x[lx..w-1], y[ly..w-1], omitting index 0 (which is 0).
        // Extract in reverse order: y[w-1..ly], then x[w-1..lx], stopping before index 0.
        let mut left = m - 1;
        let pow2 = k.is_power_of_two();
        let sh = k.trailing_zeros();
        let km = (k - 1) as u64;
        let k64 = k as u64;
        for j in (ly..w).rev() {
            if left == 0 { break; }
            let c: u32;
            if pow2 { c = (rem & km) as u32; rem >>= sh; } else { let q = rem / k64; c = (rem - q * k64) as u32; rem = q; }
            left -= 1;
            for p in 0..np { y[p] |= ((c >> p) & 1) << j; }
        }
        for i in (lx..w).rev() {
            if left == 0 { break; }
            let c: u32;
            if pow2 { c = (rem & km) as u32; rem >>= sh; } else { let q = rem / k64; c = (rem - q * k64) as u32; rem = q; }
            left -= 1;
            for p in 0..np { x[p] |= ((c >> p) & 1) << i; }
        }
        (x, y)
    }

    /// Execute `DOWN` (mv = 0) or `RIGHT` (mv = 1) for fresh letter `b in 0..k`.
    /// Returns `(rew, succ_ar, succ_sr)`.
    #[inline(always)]
    fn step_one(
        &self,
        x: &Pl,
        y: &Pl,
        dv: u32,
        dh: u32,
        mv: usize,
        b: u32,
    ) -> (u32, u32, u64) {
        let w1 = self.w - 1;
        if mv == 0 {
            let rew = dv & 1;
            let (ndh, dc) = self.row_step(b, y, dh);
            let ndv = (dv >> 1) | (dc << w1);
            let mut nx: Pl = [0; 4];
            for p in 0..self.np as usize { nx[p] = (x[p] >> 1) | (((b >> p) & 1) << w1); }
            let (ar, sr) = self.pack_canon(&nx, y, ndv, ndh);
            (rew, ar, sr)
        } else {
            let rew = dh & 1;
            let (ndv, dc) = self.row_step(b, x, dv);
            let ndh = (dh >> 1) | (dc << w1);
            let mut ny: Pl = [0; 4];
            for p in 0..self.np as usize { ny[p] = (y[p] >> 1) | (((b >> p) & 1) << w1); }
            let (ar, sr) = self.pack_canon(x, &ny, ndv, ndh);
            (rew, ar, sr)
        }
    }
}

// ============================================================================
// Per-Bucket Elias-Fano Index (`~1.5-1.8 B / state`, O(1) lookup)
// ============================================================================

#[inline(always)]
fn select_bit_in_word(word: u64, k: u32) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    unsafe {
        let bit = std::arch::x86_64::_pdep_u64(1u64 << k, word);
        return bit.trailing_zeros();
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let (mut w, mut rem) = (word, k);
        while rem > 0 {
            w &= w - 1;
            rem -= 1;
        }
        w.trailing_zeros()
    }
}

struct BucketEf {
    n: u64,
    base_slot: u64,
    l: u8,
    hi_bits: Vec<u64>,
    sel0: Vec<u32>, // bit position of (64*q)-th zero in hi_bits
    lo_bits: Vec<u64>,
}

impl BucketEf {
    fn empty(base_slot: u64) -> Self {
        BucketEf { n: 0, base_slot, l: 0, hi_bits: Vec::new(), sel0: Vec::new(), lo_bits: Vec::new() }
    }

    fn build(base_slot: u64, vals: &[u64]) -> Self {
        let n = vals.len() as u64;
        if n == 0 {
            return Self::empty(base_slot);
        }
        let max_v = *vals.last().unwrap();
        let u_size = max_v + 1;
        let l = if u_size > n {
            (63 - (u_size / n).leading_zeros()).min(62) as u8
        } else {
            0u8
        };
        let l_u32 = l as u32;
        let l_mask = if l_u32 == 0 { 0u64 } else { (1u64 << l_u32) - 1 };
        let max_hi = (max_v >> l_u32) + 1;
        let total_hi_bits = (n + max_hi + 1) as usize;
        let mut hi_bits = vec![0u64; total_hi_bits.div_ceil(64) + 1];
        let lo_total_bits = (n as usize) * (l as usize);
        let mut lo_bits = vec![0u64; lo_total_bits.div_ceil(64) + 1];

        for (i, &v) in vals.iter().enumerate() {
            let vu = v as u64;
            let hi = vu >> l_u32;
            let pos = (i as u64 + hi) as usize;
            hi_bits[pos >> 6] |= 1u64 << (pos & 63);
            if l_u32 > 0 {
                let lo = vu & l_mask;
                let bit = i * (l as usize);
                let w = bit >> 6;
                let off = bit & 63;
                lo_bits[w] |= lo << off;
                if off + (l as usize) > 64 {
                    lo_bits[w + 1] |= lo >> (64 - off);
                }
            }
        }
        // Build sel0: bit position of (64*q)-th zero in hi_bits
        let mut sel0 = Vec::with_capacity((max_hi as usize / 64) + 2);
        let mut zeros_seen = 0u64;
        let mut next_target = 0u64;
        for (wi, &word) in hi_bits.iter().enumerate() {
            let inv = !word;
            let z = inv.count_ones() as u64;
            while next_target < zeros_seen + z {
                let rem = (next_target - zeros_seen) as u32;
                let bit = select_bit_in_word(inv, rem);
                sel0.push((wi as u32) * 64 + bit);
                next_target += 64;
            }
            zeros_seen += z;
            if zeros_seen > max_hi {
                break;
            }
        }
        BucketEf { n, base_slot, l, hi_bits, sel0, lo_bits }
    }

    #[inline(always)]
    fn get_lo(&self, idx: u64) -> u64 {
        let l = self.l as usize;
        if l == 0 { return 0; }
        let bit = (idx as usize) * l;
        let w = bit >> 6;
        let off = bit & 63;
        let lo_mask = (1u64 << l) - 1;
        let v = unsafe { *self.lo_bits.get_unchecked(w) } >> off;
        if off + l <= 64 {
            v & lo_mask
        } else {
            let v2 = unsafe { *self.lo_bits.get_unchecked(w + 1) } << (64 - off);
            (v | v2) & lo_mask
        }
    }

    #[inline(always)]
    fn select0(&self, k: u64) -> u64 {
        let q = (k >> 6) as usize;
        let mut rem = (k & 63) as u32;
        let start_bit = unsafe { *self.sel0.get_unchecked(q) } as usize;
        if rem == 0 { return start_bit as u64; }
        let mut wi = start_bit >> 6;
        let bit_off = start_bit & 63;
        let first_inv = (!unsafe { *self.hi_bits.get_unchecked(wi) }) & (!0u64 << bit_off);
        let c0 = first_inv.count_ones();
        if rem < c0 {
            return (wi as u64) * 64 + select_bit_in_word(first_inv, rem) as u64;
        }
        rem -= c0;
        wi += 1;
        loop {
            let inv = !unsafe { *self.hi_bits.get_unchecked(wi) };
            let c = inv.count_ones();
            if rem < c {
                return (wi as u64) * 64 + select_bit_in_word(inv, rem) as u64;
            }
            rem -= c;
            wi += 1;
        }
    }

    #[inline(always)]
    fn find(&self, target: u64) -> Option<u64> {
        if self.n == 0 { return None; }
        let l = self.l as u32;
        let hi = target >> l;
        let q = (hi >> 6) as usize;
        if q >= self.sel0.len() { return None; }
        let start_pos = if hi == 0 { 0u64 } else { self.select0(hi - 1) + 1 };
        let mut idx = start_pos - hi;
        if idx >= self.n { return None; }
        let t_lo = target & (if l == 0 { 0 } else { (1u64 << l) - 1 });

        let mut pos = start_pos as usize;
        loop {
            let word = unsafe { *self.hi_bits.get_unchecked(pos >> 6) };
            if ((word >> (pos & 63)) & 1) == 0 {
                return None;
            }
            let lo = self.get_lo(idx);
            if lo == t_lo {
                return Some(self.base_slot + idx);
            }
            if lo > t_lo {
                return None;
            }
            idx += 1;
            if idx >= self.n { return None; }
            pos += 1;
        }
    }

    #[inline(always)]
    fn iter(&self, mut f: impl FnMut(u64, u64)) {
        if self.n == 0 { return; }
        let l = self.l as u32;
        let mut idx = 0u64;
        let mut wi = 0usize;
        let mut word = self.hi_bits[0];
        while idx < self.n {
            while word == 0 {
                wi += 1;
                word = unsafe { *self.hi_bits.get_unchecked(wi) };
            }
            let tz = word.trailing_zeros() as u64;
            let pos = (wi as u64) * 64 + tz;
            let hi = pos - idx;
            let lo = self.get_lo(idx);
            let sr = (hi << l) | lo;
            f(self.base_slot + idx, sr);
            word &= word - 1;
            idx += 1;
        }
    }

    fn mem_bytes(&self) -> usize {
        self.hi_bits.len() * 8 + self.sel0.len() * 4 + self.lo_bits.len() * 8
    }
}

struct KaryIndex {
    k: u32,
    w: u32,
    n: u64,
    buckets: Vec<BucketEf>,
}

impl KaryIndex {
    #[inline(always)]
    fn find(&self, ar: u32, sr: u64) -> Option<u64> {
        unsafe { self.buckets.get_unchecked(ar as usize) }.find(sr)
    }

    fn mem_bytes(&self) -> usize {
        let mut s = self.buckets.len() * std::mem::size_of::<BucketEf>();
        for b in &self.buckets { s += b.mem_bytes(); }
        s
    }

    fn save(&self, path: &str) {
        write_atomic(path, |f| {
            f.write_all(&INDEX_MAGIC.to_le_bytes()).unwrap();
            f.write_all(&self.k.to_le_bytes()).unwrap();
            f.write_all(&self.w.to_le_bytes()).unwrap();
            f.write_all(&self.n.to_le_bytes()).unwrap();
            let nb = self.buckets.len() as u32;
            f.write_all(&nb.to_le_bytes()).unwrap();
            for b in &self.buckets {
                f.write_all(&b.n.to_le_bytes()).unwrap();
                f.write_all(&b.base_slot.to_le_bytes()).unwrap();
                f.write_all(&[b.l]).unwrap();
                f.write_all(&(b.hi_bits.len() as u64).to_le_bytes()).unwrap();
                f.write_all(&(b.sel0.len() as u64).to_le_bytes()).unwrap();
                f.write_all(&(b.lo_bits.len() as u64).to_le_bytes()).unwrap();
                if !b.hi_bits.is_empty() {
                    let bytes = unsafe {
                        std::slice::from_raw_parts(b.hi_bits.as_ptr() as *const u8, b.hi_bits.len() * 8)
                    };
                    f.write_all(bytes).unwrap();
                }
                if !b.sel0.is_empty() {
                    let bytes = unsafe {
                        std::slice::from_raw_parts(b.sel0.as_ptr() as *const u8, b.sel0.len() * 4)
                    };
                    f.write_all(bytes).unwrap();
                }
                if !b.lo_bits.is_empty() {
                    let bytes = unsafe {
                        std::slice::from_raw_parts(b.lo_bits.as_ptr() as *const u8, b.lo_bits.len() * 8)
                    };
                    f.write_all(bytes).unwrap();
                }
            }
        });
    }

    fn load(path: &str, expect_k: u32, expect_w: u32) -> Self {
        let mut f = BufReader::with_capacity(1 << 22, File::open(path).unwrap());
        let mut b8 = [0u8; 8];
        let mut b4 = [0u8; 4];
        let mut b1 = [0u8; 1];
        f.read_exact(&mut b8).unwrap();
        assert_eq!(u64::from_le_bytes(b8), INDEX_MAGIC, "bad index magic");
        f.read_exact(&mut b4).unwrap();
        assert_eq!(u32::from_le_bytes(b4), expect_k, "index k mismatch");
        f.read_exact(&mut b4).unwrap();
        assert_eq!(u32::from_le_bytes(b4), expect_w, "index w mismatch");
        f.read_exact(&mut b8).unwrap();
        let n = u64::from_le_bytes(b8);
        f.read_exact(&mut b4).unwrap();
        let nb = u32::from_le_bytes(b4) as usize;
        let mut buckets = Vec::with_capacity(nb);
        for _ in 0..nb {
            f.read_exact(&mut b8).unwrap();
            let bn = u64::from_le_bytes(b8);
            f.read_exact(&mut b8).unwrap();
            let base_slot = u64::from_le_bytes(b8);
            f.read_exact(&mut b1).unwrap();
            let l = b1[0];
            f.read_exact(&mut b8).unwrap();
            let hl = u64::from_le_bytes(b8) as usize;
            f.read_exact(&mut b8).unwrap();
            let sl = u64::from_le_bytes(b8) as usize;
            f.read_exact(&mut b8).unwrap();
            let ll = u64::from_le_bytes(b8) as usize;
            let mut hi_bits = vec![0u64; hl];
            if hl > 0 {
                let bytes = unsafe { std::slice::from_raw_parts_mut(hi_bits.as_mut_ptr() as *mut u8, hl * 8) };
                f.read_exact(bytes).unwrap();
            }
            let mut sel0 = vec![0u32; sl];
            if sl > 0 {
                let bytes = unsafe { std::slice::from_raw_parts_mut(sel0.as_mut_ptr() as *mut u8, sl * 4) };
                f.read_exact(bytes).unwrap();
            }
            let mut lo_bits = vec![0u64; ll];
            if ll > 0 {
                let bytes = unsafe { std::slice::from_raw_parts_mut(lo_bits.as_mut_ptr() as *mut u8, ll * 8) };
                f.read_exact(bytes).unwrap();
            }
            buckets.push(BucketEf { n: bn, base_slot, l, hi_bits, sel0, lo_bits });
        }
        KaryIndex { k: expect_k, w: expect_w, n, buckets }
    }
}

// ============================================================================
// Partitioned External BFS (with streaming tail filter)
// ============================================================================

fn read_u64_file(path: &str) -> Vec<u64> {
    let mut f = File::open(path).unwrap();
    let len = f.metadata().unwrap().len() as usize;
    assert_eq!(len % 8, 0);
    let mut v = vec![0u64; len / 8];
    if len > 0 {
        let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len) };
        f.read_exact(bytes).unwrap();
    }
    v
}

fn write_u64_file(path: &str, v: &[u64]) {
    let mut f = BufWriter::with_capacity(1 << 20, File::create(path).unwrap());
    if !v.is_empty() {
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) };
        f.write_all(bytes).unwrap();
    }
    f.flush().unwrap();
}

fn enumerate_starts(g: &Geo) -> Vec<u64> {
    // All (x, y, 0, 0) for x, y in {0..k-1}^w, canonicalized under S_k x Z_2.
    // Since dv = dh = 0, lx = ly = 0, ar = arm_rank(0, 0) = 0.
    // Note: first letter of x is canonicalized to 0 in orientation A; enumerate all words of length w
    // with x[0] = 0? Careful: swap orientation B puts y[0] first! Enumerating all (x, y) with
    // canonicalized x (first letter 0, first non-0 is 1, etc.) covers all orbits of (x, y) under S_k!
    let k = g.k;
    let w = g.w;
    let np = g.np as usize;
    let mut x_words: Vec<(Pl, u32)> = vec![([0; 4], 0)]; // (planes, next_unused_symbol)
    for i in 0..w {
        let mut nxt = Vec::with_capacity(x_words.len() * (k as usize));
        for &(pl, used) in &x_words {
            let lim = (used + 1).min(k);
            for c in 0..lim {
                let mut n = pl;
                for p in 0..np { n[p] |= ((c >> p) & 1) << i; }
                nxt.push((n, used.max(c + 1)));
            }
        }
        x_words = nxt;
    }
    let mut y_words: Vec<Pl> = vec![[0; 4]];
    for j in 0..w {
        let mut nxt = Vec::with_capacity(y_words.len() * (k as usize));
        for pl in &y_words {
            for c in 0..k {
                let mut n = *pl;
                for p in 0..np { n[p] |= ((c >> p) & 1) << j; }
                nxt.push(n);
            }
        }
        y_words = nxt;
    }
    let ar0 = g.arm_rank(0, 0);
    let parts = par_chunks(x_words.len(), 64, |lo_i, hi_i| {
        let mut out = Vec::new();
        for (xp, _) in &x_words[lo_i..hi_i] {
            for yp in &y_words {
                let (ar, sr) = g.pack_canon(xp, yp, 0, 0);
                debug_assert_eq!(ar, ar0);
                out.push(((ar as u64) << SR_BITS) | sr);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    });
    let mut all = Vec::new();
    for p in parts { all.extend_from_slice(&p); }
    all.sort_unstable();
    all.dedup();
    all
}

fn bfs_build_index(g: &Geo, work_dir: &str, n_parts: usize) -> KaryIndex {
    let t0 = Instant::now();
    fs::create_dir_all(work_dir).unwrap();
    assert!(n_parts.is_power_of_two() && n_parts >= 1);
    let m_arms = g.m_arms as usize;

    // Partition by `ar * n_parts / m_arms` so each partition holds a contiguous range of `arm_rank`!
    let part_of_ar = |ar: u32| -> usize {
        ((ar as usize) * n_parts) / m_arms
    };

    let seen_path = |p: usize| format!("{work_dir}/seen_{p:03}.bin");
    let front_path = |p: usize| format!("{work_dir}/front_{p:03}.bin");
    let inbox_path = |p: usize| format!("{work_dir}/inbox_{p:03}.bin");

    let starts = enumerate_starts(g);
    let n_start = starts.len() as u64;
    let mut init_parts: Vec<Vec<u64>> = vec![Vec::new(); n_parts];
    for &key in &starts {
        let ar = (key >> SR_BITS) as u32;
        init_parts[part_of_ar(ar)].push(key);
    }
    for p in 0..n_parts {
        init_parts[p].sort_unstable();
        init_parts[p].dedup();
        write_u64_file(&seen_path(p), &init_parts[p]);
        write_u64_file(&front_path(p), &init_parts[p]);
    }
    let seen_lens: Vec<AtomicU64> = (0..n_parts)
        .map(|p| AtomicU64::new(init_parts[p].len() as u64))
        .collect();
    let tails: Vec<Mutex<Vec<u64>>> = (0..n_parts).map(|_| Mutex::new(Vec::new())).collect();

    eprintln!(
        "BFS k={} w={} (W={}): {} start states, {} arm buckets, {} partitions",
        g.k, g.w, 2 * g.w, n_start, m_arms, n_parts
    );

    let mut total = n_start;
    let mut front_total = n_start;
    let mut level = 0usize;
    let nt = threads();

    while front_total > 0 {
        level += 1;
        let tl = Instant::now();
        // Prepare inbox files
        let inboxes: Vec<Mutex<BufWriter<File>>> = (0..n_parts)
            .map(|p| Mutex::new(BufWriter::with_capacity(1 << 18, File::create(inbox_path(p)).unwrap())))
            .collect();

        // Expand frontier partitions in parallel
        let next_p = AtomicU64::new(0);
        thread::scope(|s| {
            for _ in 0..nt {
                let next_p = &next_p;
                let inboxes = &inboxes;
                s.spawn(move || {
                    let mut local: Vec<Vec<u64>> = vec![Vec::new(); n_parts];
                    let flush_local = |local: &mut [Vec<u64>]| {
                        for p in 0..n_parts {
                            if !local[p].is_empty() {
                                local[p].sort_unstable();
                                local[p].dedup();
                                let mut w = inboxes[p].lock().unwrap();
                                let bytes = unsafe {
                                    std::slice::from_raw_parts(
                                        local[p].as_ptr() as *const u8,
                                        local[p].len() * 8,
                                    )
                                };
                                w.write_all(bytes).unwrap();
                                local[p].clear();
                            }
                        }
                    };
                    loop {
                        let p = next_p.fetch_add(1, Relaxed) as usize;
                        if p >= n_parts { break; }
                        let front = read_u64_file(&front_path(p));
                        if front.is_empty() { continue; }
                        for &key in &front {
                            let ar = (key >> SR_BITS) as u32;
                            let sr = key & SR_MASK;
                            let info = &g.arms[ar as usize];
                            let (xp, yp) = g.unpack_str(sr, info.lx as u32, info.ly as u32);
                            let dv = info.dv as u32;
                            let dh = info.dh as u32;
                            // If diff == 0 (sv == sh): both DOWN and RIGHT; if diff == 1 (sh == sv + 1): only RIGHT
                            if info.diff == 0 {
                                for b in 0..g.k {
                                    let (_, nar, nsr) = g.step_one(&xp, &yp, dv, dh, 0, b);
                                    let nk = ((nar as u64) << SR_BITS) | nsr;
                                    let dp = part_of_ar(nar);
                                    local[dp].push(nk);
                                }
                            }
                            for b in 0..g.k {
                                let (_, nar, nsr) = g.step_one(&xp, &yp, dv, dh, 1, b);
                                let nk = ((nar as u64) << SR_BITS) | nsr;
                                let dp = part_of_ar(nar);
                                local[dp].push(nk);
                            }
                            if local[0].len() > 1_000_000 {
                                flush_local(&mut local);
                            }
                        }
                        let sum_len: usize = local.iter().map(|v| v.len()).sum();
                        if sum_len > 2_000_000 {
                            flush_local(&mut local);
                        }
                    }
                    flush_local(&mut local);
                });
            }
        });
        for m in inboxes {
            let mut w = m.into_inner().unwrap();
            w.flush().unwrap();
        }

        // Deduplicate inbox against seen + tail
        let added = AtomicU64::new(0);
        let next_m = AtomicU64::new(0);
        thread::scope(|s| {
            for _ in 0..nt {
                let next_m = &next_m;
                let added = &added;
                let seen_lens = &seen_lens;
                let tails = &tails;
                s.spawn(move || {
                    loop {
                        let p = next_m.fetch_add(1, Relaxed) as usize;
                        if p >= n_parts { break; }
                        let mut cand = read_u64_file(&inbox_path(p));
                        if cand.is_empty() {
                            write_u64_file(&front_path(p), &[]);
                            continue;
                        }
                        cand.sort_unstable();
                        cand.dedup();

                        let mut tail = tails[p].lock().unwrap();
                        let slen = seen_lens[p].load(Relaxed) as usize;

                        // Streaming read-only tail filter when candidates are small relative to seen
                        if slen > 65536 && cand.len() * 8 < slen && tail.len() * 4 < slen {
                            // First filter cand against sorted tail
                            let mut rem = Vec::new();
                            let (mut ci, mut ti) = (0usize, 0usize);
                            while ci < cand.len() && ti < tail.len() {
                                if cand[ci] < tail[ti] { rem.push(cand[ci]); ci += 1; }
                                else if cand[ci] == tail[ti] { ci += 1; ti += 1; }
                                else { ti += 1; }
                            }
                            if ci < cand.len() { rem.extend_from_slice(&cand[ci..]); }
                            drop(cand);

                            let mut new_front = Vec::new();
                            if !rem.is_empty() {
                                let mut sf = File::open(&seen_path(p)).unwrap();
                                let mut chunk = vec![0u64; 1 << 16];
                                let mut left = slen;
                                let mut ri = 0usize;
                                while left > 0 && ri < rem.len() {
                                    let take = left.min(chunk.len());
                                    let bytes = unsafe {
                                        std::slice::from_raw_parts_mut(chunk.as_mut_ptr() as *mut u8, take * 8)
                                    };
                                    sf.read_exact(bytes).unwrap();
                                    left -= take;
                                    let mut si = 0usize;
                                    while ri < rem.len() && si < take {
                                        if rem[ri] < chunk[si] { new_front.push(rem[ri]); ri += 1; }
                                        else if rem[ri] == chunk[si] { ri += 1; si += 1; }
                                        else { si += 1; }
                                    }
                                }
                                if ri < rem.len() { new_front.extend_from_slice(&rem[ri..]); }
                            }
                            if new_front.is_empty() {
                                write_u64_file(&front_path(p), &[]);
                            } else {
                                added.fetch_add(new_front.len() as u64, Relaxed);
                                write_u64_file(&front_path(p), &new_front);
                                tail.extend_from_slice(&new_front);
                                tail.sort_unstable();
                            }
                            continue;
                        }

                        // Full merge path
                        let mut seen = read_u64_file(&seen_path(p));
                        let absorbed_tail = !tail.is_empty();
                        if absorbed_tail {
                            let mut comb = Vec::with_capacity(seen.len() + tail.len());
                            let (mut a, mut b) = (0usize, 0usize);
                            while a < seen.len() && b < tail.len() {
                                if seen[a] < tail[b] { comb.push(seen[a]); a += 1; }
                                else { comb.push(tail[b]); b += 1; }
                            }
                            comb.extend_from_slice(&seen[a..]);
                            comb.extend_from_slice(&tail[b..]);
                            seen = comb;
                            tail.clear();
                        }

                        let mut new_front = Vec::new();
                        let (mut i, mut j) = (0usize, 0usize);
                        while i < cand.len() && j < seen.len() {
                            if cand[i] < seen[j] { new_front.push(cand[i]); i += 1; }
                            else if cand[i] == seen[j] { i += 1; j += 1; }
                            else { j += 1; }
                        }
                        if i < cand.len() { new_front.extend_from_slice(&cand[i..]); }
                        drop(cand);

                        if new_front.is_empty() {
                            write_u64_file(&front_path(p), &[]);
                            if absorbed_tail {
                                seen_lens[p].store(seen.len() as u64, Relaxed);
                                write_u64_file(&seen_path(p), &seen);
                            }
                        } else {
                            added.fetch_add(new_front.len() as u64, Relaxed);
                            write_u64_file(&front_path(p), &new_front);
                            let mut merged = Vec::with_capacity(seen.len() + new_front.len());
                            let (mut a, mut b) = (0usize, 0usize);
                            while a < seen.len() && b < new_front.len() {
                                if seen[a] < new_front[b] { merged.push(seen[a]); a += 1; }
                                else { merged.push(new_front[b]); b += 1; }
                            }
                            merged.extend_from_slice(&seen[a..]);
                            merged.extend_from_slice(&new_front[b..]);
                            seen_lens[p].store(merged.len() as u64, Relaxed);
                            write_u64_file(&seen_path(p), &merged);
                        }
                    }
                });
            }
        });

        front_total = added.load(Relaxed);
        total += front_total;
        if level <= 20 || level % 5 == 0 || front_total == 0 {
            eprintln!(
                "  level {:2}: +{:<12} total={:<12} ({:.2}s, rss={:.2} GB)",
                level,
                front_total,
                total,
                tl.elapsed().as_secs_f64(),
                peak_rss_kb() as f64 / 1048576.0
            );
        }
    }

    // Absorb any unmerged tails and build per-bucket Elias-Fano index!
    let t_ef = Instant::now();
    // First compute exact per-partition base slots
    let mut part_counts = vec![0u64; n_parts];
    for p in 0..n_parts {
        let t = tails[p].lock().unwrap();
        part_counts[p] = seen_lens[p].load(Relaxed) + t.len() as u64;
    }
    let mut part_base = vec![0u64; n_parts + 1];
    for p in 0..n_parts {
        part_base[p + 1] = part_base[p] + part_counts[p];
    }
    assert_eq!(part_base[n_parts], total);

    let buckets_mutex: Vec<Mutex<Option<BucketEf>>> =
        (0..m_arms).map(|_| Mutex::new(None)).collect();

    let next_b = AtomicU64::new(0);
    thread::scope(|s| {
        for _ in 0..nt {
            let next_b = &next_b;
            let tails = &tails;
            let buckets_mutex = &buckets_mutex;
            let part_base = &part_base;
            s.spawn(move || {
                loop {
                    let p = next_b.fetch_add(1, Relaxed) as usize;
                    if p >= n_parts { break; }
                    let mut seen = read_u64_file(&seen_path(p));
                    let mut tail = tails[p].lock().unwrap();
                    if !tail.is_empty() {
                        let mut comb = Vec::with_capacity(seen.len() + tail.len());
                        let (mut a, mut b) = (0usize, 0usize);
                        while a < seen.len() && b < tail.len() {
                            if seen[a] < tail[b] { comb.push(seen[a]); a += 1; }
                            else { comb.push(tail[b]); b += 1; }
                        }
                        comb.extend_from_slice(&seen[a..]);
                        comb.extend_from_slice(&tail[b..]);
                        seen = comb;
                        tail.clear();
                    }
                    drop(tail);
                    let mut slot = part_base[p];
                    let mut i = 0usize;
                    while i < seen.len() {
                        let ar = (seen[i] >> SR_BITS) as usize;
                        let mut j = i + 1;
                        while j < seen.len() && (seen[j] >> SR_BITS) as usize == ar {
                            j += 1;
                        }
                        let mut srs = Vec::with_capacity(j - i);
                        for &k in &seen[i..j] {
                            srs.push(k & SR_MASK);
                        }
                        let bef = BucketEf::build(slot, &srs);
                        *buckets_mutex[ar].lock().unwrap() = Some(bef);
                        slot += (j - i) as u64;
                        i = j;
                    }
                    let _ = fs::remove_file(seen_path(p));
                    let _ = fs::remove_file(front_path(p));
                    let _ = fs::remove_file(inbox_path(p));
                }
            });
        }
    });
    let _ = fs::remove_dir(work_dir);

    let mut cur_slot = 0u64;
    let mut buckets = Vec::with_capacity(m_arms);
    for ar in 0..m_arms {
        let b = buckets_mutex[ar].lock().unwrap().take().unwrap_or_else(|| BucketEf::empty(cur_slot));
        if b.n > 0 {
            assert_eq!(b.base_slot, cur_slot);
            cur_slot += b.n;
        }
        buckets.push(b);
    }
    assert_eq!(cur_slot, total);

    let idx = KaryIndex { k: g.k, w: g.w, n: total, buckets };
    eprintln!(
        "Index built in {:.2}s (total BFS+EF {:.2}s): {} states, EF mem={:.2} GB ({:.2} B/state), rss={:.2} GB",
        t_ef.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64(),
        idx.n,
        idx.mem_bytes() as f64 / 1073741824.0,
        idx.mem_bytes() as f64 / (idx.n.max(1) as f64),
        peak_rss_kb() as f64 / 1048576.0
    );
    idx
}

// ============================================================================
// Bit-Packed Potential Store (fast byte-aligned 24-bit path + generic path)
// ============================================================================

struct PackedVals {
    n: u64,
    vbits: u32,
    mask: u64,
    bytes: Box<[AtomicU8]>,
}

impl PackedVals {
    fn new(n: u64, vbits: u32) -> Self {
        assert!((16..=32).contains(&vbits));
        let total_bits = (n as usize) * (vbits as usize);
        let nbytes = total_bits.div_ceil(8) + 8;
        let raw = vec![0u8; nbytes].into_boxed_slice();
        // SAFETY: AtomicU8 has the exact same size, alignment, and bit validity as u8.
        let bytes = unsafe { Box::from_raw(Box::into_raw(raw) as *mut [AtomicU8]) };
        PackedVals {
            n,
            vbits,
            mask: if vbits == 32 { 0xFFFF_FFFF } else { (1u64 << vbits) - 1 },
            bytes,
        }
    }

    /// Borrow as `&[u8]` when no concurrent writers are active.
    unsafe fn as_bytes(&self) -> &[u8] {
        std::slice::from_raw_parts(self.bytes.as_ptr() as *const u8, self.bytes.len())
    }

    fn as_bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.bytes.as_mut_ptr() as *mut u8, self.bytes.len()) }
    }

    #[inline(always)]
    unsafe fn get(&self, idx: u64) -> u64 {
        if self.vbits == 24 {
            let b = (idx as usize) * 3;
            let b0 = self.bytes.get_unchecked(b).load(Relaxed) as u64;
            let b1 = self.bytes.get_unchecked(b + 1).load(Relaxed) as u64;
            let b2 = self.bytes.get_unchecked(b + 2).load(Relaxed) as u64;
            return b0 | (b1 << 8) | (b2 << 16);
        }
        let bit = (idx as usize) * (self.vbits as usize);
        let b0 = bit >> 3;
        let mut word = 0u64;
        for j in 0..5 {
            word |= (self.bytes.get_unchecked(b0 + j).load(Relaxed) as u64) << (8 * j);
        }
        (word >> (bit & 7)) & self.mask
    }

    #[inline(always)]
    unsafe fn set(&self, idx: u64, val: u64) {
        if self.vbits == 24 {
            let b = (idx as usize) * 3;
            self.bytes.get_unchecked(b).store(val as u8, Relaxed);
            self.bytes.get_unchecked(b + 1).store((val >> 8) as u8, Relaxed);
            self.bytes.get_unchecked(b + 2).store((val >> 16) as u8, Relaxed);
            return;
        }
        let bit = (idx as usize) * (self.vbits as usize);
        let b0 = bit >> 3;
        let sh = bit & 7;
        let m64 = self.mask << sh;
        let v64 = (val & self.mask) << sh;
        for j in 0..5 {
            let mb = (m64 >> (8 * j)) as u8;
            if mb == 0 { continue; }
            let vb = (v64 >> (8 * j)) as u8;
            let a = self.bytes.get_unchecked(b0 + j);
            if mb == 0xFF {
                a.store(vb, Relaxed);
            } else {
                let _ = a.fetch_update(Relaxed, Relaxed, |old| Some((old & !mb) | vb));
            }
        }
    }

    fn fill(&mut self, val: u64) {
        for i in 0..self.n {
            unsafe { self.set(i, val); }
        }
    }
}

#[derive(Clone)]
struct Pot {
    off: Vec<i64>, // length 2*w + 1, indexed by off_idx = 2*sv + diff
    m: i64,
}

// ============================================================================
// Solver: Gauss-Seidel VI + Refine + Repair + Exact Certification
// ============================================================================

const SUCC_NONE: u64 = (1u64 << 40) - 1;
const SLOT_BITS: u32 = 35;
const SLOT_MASK: u64 = (1u64 << SLOT_BITS) - 1;

/// Precomputed successor table: per bucket `ar`, stride `2k` (DOWN b=0..k-1, RIGHT b=0..k-1)
/// when `diff == 0`, else stride `k` (RIGHT only). Entry = slot | off_idx << 35 in 5 bytes.
struct SuccTable {
    ebase: Vec<u64>,
    data: Vec<u8>,
}

impl SuccTable {
    #[inline(always)]
    unsafe fn get(&self, e: u64) -> u64 {
        let mut v = 0u64;
        std::ptr::copy_nonoverlapping(self.data.as_ptr().add((e as usize) * 5), &mut v as *mut u64 as *mut u8, 5);
        v
    }
}

fn build_succ(g: &Geo, idx: &KaryIndex) -> SuccTable {
    let t0 = Instant::now();
    let nb = idx.buckets.len();
    let k = g.k as u64;
    assert!(idx.n < (1u64 << SLOT_BITS), "too many states for 35-bit slots");
    assert!(2 * g.w + 1 < 31, "off_idx must fit 5 bits below sentinel");
    let mut ebase = vec![0u64; nb + 1];
    for ar in 0..nb {
        let stride = if g.arms[ar].diff == 0 { 2 * k } else { k };
        ebase[ar + 1] = ebase[ar] + idx.buckets[ar].n * stride;
    }
    let total = ebase[nb];
    let bytes = total as usize * 5 + 8;
    eprintln!("SUCC table: {} entries ({:.2} per state), {:.2} GB", total, total as f64 / idx.n as f64, bytes as f64 / 1e9);
    if let Some(cap) = std::env::var("SUCC_MAX_GB").ok().and_then(|s| s.parse::<f64>().ok()) {
        assert!((bytes as f64) / 1e9 <= cap, "SUCC table exceeds SUCC_MAX_GB");
    }
    let mut data = vec![0u8; bytes];
    let dptr = data.as_mut_ptr() as usize;
    let missing = AtomicU64::new(0);
    let ebase_ref = &ebase;
    par_chunks(nb, 1, |lo, hi| {
        for ar in lo..hi {
            let b = &idx.buckets[ar];
            if b.n == 0 { continue; }
            let info = &g.arms[ar];
            let (dv, dh, lx, ly) = (info.dv as u32, info.dh as u32, info.lx as u32, info.ly as u32);
            let mvs: &[usize] = if info.diff == 0 { &[0, 1] } else { &[1] };
            let stride = mvs.len() as u64 * k;
            let e0 = ebase_ref[ar];
            let mut miss = 0u64;
            b.iter(|slot, sr| {
                let (xp, yp) = g.unpack_str(sr, lx, ly);
                let mut e = e0 + (slot - b.base_slot) * stride;
                for &mv in mvs {
                    for c in 0..g.k {
                        let (_, nar, nsr) = g.step_one(&xp, &yp, dv, dh, mv, c);
                        let v = match idx.find(nar, nsr) {
                            Some(s) => s | ((g.arms[nar as usize].off_idx as u64) << SLOT_BITS),
                            None => { miss += 1; SUCC_NONE }
                        };
                        unsafe {
                            std::ptr::copy_nonoverlapping(&v as *const u64 as *const u8, (dptr as *mut u8).add((e as usize) * 5), 5);
                        }
                        e += 1;
                    }
                }
            });
            if miss > 0 { missing.fetch_add(miss, Relaxed); }
        }
    });
    eprintln!("SUCC table built in {:.1}s (missing successor entries: {}), rss={:.2} GB",
              t0.elapsed().as_secs_f64(), missing.load(Relaxed), peak_rss_kb() as f64 / 1048576.0);
    SuccTable { ebase, data }
}

struct Solver {
    g: Geo,
    idx: KaryIndex,
    s_scale: i64,
    vals: PackedVals,
    succ: Option<SuccTable>,
    bucket_base: Vec<u64>,
}

impl Solver {
    fn new(g: Geo, idx: KaryIndex, log2_s: u32, vbits: u32) -> Self {
        let s_scale = 1i64 << log2_s;
        let vals = PackedVals::new(idx.n, vbits);
        let mut bucket_base: Vec<u64> = idx.buckets.iter().map(|b| b.base_slot).collect();
        bucket_base.push(idx.n);
        for i in 1..bucket_base.len() { assert!(bucket_base[i - 1] <= bucket_base[i], "bucket base_slot not monotone"); }
        for (i, b) in idx.buckets.iter().enumerate() { assert_eq!(b.base_slot + b.n, bucket_base[i + 1], "bucket slots not contiguous"); }
        Solver { g, idx, s_scale, vals, succ: None, bucket_base }
    }

    /// Evaluate move `mv` (`0=DOWN`, `1=RIGHT`) from state `(x, y, dv, dh)` under `pot`.
    /// Returns exact `k * S * rew + sum_{b=0}^{k-1} u(succ_b)` as i128, or i128::MIN if any succ missing.
    #[inline(always)]
    fn eval_move(
        &self,
        pot: &Pot,
        xp: &Pl,
        yp: &Pl,
        dv: u32,
        dh: u32,
        mv: usize,
    ) -> i128 {
        let rew = if mv == 0 { dv & 1 } else { dh & 1 } as i128;
        let mut sum: i128 = (self.g.k as i128) * (self.s_scale as i128) * rew;
        for b in 0..self.g.k {
            let (_, nar, nsr) = self.g.step_one(xp, yp, dv, dh, mv, b);
            let Some(slot) = self.idx.find(nar, nsr) else {
                return i128::MIN;
            };
            let oi = unsafe { self.g.arms.get_unchecked(nar as usize).off_idx } as usize;
            let raw = unsafe { self.vals.get(slot) } as i128;
            let uu = unsafe { *pot.off.get_unchecked(oi) } as i128 + (pot.m as i128) * raw;
            sum += uu;
        }
        sum
    }

    #[inline(always)]
    fn eval_tbl(&self, pot: &Pot, t: &SuccTable, e: u64, rew: u32) -> i128 {
        let mut sum: i128 = (self.g.k as i128) * (self.s_scale as i128) * (rew as i128);
        for b in 0..self.g.k as u64 {
            let v = unsafe { t.get(e + b) };
            if v == SUCC_NONE { return i128::MIN; }
            let raw = unsafe { self.vals.get(v & SLOT_MASK) } as i128;
            sum += unsafe { *pot.off.get_unchecked((v >> SLOT_BITS) as usize) } as i128 + (pot.m as i128) * raw;
        }
        sum
    }

    /// Best move value `max over legal moves of k*S*rew + sum_b u(succ_b)` (i128::MIN if none valid).
    #[inline(always)]
    fn best_move(&self, pot: &Pot, ar: usize, slot: u64, sr: u64) -> i128 {
        let info = unsafe { self.g.arms.get_unchecked(ar) };
        let dv = info.dv as u32;
        let dh = info.dh as u32;
        if let Some(t) = &self.succ {
            let k = self.g.k as u64;
            let rel = slot - unsafe { self.idx.buckets.get_unchecked(ar) }.base_slot;
            if info.diff == 0 {
                let e = unsafe { *t.ebase.get_unchecked(ar) } + rel * 2 * k;
                let vd = self.eval_tbl(pot, t, e, dv & 1);
                let vr = self.eval_tbl(pot, t, e + k, dh & 1);
                vd.max(vr)
            } else {
                let e = unsafe { *t.ebase.get_unchecked(ar) } + rel * k;
                self.eval_tbl(pot, t, e, dh & 1)
            }
        } else {
            let (xp, yp) = self.g.unpack_str(sr, info.lx as u32, info.ly as u32);
            let v_right = self.eval_move(pot, &xp, &yp, dv, dh, 1);
            if info.diff == 0 {
                let v_down = self.eval_move(pot, &xp, &yp, dv, dh, 0);
                v_down.max(v_right)
            } else {
                v_right
            }
        }
    }

    /// Slot-range parallel driver (table mode): fixed-size slot chunks, independent of bucket sizes.
    fn for_slots<T: Send>(&self, reverse: bool, init: impl Fn() -> T + Sync,
                          body: impl Fn(&mut T, usize, u64) + Sync) -> Vec<T> {
        const CH: u64 = 1 << 16;
        let n = self.idx.n;
        let nch = n.div_ceil(CH) as usize;
        let bases = &self.bucket_base;
        par_chunks(nch, 4, |lo_c, hi_c| {
            let mut acc = init();
            for c0 in lo_c..hi_c {
                let c = if reverse { nch - 1 - c0 } else { c0 };
                let lo = c as u64 * CH;
                let hi = (lo + CH).min(n);
                let mut ar = bases.partition_point(|&b| b <= lo) - 1;
                let mut s = lo;
                while s < hi {
                    while unsafe { *bases.get_unchecked(ar + 1) } <= s { ar += 1; }
                    let e = unsafe { *bases.get_unchecked(ar + 1) }.min(hi);
                    for slot in s..e { body(&mut acc, ar, slot); }
                    s = e;
                }
            }
            acc
        })
    }

    fn sweep_tbl(&self, pot: &Pot, g_est: i64, reverse: bool) -> (i64, i64, u64, u64, f64, f64) {
        let k_i = self.g.k as i128;
        let k_f = self.g.k as f64;
        let inv = 1.0 / ((pot.m as f64) * k_f);
        let umax = self.vals.mask as f64;
        let kg = k_i * (g_est as i128);
        self.for_slots(reverse, || (i64::MAX, i64::MIN, u64::MAX, 0u64, f64::INFINITY, f64::NEG_INFINITY), |a, ar, slot| {
            let off = unsafe { *pot.off.get_unchecked(self.g.arms.get_unchecked(ar).off_idx as usize) };
            let koff = k_i * (off as i128);
            let u_old = unsafe { self.vals.get(slot) };
            let uu = off as i128 + (pot.m as i128) * (u_old as i128);
            let best = self.best_move(pot, ar, slot, 0);
            let rhs = best - kg;
            let target_u = (rhs - koff) as f64 * inv;
            let damped_u = 0.25 * (u_old as f64) + 0.75 * target_u;
            let new_u = (damped_u.round_ties_even()).clamp(0.0, umax) as u64;
            unsafe { self.vals.set(slot, new_u); }
            let du = new_u as i64 - u_old as i64;
            let r = (best - k_i * uu) as f64 / k_f;
            *a = (a.0.min(du), a.1.max(du), a.2.min(new_u), a.3.max(new_u), a.4.min(r), a.5.max(r));
        })
        .into_iter()
        .fold((i64::MAX, i64::MIN, u64::MAX, 0, f64::INFINITY, f64::NEG_INFINITY), |a, x| {
            (a.0.min(x.0), a.1.max(x.1), a.2.min(x.2), a.3.max(x.3), a.4.min(x.4), a.5.max(x.5))
        })
    }

    /// One parallel Gauss-Seidel sweep at target rate `g_est` (scaled by `S`).
    /// Returns `(min_du, max_du, min_u, max_u, min_r, max_r)`.
    fn sweep(&self, pot: &Pot, g_est: i64, reverse: bool) -> (i64, i64, u64, u64, f64, f64) {
        if self.succ.is_some() { return self.sweep_tbl(pot, g_est, reverse); }
        let nb = self.idx.buckets.len();
        let k_i = self.g.k as i128;
        let k_f = self.g.k as f64;
        let inv = 1.0 / ((pot.m as f64) * k_f);
        let umax = self.vals.mask as f64;
        let kg = k_i * (g_est as i128);

        par_chunks(nb, 1, |lo, hi| {
            let mut a = (i64::MAX, i64::MIN, u64::MAX, 0u64, f64::INFINITY, f64::NEG_INFINITY);
            for d0 in lo..hi {
                let ar = if reverse { nb - 1 - d0 } else { d0 };
                let bucket = &self.idx.buckets[ar];
                if bucket.n == 0 { continue; }
                let info = &self.g.arms[ar];
                let dv = info.dv as u32;
                let dh = info.dh as u32;
                let lx = info.lx as u32;
                let ly = info.ly as u32;
                let diff = info.diff;
                let off = pot.off[info.off_idx as usize];
                let koff = k_i * (off as i128);

                bucket.iter(|slot, sr| {
                    let u_old = unsafe { self.vals.get(slot) };
                    let uu = off as i128 + (pot.m as i128) * (u_old as i128);

                    let best = self.best_move(pot, ar, slot, sr);
                    let rhs = best - kg;
                    // Aperiodicity damping (alpha = 0.75) kills period-2 oscillation cleanly
                    let target_u = (rhs - koff) as f64 * inv;
                    let damped_u = 0.25 * (u_old as f64) + 0.75 * target_u;
                    let new_u = (damped_u.round_ties_even()).clamp(0.0, umax) as u64;
                    unsafe { self.vals.set(slot, new_u); }
                    let du = new_u as i64 - u_old as i64;
                    let r = (best - k_i * uu) as f64 / k_f;
                    a = (a.0.min(du), a.1.max(du), a.2.min(new_u), a.3.max(new_u), a.4.min(r), a.5.max(r));
                });
            }
            a
        })
        .into_iter()
        .fold((i64::MAX, i64::MIN, u64::MAX, 0, f64::INFINITY, f64::NEG_INFINITY), |a, x| {
            (a.0.min(x.0), a.1.max(x.1), a.2.min(x.2), a.3.max(x.3), a.4.min(x.4), a.5.max(x.5))
        })
    }

    /// Re-fit per-`(sv, diff)` offsets and finest step `m` fitting in `VBITS`.
    fn refine(&self, pot: &Pot) -> (Pot, u64) {
        let nb = self.idx.buckets.len();
        let noff = (2 * self.g.w + 1) as usize;
        let parts = par_chunks(nb, 32, |lo, hi| {
            let mut mm = vec![(i64::MAX, i64::MIN); noff];
            for ar in lo..hi {
                let b = &self.idx.buckets[ar];
                if b.n == 0 { continue; }
                let oi = self.g.arms[ar].off_idx as usize;
                let off = pot.off[oi];
                b.iter(|slot, _| {
                    let uu = off + pot.m * unsafe { self.vals.get(slot) } as i64;
                    mm[oi] = (mm[oi].0.min(uu), mm[oi].1.max(uu));
                });
            }
            mm
        });
        let mut mm = vec![(i64::MAX, i64::MIN); noff];
        for p in parts {
            for i in 0..noff {
                mm[i] = (mm[i].0.min(p[i].0), mm[i].1.max(p[i].1));
            }
        }
        let mut mid = vec![0i64; noff];
        let mut max_half = 0i64;
        for i in 0..noff {
            if mm[i].0 <= mm[i].1 {
                mid[i] = (mm[i].0 + mm[i].1).div_euclid(2);
                max_half = max_half.max(mm[i].1 - mid[i]).max(mid[i] - mm[i].0);
            }
        }
        let span = 2 * max_half;
        let margin = span / 8 + 8 * pot.m;
        let m = ((span + 2 * margin) as u64).div_ceil(self.vals.mask).max(1) as i64;
        let mut off = vec![0i64; noff];
        for i in 0..noff {
            off[i] = mid[i] - max_half - margin;
        }
        let new_pot = Pot { off, m };
        par_chunks(nb, 32, |lo, hi| {
            for ar in lo..hi {
                let b = &self.idx.buckets[ar];
                if b.n == 0 { continue; }
                let oi = self.g.arms[ar].off_idx as usize;
                let old_off = pot.off[oi];
                let new_off = new_pot.off[oi];
                b.iter(|slot, _| {
                    let uu = old_off + pot.m * unsafe { self.vals.get(slot) } as i64;
                    let nu = ((uu - new_off) as f64 / m as f64).round().clamp(0.0, self.vals.mask as f64) as u64;
                    unsafe { self.vals.set(slot, nu); }
                });
            }
        });
        (new_pot, (margin / m) as u64)
    }

    /// Repair sweep: lower `u(s)` whenever `k * (u(s) + target_r) > best_move(s)`.
    fn repair(&self, pot: &Pot, target_r: i64, reverse: bool) -> u64 {
        let nb = self.idx.buckets.len();
        let k_i = self.g.k as i128;
        let k_r = k_i * (target_r as i128);
        let km = k_i * (pot.m as i128);
        if self.succ.is_some() {
            return self.for_slots(reverse, || 0u64, |changed, ar, slot| {
                let off = unsafe { *pot.off.get_unchecked(self.g.arms.get_unchecked(ar).off_idx as usize) };
                let koff = k_i * (off as i128);
                let u_old = unsafe { self.vals.get(slot) };
                let uu = off as i128 + (pot.m as i128) * (u_old as i128);
                let best = self.best_move(pot, ar, slot, 0);
                if k_i * uu + k_r > best {
                    let num = best - k_r - koff;
                    let nu = if num <= 0 { 0u64 } else { (num.div_euclid(km) as u64).min(self.vals.mask) };
                    if nu < u_old {
                        unsafe { self.vals.set(slot, nu); }
                        *changed += 1;
                    }
                }
            }).into_iter().sum();
        }
        par_chunks(nb, 1, |lo, hi| {
            let mut changed = 0u64;
            for d0 in lo..hi {
                let ar = if reverse { nb - 1 - d0 } else { d0 };
                let bucket = &self.idx.buckets[ar];
                if bucket.n == 0 { continue; }
                let info = &self.g.arms[ar];
                let dv = info.dv as u32;
                let dh = info.dh as u32;
                let lx = info.lx as u32;
                let ly = info.ly as u32;
                let diff = info.diff;
                let off = pot.off[info.off_idx as usize];
                let koff = k_i * (off as i128);

                bucket.iter(|slot, sr| {
                    let u_old = unsafe { self.vals.get(slot) };
                    let uu = off as i128 + (pot.m as i128) * (u_old as i128);
                    let best = self.best_move(pot, ar, slot, sr);
                    if k_i * uu + k_r > best {
                        let num = best - k_r - koff;
                        let nu = if num <= 0 { 0u64 } else { (num.div_euclid(km) as u64).min(self.vals.mask) };
                        if nu < u_old {
                            unsafe { self.vals.set(slot, nu); }
                            changed += 1;
                        }
                    }
                });
            }
            changed
        })
        .into_iter()
        .sum()
    }

    /// Deterministic read-only exact 128-bit certification pass.
    /// Returns `(best_r, u_min, u_max, dead, nostart)`.
    fn best_r(&self, pot: &Pot) -> (i64, i64, i64, u64, u64) {
        let nb = self.idx.buckets.len();
        let k_i = self.g.k as i128;

        // Check all start states exist
        let starts = enumerate_starts(&self.g);
        let mut nostart = 0u64;
        for &key in &starts {
            let ar = (key >> SR_BITS) as u32;
            let sr = key & SR_MASK;
            if self.idx.find(ar, sr).is_none() {
                nostart += 1;
            }
        }

        if self.succ.is_some() {
            let res = self.for_slots(false, || (i64::MAX, i64::MAX, i64::MIN, 0u64), |a, ar, slot| {
                let off = unsafe { *pot.off.get_unchecked(self.g.arms.get_unchecked(ar).off_idx as usize) };
                let uu = off + pot.m * unsafe { self.vals.get(slot) } as i64;
                a.1 = a.1.min(uu);
                a.2 = a.2.max(uu);
                let best = self.best_move(pot, ar, slot, 0);
                if best == i128::MIN { a.3 += 1; } else {
                    let r_here = (best - k_i * (uu as i128)).div_euclid(k_i) as i64;
                    a.0 = a.0.min(r_here);
                }
            });
            let (mut r_min, mut u_min, mut u_max, mut dead) = (i64::MAX, i64::MAX, i64::MIN, 0u64);
            for (r, mn, mx, d) in res { r_min = r_min.min(r); u_min = u_min.min(mn); u_max = u_max.max(mx); dead += d; }
            return (r_min, u_min, u_max, dead, nostart);
        }
        let res = par_chunks(nb, 1, |lo, hi| {
            let mut r_min = i64::MAX;
            let mut u_min = i64::MAX;
            let mut u_max = i64::MIN;
            let mut dead = 0u64;
            for ar in lo..hi {
                let bucket = &self.idx.buckets[ar];
                if bucket.n == 0 { continue; }
                let info = &self.g.arms[ar];
                let dv = info.dv as u32;
                let dh = info.dh as u32;
                let lx = info.lx as u32;
                let ly = info.ly as u32;
                let diff = info.diff;
                let off = pot.off[info.off_idx as usize];

                bucket.iter(|slot, sr| {
                    let uu = off + pot.m * unsafe { self.vals.get(slot) } as i64;
                    u_min = u_min.min(uu);
                    u_max = u_max.max(uu);
                    let best = self.best_move(pot, ar, slot, sr);
                    if best == i128::MIN {
                        dead += 1;
                    } else {
                        // Largest integer R such that k * (uu + R) <= best
                        let r_here = (best - k_i * (uu as i128)).div_euclid(k_i) as i64;
                        r_min = r_min.min(r_here);
                    }
                });
            }
            (r_min, u_min, u_max, dead)
        });
        let mut r_min = i64::MAX;
        let mut u_min = i64::MAX;
        let mut u_max = i64::MIN;
        let mut dead = 0u64;
        for (r, mn, mx, d) in res {
            r_min = r_min.min(r);
            u_min = u_min.min(mn);
            u_max = u_max.max(mx);
            dead += d;
        }
        (r_min, u_min, u_max, dead, nostart)
    }

    fn save_ckpt(&self, path: &str, pot: &Pot, g_est: i64, phase: u32) {
        write_atomic(path, |f| {
            f.write_all(&CKPT_MAGIC.to_le_bytes()).unwrap();
            f.write_all(&self.g.k.to_le_bytes()).unwrap();
            f.write_all(&self.g.w.to_le_bytes()).unwrap();
            f.write_all(&self.idx.n.to_le_bytes()).unwrap();
            f.write_all(&self.vals.vbits.to_le_bytes()).unwrap();
            f.write_all(&self.s_scale.to_le_bytes()).unwrap();
            f.write_all(&g_est.to_le_bytes()).unwrap();
            f.write_all(&phase.to_le_bytes()).unwrap();
            f.write_all(&pot.m.to_le_bytes()).unwrap();
            f.write_all(&(pot.off.len() as u32).to_le_bytes()).unwrap();
            for &o in &pot.off {
                f.write_all(&o.to_le_bytes()).unwrap();
            }
            let nbytes = ((self.idx.n as usize) * (self.vals.vbits as usize)).div_ceil(8);
            f.write_all(unsafe { &self.vals.as_bytes()[..nbytes] }).unwrap();
        });
    }

    fn load_ckpt(&mut self, path: &str) -> (Pot, i64, u32) {
        let mut f = BufReader::with_capacity(1 << 22, File::open(path).unwrap());
        let mut b8 = [0u8; 8];
        let mut b4 = [0u8; 4];
        f.read_exact(&mut b8).unwrap();
        assert_eq!(u64::from_le_bytes(b8), CKPT_MAGIC, "bad ckpt magic");
        f.read_exact(&mut b4).unwrap();
        assert_eq!(u32::from_le_bytes(b4), self.g.k);
        f.read_exact(&mut b4).unwrap();
        assert_eq!(u32::from_le_bytes(b4), self.g.w);
        f.read_exact(&mut b8).unwrap();
        assert_eq!(u64::from_le_bytes(b8), self.idx.n);
        f.read_exact(&mut b4).unwrap();
        assert_eq!(u32::from_le_bytes(b4), self.vals.vbits);
        f.read_exact(&mut b8).unwrap();
        assert_eq!(i64::from_le_bytes(b8), self.s_scale);
        f.read_exact(&mut b8).unwrap();
        let g_est = i64::from_le_bytes(b8);
        f.read_exact(&mut b4).unwrap();
        let phase = u32::from_le_bytes(b4);
        f.read_exact(&mut b8).unwrap();
        let m = i64::from_le_bytes(b8);
        f.read_exact(&mut b4).unwrap();
        let noff = u32::from_le_bytes(b4) as usize;
        let mut off = vec![0i64; noff];
        for o in &mut off {
            f.read_exact(&mut b8).unwrap();
            *o = i64::from_le_bytes(b8);
        }
        let nbytes = ((self.idx.n as usize) * (self.vals.vbits as usize)).div_ceil(8);
        f.read_exact(&mut self.vals.as_bytes_mut()[..nbytes]).unwrap();
        (Pot { off, m }, g_est, phase)
    }

    /// Write compact self-contained `.kcert` file for independent `corner_kary_checker`:
    ///   Header: magic(8), k(4), w(4), vbits(4), m_arms(4), n_states(8), S(8), R(8), K_bound(8), pot_m(8),
    ///           pot_off_shifted[(2*w+1) * 8]  (shifted so every u(s) >= 0 and max u(s) == K_bound!)
    ///   bucket_off[(m_arms + 1) * 8]
    ///   str_ranks[n_states * 4]  (u32 per state, sorted strictly increasing within each bucket);
    ///   KCRNCRT2 (used iff k^(2w-1) > 2^32): identical layout but str_ranks[n_states * 8] (u64 LE)
    ///   vals_packed[ceil(n_states * vbits / 8)]
    fn save_cert(&self, path: &str, pot: &Pot, r_cert: i64, u_min: i64, u_max: i64) {
        let k_bound = u_max - u_min;
        assert!(k_bound >= 0);
        let t0 = Instant::now();
        write_atomic(path, |f| {
            f.write_all(&(if self.g.sr_wide { CERT2_MAGIC } else { CERT_MAGIC }).to_le_bytes()).unwrap();
            f.write_all(&self.g.k.to_le_bytes()).unwrap();
            f.write_all(&self.g.w.to_le_bytes()).unwrap();
            f.write_all(&self.vals.vbits.to_le_bytes()).unwrap();
            f.write_all(&self.g.m_arms.to_le_bytes()).unwrap();
            f.write_all(&self.idx.n.to_le_bytes()).unwrap();
            f.write_all(&self.s_scale.to_le_bytes()).unwrap();
            f.write_all(&r_cert.to_le_bytes()).unwrap();
            f.write_all(&k_bound.to_le_bytes()).unwrap();
            f.write_all(&pot.m.to_le_bytes()).unwrap();
            for &o in &pot.off {
                f.write_all(&(o - u_min).to_le_bytes()).unwrap();
            }
            let mut acc = 0u64;
            f.write_all(&acc.to_le_bytes()).unwrap();
            for b in &self.idx.buckets {
                acc += b.n;
                f.write_all(&acc.to_le_bytes()).unwrap();
            }
            assert_eq!(acc, self.idx.n);
            // Stream decoded str_ranks bucket by bucket (u32 for KCRNCRT1, u64 for KCRNCRT2)
            let wide = self.g.sr_wide;
            let mut buf = Vec::<u8>::with_capacity(1 << 22);
            for b in &self.idx.buckets {
                if b.n == 0 { continue; }
                b.iter(|_, sr| {
                    if wide { buf.extend_from_slice(&sr.to_le_bytes()); }
                    else { buf.extend_from_slice(&(sr as u32).to_le_bytes()); }
                    if buf.len() >= (1 << 22) - 8 {
                        f.write_all(&buf).unwrap();
                        buf.clear();
                    }
                });
            }
            if !buf.is_empty() {
                f.write_all(&buf).unwrap();
            }
            let nbytes = ((self.idx.n as usize) * (self.vals.vbits as usize)).div_ceil(8);
            f.write_all(unsafe { &self.vals.as_bytes()[..nbytes] }).unwrap();
        });
        eprintln!(
            "Wrote certificate {} ({:.2} GB) in {:.2}s",
            path,
            fs::metadata(path).unwrap().len() as f64 / 1073741824.0,
            t0.elapsed().as_secs_f64()
        );
    }
}


// ============================================================================
// Bridge: key dump (gpu_corner.cu canon_key layout) and INIT_U loading
// ============================================================================

/// gpu_corner.cu `enc_one`: relabel live letters of x then y by first appearance, dead -> 0.
/// key = ((dv << w | dh) << (2*w*b)) | (xc << (w*b)) | yc with b bits per letter, position i at bits [i*b, (i+1)*b).
fn bridge_enc_one(w: u32, b: u32, x: &[u8], y: &[u8], dv: u32, dh: u32) -> u64 {
    let mut mp = [0xFFu8; 16];
    let mut nxt = 0u8;
    let lx = (!dv).trailing_zeros().min(w);
    let ly = (!dh).trailing_zeros().min(w);
    let (mut xc, mut yc) = (0u64, 0u64);
    for i in lx..w {
        let l = x[i as usize] as usize;
        if mp[l] == 0xFF { mp[l] = nxt; nxt += 1; }
        xc |= (mp[l] as u64) << (i * b);
    }
    for j in ly..w {
        let l = y[j as usize] as usize;
        if mp[l] == 0xFF { mp[l] = nxt; nxt += 1; }
        yc |= (mp[l] as u64) << (j * b);
    }
    let arms = ((dv as u64) << w) | dh as u64;
    (arms << (2 * w * b)) | (xc << (w * b)) | yc
}

fn bridge_key(w: u32, b: u32, x: &[u8], y: &[u8], dv: u32, dh: u32) -> u64 {
    let sv = dv.count_ones();
    let sh = dh.count_ones();
    if sv < sh { return bridge_enc_one(w, b, x, y, dv, dh); }
    if sv > sh { return bridge_enc_one(w, b, y, x, dh, dv); }
    bridge_enc_one(w, b, x, y, dv, dh).min(bridge_enc_one(w, b, y, x, dh, dv))
}

fn dump_dkeys(g: &Geo, idx: &KaryIndex, path: &str) {
    use std::os::unix::fs::FileExt;
    let w = g.w;
    let mut b = 1u32;
    while (1u32 << b) < g.k { b += 1; }
    let fmt_b = std::env::var("DUMP_FMT").ok().as_deref() == Some("B");
    if !fmt_b { assert!(2 * w * (b + 1) <= 64, "dump keys: 2w(b+1) > 64 bits (format A unsupported; use DUMP_FMT=B)"); }
    let f = File::create(path).unwrap();
    f.set_len(idx.n * 8).unwrap();
    let nb = idx.buckets.len();
    let np = g.np as usize;
    par_chunks(nb, 8, |lo, hi| {
        let mut buf: Vec<u8> = Vec::new();
        for ar in lo..hi {
            let bk = &idx.buckets[ar];
            if bk.n == 0 { continue; }
            let info = &g.arms[ar];
            let (dv, dh) = (info.dv as u32, info.dh as u32);
            let (lx, ly) = (info.lx as u32, info.ly as u32);
            buf.clear();
            let mut first_slot = 0u64;
            let mut first = true;
            bk.iter(|slot, sr| {
                if first { first_slot = slot; first = false; }
                if fmt_b {   // format B: (arm_rank << 48) | str_rank, strictly increasing in slot order
                    buf.extend_from_slice(&(((ar as u64) << SR_BITS) | sr).to_le_bytes());
                    return;
                }
                let (xp, yp) = g.unpack_str(sr, lx, ly);
                let mut xs = [0u8; 16];
                let mut ys = [0u8; 16];
                for i in 0..w as usize {
                    let (mut cx, mut cy) = (0u32, 0u32);
                    for p in 0..np { cx |= ((xp[p] >> i) & 1) << p; cy |= ((yp[p] >> i) & 1) << p; }
                    xs[i] = cx as u8; ys[i] = cy as u8;
                }
                let key = bridge_key(w, b, &xs, &ys, dv, dh);
                buf.extend_from_slice(&key.to_le_bytes());
            });
            f.write_all_at(&buf, first_slot * 8).unwrap();
        }
    });
    f.sync_all().unwrap();
    eprintln!("DUMP_DKEYS: wrote {} keys (b={} bits/letter) to {}", idx.n, b, path);
}

impl Solver {
    /// Load n u64 potentials (slot order, absolute integer U at scale S) and quantise into `vals`.
    fn init_from_u(&self, path: &str) -> Pot {
        use std::os::unix::fs::FileExt;
        let f = File::open(path).unwrap();
        assert_eq!(f.metadata().unwrap().len(), self.idx.n * 8, "INIT_U size mismatch");
        let nb = self.idx.buckets.len();
        let noff = (2 * self.g.w + 1) as usize;
        const CH: usize = 1 << 20;
        let read_range = |base: u64, n: u64, mut cb: Box<dyn FnMut(u64, &[i64]) + '_>| {
            let mut done = 0u64;
            let mut raw = vec![0u8; CH * 8];
            while done < n {
                let c = ((n - done) as usize).min(CH);
                f.read_exact_at(&mut raw[..c * 8], (base + done) * 8).unwrap();
                let v: Vec<i64> = raw[..c * 8].chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect();
                cb(base + done, &v);
                done += c as u64;
            }
        };
        let parts = par_chunks(nb, 32, |lo, hi| {
            let mut mm = vec![(i64::MAX, i64::MIN); noff];
            for ar in lo..hi {
                let b = &self.idx.buckets[ar];
                if b.n == 0 { continue; }
                let oi = self.g.arms[ar].off_idx as usize;
                read_range(b.base_slot, b.n, Box::new(|_, v| {
                    for &u in v { mm[oi].0 = mm[oi].0.min(u); mm[oi].1 = mm[oi].1.max(u); }
                }));
            }
            mm
        });
        let mut mm = vec![(i64::MAX, i64::MIN); noff];
        for p in parts { for i in 0..noff { mm[i] = (mm[i].0.min(p[i].0), mm[i].1.max(p[i].1)); } }
        let mut mid = vec![0i64; noff];
        let mut max_half = 0i64;
        for i in 0..noff {
            if mm[i].0 <= mm[i].1 {
                mid[i] = (mm[i].0 + mm[i].1).div_euclid(2);
                max_half = max_half.max(mm[i].1 - mid[i]).max(mid[i] - mm[i].0);
            }
        }
        // Same recipe as `refine`, with a tight margin (Phase 2 re-refines).
        let span = 2 * max_half;
        let margin = span / 16 + 8;
        let m = ((span + 2 * margin) as u64).div_ceil(self.vals.mask).max(1) as i64;
        let off: Vec<i64> = (0..noff).map(|i| mid[i] - max_half - margin).collect();
        let pot = Pot { off, m };
        par_chunks(nb, 32, |lo, hi| {
            for ar in lo..hi {
                let b = &self.idx.buckets[ar];
                if b.n == 0 { continue; }
                let no = pot.off[self.g.arms[ar].off_idx as usize];
                read_range(b.base_slot, b.n, Box::new(|s0, v| {
                    for (j, &u) in v.iter().enumerate() {
                        let nu = ((u - no) as f64 / m as f64).round().clamp(0.0, self.vals.mask as f64) as u64;
                        unsafe { self.vals.set(s0 + j as u64, nu); }
                    }
                }));
            }
        });
        eprintln!("INIT_U: loaded {} potentials from {}, m={} margin={}", self.idx.n, path, m, margin);
        pot
    }
}

// ============================================================================
// Built-in Self-Tests (Bit-Parallel vs Scalar LCS DP, Canonicalization, EF)
// ============================================================================

fn scalar_row_step(w: u32, np: usize, letter: u32, t: &Pl, d: u32) -> (u32, u32) {
    let mut prev_t = 0u32;
    let mut prev_r = 0u32;
    let mut nd = 0u32;
    for j in 0..w {
        let mut tj = 0u32;
        for p in 0..np { tj |= ((t[p] >> j) & 1) << p; }
        let dj = (d >> j) & 1;
        let cur_t = prev_t + dj;
        let m = if letter == tj { 1 } else { 0 };
        let cur_r = prev_r.max(cur_t).max(prev_t + m);
        if cur_r > prev_r {
            nd |= 1u32 << j;
        }
        prev_t = cur_t;
        prev_r = cur_r;
    }
    (nd, prev_r - prev_t)
}

fn run_selftest() {
    let mut cfgs: Vec<(u32, u32)> = (2..=16u32).map(|k| (k, if k <= 4 { 4u32 } else if k <= 8 { 3 } else { 2 })).collect();
    // wide (> 2^32) str_rank configurations (KCRNCRT2 range)
    cfgs.extend_from_slice(&[(7, 6), (8, 6), (12, 5), (15, 6), (16, 6), (8, 7)]);
    for (k, w) in cfgs {
        let g = Geo::new(k, w);
        let np = g.np as usize;
        let mut rng = 0x123456789abcdef0u64;
        let mut next_u32 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as u32
        };
        let rand_pl = |next: &mut dyn FnMut() -> u32| -> Pl {
            let mut t: Pl = [0; 4];
            for j in 0..w {
                let c = next() % k;
                for p in 0..np { t[p] |= ((c >> p) & 1) << j; }
            }
            t
        };
        // 1. bit-parallel row_step vs scalar_row_step
        for _ in 0..5000 {
            let t = rand_pl(&mut next_u32);
            let d = next_u32() & g.mask;
            let b = next_u32() % k;
            let r1 = g.row_step(b, &t, d);
            let r2 = scalar_row_step(w, np, b, &t, d);
            assert_eq!(r1, r2, "row_step mismatch k={k}");
        }
        // 2. pack_canon / unpack_str round-trip and S_k x Z_2 invariance
        for _ in 0..2000 {
            let x = rand_pl(&mut next_u32);
            let y = rand_pl(&mut next_u32);
            let ar0 = (next_u32() % g.m_arms) as usize;
            let dv = g.arms[ar0].dv as u32;
            let dh = g.arms[ar0].dh as u32;
            let (ar, sr) = g.pack_canon(&x, &y, dv, dh);
            let (ar_s, sr_s) = g.pack_canon(&y, &x, dh, dv);
            assert_eq!((ar, sr), (ar_s, sr_s), "swap invariance failed k={k}");
            let perm = |t: &Pl| -> Pl {
                let mut n: Pl = [0; 4];
                for j in 0..w {
                    let mut c = 0u32;
                    for p in 0..np { c |= ((t[p] >> j) & 1) << p; }
                    let c = (c + 1) % k;
                    for p in 0..np { n[p] |= ((c >> p) & 1) << j; }
                }
                n
            };
            let (ar_p, sr_p) = g.pack_canon(&perm(&x), &perm(&y), dv, dh);
            assert_eq!((ar, sr), (ar_p, sr_p), "perm invariance failed k={k}");
            let info = &g.arms[ar as usize];
            let (ux, uy) = g.unpack_str(sr, info.lx as u32, info.ly as u32);
            let (ar2, sr2) = g.pack_canon(&ux, &uy, info.dv as u32, info.dh as u32);
            assert_eq!((ar, sr), (ar2, sr2), "round-trip failed k={k}");
        }
        // 3. Test BucketEf build / find / iter
        let mut vals: Vec<u64> = (0..500).map(|_| (next_u32() % 50000) as u64 + if k % 2 == 0 { 0 } else { 1u64 << 40 }).collect();
        vals.sort_unstable();
        vals.dedup();
        let bef = BucketEf::build(100, &vals);
        for (i, &v) in vals.iter().enumerate() {
            assert_eq!(bef.find(v), Some(100 + i as u64));
        }
        assert_eq!(bef.find(vals[vals.len() - 1] + 1), None);
        let mut dec = Vec::new();
        bef.iter(|slot, sr| dec.push((slot, sr)));
        assert_eq!(dec.len(), vals.len());
        for (i, &v) in vals.iter().enumerate() {
            assert_eq!(dec[i], (100 + i as u64, v));
        }
    }
    eprintln!("SELFTEST PASSED for k=2..=16!");
}

// ============================================================================
// Main
// ============================================================================

fn main() {
    if std::env::var("SELFTEST").ok().as_deref() == Some("1") {
        run_selftest();
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: corner-kary-bridge K W_HALF [LOG2_S=30] [TOL=1e-8]");
        std::process::exit(1);
    }
    let k: u32 = args[1].parse().unwrap();
    let w: u32 = args[2].parse().unwrap();
    let log2_s: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(30);
    let tol: f64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1e-8);
    let vbits: u32 = std::env::var("VBITS").ok().and_then(|s| s.parse().ok()).unwrap_or(24);
    let maxit: usize = std::env::var("MAXIT").ok().and_then(|s| s.parse().ok()).unwrap_or(400);
    let work_dir = std::env::var("WORK_DIR").unwrap_or_else(|_| format!("/tmp/ckary_bfs_k{k}_w{w}"));
    let default_parts = match (k, w) {
        (2, 0..=8) | (3, 0..=6) | (4, 0..=5) => 4,
        (3, 7) | (4, 6) => 16,
        (3, 8) | (4, 7) => 64,
        (2..=4, _) => 128,
        (_, 0..=4) => 4,
        (_, 5) => 32,
        _ => 128,
    };
    let n_parts: usize = std::env::var("PARTS").ok().and_then(|s| s.parse().ok()).unwrap_or(default_parts);
    let index_path = std::env::var("INDEX").ok();
    let ckpt_path = std::env::var("CKPT").ok();
    let cert_path = std::env::var("CERT").ok();
    let count_only = std::env::var("COUNT_ONLY").ok().as_deref() == Some("1");

    let t_all = Instant::now();
    let g = Geo::new(k, w);
    let idx = if let Some(ref ip) = index_path {
        if Path::new(ip).exists() {
            eprintln!("Loading index from {ip}...");
            KaryIndex::load(ip, k, w)
        } else {
            let idx = bfs_build_index(&g, &work_dir, n_parts);
            eprintln!("Saving index to {ip}...");
            idx.save(ip);
            idx
        }
    } else {
        bfs_build_index(&g, &work_dir, n_parts)
    };

    if count_only {
        eprintln!("COUNT_ONLY done: k={k} w={w} (W={}) states={}", 2 * w, idx.n);
        return;
    }

    if let Ok(dp) = std::env::var("DUMP_DKEYS") {
        dump_dkeys(&g, &idx, &dp);
        return;
    }
    let init_u = std::env::var("INIT_U").ok();
    let mut solver = Solver::new(g, idx, log2_s, vbits);
    if std::env::var("SUCC").ok().as_deref() == Some("1") {
        solver.succ = Some(build_succ(&solver.g, &solver.idx));
    }
    let s_f = solver.s_scale as f64;
    let noff = (2 * solver.g.w + 1) as usize;

    let (mut pot, mut g_est, mut phase) = if let Some(ref iu) = init_u {
        let p = solver.init_from_u(iu);
        let g0: f64 = std::env::var("INIT_G").ok().and_then(|s| s.parse().ok()).unwrap_or(0.65);
        (p, (g0 * s_f) as i64, 2u32)
    } else if let Some(ref cp) = ckpt_path {
        if Path::new(cp).exists() {
            eprintln!("Loading checkpoint from {cp}...");
            solver.load_ckpt(cp)
        } else {
            let m0 = ((20 * solver.s_scale) as u64).div_ceil(solver.vals.mask).max(1) as i64;
            let off0 = vec![-10 * solver.s_scale; noff];
            solver.vals.fill(solver.vals.mask / 2);
            (Pot { off: off0, m: m0 }, (0.65 * s_f) as i64, 1u32)
        }
    } else {
        let m0 = ((20 * solver.s_scale) as u64).div_ceil(solver.vals.mask).max(1) as i64;
        let off0 = vec![-10 * solver.s_scale; noff];
        solver.vals.fill(solver.vals.mask / 2);
        (Pot { off: off0, m: m0 }, (0.65 * s_f) as i64, 1u32)
    };

    let mut total_sweeps = 0usize;

    // Phase 1: Coarse VI
    if phase == 1 {
        eprintln!("=== Phase 1 (coarse VI, m={}) ===", pot.m);
        for it in 1..=maxit {
            let ts = Instant::now();
            let (dmin, dmax, umin, umax, rmin, rmax) = solver.sweep(&pot, g_est, it % 2 == 0);
            total_sweeps += 1;
            let span = (rmax - rmin) / s_f;
            let mid = 0.5 * (rmin + rmax);
            g_est = mid.round() as i64;
            if it <= 10 || it % 10 == 0 || span < 1e-4 {
                eprintln!(
                    "  P1 it {:3}: r=[{:.7}, {:.7}] span={:.2e} du=[{}, {}] u=[{}, {}] ({:.2}s)",
                    it, rmin / s_f, rmax / s_f, span, dmin, dmax, umin, umax, ts.elapsed().as_secs_f64()
                );
            }
            if it >= 15 && span < 1e-4 {
                break;
            }
        }
        let (np, margin_u) = solver.refine(&pot);
        pot = np;
        phase = 2;
        eprintln!("Refined after Phase 1: m={}, margin={} units", pot.m, margin_u);
        if let Some(ref cp) = ckpt_path {
            solver.save_ckpt(cp, &pot, g_est, phase);
        }
    }

    // Phase 2: Fine VI
    if phase == 2 {
        eprintln!("=== Phase 2 (fine VI, m={}) ===", pot.m);
        let mut refined_once = false;
        for it in 1..=maxit {
            let ts = Instant::now();
            let (dmin, dmax, umin, umax, rmin, rmax) = solver.sweep(&pot, g_est, it % 2 == 0);
            total_sweeps += 1;
            let span = (rmax - rmin) / s_f;
            let mid = 0.5 * (rmin + rmax);
            g_est = mid.round() as i64;
            if it <= 5 || it % 10 == 0 || span < tol {
                eprintln!(
                    "  P2 it {:3}: r=[{:.9}, {:.9}] span={:.2e} du=[{}, {}] u=[{}, {}] ({:.2}s)",
                    it, rmin / s_f, rmax / s_f, span, dmin, dmax, umin, umax, ts.elapsed().as_secs_f64()
                );
            }
            if (umin == 0 || umax == solver.vals.mask) && !refined_once {
                let (np, margin_u) = solver.refine(&pot);
                pot = np;
                refined_once = true;
                eprintln!("  Re-refined during Phase 2: m={}, margin={} units", pot.m, margin_u);
            }
            if it >= 10 && span < tol {
                break;
            }
            if total_sweeps >= maxit * 2 {
                break;
            }
        }
        let (np, margin_u) = solver.refine(&pot);
        pot = np;
        phase = 3;
        eprintln!("Refined after Phase 2: m={}, margin={} units", pot.m, margin_u);
        if let Some(ref cp) = ckpt_path {
            solver.save_ckpt(cp, &pot, g_est, phase);
        }
    }

    // Phase 3: Exact certification + repair polish
    let (mut best_r, mut u_min, mut u_max, dead, nostart) = solver.best_r(&pot);
    eprintln!(
        "Pre-repair exact: R={} S=2^{} rate={} K={} dead={} nostart={}",
        best_r, log2_s, rate_str(best_r, solver.s_scale), u_max - u_min, dead, nostart
    );
    assert_eq!(dead, 0, "dead states found!");
    assert_eq!(nostart, 0, "missing start states!");

    // Repair polish toward g_est (save pre-repair snapshot in case target is infeasible)
    let target = (g_est - pot.m.max(4)).max(best_r + 1);
    let skip_repair = std::env::var("SKIP_REPAIR").ok().as_deref() == Some("1");
    if target > best_r && !skip_repair {
        let pre_repair = unsafe { solver.vals.as_bytes() }.to_vec();
        eprintln!("=== Phase 3 (repair toward R={target}, rate={}) ===", rate_str(target, solver.s_scale));
        for it in 1..=60 {
            let ch = solver.repair(&pot, target, it % 2 == 0);
            if it <= 5 || it % 10 == 0 || ch == 0 {
                eprintln!("  repair it {:2}: changed={}", it, ch);
            }
            if ch == 0 { break; }
        }
        let (r2, mn2, mx2, d2, ns2) = solver.best_r(&pot);
        if r2 > best_r && d2 == 0 && ns2 == 0 {
            best_r = r2; u_min = mn2; u_max = mx2;
        } else {
            solver.vals.as_bytes_mut().copy_from_slice(&pre_repair);
        }
    }

    let k_bound = u_max - u_min;
    println!(
        "CERTIFIED k={} w={} (W={}) states={} S=2^{} R={} K={} rate={} (elapsed={:.1}s, rss={:.2} GB)",
        solver.g.k,
        solver.g.w,
        2 * solver.g.w,
        solver.idx.n,
        log2_s,
        best_r,
        k_bound,
        rate_str(best_r, solver.s_scale),
        t_all.elapsed().as_secs_f64(),
        peak_rss_kb() as f64 / 1048576.0
    );

    if let Some(ref cp) = ckpt_path {
        solver.save_ckpt(cp, &pot, g_est, 3);
    }
    if let Some(ref certp) = cert_path {
        solver.save_cert(certp, &pot, best_r, u_min, u_max);
    }
}
