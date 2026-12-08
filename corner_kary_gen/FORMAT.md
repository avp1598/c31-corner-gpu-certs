# KCRNCRT1 / KCRNCRT2 certificate layout (corner-kary-gen)

All integers little-endian. Written by `Solver::save_cert` in `src/main.rs`.
KCRNCRT1 is Frazier's original format (unchanged). KCRNCRT2 is identical except
(a) the magic and (b) `str_ranks` entries are u64 instead of u32. A solver writes
KCRNCRT2 iff `k^(2w-1) > 2^32` (otherwise KCRNCRT1), so every certificate that fits
KCRNCRT1 is still emitted as KCRNCRT1 byte-for-byte compatible with Frazier's tools.

```
off  size  field
0    8     magic   0x4b43524e43525431 ("KCRNCRT1")  or  0x4b43524e43525432 ("KCRNCRT2")
8    4     k       alphabet size (2..16)
12   4     w       half width (total corner width W = 2w)
16   4     vbits   bits per stored potential (16..32; default 24)
20   4     m_arms  number of arm buckets (see "buckets")
24   8     n_states
32   8     S       rate scale (2^log2_s, 2^30 by default)
40   8     R       certified rate numerator: gamma_k >= R/S   (i64)
48   8     K       K_bound = max U - min U   (i64)
56   8     pot_m   potential step m (i64)
64   8*(2w+1)  pot_off_shifted[i], i = 2*sv + diff (i64)  (already shifted so min U = 0, max U = K)
...  8*(m_arms+1)  bucket_off[0..=m_arms] (u64 prefix sums; bucket_off[0]=0, [m_arms]=n_states)
...  n_states * (4 | 8)   str_ranks   (u32 for CRT1, u64 for CRT2), strictly increasing inside each bucket
...  ceil(n_states*vbits/8)  vals_packed (bit-packed, LSB-first, vbits per state, state order = bucket order)
```
U(s) = pot_off_shifted[off_idx(bucket(s))] + pot_m * val(s), with val(s) the vbits-bit field of state s
(index = global slot = bucket_off[ar] + position inside bucket).

## Buckets (arm_rank)
Enumerate `sv = 0..=w`; for each sv: (a) diff=0: all (dv, dh) with popcount(dv)=popcount(dh)=sv, dv ascending outer, dh ascending inner
(dv, dh iterate over d in 0..2^w grouped by popcount, ascending d); (b) if sv < w, diff=1: popcount(dv)=sv, popcount(dh)=sv+1.
Bucket index = order of appearance. `off_idx = 2*sv + diff`. (Identical to Frazier's `Geo::new`.)

## str_rank (state key inside bucket)
State = (x, y, dv, dh), x,y in {0..k-1}^w (x[0] is the position adjacent to the corner, i.e. bit 0 of dv/dh = first position).
lx = lead1s[dv] = number of consecutive 1 bits of dv starting at bit 0 (trailing_zeros(~dv)); ly = lead1s[dh] likewise.
Active letters = x[lx..w) followed by y[ly..w). Relabel letters in order of first appearance along that sequence (S_k
canonicalization) to 0,1,2,...; the first active letter is therefore always 0 and is omitted.
str_rank = base-k number whose digits (most significant first) are the relabelled letters of the active sequence minus its first
element: 2w-1-lx-ly digits at most. For sv == sh (diff=0) the state is also canonicalized under arm swap (x,dv)<->(y,dh):
take the lexicographically smaller (arm_rank, str_rank) of the two orientations. For sv > sh the arms are swapped so that the
stored bucket always has sv <= sh.
Digit-count bound: str_rank < k^(2w-1). CRT1 requires k^(2w-1) <= 2^32; CRT2 allows up to 2^48 (generator asserts this).
Internal generator key = (arm_rank << 48) | str_rank (not stored in the certificate).

## Certified inequality (checker semantics, unchanged from Frazier)
For every stored state s (move set: diff==0 -> DOWN and RIGHT; diff==1 -> RIGHT only), some move m satisfies
`k*(U(s)+R) <= k*S*rew(m) + sum_{b=0}^{k-1} U(succ(s,m,b))`, all successors exist in the table, 0 <= U <= K,
and all canonical starts (x,y,0,0) exist. Then gamma_k >= R/S.
