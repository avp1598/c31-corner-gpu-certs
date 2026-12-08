#!/usr/bin/env python3
"""kcert_corrupt.py -- write corrupted COPIES of a KCRNCRT1 certificate (never modifies the source).
  kcert_corrupt.py raw-plus1      SRC DST SLOT          +1 to stored raw potential of SLOT
  kcert_corrupt.py raw-minus1     SRC DST SLOT          -1 to stored raw potential of SLOT (SLOT must have raw>0)
  kcert_corrupt.py R-plus         SRC DST T             header R -> R+T
  kcert_corrupt.py delete-start   SRC DST               remove the entry of start state (0^w,1^w,0,0)
  kcert_corrupt.py alter-start    SRC DST               change that entry's str_rank to an unused neighbouring value
  kcert_corrupt.py swap-sr        SRC DST               swap the str_ranks of the first two states of the largest bucket
  kcert_corrupt.py swap-pot       SRC DST SLOT          swap raw potential of SLOT with a larger-raw state of its bucket
"""
import sys, struct, shutil, os
import numpy as np

def hdr(b):
    magic, k, w, vbits, m_arms, n = struct.unpack_from('<QIIIIQ', b, 0)
    S, R, K, pm = struct.unpack_from('<qqqq', b, 32)
    assert magic in (0x4b43524e43525431, 0x4b43524e43525432)
    wide = magic == 0x4b43524e43525432; sw = 8 if wide else 4
    off_pot = 64; off_b = off_pot + 8 * (2 * w + 1); off_sr = off_b + 8 * (m_arms + 1)
    off_v = off_sr + sw * n
    return dict(wide=wide, sw=sw, k=k, w=w, vbits=vbits, m=m_arms, n=n, S=S, R=R, K=K, pm=pm, off_b=off_b, off_sr=off_sr, off_v=off_v)

def get_raw(b, h, i):
    bit = i * h['vbits']; o = h['off_v'] + (bit >> 3)
    word = int.from_bytes(bytes(b[o:o + 8]), 'little')
    return (word >> (bit & 7)) & ((1 << h['vbits']) - 1)

def set_raw(b, h, i, val):
    vb = h['vbits']; bit = i * vb; o = h['off_v'] + (bit >> 3); sh = bit & 7
    nb = (sh + vb + 7) // 8
    word = int.from_bytes(bytes(b[o:o + nb]), 'little')
    mask = ((1 << vb) - 1) << sh
    word = (word & ~mask) | ((val & ((1 << vb) - 1)) << sh)
    b[o:o + nb] = word.to_bytes(nb, 'little')

def buckets(b, h):
    return np.frombuffer(b, dtype='<u8', count=h['m'] + 1, offset=h['off_b'])

def start_sr(h):
    k, w = h['k'], h['w']
    return sum(k ** i for i in range(w))      # digits 0^(w-1) 1^w  (first digit of 0^w dropped)

def find_start_slot(b, h):
    bo = buckets(b, h); lo, hi = int(bo[0]), int(bo[1])
    sr = np.frombuffer(b, dtype=('<u8' if h['wide'] else '<u4'), count=h['n'], offset=h['off_sr'])
    j = lo + int(np.searchsorted(sr[lo:hi], start_sr(h)))
    assert j < hi and sr[j] == start_sr(h), "start state not found in arm 0"
    return j, sr

def main():
    op, src, dst = sys.argv[1:4]
    assert os.path.abspath(src) != os.path.abspath(dst)
    b = bytearray(open(src, 'rb').read()); h = hdr(b)
    if op == 'raw-plus1':
        s = int(sys.argv[4]); set_raw(b, h, s, get_raw(b, h, s) + 1)
    elif op == 'raw-minus1':
        s = int(sys.argv[4]); r = get_raw(b, h, s); assert r > 0; set_raw(b, h, s, r - 1)
    elif op == 'R-plus':
        struct.pack_into('<q', b, 40, h['R'] + int(sys.argv[4]))
    elif op == 'alter-start':
        j, sr = find_start_slot(b, h)
        v = int(sr[j]); nxt = int(sr[j + 1]) if j + 1 < h['n'] else 1 << 32
        newv = v + 1 if v + 1 < nxt else v - 1
        struct.pack_into('<Q' if h['wide'] else '<I', b, h['off_sr'] + h['sw'] * j, newv)
    elif op == 'swap-sr':
        bo = buckets(b, h); sizes = np.diff(bo.astype(np.int64)); a = int(np.argmax(sizes)); lo = int(bo[a])
        f = '<QQ' if h['wide'] else '<II'; o = h['off_sr'] + h['sw'] * lo
        x = struct.unpack_from(f, b, o); struct.pack_into(f, b, o, x[1], x[0])
    elif op == 'swap-pot':
        s = int(sys.argv[4]); bo = buckets(b, h)
        arm = int(np.searchsorted(bo, s, side='right')) - 1; lo, hi = int(bo[arm]), int(bo[arm + 1])
        ra = get_raw(b, h, s); best = None
        for t in range(lo, hi):
            rt = get_raw(b, h, t)
            if rt > ra and (best is None or rt - ra > best[0]): best = (rt - ra, t)
        assert best, "no larger-potential state in bucket"
        t = best[1]; rb = get_raw(b, h, t); set_raw(b, h, s, rb); set_raw(b, h, t, ra)
    elif op == 'delete-start':
        j, sr = find_start_slot(b, h)
        n, vb = h['n'], h['vbits']
        bits = np.unpackbits(np.frombuffer(b, dtype=np.uint8, count=(n * vb + 7) // 8, offset=h['off_v']), bitorder='little')[:n * vb].reshape(n, vb)
        bits = np.delete(bits, j, axis=0)
        newv = np.packbits(bits.reshape(-1), bitorder='little').tobytes()
        newsr = np.delete(sr, j).astype('<u8' if h['wide'] else '<u4').tobytes()
        bo = buckets(b, h).copy(); bo[1:] = np.where(np.arange(1, h['m'] + 1) >= 1, bo[1:] - 1, bo[1:])
        out = bytearray(b[:h['off_b']]) + bo.astype('<u8').tobytes() + newsr + newv
        struct.pack_into('<Q', out, 24, n - 1)
        b = out
    else:
        sys.exit("unknown op")
    open(dst, 'wb').write(b)

main()
