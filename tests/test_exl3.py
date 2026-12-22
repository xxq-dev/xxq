#!/usr/bin/env python3
"""Independent pure-Python checks of the original EXL3 decoder in build/xxq-exl3-decode."""
import math, os, random, struct, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "xxq-exl3-decode")
MUL1 = 0x83DCD12D
KINV = struct.unpack("<e", struct.pack("<H", 0x1EEE))[0]
KBIAS = struct.unpack("<e", struct.pack("<H", 0xC931))[0]


def f16_bits(x):
    return struct.unpack("<H", struct.pack("<e", x))[0]


def f16_val(h):
    return struct.unpack("<e", struct.pack("<H", h))[0]


def mul1_table():
    out = []
    for s in range(65536):
        x = (s * MUL1) & 0xFFFFFFFF
        bs = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)
        out.append(f16_val(f16_bits((1024 + bs) * KINV + KBIAS)))
    return out


TAB = mul1_table()


def perm():
    p = [0] * 256
    rows = (0, 1, 8, 9)
    for t in range(32):
        r0, c0 = (t % 4) * 2, t // 4
        for j, (r, c) in enumerate(
            [(r0 + r, c0) for r in rows] + [(r0 + r, c0 + 8) for r in rows]
        ):
            p[t * 8 + j] = r * 16 + c
    return p


PERM = perm()


def step_end(k2, t):
    if k2 % 2 == 0:
        return (t + 1) * (k2 // 2)
    ka = k2 // 2
    return ((t + 1) // 2) * k2 + (ka if t % 2 == 0 else 0)


def states_of_tile(tile_u16, k2):
    nw = 4 * k2
    words32 = [tile_u16[2 * i] | (tile_u16[2 * i + 1] << 16) for i in range(nw)]
    st = []
    for t in range(256):
        e = step_end(k2, t)
        hi = (e - 1) // 32
        lo = (hi + nw - 1) % nw
        v = (words32[lo] << 32) | words32[hi]
        st.append((v >> ((hi + 1) * 32 - e)) & 0xFFFF)
    return st


def hadamard(v):
    # unnormalized Sylvester; normalize at end
    n = len(v)
    a = list(v)
    length = 1
    while length < n:
        for i in range(0, n, 2 * length):
            for j in range(i, i + length):
                x, y = a[j], a[j + length]
                a[j] = x + y
                a[j + length] = x - y
        length *= 2
    s = 1.0 / math.sqrt(n)
    return [x * s for x in a]


def q_as_float(bits_bytes):
    return struct.unpack("<%de" % (len(bits_bytes) // 2), bits_bytes)


def main():
    random.seed(1234)
    tmp = tempfile.mkdtemp(prefix="xxq_exl3_test_")
    try:
        for k2 in (4, 8, 10, 12, 16, 3, 5):
            # one tile states check
            words = 8 * k2  # uint16
            data = bytes(random.randrange(256) for _ in range(2 * words))
            tf = os.path.join(tmp, "tile.bin")
            of = os.path.join(tmp, "st.bin")
            open(tf, "wb").write(data)
            subprocess.check_call([BIN, "states", tf, str(k2), of])
            got = list(struct.unpack("<256H", open(of, "rb").read()))
            exp = states_of_tile(list(struct.unpack("<%dH" % words, data)), k2)
            assert got == exp, f"states mismatch k2={k2}"

        for k2 in (8, 10, 12):
            kt, nt = 3, 2
            words = 8 * k2
            nbytes = kt * nt * words * 2
            data = bytes(random.randrange(256) for _ in range(nbytes))
            tf = os.path.join(tmp, "tr.bin")
            of = os.path.join(tmp, "inner.f32")
            open(tf, "wb").write(data)
            subprocess.check_call([BIN, "inner", tf, str(kt), str(nt), str(k2), of])
            got = struct.unpack("<%df" % (kt * 16 * nt * 16), open(of, "rb").read())
            exp = [0.0] * (kt * 16 * nt * 16)
            u16 = list(struct.unpack("<%dH" % (nbytes // 2), data))
            for i in range(kt):
                for j in range(nt):
                    base = (i * nt + j) * words
                    st = states_of_tile(u16[base:base + words], k2)
                    for t in range(256):
                        p = PERM[t]
                        r, c = p >> 4, p & 15
                        exp[(16 * i + r) * (16 * nt) + 16 * j + c] = TAB[st[t]]
            assert len(got) == len(exp)
            for a, b in zip(got, exp):
                assert a == b, f"inner mismatch k2={k2}"

        # full weight check with random fp16 sign-and-scale vectors
        n_in = n_out = 128
        k2 = 10
        words = 8 * k2
        kt, nt = 8, 8
        data = bytes(random.randrange(256) for _ in range(kt * nt * words * 2))
        tr = os.path.join(tmp, "wtr.bin")
        open(tr, "wb").write(data)
        # tiny synthetic pack fixture for the weight command
        suh = [f16_bits(random.uniform(-1.5, 1.5)) for _ in range(n_in)]
        svh = [f16_bits(random.uniform(-1.5, 1.5)) for _ in range(n_out)]
        # compare weight transform entirely in Python from expected inner
        u16 = list(struct.unpack("<%dH" % (len(data) // 2), data))
        inner = [[0.0] * n_out for _ in range(n_in)]
        for i in range(kt):
            for j in range(nt):
                base = (i * nt + j) * words
                st = states_of_tile(u16[base:base + words], k2)
                for t in range(256):
                    p = PERM[t]
                    inner[16 * i + (p >> 4)][16 * j + (p & 15)] = TAB[st[t]]
        # Hk on inputs + suh
        mid = [[0.0] * n_out for _ in range(n_in)]
        for j in range(n_out):
            col = hadamard([inner[i][j] for i in range(n_in)])
            for i in range(n_in):
                mid[i][j] = col[i] * f16_val(suh[i])
        w = [[0.0] * n_out for _ in range(n_in)]
        for i in range(n_in):
            row = hadamard(mid[i])
            for j in range(n_out):
                w[i][j] = row[j] * f16_val(svh[j])
        # Build tiny pack directory with one dense tensor group.
        import json
        pack = os.path.join(tmp, "pack")
        os.makedirs(pack)
        buf = bytearray(4096)
        offs = {}
        for suffix, payload in ((".trellis", data), (".suh", struct.pack("<128H", *suh)),
                                 (".svh", struct.pack("<128H", *svh))):
            while len(buf) % 4096:
                buf.append(0)
            offs[suffix] = len(buf)
            buf += payload
        manifest = {
            "format": "xxq-pack", "version": 1, "total_size": len(buf),
            "sections": {"dense": {"offset": 4096, "size": 0, "tensors": {
                "t.trellis": {"dtype": "I16", "shape": [kt, nt, words], "offset": offs[".trellis"], "size": len(data)},
                "t.suh": {"dtype": "F16", "shape": [n_in], "offset": offs[".suh"], "size": 256},
                "t.svh": {"dtype": "F16", "shape": [n_out], "offset": offs[".svh"], "size": 256},
            }}},
        }
        mlen = len(json.dumps(manifest).encode())
        header = b"XXQPACK1" + struct.pack("<IQQQQ", 1, 4096, mlen, len(buf), len(buf) + mlen)
        header += b"\0" * (4096 - len(header))
        # fix header total to include manifest
        total = 4096 + len(buf) - 4096 + mlen
        header = b"XXQPACK1" + struct.pack("<IQQQQ", 1, 4096, mlen, len(buf), len(buf) + mlen)
        header += b"\0" * (4096 - len(header))
        with open(os.path.join(pack, "model.xxq"), "wb") as f:
            f.write(header)
            f.write(buf[4096:])
            f.write(json.dumps(manifest).encode())
        out = os.path.join(tmp, "w.f32")
        subprocess.check_call([BIN, "weight", pack, "t", out])
        got = struct.unpack("<%df" % (n_in * n_out), open(out, "rb").read())
        for j in range(n_out):
            for i in range(n_in):
                g = got[j * n_in + i]
                e = w[i][j]
                assert abs(g - e) <= 1e-4 * max(1.0, abs(e)), f"weight mismatch {i},{j}: {g} vs {e}"
        print("EXL3 TESTS PASSED")
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
