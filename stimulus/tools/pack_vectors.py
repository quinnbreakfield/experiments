"""Packs emotion-extract's control-vector GGUFs into one file the browser downloads.

    python tools/pack_vectors.py vectors-src web/model --gain 5

Writes
  vectors.bin   float32 [n_emotions][n_layer-1][n_embd]  (slot il-1 holds layer il)
  vectors.json  {"emotions": [...], "n_layer", "n_embd", "defaults": {...}, "model": ...}

Like emotion-server, every emotion is rescaled so that at each layer it has the mean norm of all
emotions at that layer: strength 1.0 is then the same dose for every emotion.
Pure Python (no numpy): the files are small (a few MB).
"""
import argparse
import array
import json
import math
import os
import struct
import sys

GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_gguf_f32_tensors(path):
    """Returns {name: array('f')} for the F32 tensors of a GGUF file."""
    with open(path, "rb") as f:
        data = f.read()
    off = 0

    def take(fmt):
        nonlocal off
        v = struct.unpack_from("<" + fmt, data, off)
        off += struct.calcsize("<" + fmt)
        return v[0]

    def string():
        nonlocal off
        n = take("Q")
        s = data[off:off + n].decode("utf-8", "replace")
        off += n
        return s

    def value(t):
        if t in GGUF_SCALARS:
            return take(GGUF_SCALARS[t])
        if t == 8:
            return string()
        if t == 9:
            at, n = take("I"), take("Q")
            return [value(at) for _ in range(n)]
        raise ValueError(f"unknown gguf type {t}")

    if data[:4] != b"GGUF":
        raise ValueError(f"{path}: not a GGUF file")
    off = 4
    take("I")  # version
    n_tensors, n_kv = take("Q"), take("Q")
    alignment = 32
    for _ in range(n_kv):
        k = string()
        v = value(take("I"))
        if k == "general.alignment":
            alignment = v
    infos = []
    for _ in range(n_tensors):
        name = string()
        nd = take("I")
        dims = [take("Q") for _ in range(nd)]
        typ, toff = take("I"), take("Q")
        infos.append((name, dims, typ, toff))
    base = (off + alignment - 1) // alignment * alignment
    out = {}
    for name, dims, typ, toff in infos:
        if typ != 0:
            raise ValueError(f"{path}: tensor {name} is not F32")
        n = math.prod(dims)
        a = array.array("f")
        a.frombytes(data[base + toff: base + toff + 4 * n])
        out[name] = a
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="directory with <emotion>.gguf + meta.json from emotion-extract --center")
    ap.add_argument("out", help="output directory (e.g. web/model)")
    ap.add_argument("--gain", type=float, default=5.0)
    ap.add_argument("--layer-start", type=int)
    ap.add_argument("--layer-end", type=int)
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.src, "meta.json"), encoding="utf-8"))
    n_layer, n_embd = meta["n_layer"], meta["n_embd"]
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(a.src) if f.endswith(".gguf"))

    vecs = {}
    for n in names:
        t = read_gguf_f32_tensors(os.path.join(a.src, n + ".gguf"))
        full = array.array("f", bytes(4 * n_embd * (n_layer - 1)))
        for il in range(1, n_layer):
            d = t.get(f"direction.{il}")
            if d is None:
                continue
            if len(d) != n_embd:
                sys.exit(f"{n}: direction.{il} has {len(d)} values, expected {n_embd}")
            full[(il - 1) * n_embd: il * n_embd] = d
        vecs[n] = full

    # per-layer norm equalization (same as emotion-server)
    for il in range(1, n_layer):
        o = (il - 1) * n_embd
        norms = {n: math.sqrt(sum(x * x for x in vecs[n][o:o + n_embd])) for n in names}
        mean = sum(norms.values()) / len(norms)
        for n in names:
            if norms[n] > 1e-12:
                f = mean / norms[n]
                v = vecs[n]
                for c in range(o, o + n_embd):
                    v[c] *= f

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "vectors.bin"), "wb") as f:
        for n in names:
            vecs[n].tofile(f)
    info = {
        "model": meta.get("model", ""),
        "emotions": names,
        "n_layer": n_layer,
        "n_embd": n_embd,
        "defaults": {
            "layer_start": a.layer_start or n_layer // 5,
            "layer_end": a.layer_end or n_layer * 3 // 4,
            "gain": a.gain,
        },
        "coherent_range": [-2.0, 2.0],
        "recommended_range": [-3.0, 3.0],
    }
    json.dump(info, open(os.path.join(a.out, "vectors.json"), "w", encoding="utf-8"), indent=2)
    size = os.path.getsize(os.path.join(a.out, "vectors.bin"))
    print(f"packed {len(names)} emotions ({n_layer} layers x {n_embd}) -> {a.out} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
