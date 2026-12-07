"""Fit the integer model's power-of-two exponents on calibration windows, in the spirit of FlashProve's
scales/ (static calibration by the largest absolute value, scales that are powers of two).

record_maxima(cfg, W, tokens) runs float_ref.forward and returns the largest |value| at every site
and layer. fit(cfg, maxima, state_bits) turns them into exponents (INTEGER_MODEL.md, section 10):

  cell site   (12-bit cell)          Es = largest E with mx 2^E <= 2,047
  norm site   (cell, also M - K)     the same, at most 14
  wide site   (16-bit, unclamped)    Es = largest E with mx 2^E <= 2^14 (one bit below the limb limit)
  state S     (three limbs)          Es = largest E with mx 2^E <= 2^state_bits
  table keys, table outputs          fixed (8 for every key; 6 for Ts; 16 for Sig; ed for the decay),
                                     except the fitted SiLU tables of variant 'fine': key exponent
                                     largest E <= 12 with mx 2^E <= 2^14, output exponent largest E
                                     with mx 2^E <= 4,095

The shifts themselves are computed in integer_model.IntModel from these exponents and the weight
exponents, as in scales/README.md, "The shifts". e_res is fixed at 11, FlashProve's default.

Usage: python fit_scales.py [--state-bits 21]  ->  writes scales.json
"""

import argparse
import json
import math
import os

import numpy as np
import torch

import float_ref

HERE = os.path.dirname(os.path.abspath(__file__))
E_RES = 11


def record_maxima(cfg, W, tokens, chunk=32):
    mx = {}

    def rec(name, layer, t):
        key = f"{name}@{layer}"
        mx[key] = max(mx.get(key, 0.0), float(t.abs().max()))

    for s in range(0, tokens.shape[0], chunk):
        float_ref.forward(cfg, W, tokens[s : s + chunk], rec)
    return mx


def _largest(mx, limit):
    e = math.floor(math.log2(limit / mx))
    while mx * 2.0 ** (e + 1) <= limit:
        e += 1
    while mx * 2.0**e > limit:
        e -= 1
    return e


def cell(mx):
    return _largest(mx, 2047)


def wide(mx):
    return _largest(mx, 1 << 14)


def table_out(mx):
    """Output exponent of a fitted SiLU table: largest E with mx 2^E <= 4,095 (Ts's smax)."""
    return _largest(mx, 4095)


def key(mx):
    """Key exponent of a fitted SiLU table: largest E <= 12 with mx 2^E <= 2^14."""
    return min(12, _largest(mx, 1 << 14))


def fit(cfg, mx, state_bits=21):
    g = lambda name, l: mx[f"{name}@{l}"]
    layers = []
    for l, kind in enumerate(cfg["layer_types"]):
        E = {"n1": min(14, cell(g("n1", l))), "n2": min(14, cell(g("n2", l))), "mlp_u": cell(g("mlp_u", l)),
             "mlp_s_eo": table_out(g("mlp_s", l)), "mlp_gk_eg": key(g("mlp_gk", l))}
        if kind == "linear_attention":
            for name in ("cq", "ck", "cv", "qn", "kn", "gn"):
                E[name] = cell(g(name, l))
            for name in ("sq", "sk", "sv", "sz"):
                E[name + "_eo"] = table_out(g(name, l))
            for name in ("convq", "convk", "convv", "zk"):
                E[name + "_eg"] = key(g(name, l))
            E["S"] = _largest(g("S_absmax", l), 1 << state_bits)
            E["o"] = wide(g("o", l))
        else:
            for name in ("v", "qna", "kna", "qr", "kr"):
                E[name] = cell(g(name, l))
            for name in ("qw", "kw"):
                E[name] = wide(g(name, l))
        layers.append(E)
    return {"e_res": E_RES, "nF": min(14, cell(mx["nF@None"])), "state_bits": state_bits, "layers": layers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{HERE}/ckpt")
    ap.add_argument("--state-bits", type=int, default=21)
    ap.add_argument("--out", default=f"{HERE}/scales.json")
    args = ap.parse_args()
    cfg, W = float_ref.load_weights(args.ckpt)
    toks = torch.from_numpy(np.load(f"{HERE}/data/calib.npy")).long()
    mx = record_maxima(cfg, W, toks)
    sc = fit(cfg, mx, args.state_bits)
    sc["maxima"] = mx
    json.dump(sc, open(args.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in sc.items() if k != "maxima"}, indent=None))


if __name__ == "__main__":
    main()
