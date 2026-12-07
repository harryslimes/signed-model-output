"""Checks integer_model.py against the formulas of INTEGER_MODEL.md written out with Python integers.

For two held-out windows it captures the integer inputs of layer 0's recurrence (qn, kn, sv, beta,
gamma) and recomputes o with unbounded Python integers, per section 6.5; it recomputes the first norm
n1 with math.isqrt, per FlashProve's section 5; and it recomputes the conv keys of layer 0. Every
value must be equal. Usage: python test_exact.py [variant-name]
"""

import math
import sys

import numpy as np
import torch

import float_ref
from fit_scales import fit, record_maxima
from integer_model import IntModel
from measure import VARIANTS

HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))


def rq(a, k):
    return (a + (1 << (k - 1))) >> k


def main():
    vname = sys.argv[1] if len(sys.argv) > 1 else "fine_all"
    cfg, W = float_ref.load_weights()
    mx = record_maxima(cfg, W, torch.from_numpy(np.load(f"{HERE}/data/calib.npy")[:16]).long())
    var = VARIANTS[vname]
    m = IntModel(cfg, W, fit(cfg, mx, var.get("state_bits", 21)), var)
    toks = torch.from_numpy(np.load(f"{HERE}/data/heldout.npy")[:2]).long()
    cap = {}
    m.forward(toks, lambda n, l, t, E: cap.__setitem__((n, l), t.clone()) if l in (0, None) else None)
    Lw = m.L[0]
    E = Lw["E"]
    nk, nv = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
    dk, dv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
    ed, ES, Ek, Ev = m.v["ed"], E["S"], E["kn"], Lw["E_sv"]
    qn, kn = cap[("qn", 0)].tolist(), cap[("kn", 0)].tolist()
    sv = cap[("sv", 0)].tolist()
    beta, gamma = cap[("beta", 0)].tolist(), cap[("gamma", 0)].tolist()
    o_model = cap[("o", 0)].tolist()
    rep = nv // nk
    checked = 0
    for b in range(2):
        for h in range(nv):
            g = h // rep
            S = [[0] * dv for _ in range(dk)]
            for t in range(toks.shape[1]):
                k = kn[b][t][g]
                q = qn[b][t][g]
                v = sv[b][t][h * dv : (h + 1) * dv]
                gm, bt = gamma[b][t][h], beta[b][t][h]
                for j in range(dv):
                    Pk = sum(S[i][j] * k[i] for i in range(dk))
                    mem = rq(gm * Pk, ed + Ek)
                    vs = v[j] << (ES - Ev) if ES >= Ev else rq(v[j], Ev - ES)
                    delta = rq(bt * (vs - mem), 16)
                    for i in range(dk):
                        S[i][j] = rq(gm * S[i][j] * (1 << Ek) + k[i] * delta * (1 << ed), ed + Ek)
                for j in range(dv):
                    o = rq(sum(S[i][j] * q[i] for i in range(dk)), Lw["ko"])
                    assert o == o_model[b][t][h][j], (b, t, h, j, o, o_model[b][t][h][j])
                    checked += 1
    # the first norm
    x = cap[("x", 0)].tolist()
    n1 = cap[("n1", 0)].tolist()
    for b in range(2):
        for t in range(toks.shape[1]):
            row = x[b][t]
            sigma = math.isqrt(sum(v * v for v in row) + m.eps_stream)
            Rc = ((1 << Lw["M1"]) + sigma // 2) // sigma
            for kk, v in enumerate(row):
                assert max(-2047, min(2047, rq(v * Rc, Lw["K1"]))) == n1[b][t][kk]
                checked += 1
    # the conv keys of layer 0 (q part)
    cq = cap[("cq", 0)].tolist()
    keys = cap[("convq", 0)].tolist()
    C = Lw["Cq"].tolist()
    for b in range(2):
        for t in range(toks.shape[1]):
            for c in range(len(C)):
                acc = sum(C[c][tau] * cq[b][t - 3 + tau][c] for tau in range(4) if t - 3 + tau >= 0)
                assert rq(acc, Lw["kconvq"]) == keys[b][t][c]
                checked += 1
    print(f"test_exact ({vname}): {checked} values equal")


if __name__ == "__main__":
    main()
