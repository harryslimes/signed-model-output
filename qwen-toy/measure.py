"""Integer model against the float reference on held-out windows.

For each variant of the integer model (integer_model.DEFAULT_VARIANT and the variants below) it
reports top-1 agreement with the float64 reference (overall, per position, and where the float
margin between the best two tokens is at least 0.5), the range-condition statistics per site, and
the relative error ||int - float|| / ||float|| at every site (the integer model's dequantized value
against the float model's value at the same site, on the same tokens).

Usage: python measure.py [--n 256] [--variants default,fine_all,...] [--out results.json]
"""

import argparse
import json
import os
import time

import numpy as np
import torch

import float_ref
from fit_scales import fit, record_maxima
from integer_model import IntModel, Ranges

HERE = os.path.dirname(os.path.abspath(__file__))

VARIANTS = {
    "default": {},
    "conv_fine": {"conv_silu": "fine"},
    "mlp_fine": {"mlp_silu": "fine"},
    "z_fine": {"z_silu": "fine"},
    "fine_all": {"conv_silu": "fine", "mlp_silu": "fine", "z_silu": "fine"},
    "decay_public": {"decay": "public"},
    "state16": {"state_bits": 16},
    "state12": {"state_bits": 12},
}
FINE = {"conv_silu": "fine", "mlp_silu": "fine", "z_silu": "fine"}
VARIANTS.update({
    "fine_but_conv_ts": dict(FINE, conv_silu="ts"),
    "fine_but_mlp_ts": dict(FINE, mlp_silu="ts"),
    "fine_but_z_ts": dict(FINE, z_silu="ts"),
    "fine_decay_public": dict(FINE, decay="public"),
    "fine_ed12": dict(FINE, ed=12),
    "fine_state16": dict(FINE, state_bits=16),
    "fine_state12": dict(FINE, state_bits=12),
    "fine_state10": dict(FINE, state_bits=10),
    "fine_state8": dict(FINE, state_bits=8),
    "fine_state6": dict(FINE, state_bits=6),
})


def run(cfg, W, toks, maxima, variants, chunk=64, site_errors=True):
    results = {}
    float_cache = []
    t0 = time.time()
    for s in range(0, toks.shape[0], chunk):
        rec = {}
        lam = float_ref.forward(cfg, W, toks[s : s + chunk], lambda n, l, t: rec.__setitem__((n, l), t))
        top2 = lam.topk(2, dim=-1).values
        float_cache.append((rec, lam.argmax(-1), top2[..., 0] - top2[..., 1], lam))
    t_float = time.time() - t0
    for vname in variants:
        var = VARIANTS[vname]
        sc = fit(cfg, maxima, var.get("state_bits", 21))
        t0 = time.time()
        model = IntModel(cfg, W, sc, {k: v for k, v in var.items()})
        R = Ranges(toks.shape[0])
        err, growth = {}, {}
        kls, dlog = [], 0.0
        agree, margins = [], []
        for ci, s in enumerate(range(0, toks.shape[0], chunk)):
            frec, farg, fmargin, flam = float_cache[ci]
            Rc = Ranges(min(chunk, toks.shape[0] - s))

            def rec(name, layer, t, E):
                if name in ("S_absmax", "delta_absmax"):
                    pm = growth.setdefault(f"{name}@{layer}", torch.zeros(t.shape[1], dtype=torch.float64))
                    torch.maximum(pm, t.amax(0).to(torch.float64) / 2.0**E, out=pm)
                if not site_errors:
                    return
                f = frec.get((name, layer))
                if f is None:
                    return
                q = t.to(torch.float64) / 2.0**E
                a = err.setdefault(f"{name}@{layer}", [0.0, 0.0])
                a[0] += float(((q - f.reshape(q.shape)) ** 2).sum())
                a[1] += float((f**2).sum())

            lam = model.forward(toks[s : s + chunk], rec, Rc)
            agree.append(lam.argmax(-1) == farg)
            margins.append(fmargin)
            li = lam.to(torch.float64) / 2.0**model.E_logit
            lpf, lpi = torch.log_softmax(flam, -1), torch.log_softmax(li, -1)
            kls.append((lpf.exp() * (lpf - lpi)).sum(-1).flatten())
            dlog = max(dlog, float((li - flam).abs().max()))
            R.fail[s : s + Rc.B] = Rc.fail
            for key, e in Rc.stats.items():
                tot = R._entry(*key, e["limit"])
                for f in ("n", "violations", "clamped", "windows_failing"):
                    tot[f] += e[f]
                tot["absmax"] = max(tot["absmax"], e["absmax"])
        agree = torch.cat(agree).double()
        margins = torch.cat(margins)
        big = margins >= 0.5
        results[vname] = {
            "variant": var,
            "n_positions": agree.numel(),
            "n_windows": agree.shape[0],
            "top1_agreement": agree.mean().item(),
            "top1_agreement_margin_ge_0.5": agree[big].mean().item(),
            "frac_positions_margin_ge_0.5": big.double().mean().item(),
            "per_position": agree.mean(0).tolist(),
            "disagreements": int((agree == 0).sum()),
            "float_margin_at_disagreements_max": float(margins[agree == 0].max()) if (agree == 0).any() else 0.0,
            "float_margin_at_disagreements_median": float(margins[agree == 0].median()) if (agree == 0).any() else 0.0,
            "kl_float_int_mean": float(torch.cat(kls).mean()),
            "kl_float_int_max": float(torch.cat(kls).max()),
            "max_abs_logit_diff": dlog,
            "windows_failing_any_range_condition": int(R.fail.sum()),
            "ranges": sorted([dict(e) for e in R.stats.values()], key=lambda e: (str(e["layer"]), e["site"])),
            "site_rel_error": {k: (v[0] / v[1]) ** 0.5 for k, v in err.items() if v[1] > 0},
            "state_growth_per_position": {k: v.tolist() for k, v in growth.items()},
            "seconds": time.time() - t0,
            "scales": {k: v for k, v in sc.items() if k != "maxima"},
            "E_logit": model.E_logit,
        }
        print(f"{vname:18s} top1 {results[vname]['top1_agreement']:.4f} (n={agree.numel()}) "
              f"margin>=0.5: {results[vname]['top1_agreement_margin_ge_0.5']:.4f} "
              f"disagree at float margin <= {results[vname]['float_margin_at_disagreements_max']:.3f} "
              f"KL {results[vname]['kl_float_int_mean']:.1e} "
              f"windows failing ranges {int(R.fail.sum())}/{agree.shape[0]}  {time.time() - t0:.1f}s", flush=True)
    return results, t_float


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{HERE}/ckpt")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--variants", default="default")
    ap.add_argument("--out", default=f"{HERE}/results/measure.json")
    ap.add_argument("--long", type=int, default=0, help="use windows of this many tokens (stress test)")
    ap.add_argument("--chunk", type=int, default=64)
    args = ap.parse_args()
    torch.set_num_threads(min(16, os.cpu_count()))
    cfg, W = float_ref.load_weights(args.ckpt)
    t0 = time.time()
    maxima = record_maxima(cfg, W, torch.from_numpy(np.load(f"{HERE}/data/calib.npy")).long())
    t_cal = time.time() - t0
    if args.long:
        # args.n windows of args.long tokens from the held-out stream, each starting after an id 0
        val = np.fromfile(f"{HERE}/data/val.bin", dtype=np.uint16).astype(np.int64)
        starts = np.flatnonzero(val == 0)[:: 7]
        starts = [s for s in starts if s + args.long <= len(val)][: args.n]
        toks = torch.from_numpy(np.stack([val[s : s + args.long] for s in starts])).long()
    else:
        toks = torch.from_numpy(np.load(f"{HERE}/data/heldout.npy")[: args.n]).long()
    variants = list(VARIANTS) if args.variants == "all" else args.variants.split(",")
    res, t_float = run(cfg, W, toks, maxima, variants, chunk=args.chunk)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"calibration_seconds": t_cal, "float_seconds": t_float, "maxima": maxima, "variants": res},
              open(args.out, "w"), indent=1)
    print(f"calibration {t_cal:.1f}s, float pass {t_float:.1f}s; wrote {args.out}")


if __name__ == "__main__":
    main()
