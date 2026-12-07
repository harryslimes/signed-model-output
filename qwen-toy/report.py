"""Print a short summary of a measure.py result file: agreement per variant, the sites where the
relative error grows most, and the range-condition headroom.

Usage: python report.py results/measure.json [variant ...]
"""

import json
import math
import sys


def main():
    r = json.load(open(sys.argv[1]))
    V = r["variants"]
    print(f"{'variant':20s} {'top1':>7s} {'n':>6s} {'m>=0.5':>7s} {'pos0-7':>7s} {'pos56-63':>8s} fail")
    for name, d in V.items():
        pp = d["per_position"]
        print(f"{name:20s} {d['top1_agreement']:7.4f} {d['n_positions']:6d} {d['top1_agreement_margin_ge_0.5']:7.4f} "
              f"{sum(pp[:8]) / 8:7.4f} {sum(pp[-8:]) / 8:8.4f} {d['windows_failing_any_range_condition']}/{d['n_windows']}")
    for name in sys.argv[2:] or list(V)[:1] + list(V)[-1:]:
        d = V[name]
        err = d["site_rel_error"]
        print(f"\n[{name}] largest relative errors (||int - float|| / ||float||):")
        for k, e in sorted(err.items(), key=lambda kv: -kv[1])[:8]:
            print(f"  {k:16s} {e:.4f}")
        print(f"[{name}] range conditions (limb limits) with the least headroom (bits = log2(limit / max)):")
        rows = [(math.log2(e["limit"][1] / max(1, e["absmax"])), e) for e in d["ranges"] if e["limit"][1] != 2047]
        for hb, e in sorted(rows, key=lambda x: x[0])[:8]:
            print(f"  {e['site']:10s} layer {str(e['layer']):4s} max {e['absmax']:>9d} limit {e['limit'][1]:>12d} "
                  f"headroom {hb:5.1f} bits  violations {e['violations']}")
        cl = [e for e in d["ranges"] if e["limit"][1] == 2047 and e["clamped"]]
        print(f"[{name}] 12-bit cells that clamped: " + (", ".join(
            f"{e['site']}@{e['layer']} {e['clamped']}/{e['n']}" for e in cl) or "none"))

if __name__ == "__main__":
    main()
