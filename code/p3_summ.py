"""P3 summaries. attn JSON -> per-layer table (head mean and best head) of the cross-view mass share within k patches of
the GT epipolar segment / GT match, with chance; run JSON(s) -> per config means and paired change vs base.
Usage: p3_summ.py attn f.json [...];  p3_summ.py run f.json [...] [--by s]"""
import json, sys
from collections import defaultdict
import numpy as np


def attn(files):
    for f in files:
        d = json.load(open(f))
        print(f"== {f} {d['meta']['model']} {d['meta']['data']}")
        for c, rec in d["attn"].items():
            print(f"-- cfg {c}")
            print(" L | cross | epi1  epi2  epi4 (chance 1/2/4)          | best-head epi2 | match1 match2 (chance)  | best match2")
            for l in sorted(rec, key=int):
                a = {k: np.array(v) for k, v in rec[l].items()}
                n = a["n"]
                cr = a["cross"] / n
                ef = {b: a[f"epi_frac{b}"] / n for b in (1, 2, 4)}
                ch = {b: a[f"chance{b}"][0] / n[0] for b in (1, 2, 4)}
                s = (f"{int(l):2d} | {cr.mean():.3f} | {ef[1].mean():.3f} {ef[2].mean():.3f} {ef[4].mean():.3f} "
                     f"({ch[1]:.3f}/{ch[2]:.3f}/{ch[4]:.3f}) | h{ef[2].argmax():02d} {ef[2].max():.3f}")
                if a["n_m"][0] > 0:
                    nm = a["n_m"]
                    mf = {b: a[f"match_frac{b}"] / nm for b in (1, 2)}
                    mc = {b: a[f"mchance{b}"][0] / nm[0] for b in (1, 2)}
                    s += f" | {mf[1].mean():.3f} {mf[2].mean():.3f} ({mc[1]:.3f}/{mc[2]:.3f}) | h{mf[2].argmax():02d} {mf[2].max():.3f}"
                print(s)


def run(files, by=None):
    rows = [r for f in files for r in json.load(open(f))["rows"]]
    base = {r["key"]: r for r in rows if r["cfg"] == "base"}
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get(by) if by else None, r["cfg"])].append(r)
    keys = ["depth_absrel", "depth_d125", "auc5", "auc15", "auc30", "rerr_med", "terr_med"]
    print(f"{'group':>8} {'cfg':28s} n   " + " ".join(f"{k:>12s}" for k in keys) + "   dAbsRel%  (paired, wins)")
    for (g, c), rs in sorted(groups.items(), key=lambda t: (str(t[0][0]), t[0][1] != "base", t[0][1])):
        vals = [np.mean([r[k] for r in rs if k in r]) if any(k in r for r in rs) else np.nan for k in keys]
        s = f"{str(g):>8} {c:28s} {len(rs):3d} " + " ".join(f"{v:12.4f}" for v in vals)
        if c != "base" and "depth_absrel" in rs[0]:
            pr = [(r["depth_absrel"], base[r["key"]]["depth_absrel"]) for r in rs if r["key"] in base]
            if pr:
                a, b = np.array(pr).T
                s += f"   {100 * (a.mean() / b.mean() - 1):+6.1f}%  wins {int((a < b).sum())}/{len(a)}"
        print(s)


if __name__ == "__main__":
    mode, files = sys.argv[1], [f for f in sys.argv[2:] if not f.startswith("--")]
    by = sys.argv[sys.argv.index("--by") + 1] if "--by" in sys.argv else None
    if by:
        files = [f for f in files if f != by]
    attn(files) if mode == "attn" else run(files, by)
