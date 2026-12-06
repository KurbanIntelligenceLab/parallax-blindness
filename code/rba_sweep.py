"""Offline parameter sweep for the RBA-select decision rules (refine_ba.py --decision select, run with --lr_thresh inf)
on one F1-type set, and the pre-registered choice (ops/LOG.md, 23 Oct): the smallest parameter whose scene P(3D)
(GT relief >= min_relief) drops by at most 0.02 pooled over s > 0 and by at most 0.05 at any s level with >= 30 scenes.

Rules: lr (switch when the better alternative's likelihood ratio over the model exceeds tau) and se (switch when the
free-fit lam is confidently below 1/2: lam + z * SE < 0.5, flipped if lam < -0.5). The harness score q is the predicted
relief over the scene twin's GT relief, so a flat switch sets q to 0, and a flip or a kept model leaves the base q.
The free-lam rule of the first RBA version is approximated as q * |lam| when the gate is open."""
import argparse, glob, json, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rba_dir", required=True); ap.add_argument("--base_report", required=True)
    ap.add_argument("--set", required=True); ap.add_argument("--min_relief", type=float, default=0.02)
    ap.add_argument("--taus", default="0,5,10,20,50,100,200,500,1000,2000,5000,10000,100000")
    ap.add_argument("--zs", default="0,0.5,1,1.5,2,3,4,6,8")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rep = json.load(open(a.base_report)); rows = rep[f"f1_{a.set}_rows"]; rel = rep[f"f1_{a.set}_relief"]
    recs = []
    for f in sorted(glob.glob(os.path.join(a.rba_dir, "*.npz"))):
        z = np.load(f, allow_pickle=True)
        if "rba_hyp" not in z:
            continue
        sd = str(z["seq_dir"]); item = os.path.basename(sd.rstrip("/"))
        meta = json.load(open(os.path.join(sd, "meta.json")))
        if item not in rows:
            continue
        key = next((k for k in rows[item] if abs(float(k) - meta["s"]) < 1e-9), None)
        if key is None or meta["cls"] not in rows[item][key]:
            continue
        h = z["rba_hyp"]; ls = z["rba_lam_se"] if "rba_lam_se" in z else (np.nan, np.nan)
        recs.append(dict(s=float(key), cls=meta["cls"], q=float(rows[item][key][meta["cls"]]), relief=float(rel[item][key]),
                         gate=int(z["rba_gate"]), lr0=float(h[5]), lrm=float(h[6]), lam=float(ls[0]), se=float(ls[1])))
    print(f"[rba_sweep] {a.set}: {len(recs)} items with select outputs")
    levels = sorted({r["s"] for r in recs})

    def table(qfun):
        out = {}
        for s in levels:
            pr = [qfun(r) for r in recs if r["s"] == s and r["cls"] == "print"]
            sc = [qfun(r) for r in recs if r["s"] == s and r["cls"] == "scene" and r["relief"] >= a.min_relief]
            out[s] = ((float(np.mean(np.array(pr) > 0.5)) if pr else np.nan, len(pr)),
                      (float(np.mean(np.array(sc) > 0.5)) if sc else np.nan, len(sc)))
        return out

    def lr_rule(t):
        return lambda r: 0.0 if (r["gate"] and max(r["lr0"], r["lrm"]) > t and r["lr0"] >= r["lrm"]) else r["q"]

    def se_rule(zz):
        return lambda r: 0.0 if (r["gate"] and r["lam"] + zz * r["se"] < 0.5 and r["lam"] >= -0.5) else r["q"]

    base = table(lambda r: r["q"])
    res = {"base": base, "free_lam": table(lambda r: r["q"] * abs(r["lam"]) if r["gate"] else r["q"])}
    for t in a.taus.split(","):
        res[f"lr:{t}"] = table(lr_rule(float(t)))
    for zz in a.zs.split(","):
        res[f"se:{zz}"] = table(se_rule(float(zz)))

    pos = [s for s in levels if s > 0]

    def summary(tab):
        nsc = sum(base[s][1][1] for s in pos)
        pooled = sum((base[s][1][0] - tab[s][1][0]) * base[s][1][1] for s in pos) / max(nsc, 1)
        worst = max((base[s][1][0] - tab[s][1][0]) for s in pos if base[s][1][1] >= 30)
        hi = [s for s in levels if s >= 0.04]
        npr = sum(tab[s][0][1] for s in hi)
        pr = sum(tab[s][0][0] * tab[s][0][1] for s in hi) / max(npr, 1)
        return pooled, worst, pr

    print("rule        " + "  ".join(f"s={s:<5g} pr/sc" for s in levels) + "   scene-drop pooled/worst  print>=0.04")
    for name, tab in res.items():
        p, w, pr = summary(tab)
        print(f"{name:11s} " + "  ".join(f"{tab[s][0][0]:.2f}/{tab[s][1][0]:.2f}  " for s in levels) + f"   {p:+.3f}/{w:+.3f}   {pr:.3f}")
    print("n (print/scene) " + "  ".join(f"{base[s][0][1]}/{base[s][1][1]}" for s in levels))
    pick = {}
    for fam, grid in (("lr", a.taus.split(",")), ("se", a.zs.split(","))):
        ok = [g for g in grid if summary(res[f"{fam}:{g}"])[0] <= 0.02 and summary(res[f"{fam}:{g}"])[1] <= 0.05]
        pick[fam] = ok[0] if ok else grid[-1]
        print(f"pre-registered pick {fam}: {pick[fam]}  (print P3D pooled s>=0.04: {summary(res[f'{fam}:{pick[fam]}'])[2]:.3f})")
    pl, ps = summary(res[f"lr:{pick['lr']}"])[2], summary(res[f"se:{pick['se']}"])[2]
    print("CHOSEN:", f"lr:{pick['lr']}" if pl < ps else f"se:{pick['se']}")
    if a.out:
        json.dump({"tables": {k: {str(s): v for s, v in tab.items()} for k, tab in res.items()}, "pick": pick,
                   "chosen": f"lr:{pick['lr']}" if pl < ps else f"se:{pick['se']}"}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
