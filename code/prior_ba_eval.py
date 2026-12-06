"""Matched-protocol evaluation of the prior-BA baseline (prior_ba.py) against RBA-select.

For each prior weight w, the dense harness score is scaled by the relief change the BA made at the sampled points:
q_w = q_base * relief_w / relief_model (3D when q_w > 0.5). The weight is chosen on the dev set with RBA-select's
pre-registered scene criterion (scene P(3D) drop <= 0.02 pooled over s > 0, <= 0.05 at any level with >= 30 scenes;
then the lowest print P(3D) pooled over s >= 0.04), with and without RBA-select's translation-evidence gate, and
applied once to the test sets. RBA-select's frozen decision on the same items gives the paired comparison.
Usage: prior_ba_eval.py DEV_PREFIX DEV_REPORT DEV_RBA_RAW TEST_PREFIX TEST_REPORT TEST_RBA_RAW OUT_JSON"""
import glob, json, os, sys
import numpy as np
from ood_scenes import ood_scene
from baseline_eval import evaluate, paired, final_rule

WS = ("100.0", "10.0", "1.0", "0.3", "0.1", "0.03", "0.01", "0.0")


def load(prefix, report, rba_raw):
    rep = json.load(open(report))
    rows = {k[3:-5]: rep[k] for k in rep if k.startswith("f1_ood") and k.endswith("_rows")}
    rel = {k: rep[f"f1_{k}_relief"] for k in rows}
    R = []
    for f in sorted(glob.glob(prefix + ".shard*.jsonl")):
        for l in open(f):
            d = json.loads(l)
            sd = d["seq_dir"].rstrip("/"); item = os.path.basename(sd)
            sets = [st for st in rows if item in rows[st] and (("_raw" in st) == ("_rn/" not in sd))]
            if not sets or not d.get("n"):
                continue
            st = sets[0]; meta = json.load(open(sd + "/meta.json"))
            key = next((k for k in rows[st][item] if abs(float(k) - meta["s"]) < 1e-9), None)
            if key is None or meta["cls"] not in rows[st][item][key]:
                continue
            zf = os.path.join(rba_raw, sd.replace("/", "__")[-180:] + ".npz")
            if not os.path.exists(zf):
                continue
            z = np.load(zf, allow_pickle=True)
            if "rba_hyp" not in z:
                continue
            h = z["rba_hyp"]; rg = z["rba_regions"]; ok = rg[:, 1] >= 100
            R.append(dict(set=st, item=item, scene=ood_scene(item.rsplit("_", 1)[0]), s=float(key), cls=meta["cls"],
                          q=float(rows[st][item][key][meta["cls"]]), rel=float(rel[st][item][key]), gate=int(z["rba_gate"]),
                          lr0=float(h[5]), lrm=float(h[6]), rmax=float(np.max(rg[ok, 0])) if ok.any() else float("nan"),
                          rm=d.get("relief_model"), rw=d.get("relief", {})))
    return R


def ba_q(r, w, gated):
    """q after the BA: the base score scaled by the relief change at the sampled points (unchanged when the weight's
    solve failed, the model relief is degenerate, or the gate is closed in the gated variant)."""
    rw, rm = r["rw"].get(w), r["rm"]
    if rw is None or not rm or rm <= 0 or (gated and not r["gate"]):
        return r["q"]
    return r["q"] * rw / rm


def evaluate_q(R, w, gated):
    """baseline_eval.evaluate with a general new score instead of a flat switch (the BA can also add relief)."""
    q3 = np.array([ba_q(r, w, gated) > 0.5 for r in R]); b3 = np.array([r["q"] > 0.5 for r in R])
    s = np.array([r["s"] for r in R]); pr = np.array([r["cls"] == "print" for r in R])
    sc = np.array([r["cls"] == "scene" and r["rel"] >= 0.02 for r in R])
    pos = sorted({x for x in s if x > 0})
    drops = [(b3[(s == x) & sc].mean() - q3[(s == x) & sc].mean(), ((s == x) & sc).sum()) for x in pos if ((s == x) & sc).any()]
    pooled = sum(d * n for d, n in drops) / max(sum(n for _, n in drops), 1)
    worst = max([d for d, n in drops if n >= 30] or [0.0])
    hi = (s >= 0.04) & pr
    return {"scene_drop_pooled": float(pooled), "scene_drop_worst": float(worst),
            "print_p3d_s>=0.04": float(q3[hi].mean()) if hi.any() else None}, q3


def main():
    dp, drep, draw, tp, trep, traw, out = sys.argv[1:8]
    dev, test = load(dp, drep, draw), load(tp, trep, traw)
    print(f"[prior_ba_eval] dev {len(dev)} test {len(test)}", flush=True)
    res = {}
    for gated in (False, True):
        name = "prior_ba" + ("+gate" if gated else "")
        cd = [(w, evaluate_q(dev, w, gated)[0]) for w in WS]
        ok = [(w, e) for w, e in cd if e["scene_drop_pooled"] <= 0.02 and e["scene_drop_worst"] <= 0.05]
        pick = min(ok, key=lambda we: we[1]["print_p3d_s>=0.04"])[0] if ok else None
        entry = {"dev_curve": dict(cd), "dev_pick": pick, "test": {}}
        for st in sorted({r["set"] for r in test}):
            Rs = [r for r in test if r["set"] == st]
            curve = {w: evaluate_q(Rs, w, gated)[0] for w in WS}
            at = None
            if pick is not None:
                at, q3 = evaluate_q(Rs, pick, gated); _, fq = evaluate(Rs, final_rule)
                at["rba_minus_this_prints_s>=0.04"] = paired(Rs, fq, q3, [r["cls"] == "print" and r["s"] >= 0.04 for r in Rs])
                at["rba_minus_this_scenes_s>0"] = paired(Rs, fq, q3, [r["cls"] == "scene" and r["s"] > 0 and r["rel"] >= 0.02 for r in Rs])
            entry["test"][st] = {"at_pick": at, "curve": curve}
            if at:
                d = at["rba_minus_this_prints_s>=0.04"]
                print(f"{name} pick w={pick} {st}: prints {at['print_p3d_s>=0.04']:.3f} scene -{at['scene_drop_pooled']:.3f} "
                      f"RBA-this {d['diff']:+.3f} [{d['ci'][0]:+.3f},{d['ci'][1]:+.3f}]", flush=True)
        if pick is None:
            print(f"{name}: no weight meets the scene criterion on dev; curve: " +
                  " ".join(f"w={w}: pr {e['print_p3d_s>=0.04']:.2f} sc -{e['scene_drop_pooled']:.3f}" for w, e in cd), flush=True)
        res[name] = entry
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
