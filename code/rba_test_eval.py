"""Test-set evaluation of the frozen RBA-select rule (ops/LOG.md, 23 Oct 03:30) and its ablations on the OOD-real sets,
from the decision-free run (refine_ba.py --decision select --lr_thresh inf --regions 3) and the base harness report.

The harness score q is the predicted relief over the scene twin's GT relief (3D when q > 0.5). A flat switch makes
frame 0 an exact plane in inverse depth, so q = 0; a kept model keeps the base q. P(3D) here is therefore exact for
the switch rules. Rules: final (gate, LR0 > 5000 >= LR-1 ordering, max region gain < 0.3), single gain (gate, LR0 >
5000, floor 3 px), LR only (gate, LR0 > 5000), classical override + our gate (off-plane < tau_c), classical alone.
Paired bootstrap over physical scenes (ood_scenes.ood_scene) for final - base."""
import glob, json, os, sys
import numpy as np
from ood_scenes import ood_scene

S = "<scratch_root>"; R = "<project_root>"


def load(model, base_report=None, raw_dir=None, tag=None):
    rep = json.load(open(base_report or f"{S}/outputs/harness/base/report_v3_{model}.json"))
    sets = [k[3:-5] for k in rep if k.startswith("f1_ood") and k.endswith("_rows")]
    rows = {st: rep[f"f1_{st}_rows"] for st in sets}; rel = {st: rep[f"f1_{st}_relief"] for st in sets}
    tau_c = json.load(open(f"{R}/outputs/gate_stat_selection_v1d.json"))["candidates"]["off_plane"]["tau"]
    opf = {}
    for d in ("f1_ood_v2_rn", "f1_ood_v2"):
        for l in open(f"{R}/stimuli/{d}/classical_stats.jsonl"):
            j = json.loads(l); opf[j["seq_dir"].rstrip("/")] = np.nan if j["off_plane"] is None else float(j["off_plane"])
    cache = f"{S}/outputs/harness/rba_final_offline/{tag or model}_recs.json"
    if os.path.exists(cache):
        return json.load(open(cache)), tau_c
    global _G
    _G = (rows, rel, opf)
    from multiprocessing import Pool
    files = glob.glob(f"{raw_dir or S + '/outputs/harness/rba_sel3_raw/' + model}/*f1_ood_v2*.npz")
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))) as pool:
        recs = [r for r in pool.map(_one, files, chunksize=64) if r is not None]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(recs, open(cache, "w"))
    return recs, tau_c


_G = None


def _one(f):
    rows, rel, opf = _G
    if True:
        z = np.load(f, allow_pickle=True)
        sd = str(z["seq_dir"]).rstrip("/")
        item = os.path.basename(sd); src = "tum" if item.startswith("tum-") else "eth"
        st = f"ood{src}" + ("" if "/f1_ood_v2_rn/" in sd else "_raw")
        if st not in rows or item not in rows[st]:
            return None
        meta = json.load(open(sd + "/meta.json"))
        key = next((k for k in rows[st][item] if abs(float(k) - meta["s"]) < 1e-9), None)
        if key is None or meta["cls"] not in rows[st][item][key]:
            return None
        r = dict(set=st, item=item, scene=ood_scene(item.rsplit("_", 1)[0]), s=float(key), cls=meta["cls"],
                 q=float(rows[st][item][key][meta["cls"]]), rel=float(rel[st][item][key]), op=opf.get(sd, np.nan))
        if "rba_hyp" in z:
            h = z["rba_hyp"]; rg = z["rba_regions"]; ok = rg[:, 1] >= 100
            r.update(gate=int(z["rba_gate"]), lr0=float(h[5]), lrm=float(h[6]), rot=float(np.max(z["rba_info"][:, 1])),
                     rmax=float(np.max(rg[ok, 0])) if ok.any() else np.nan)
        else:
            r.update(gate=0, lr0=-1e30, lrm=-1e30, rot=0.0, rmax=np.nan)
        return r


def main():
    # usage: rba_test_eval.py MODEL [BASE_REPORT RAW_DIR TAG]  (Route 2 + RBA: the fine-tuned model's report and run)
    model = sys.argv[1]
    base_report, raw_dir, tag = (sys.argv[2:5] + [None] * 3)[:3]
    recs, tau_c = load(model, base_report, raw_dir, tag)
    rules = {
        "base": lambda r: False,
        "final": lambda r: r["gate"] and r["lr0"] > 5000 and r["lr0"] >= r["lrm"] and (r["rmax"] == r["rmax"]) and r["rmax"] < 0.3,
        "single": lambda r: r["gate"] and r["lr0"] > 5000 and r["lr0"] >= r["lrm"] and r["rot"] >= 3,
        "lr_only": lambda r: r["gate"] and r["lr0"] > 5000 and r["lr0"] >= r["lrm"],
        "classical+gate": lambda r: r["gate"] and (r["op"] == r["op"]) and r["op"] < tau_c,
        "classical": lambda r: (r["op"] == r["op"]) and r["op"] < tau_c,
    }
    rng = np.random.default_rng(0)
    out = {"model": model, "tag": tag or model, "base_report": base_report, "tau_c": tau_c, "n": len(recs), "sets": {}}
    for st in sorted({r["set"] for r in recs}):
        R_ = [r for r in recs if r["set"] == st]
        levels = sorted({r["s"] for r in R_})
        res = {}
        for name, fn in rules.items():
            sw = np.array([bool(fn(r)) for r in R_])
            q3 = np.array([(0.0 if w else r["q"]) > 0.5 for r, w in zip(R_, sw)])
            tab = {}
            for s in levels:
                mp = np.array([r["s"] == s and r["cls"] == "print" for r in R_])
                ms = np.array([r["s"] == s and r["cls"] == "scene" and r["rel"] >= 0.02 for r in R_])
                tab[str(s)] = [float(q3[mp].mean()) if mp.any() else None, int(mp.sum()),
                               float(q3[ms].mean()) if ms.any() else None, int(ms.sum())]
            res[name] = {"per_s": tab, "_q3": q3}
        # paired bootstrap over scenes: final - base, prints at s = 0.08 and 0.16, scenes pooled over s > 0 and at s = 0
        scenes = sorted({r["scene"] for r in R_}); C = len(scenes); cid = np.array([scenes.index(r["scene"]) for r in R_])
        b3, f3 = res["base"]["_q3"].astype(float), res["final"]["_q3"].astype(float)
        masks = {"print_s0.08": [r["cls"] == "print" and r["s"] == 0.08 for r in R_],
                 "print_s0.16": [r["cls"] == "print" and r["s"] == 0.16 for r in R_],
                 "scene_s>0": [r["cls"] == "scene" and r["s"] > 0 and r["rel"] >= 0.02 for r in R_],
                 "scene_s0": [r["cls"] == "scene" and r["s"] == 0 and r["rel"] >= 0.02 for r in R_]}
        tests = {}
        draws = rng.integers(0, C, size=(2000, C))
        for nm, mk in masks.items():
            mk = np.array(mk)
            if not mk.any():
                continue
            n_c = np.bincount(cid[mk], minlength=C).astype(float)
            sb = np.bincount(cid[mk], weights=b3[mk], minlength=C); sf = np.bincount(cid[mk], weights=f3[mk], minlength=C)
            N = n_c[draws].sum(1); D = (sf[draws].sum(1) - sb[draws].sum(1)) / np.maximum(N, 1)
            lo, hi = np.percentile(D[N > 0], [2.5, 97.5])
            tests[nm] = {"base": float(b3[mk].mean()), "final": float(f3[mk].mean()), "diff": float(f3[mk].mean() - b3[mk].mean()),
                         "ci": [float(lo), float(hi)], "n": int(mk.sum()), "n_scenes": int((n_c > 0).sum())}
        for v in res.values():
            v.pop("_q3")
        out["sets"][st] = {"rules": res, "paired": tests, "switched_final": int(sum(bool(rules["final"](r)) for r in R_))}
        print(f"== {tag or model} {st}  n={len(R_)}  switched(final)={out['sets'][st]['switched_final']}")
        for name in rules:
            print(f"  {name:15s} " + "  ".join(f"s={s}: {v[0]:.2f}/{v[2]:.2f}" if v[0] is not None and v[2] is not None else f"s={s}: -" for s, v in res[name]["per_s"].items()))
        for nm, t in tests.items():
            print(f"  paired {nm:12s} base {t['base']:.2f} -> final {t['final']:.2f}  diff {t['diff']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]  n={t['n']}")
    os.makedirs(f"{S}/outputs/harness/rba_final_offline", exist_ok=True)
    json.dump(out, open(f"{S}/outputs/harness/rba_final_offline/{tag or model}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
