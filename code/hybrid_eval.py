"""H1: hybrid of the frozen RBA-select rule with one classical two-view statistic (pre-registered in ops/LOG.md, 24 Oct 00:40).

Works on the compact decision-free tables of rigor_extract.py (rba_dev4_raw for ooddev, rba_sel4_raw for OOD v2 and f1_rotctrl)
and the base harness reports, CPU only. q after a rule is exact: a flat switch gives q = 0, a kept model keeps the base q.
Classical statistics (cls_stats on the RAFT points RBA fits) are taken at the frame with the largest pure-rotation misfit, as
in baseline_eval.py. Families (P = rotation-misfit floor in px, t = classical threshold):
  A  OR:      final OR [gate AND rot >= P AND rH >= t]          (rH = homography RANSAC inlier ratio)
  B  switch:  [gate AND rH >= t] where rot >= P, final elsewhere
  C  logit:   gate AND LR0 >= LR-1 AND p(LR0, max region gain, rH) >= theta  (logistic fit on dev)
  D  OR:      final OR [gate AND rot >= P AND opf < t]          (opf = off-plane fraction)
Usage:
  hybrid_eval.py dev  --data DIR --out dev.json                   (dev grid + pick; DIR has tables/dev_vggt.npz, base/report_dev_v3_vggt.json)
  hybrid_eval.py test --data DIR --pick dev.json --out test.json  (DIR has tables/test_vggt.npz, tables/rotctrl_vggt.npz, base/report_v3_vggt.json)"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rigor_tables import load_table, gate_of, rmax_of, flat_final, sub

P_GRID = [0, 1, 2, 4, 8, 16, 32, 64]
T_RH = [0.80, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]
T_OPF = [0.01, 0.02, 0.05, 0.08, 0.1, 0.1259, 0.15, 0.2, 0.3]
THETA = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995]
B_BOOT = 2000


def add_fields(T):
    """rot, gate, rmax and the classical statistics at the frame of max rotation misfit."""
    rotk = T["info"][:, :, 1]
    kk = np.argmax(np.where(np.isfinite(rotk), rotk, -np.inf), axis=1)
    cs = T["cls_stats"][np.arange(T["n"]), kk]                       # [n, 6]: rH, rF, ORB R_H, GRIC, H/E, opf
    T["rH"], T["opf"] = cs[:, 0], cs[:, 5]
    T["g"] = gate_of(T); T["rmax"] = rmax_of(T); T["final"] = flat_final(T)
    return T


def features(T):
    lr0 = T["lr0"]
    x1 = np.sign(lr0) * np.log10(1 + np.abs(lr0))
    x2 = np.where(np.isfinite(T["rmax"]), T["rmax"], 1.0)
    x3 = np.where(np.isfinite(T["rH"]), T["rH"], 0.0)
    return np.c_[x1, x2, x3]


def fit_logistic(X, y, C=1.0, iters=100):
    """L2-penalised (intercept free), class-balanced logistic regression by Newton steps; returns (mu, sd, w, b)."""
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd; n = len(y)
    cw = np.where(y == 1, n / (2.0 * max(y.sum(), 1)), n / (2.0 * max((1 - y).sum(), 1)))
    A = np.c_[Z, np.ones(n)]; th = np.zeros(A.shape[1]); R = np.eye(A.shape[1]) / C; R[-1, -1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A @ th))
        g = A.T @ (cw * (p - y)) + R @ th
        H = (A * (cw * p * (1 - p))[:, None]).T @ A + R
        step = np.linalg.solve(H, g); th -= step
        if np.abs(step).max() < 1e-10:
            break
    return mu, sd, th[:-1], th[-1]


def prob(T, model):
    mu, sd, w, b = model
    return 1 / (1 + np.exp(-(((features(T) - mu) / sd) @ w + b)))


def flat_of(T, cfg, model=None):
    fam = cfg["fam"]
    if fam == "final":
        return T["final"].copy()
    if fam == "base":
        return np.zeros(T["n"], bool)
    if fam == "C":
        return T["g"] & (T["lr0"] >= T["lrm"]) & (prob(T, model) >= cfg["theta"])
    P, t = cfg["P"], cfg["t"]
    hi = T["rot"] >= P
    if fam == "D":
        cl = T["g"] & np.isfinite(T["opf"]) & (T["opf"] < t)
    else:
        cl = T["g"] & np.isfinite(T["rH"]) & (T["rH"] >= t)
    if fam == "A" or fam == "D":
        return T["final"] | (hi & cl)
    if fam == "B":
        return np.where(hi, cl, T["final"])
    raise ValueError(fam)


def masks(T):
    pr = T["cls"] == "print"; sc = (T["cls"] == "scene") & (T["rel"] >= 0.02)
    return pr, sc


def evaluate(T, flat):
    """Dev criterion quantities, as baseline_eval.evaluate, plus s = 0 scene flattening and per-s tables."""
    q3 = np.where(flat, 0.0, T["q"]) > 0.5; b3 = T["q"] > 0.5
    s = T["s"]; pr, sc = masks(T)
    drops = [(b3[(s == x) & sc].mean() - q3[(s == x) & sc].mean(), int(((s == x) & sc).sum())) for x in sorted(set(s[s > 0])) if ((s == x) & sc).any()]
    pooled = sum(d * n for d, n in drops) / max(sum(n for _, n in drops), 1)
    worst = max([d for d, n in drops if n >= 30] or [0.0])
    hi = (s >= 0.04) & pr
    per_s = {}
    for x in sorted(set(s)):
        mp, ms = (s == x) & pr, (s == x) & sc
        per_s[str(x)] = dict(print=float(q3[mp].mean()) if mp.any() else None, n_print=int(mp.sum()),
                             scene=float(q3[ms].mean()) if ms.any() else None, n_scene=int(ms.sum()),
                             print_base=float(b3[mp].mean()) if mp.any() else None, scene_base=float(b3[ms].mean()) if ms.any() else None,
                             flat_print=float(flat[mp].mean()) if mp.any() else None, flat_scene=float(flat[ms].mean()) if ms.any() else None)
    return dict(scene_drop_pooled=float(pooled), scene_drop_worst=float(worst), print_hi=float(q3[hi].mean()) if hi.any() else None,
                s0_scene_flat=int((flat & sc & (s == 0)).sum()), s0_print_flat=int((flat & pr & (s == 0)).sum()),
                n_flat=int(flat.sum()), per_s=per_s), q3


def paired(T, qa, qb, m, seed=0):
    """Scene-cluster bootstrap of mean(qa) - mean(qb) over the items in m (ood_scenes clusters), as baseline_eval.paired."""
    scenes = sorted(set(T["scene"])); C = len(scenes); cid = np.array([scenes.index(x) for x in T["scene"]])
    rng = np.random.default_rng(seed); draws = rng.integers(0, C, size=(B_BOOT, C))
    n_c = np.bincount(cid[m], minlength=C).astype(float)
    sa = np.bincount(cid[m], weights=qa[m].astype(float), minlength=C); sb = np.bincount(cid[m], weights=qb[m].astype(float), minlength=C)
    N = n_c[draws].sum(1); D = (sa[draws].sum(1) - sb[draws].sum(1)) / np.maximum(N, 1)
    lo, hi = np.percentile(D[N > 0], [2.5, 97.5])
    return dict(a=float(qa[m].mean()), b=float(qb[m].mean()), diff=float(qa[m].mean() - qb[m].mean()), ci=[float(lo), float(hi)],
                n=int(m.sum()), n_clusters=int((n_c > 0).sum()))


def grid():
    for P in P_GRID:
        for t in T_RH:
            yield dict(fam="A", P=P, t=t)
            yield dict(fam="B", P=P, t=t)
        for t in T_OPF:
            yield dict(fam="D", P=P, t=t)
    for th in THETA:
        yield dict(fam="C", theta=th)


def train_logistic(T):
    pr, sc = masks(T)
    m = T["g"] & (T["lr0"] >= T["lrm"]) & (T["s"] > 0) & (pr | sc)
    return fit_logistic(features(T)[m], pr[m].astype(float)), int(m.sum())


def cmd_dev(a):
    T = add_fields(load_table(f"{a.data}/tables/dev_vggt.npz", f"{a.data}/base/report_dev_v3_vggt.json", dev=True))
    model, n_fit = train_logistic(T)
    ref = evaluate(T, T["final"])[0]
    print(f"[dev] n {T['n']}; final: prints {ref['print_hi']:.3f} drop {ref['scene_drop_pooled']:.3f} / {ref['scene_drop_worst']:.3f} s0 scenes flat {ref['s0_scene_flat']}")
    print(f"[dev] logistic fit on {n_fit} items: w {np.round(model[2], 3).tolist()} b {model[3]:.3f}")
    rows = []
    for cfg in grid():
        e = evaluate(T, flat_of(T, cfg, model))[0]
        ok = e["scene_drop_pooled"] <= 0.02 and e["scene_drop_worst"] <= 0.05 and e["s0_scene_flat"] <= ref["s0_scene_flat"]
        rows.append(dict(cfg=cfg, ok=bool(ok), **{k: v for k, v in e.items() if k != "per_s"}))
    ok = [r for r in rows if r["ok"]]
    key = lambda r: (r["print_hi"], r["scene_drop_pooled"], -r["cfg"].get("P", 0), -r["cfg"].get("t", r["cfg"].get("theta", 0)) * (1 if r["cfg"]["fam"] != "D" else -1))
    pick = min(ok, key=key) if ok else None
    best = {}
    for r in ok:
        f = r["cfg"]["fam"]
        if f not in best or key(r) < key(best[f]):
            best[f] = r
    for f in sorted(best):
        r = best[f]; print(f"[dev] best {f}: {r['cfg']} prints {r['print_hi']:.3f} drop {r['scene_drop_pooled']:.3f} / {r['scene_drop_worst']:.3f} s0 {r['s0_scene_flat']}")
    out = dict(final=ref, final_per_s=evaluate(T, T["final"])[0]["per_s"], logistic=dict(mu=model[0].tolist(), sd=model[1].tolist(), w=model[2].tolist(),
               b=float(model[3]), n_fit=n_fit), rows=rows, best_per_family=best, pick=pick,
               pick_per_s=evaluate(T, flat_of(T, pick["cfg"], model))[0]["per_s"] if pick else None)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"[dev] PICK {pick['cfg'] if pick else None}" + (f" prints {pick['print_hi']:.3f} drop {pick['scene_drop_pooled']:.3f} / {pick['scene_drop_worst']:.3f}" if pick else ""))


def cmd_test(a):
    dev = json.load(open(a.pick)); cfg = dev["pick"]["cfg"]; L = dev["logistic"]
    model = (np.array(L["mu"]), np.array(L["sd"]), np.array(L["w"]), L["b"])
    T = add_fields(load_table(f"{a.data}/tables/test_vggt.npz", f"{a.data}/base/report_v3_vggt.json"))
    out = dict(cfg=cfg, sets={})
    for st in sorted(set(T["set"])):
        U = sub(T, T["set"] == st)
        fl = {"base": flat_of(U, {"fam": "base"}), "final": flat_of(U, {"fam": "final"}), "hybrid": flat_of(U, cfg, model)}
        ev = {k: evaluate(U, v) for k, v in fl.items()}
        pr, sc = masks(U); s = U["s"]
        mk = {"prints_s>=0.04": pr & (s >= 0.04), "prints_0<s<0.04": pr & (s > 0) & (s < 0.04), "scenes_s>0": sc & (s > 0), "scenes_s=0": sc & (s == 0)}
        pc = {}
        for nm, m in mk.items():
            if m.any():
                pc[nm] = {"hybrid-final": paired(U, ev["hybrid"][1], ev["final"][1], m), "hybrid-base": paired(U, ev["hybrid"][1], ev["base"][1], m)}
        out["sets"][st] = dict(n=U["n"], eval={k: v[0] for k, v in ev.items()}, paired=pc,
                               switched=dict(only_hybrid=int((fl["hybrid"] & ~fl["final"]).sum()), only_final=int((fl["final"] & ~fl["hybrid"]).sum())))
        e = out["sets"][st]["eval"]
        print(f"== {st} n {U['n']}  hybrid-only flat {out['sets'][st]['switched']['only_hybrid']}  final-only flat {out['sets'][st]['switched']['only_final']}")
        for k in ("base", "final", "hybrid"):
            print(f"  {k:7s} prints>=.04 {e[k]['print_hi']:.3f}  drop {e[k]['scene_drop_pooled']:.4f} / {e[k]['scene_drop_worst']:.4f}  s0 scene flat {e[k]['s0_scene_flat']}  | "
                  + " ".join(f"{x}:{v['print']:.2f}/{v['scene']:.2f}" for x, v in e[k]["per_s"].items() if v["print"] is not None and v["scene"] is not None))
        for nm, d in pc.items():
            h, b = d["hybrid-final"], d["hybrid-base"]
            print(f"  {nm:16s} hyb-final {h['diff']:+.4f} [{h['ci'][0]:+.4f},{h['ci'][1]:+.4f}]  hyb-base {b['diff']:+.4f} [{b['ci'][0]:+.4f},{b['ci'][1]:+.4f}]  n {h['n']}")
    rc = f"{a.data}/tables/rotctrl_vggt.npz"
    if os.path.exists(rc):
        Z = dict(np.load(rc)); n = len(Z["item"])
        R = {k: v for k, v in Z.items() if len(v) == n} | {"n": n}
        R["lr0"], R["lrm"] = R["hyp"][:, 5], R["hyp"][:, 6]; R["rot"] = np.nanmax(R["info"][:, :, 1], axis=1)
        R = add_fields(R)
        ang = np.array([sd.split("/f1_rotctrl/")[1].split("/")[1] for sd in R["seq_dir"]])
        fh, ff = flat_of(R, cfg, model), R["final"]
        tab = {}
        for c in ("scene", "print"):
            for g in sorted(set(ang)):
                m = (R["cls"] == c) & (ang == g)
                tab[f"{c}/{g}"] = dict(n=int(m.sum()), final=int(ff[m].sum()), hybrid=int(fh[m].sum()), gate_open=int(R["g"][m].sum()))
        out["rotctrl"] = tab
        print("[rotctrl] " + "  ".join(f"{k}: final {v['final']} hybrid {v['hybrid']} gate {v['gate_open']} / {v['n']}" for k, v in tab.items()))
    json.dump(out, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dev", "test"]); ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--pick")
    a = ap.parse_args()
    cmd_dev(a) if a.mode == "dev" else cmd_test(a)


if __name__ == "__main__":
    main()
