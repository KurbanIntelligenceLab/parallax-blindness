"""Causal test of the focal-grid mechanism, CPU only. For each window, exact correspondences from the stimulus GT camera
(pure rotation for s = 0 scenes: p_k = K R_k K^-1 p0; print plane at z_med for s = 0.08: p_k = K (R_k + t_k n^T / d) K^-1 p0),
then refine_ra.rotation_free_focal with the model's frame-0 focal and (A) the frozen grid 0.8-1.25 x, (B) a wide grid
0.33-3 x (log-spaced, about the same step), (C) the GT focal alone. rho = max over frames of the median residual (px, model
grid), as the gate uses it. Compared with the saved RAFT-based rho of the same window (local tables)."""
import sys, json, numpy as np, collections
sys.path.insert(0, "<local_root>/pilot/src")
from refine_ra import rotation_free_focal
from rigor_tables import load_table, sub, is_scene
from h13_table1_k2 import flat_k2, gate_parts

SCR = sys.argv[1]
D = "<local_root>/ops/reports/scratch_results/rigor"
GRID_A = np.linspace(0.8, 1.25, 10)
GRID_B = np.exp(np.linspace(np.log(0.33), np.log(3.0), 60))
THR = 0.8

def rho_sim(r):
    W = 2 * r["K"][0][2] + 1; wm = r["wm"]; sc = wm / W
    Kg = np.array(r["K"], float); Kg[:2] *= sc; Kg[0, 2] = Kg[1, 2] = (wm - 1) / 2 + 0.5 * sc - 0.5 * 0  # GT K on the model grid
    Kg[0, 2] = r["K"][0][2] * sc; Kg[1, 2] = r["K"][1][2] * sc
    f0 = r["fn_model"] * wm; c = (wm - 1) / 2                  # what refine_ba.frame0_grid uses
    ys, xs = np.mgrid[int(.1 * wm):int(.9 * wm):6, int(.1 * wm):int(.9 * wm):6]
    p0 = np.c_[xs.ravel(), ys.ravel()].astype(float)
    Ki = np.linalg.inv(Kg); n = np.array([0, 0, 1.0])
    out = {"A": [], "B": [], "C": []}
    for cam in r["cams"][1:]:
        R = np.array(cam["R_cw"]); t = np.array(cam["t_cw"])
        H = R + (np.outer(t, n) / r["z_med"] if r["cls"] == "print" else 0)
        q = (Kg @ H @ Ki @ np.c_[p0, np.ones(len(p0))].T).T; q = q[:, :2] / q[:, 2:3]
        ok = (q[:, 0] >= 0) & (q[:, 0] < wm) & (q[:, 1] >= 0) & (q[:, 1] < wm)
        a, b = p0[ok], q[ok]
        if len(a) < 30: continue
        out["A"].append(rotation_free_focal(a, b, f0, c, GRID_A)[0])
        out["B"].append(rotation_free_focal(a, b, f0, c, GRID_B)[0])
        out["C"].append(rotation_free_focal(a, b, Kg[0, 0], c, np.array([1.0]))[0])
    return {k: (max(v) if v else np.nan) for k, v in out.items()}

recs = [json.loads(l) for l in open(f"{SCR}/diag_meta_1109.jsonl")]
print("records", len(recs), collections.Counter((r["model"], r["cls"]) for r in recs))
tables = {}
def saved(m):
    if m not in tables:
        T = load_table(f"{D}/tables/test_{m}.npz", f"{D}/base/report_v3_{m}.json")
        rot = T["info"][:, :, 1]
        with np.errstate(all="ignore"):
            rho = np.nanmax(np.where(np.isfinite(rot) & (rot > 0), rot, np.nan), axis=1)
        a, b, cc = gate_parts(T)
        tables[m] = {str(f): (rho[i], bool(fl), str(T["set"][i]), bool(isc)) for i, (f, fl, isc) in
                     enumerate(zip(T["fname"], flat_k2(T), is_scene(T)))}
    return tables[m]

rows = []
for r in recs:
    sv = saved(r["model"]).get(r["fname"])
    if sv is None: continue
    s = rho_sim(r)
    rows.append(dict(model=r["model"], cls=r["cls"], flag=r["flag"], set=sv[2], rho_saved=sv[0], flat=sv[1],
                     ratio=(r["K"][0][0] / (2 * r["K"][0][2] + 1)) / r["fn_model"], **s))
json.dump(rows, open(f"{SCR}/causal_rows.json", "w"))

print("\n== s = 0 ETH3D real scenes (pure rotation) ==")
print(f"{'model':12s} {'grp':7s} {'n':>4s} | {'saved rho':>9s} {'sim A':>6s} {'sim B':>6s} {'sim C':>6s} | {'>0.8 saved':>10s} {'A':>5s} {'B':>5s}")
for m in ["mapanything", "cut3r", "dust3r", "vggt"]:
    for fl in (True, False):
        R = [x for x in rows if x["model"] == m and x["cls"] == "scene" and x["flat"] == fl]
        if not R: continue
        g = lambda k: np.array([x[k] for x in R], float)
        print(f"{m:12s} {'flat' if fl else 'unflat':7s} {len(R):4d} | {np.nanmedian(g('rho_saved')):9.2f} {np.nanmedian(g('A')):6.2f} "
              f"{np.nanmedian(g('B')):6.2f} {np.nanmedian(g('C')):6.2f} | {100*np.nanmean(g('rho_saved')>THR):9.0f}% "
              f"{100*np.nanmean(g('A')>THR):4.0f}% {100*np.nanmean(g('B')>THR):4.0f}%")
    R = [x for x in rows if x["model"] == m and x["cls"] == "scene"]
    a, b = np.array([x["A"] for x in R]), np.array([x["rho_saved"] for x in R])
    k = np.isfinite(a) & np.isfinite(b)
    print(f"{'':12s} Spearman(sim A, saved rho) = {np.corrcoef(np.argsort(np.argsort(a[k])), np.argsort(np.argsort(b[k])))[0,1]:.2f}")

print("\n== s = 0.08 prints: does the wide grid let prints pass as rotations? ==")
print(f"{'model':12s} {'set':7s} {'n':>5s} | {'saved rho med':>13s} {'sim A med':>9s} {'sim B med':>9s} | {'sim A>0.8':>9s} {'sim B>0.8':>9s} | {'K2 flat':>7s} {'flat & simB<0.8':>15s}")
for m in ["vggt", "mapanything", "cut3r", "dust3r"]:
    for st in ("oodtum", "oodeth"):
        R = [x for x in rows if x["model"] == m and x["cls"] == "print" and x["set"] == st]
        if not R: continue
        g = lambda k: np.array([x[k] for x in R], float)
        fl = g("flat").astype(bool)
        print(f"{m:12s} {st:7s} {len(R):5d} | {np.nanmedian(g('rho_saved')):13.2f} {np.nanmedian(g('A')):9.2f} {np.nanmedian(g('B')):9.2f} | "
              f"{100*np.nanmean(g('A')>THR):8.0f}% {100*np.nanmean(g('B')>THR):8.0f}% | {100*fl.mean():6.0f}% {100*np.nanmean(g('B')[fl]<THR) if fl.any() else np.nan:14.0f}%")
