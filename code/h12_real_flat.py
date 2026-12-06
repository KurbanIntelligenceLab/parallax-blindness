"""H12 (YAPILACAKLAR 4.3, AI report H12 / m4): success on real flat surfaces, VGGT, from the saved per-window records (no new run).

For every real flat set, P(3D) before (the model) and after (the frozen pipeline's output), with absolute relief criteria, and the
median relief (and, where a sensor GT exists, the median relief / GT ratio) before and after, replacing the mean ratio of Table 4.
  relief r      relative plane residual of the predicted inverse depth (a6_common.plane_resid; 3DVI inside the illusion mask, the
                other sets over the central region), as saved by each set's own evaluation; r = 0 when the rule flattens.
  criterion F   the paper's harness rule with its flat-GT floor: 3D iff q = r / max(r_GT, 0.02) > 0.5 (A6, E1b, E1c and the phone
                tables use it; for sets without sensor depth r_GT counts as < 0.02, so 3D iff r > 0.01).
  criterion P95 the AI report's suggestion: 3D iff r > tau95, tau95 = 95th percentile of the L515 relief r_GT over the 3DVI stereo
                windows whose masked surface is flat by construction (PaperOnTable, video, video_monitor; the PosterAndObject masks
                can contain the real object, their r_GT reaches 0.06). Fixed before any P(3D) under it was computed.
Sets (record files under ops/reports and captures; decisions as saved):
  3DVI stereo (V = 2, the rectified pair) and multi-view (V = 3), A6 rows (a6_data/3dvi_eval.json), frozen rule as in Table 4;
  PlanarTrack (E1c rows; main group: picture, poster, static screen) and POT-210 (E1b pot_rows), K2 decisions (as the reports);
  phone clips: room on a monitor (twin4_1029, 17), room on a paper print (prints4_1106, 16), real rooms (prints4_1106, 16).
Intervals: percentile cluster bootstrap, 2,000 draws, seed 0 (clusters: 3DVI scene, PlanarTrack / POT-210 sequence); Wilson for
the phone clips (one clip per room and setting is not resampled).
Usage: python h12_real_flat.py --out ops/reports/H12_data"""
import argparse, csv, json, os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FLOOR = 0.02
Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def boot(stat, x, groups, n_boot=2000, seed=0):
    """Percentile 95 % interval of stat over a cluster bootstrap (clusters resampled with replacement)."""
    g = np.asarray(groups); ug = sorted(set(g.tolist())); idx = {u: np.flatnonzero(g == u) for u in ug}
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n_boot):
        take = np.concatenate([idx[ug[i]] for i in rng.integers(0, len(ug), len(ug))])
        vals.append(stat(*(v[take] for v in x)))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def f3d(r, rgt):
    return r / np.maximum(np.nan_to_num(rgt, nan=0.0), FLOOR) > 0.5


def summarize(name, rb, ra, rgt, groups, tau95, wil=False, extra=None):
    rb, ra, rgt = (np.asarray(v, float) for v in (rb, ra, rgt))
    g = np.asarray(groups)
    n = len(rb); out = {"set": name, "n": n, "n_clusters": len(set(g.tolist())), "n_flattened": int(np.sum(ra == 0) - np.sum(rb == 0))}
    for crit, fn in (("F", lambda r: f3d(r, rgt)), ("P95", lambda r: r > tau95)):
        b, a = fn(rb), fn(ra)
        out[f"p3d_{crit}_before"], out[f"p3d_{crit}_after"] = float(b.mean()), float(a.mean())
        out[f"k3d_{crit}_before"], out[f"k3d_{crit}_after"] = int(b.sum()), int(a.sum())
        if wil:
            out[f"ci_{crit}_before"], out[f"ci_{crit}_after"] = list(wilson(int(b.sum()), n)), list(wilson(int(a.sum()), n))
        else:
            out[f"ci_{crit}_before"] = boot(lambda x: x.mean(), (b.astype(float),), g)
            out[f"ci_{crit}_after"] = boot(lambda x: x.mean(), (a.astype(float),), g)
            out[f"ci_{crit}_diff"] = boot(lambda x, y: y.mean() - x.mean(), (b.astype(float), a.astype(float)), g)
    out["median_r_before"], out["median_r_after"] = float(np.median(rb)), float(np.median(ra))
    if np.isfinite(rgt).all():
        qb, qa = rb / rgt, ra / rgt
        out["median_ratio_before"], out["median_ratio_after"] = float(np.median(qb)), float(np.median(qa))
        out["mean_ratio_before"], out["mean_ratio_after"] = float(np.mean(qb)), float(np.mean(qa))
        out["median_rgt"] = float(np.median(rgt))
        if not wil:
            out["ci_median_ratio_before"] = boot(np.median, (qb,), g); out["ci_median_ratio_after"] = boot(np.median, (qa,), g)
    if extra:
        out.update(extra)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dvi = json.load(open(f"{ROOT}/ops/reports/a6_data/3dvi_eval.json"))["rows"]
    st = dvi["stereo"]
    flat_cats = ("PaperOnTable", "video", "video_monitor")
    tau95 = float(np.percentile([r["r_gt"] for r in st if r["cat"] in flat_cats], 95))
    res = {"tau95": tau95, "tau95_source": f"p95 of r_GT, 3DVI stereo {flat_cats}, n {sum(r['cat'] in flat_cats for r in st)}",
           "floor": FLOOR, "sets": []}
    S = res["sets"]
    for mode, V in (("stereo", 2), ("multi", 3)):
        rows = dvi[mode]
        for nm, sel in (("all", lambda r: True), ("paper", lambda r: r["cat"] == "PaperOnTable"),
                        ("posters", lambda r: r["cat"] == "PosterAndObject"), ("screens", lambda r: r["cat"] in ("video", "video_monitor"))):
            R = [r for r in rows if sel(r)]
            if not R:
                continue
            S.append(summarize(f"3DVI {mode} {nm}", [r["r"] for r in R], [r["r_final"] for r in R], [r["r_gt"] for r in R],
                               [r["scene"] for r in R], tau95, extra={"V": V, "rule": "frozen (A6)", "n_switch": int(sum(r["switch"] for r in R))}))
    for setname, f, key, groupsel in (("PlanarTrack", "E1c_data/e1c_result.json", "rows", lambda r: r["group"] in ("picture", "poster", "screen_static")),
                                      ("POT-210", "E1b_data/e1b_result.json", "pot_rows", lambda r: True)):
        R0 = json.load(open(f"{ROOT}/ops/reports/{f}"))[key]
        for nm, sel in (("s>=0.04", lambda r: r["s"] >= 0.04), ("all s", lambda r: True)):
            R = [r for r in R0 if groupsel(r) and sel(r)]
            ra = [0.0 if r["k2_switch"] else r["r"] for r in R]
            S.append(summarize(f"{setname} {nm}", [r["r"] for r in R], ra, [np.nan] * len(R), [r["obj"] for r in R], tau95,
                               extra={"V": 4, "rule": "K2", "n_switch": int(sum(r["k2_switch"] for r in R))}))
    for nm, f, truth in (("Phone: room on a monitor", "captures/_ingest/twin4_1029/out/table.csv", "flat"),
                         ("Phone: room on a paper print", "captures/prints_1106/run_final/_ingest/prints4_1106/out/table.csv", "flat"),
                         ("Phone: real rooms", "captures/prints_1106/run_final/_ingest/prints4_1106/out/table.csv", "3d")):
        R = [r for r in csv.DictReader(open(f"{ROOT}/{f}")) if r["truth"] == truth]
        # the ingest table's r_after of a switched clip is measured on the clamped flat depth (horizon pixels at 1e6), not 0;
        # the flat output is a plane, so its relief is 0 (q = 0), as A6 / E1b / E1c record it
        rb = [float(r["r_base"]) for r in R]; ra = [0.0 if r["switch"] == "True" else float(r["r_base"]) for r in R]
        S.append(summarize(nm, rb, ra, [np.nan] * len(R), [r["clip"] for r in R], tau95, wil=True,
                           extra={"V": 4, "rule": "frozen (ingest table)", "n_switch": int(sum(r["switch"] == "True" for r in R))}))
    json.dump(res, open(f"{a.out}/h12_real_flat.json", "w"), indent=1)
    print(f"tau95 = {tau95:.5f} ({res['tau95_source']}); floor rule: 3D iff r / max(r_GT, 0.02) > 0.5")
    for x in S:
        p = lambda k: round(100 * x[k], 1)
        ci = lambda k: [round(100 * c, 1) for c in x[k]]
        line = (f"{x['set']:<32} n {x['n']:>4} ({x['n_clusters']:>3}) flat {x['n_switch']:>3} | F {p('p3d_F_before')} {ci('ci_F_before')} -> {p('p3d_F_after')} {ci('ci_F_after')}"
                f" | P95 {p('p3d_P95_before')} -> {p('p3d_P95_after')} | med r {x['median_r_before']:.4f} -> {x['median_r_after']:.4f}")
        if "median_ratio_before" in x:
            line += f" | med r/GT {x['median_ratio_before']:.2f} -> {x['median_ratio_after']:.2f} (mean {x['mean_ratio_before']:.1f} -> {x['mean_ratio_after']:.1f})"
        print(line)


if __name__ == "__main__":
    main()
