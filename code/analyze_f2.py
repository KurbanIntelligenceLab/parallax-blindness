"""Analyse F2 (dome vs bowl) model outputs: d'(FoV) vs the ideal observer, bias, confidence.

t = corr(predicted frame-0 depth at the dots, dome depth pattern): t > 0 = 'dome' (convex) report.
d'(FoV) from AUC(t | dome, t | bowl); bias = P(t > 0 | bowl) (convex answers on concave trials).
Ambiguity signalling: mean confidence on dots (frame 0) per FoV; AUROC of confidence for
'ambiguous' (ideal d' < 1) vs 'determined' (ideal d' > 3) stimuli.
"""
import argparse, glob, json, os
import numpy as np
from score import stat_f2, auc, dprime_from_auc, bootstrap_dprime, threshold_at, sample_bilinear


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stim_root", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args()
    io = json.load(open(os.path.join(a.stim_root, "ideal_observer_f2.json")))
    report = {}
    for model in a.models:
        rows = []
        for f in glob.glob(os.path.join(a.out_root, model, "*.npz")):
            if "f2_pilot" not in os.path.basename(f):
                continue
            z = np.load(f, allow_pickle=True)
            sd = str(z["seq_dir"]); meta = json.load(open(os.path.join(sd, "meta.json")))
            cell = os.path.basename(os.path.dirname(sd))
            uv0 = np.asarray(meta["uv"][0]); pattern = np.asarray(meta["relief_dome_ref"])
            t = stat_f2(z["depth_z"][0], uv0, pattern)
            s = z["depth_z"].shape[1] / 518
            conf = float(np.mean(sample_bilinear(z["conf"][0], uv0 * s)))
            fov_pred = float(np.degrees(2 * np.arctan((z["res"] / 2) / np.nanmedian(z["focal_px"]))))
            rows.append({"cell": cell, "fov": meta["fov"], "rot": meta["rot"], "mode": cell.split("_")[2],
                         "cls": meta["cls"], "t": t, "conf": conf, "fov_pred": fov_pred})
        res = {}
        for mode in ["dots", "sprites", "sprites_posctrl"]:
            sub = [r for r in rows if (r["mode"] == "sprites" and "posctrl" in r["cell"]) == (mode == "sprites_posctrl") and
                   r["mode"] == ("sprites" if mode.startswith("sprites") else mode)]
            fovs = sorted({r["fov"] for r in sub})
            curve = []
            for fov in fovs:
                d = [r for r in sub if r["fov"] == fov]
                pos = [r["t"] for r in d if r["cls"] == "dome"]; neg = [r["t"] for r in d if r["cls"] == "bowl"]
                if not pos or not neg:
                    continue
                A = auc(pos, neg); dp = dprime_from_auc(A, len(pos), len(neg))
                ci = bootstrap_dprime(pos, neg, 1000)
                key = f"fov{int(fov):02d}_rot{int(d[0]['rot']):02d}"
                dI = io.get(key, {}).get("dprime_glrt", float("nan"))
                curve.append({"fov": fov, "n": len(d), "auc": A, "dprime": dp, "ci": ci.tolist(),
                              "dprime_ideal_glrt": dI, "dprime_ideal_ske": io.get(key, {}).get("dprime_ske"),
                              "efficiency": (max(dp, 0) / dI) ** 2 if dI and dI > 0 else None,
                              "p_convex_on_bowl": float(np.mean(np.array(neg) > 0)),
                              "p_convex_on_dome": float(np.mean(np.array(pos) > 0)),
                              "conf_mean": float(np.mean([r["conf"] for r in d])),
                              "fov_pred_median": float(np.median([r["fov_pred"] for r in d]))})
            if curve:
                res[mode] = {"curve": curve,
                             "threshold_fov_dprime1": threshold_at([c["fov"] for c in curve], [c["dprime"] for c in curve]),
                             "ideal_threshold_fov": threshold_at([c["fov"] for c in curve], [c["dprime_ideal_glrt"] for c in curve])}
        report[model] = res
        print(json.dumps({model: res}, indent=1, default=float))
    json.dump(report, open(os.path.join(a.out_root, "f2_report.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
