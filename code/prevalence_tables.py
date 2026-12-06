"""Prevalence tables (R10): how often does a flat pictured surface (picture, television / monitor, whiteboard) cover a large part of a
real view? Inputs: Hypersim per-frame NYU40 label shares (prevalence_hypersim.py output dir) and the ARKitScenes summary
(prevalence_arkit.py). Output: CSV + printed tables. Frame-level rates have a cluster bootstrap 95% CI over Hypersim scenes
(ai_VVV_NNN) and over Hypersim volumes (ai_VVV, rooms of one architectural model); the scene-balanced rate averages scenes equally.
Usage: prevalence_tables.py --hypersim DIR --arkit JSON --out DIR"""
import argparse, csv, glob, json, os
import numpy as np

IDS = {"picture": 11, "television": 25, "whiteboard": 30, "mirror": 19, "paper": 26}
FLAT = ("picture", "television", "whiteboard")
THR = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90)


def load_hypersim(d):
    share, top, scene, cam = [], [], [], []
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(f); sc = os.path.basename(f)[:-4]
        share.append(z["share"]); top.append(z["top"]); scene += [sc] * len(z["fid"]); cam += list(z["cam"])
    return np.concatenate(share), np.concatenate(top), np.array(scene), np.array(cam)


def boot(x, groups, B=2000, seed=0):
    rng = np.random.default_rng(seed); u = sorted(set(groups)); idx = {g: i for i, g in enumerate(u)}
    gi = np.array([idx[g] for g in groups]); n = np.bincount(gi, minlength=len(u)).astype(float); s = np.bincount(gi, weights=x, minlength=len(u))
    dr = rng.integers(0, len(u), size=(B, len(u)))
    m = s[dr].sum(1) / n[dr].sum(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float((s / n).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hypersim", required=True); ap.add_argument("--arkit", required=True); ap.add_argument("--out", required=True)
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    share, top, scene, cam = load_hypersim(A.hypersim)
    volume = np.array([s.rsplit("_", 1)[0] for s in scene])
    n = len(share)
    cov = {k: share[:, v] for k, v in IDS.items()}
    flat_union = sum(cov[k] for k in FLAT)
    top_inst = {"picture": top[:, 0], "mirror": top[:, 1], "television": top[:, 2], "paper": top[:, 3], "whiteboard": top[:, 4]}
    flat_top = np.max(np.stack([top_inst[k] for k in FLAT]), axis=0)
    rows = []
    series = {"flat union (picture + television + whiteboard), class pixels": flat_union,
              "flat, largest single object": flat_top}
    for k in IDS:
        series[f"{k} (class pixels)"] = cov[k]
    print(f"[hypersim] frames {n}, scenes {len(set(scene))}, volumes {len(set(volume))}, cameras {len(set(zip(scene, cam)))}")
    for name, x in series.items():
        for th in THR:
            f = (x >= th).astype(float)
            m, lo, hi, bal = boot(f, scene); mv, lov, hiv, _ = boot(f, volume)
            rows.append([name, th, n, round(m, 5), round(lo, 5), round(hi, 5), round(lov, 5), round(hiv, 5), round(bal, 5), int(f.sum())])
        rows.append([name, "any (>0)", n, round(float((x > 0).mean()), 5), "", "", "", "", "", int((x > 0).sum())])
    hdr = ["quantity", "threshold(share of image)", "n_frames", "frame_rate", "ci_lo(scene)", "ci_hi(scene)", "ci_lo(volume)", "ci_hi(volume)",
           "scene_balanced_rate", "n_frames_above"]
    with open(os.path.join(A.out, "prevalence_hypersim.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    print("[hypersim] rate of frames with share >= threshold [CI by scene]")
    for r in rows:
        if r[0].startswith(("flat union", "flat, largest", "mirror")) and r[1] != "any (>0)":
            print(f"   {r[0][:58]:58s} >= {r[1]:.2f}: {100 * r[3]:.2f}% [{100 * r[4]:.2f}, {100 * r[5]:.2f}] volume [{100 * r[6]:.2f}, {100 * r[7]:.2f}] frames {r[9]}")
    sc_any = {th: float(np.mean([ (flat_union[scene == s] >= th).any() for s in sorted(set(scene))])) for th in (0.1, 0.25, 0.5)}
    print("[hypersim] share of scenes with at least one sampled frame above:", sc_any)
    # fraction of the flat-union pixels contributed by each class
    tot = sum(cov[k].sum() for k in FLAT)
    print("[hypersim] pixel share of the three classes in all frames:", {k: round(float(cov[k].sum() / tot), 3) for k in FLAT},
          "mean image share:", {k: round(float(cov[k].mean()), 4) for k in IDS})
    ark = json.load(open(A.arkit))
    json.dump({"hypersim_scene_any_frame": sc_any}, open(os.path.join(A.out, "prevalence_extra.json"), "w"))
    rows2 = [["scans annotated", ark["scans"]], ["scans with a tv_monitor box", ark["scans_with_tv_monitor"]],
             ["share of scans with a tv_monitor box", round(ark["scans_with_tv_monitor"] / ark["scans"], 4)],
             ["scans with a screen-like box (thin <= 0.3 m, long >= 0.5 m)", ark["scans_with_screen_like_box"]],
             ["share of scans with a screen-like box", round(ark["scan_rate_screen_like"], 4)], ["tv_monitor boxes", ark["tv_boxes"]],
             ["box dims sorted median (thin, mid, long) m", ark["box_dims_sorted_median"]], ["screen face area m2 median / p10 / p90", ark["face_area_m2_median_p10_p90"]],
             ["chosen scans / frames", f"{ark['chosen_scans']} / {ark['frames']}"]]
    for k, v in ark["frame_rate_given_tv_scan"].items():
        rows2.append([f"frames of screen scans with face share >= {k}", f"{100 * v['frames_pooled']:.2f}% [{100 * v['lo']:.2f}, {100 * v['hi']:.2f}]"])
    for k, v in ark["frame_rate_any_scan_upper_bound"].items():
        rows2.append([f"any scan: frames with face share >= {k} (x scan rate)", f"{100 * v[0]:.2f}% [{100 * v[1]:.2f}, {100 * v[2]:.2f}]"])
    with open(os.path.join(A.out, "prevalence_arkit.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerows(rows2)
    print("[arkit]"); [print("   ", r) for r in rows2]


if __name__ == "__main__":
    main()
