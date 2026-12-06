"""Prevalence of TV / monitor screens in real iPad scans (ARKitScenes), from files the A6b session already downloaded (no download here):
  ann/<id>.json                    raw 3D box annotations of all 5,047 scans (scan level: how many scans have a tv_monitor box, box sizes)
  scenes/<id>/lowres_wide.traj     poses of the 300 chosen scans (all frames of the clip), vga_wide_intrinsics.zip (640 x 480)
  tv_scenes.json                   the tv_monitor boxes of the 1,989 scans that have one
Per pose of a chosen scan the screen face of every tv_monitor box (the box face perpendicular to its thinnest axis that faces the
camera, as in a6b_arkit.py) is projected with the scan's median intrinsics, clipped to the frame, and its area share of the frame is
kept. Occlusion by furniture is NOT modelled (shares are upper bounds); frames where a face corner is behind the camera are skipped.
Chosen scans were drawn at random (seed 0) among scans with a screen-like box (thinnest side <= 0.3 m, longest >= 0.5 m); the scan-level
rate of such scans is computed here from all 5,047 annotations so that frame rates can be scaled to "any scan".
Usage: prevalence_arkit.py --root $S/a6b/ark --out OUT.json [--workers 8]"""
import argparse, glob, json, os, sys, zipfile
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a6b_arkit import read_traj, screen_faces, project, poly_area, clip_poly_to_rect, norm_label

FW, FH = 640, 480
THR = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90)
_G = {}


def scan_shares(vid):
    root, tv = _G["root"], _G["tv"]
    d = os.path.join(root, "scenes", vid)
    ts, R, t = read_traj(os.path.join(d, "lowres_wide.traj"))
    ks = []
    with zipfile.ZipFile(os.path.join(d, "vga_wide_intrinsics.zip")) as z:
        for n in z.namelist():
            if n.endswith(".pincam"):
                ks.append(np.array(z.read(n).decode().split(), float))
    w, h, fx, fy, cx, cy = np.median(np.array(ks), 0)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    boxes = [screen_faces(b) for b in tv[vid]["boxes"]]
    share = np.zeros(len(ts)); dist = np.full(len(ts), np.nan)
    for i in range(len(ts)):
        C = -R[i].T @ t[i]
        best, bd = 0.0, np.nan
        for faces in boxes:
            for corners, n in faces:
                cen = corners.mean(0); v = C - cen; dd = np.linalg.norm(v)
                if float(n @ v / (dd + 1e-9)) <= 0.2:
                    continue
                uv, z = project(corners, R[i], t[i], K)
                if (z < 0.1).any():
                    continue
                clipped = clip_poly_to_rect(uv, 0, 0, w, h)
                a = poly_area(clipped) / (w * h) if len(clipped) >= 3 else 0.0
                if a > best:
                    best, bd = a, dd
        share[i], dist[i] = best, bd
    return vid, share, dist, float(ts[-1] - ts[0])


def boot_mean(x, groups, B=2000, seed=0):
    """Cluster bootstrap CI of a mean of x with clusters = groups."""
    rng = np.random.default_rng(seed); u = sorted(set(groups)); idx = {g: i for i, g in enumerate(u)}
    gi = np.array([idx[g] for g in groups]); n = np.bincount(gi, minlength=len(u)).astype(float); s = np.bincount(gi, weights=x, minlength=len(u))
    d = rng.integers(0, len(u), size=(B, len(u)))
    m = s[d].sum(1) / n[d].sum(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    ann = sorted(glob.glob(os.path.join(a.root, "ann", "*.json")))
    nscan = 0; with_tv = 0; screen_like = 0; boxes_all = []
    for f in ann:
        try:
            dj = json.load(open(f))
        except Exception:
            continue
        nscan += 1
        bs = [b for b in dj.get("data", []) if norm_label(b.get("label", "")) == "tv_monitor"]
        with_tv += bool(bs)
        dims = [sorted(np.array(b["segments"]["obbAligned"]["axesLengths"], float)) for b in bs]
        like = [d for d in dims if d[0] <= 0.3 and d[2] >= 0.5]
        screen_like += bool(like)
        boxes_all += dims
    dims = np.array(boxes_all)
    out = {"scans": nscan, "scans_with_tv_monitor": with_tv, "scans_with_screen_like_box": screen_like, "tv_boxes": len(dims),
           "box_dims_sorted_median": np.median(dims, 0).round(3).tolist(), "box_dims_p10": np.percentile(dims, 10, 0).round(3).tolist(),
           "box_dims_p90": np.percentile(dims, 90, 0).round(3).tolist(),
           "face_area_m2_median_p10_p90": np.percentile(dims[:, 1] * dims[:, 2], [50, 10, 90]).round(3).tolist()}
    tv = json.load(open(os.path.join(a.root, "tv_scenes.json")))
    chosen = [v for v in json.load(open(os.path.join(a.root, "scenes_chosen.json"))) if v in tv]
    _G.update(root=a.root, tv=tv)
    with Pool(a.workers) as pool:
        res = pool.map(scan_shares, chosen, chunksize=2)
    vids = [r[0] for r in res]; shares = [r[1] for r in res]
    allx = np.concatenate(shares); grp = np.concatenate([[v] * len(s) for v, s in zip(vids, shares)])
    out.update(chosen_scans=len(chosen), frames=int(len(allx)), clip_seconds_median=float(np.median([r[3] for r in res])))
    out["frame_rate_given_tv_scan"] = {}
    for th in THR:
        m, lo, hi = boot_mean((allx >= th).astype(float), grp)
        per_scan = np.array([(s >= th).mean() for s in shares])
        out["frame_rate_given_tv_scan"][str(th)] = {"frames_pooled": m, "lo": lo, "hi": hi, "scan_mean": float(per_scan.mean()),
                                                      "scans_with_any_frame": float((per_scan > 0).mean())}
    m, lo, hi = boot_mean((allx > 0).astype(float), grp)
    out["frame_rate_given_tv_scan"]["any_visible"] = {"frames_pooled": m, "lo": lo, "hi": hi}
    out["share_quantiles_given_tv_scan_frames_visible"] = np.percentile(allx[allx > 0], [10, 50, 90, 99]).round(4).tolist() if (allx > 0).any() else None
    p_like = screen_like / nscan
    out["scan_rate_screen_like"] = p_like
    out["frame_rate_any_scan_upper_bound"] = {k: (v["frames_pooled"] * p_like, v["lo"] * p_like, v["hi"] * p_like)
                                               for k, v in out["frame_rate_given_tv_scan"].items()}
    json.dump(out, open(a.out, "w"), indent=1)
    np.savez_compressed(a.out.replace(".json", "_frames.npz"), vids=np.array(vids), **{f"s_{v}": s.astype(np.float32) for v, s in zip(vids, shares)})
    print(json.dumps({k: v for k, v in out.items() if k != "frame_rate_any_scan_upper_bound"}, indent=1)[:3000])
    print("any-scan upper bound:", {k: [round(x, 4) for x in v] for k, v in out["frame_rate_any_scan_upper_bound"].items()})


if __name__ == "__main__":
    main()
