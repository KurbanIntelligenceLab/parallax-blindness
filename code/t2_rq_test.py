"""Unit test of the RQ camera conversion for non-standard Hypersim cameras (advisor E, before D6b).

For each scene: take a usable frame from data/hypersim_traj (K and planar z in the rotated camera
frame from hypersim_fetch_traj.camera_from_metadata), render frame 0 with the pilot F1 generator
(s = 0, no noise) and compare it with a direct crop of the source photo around the principal point at
the render scale, exactly as gen_f1_set.unit_tests does for standard scenes (pilot: mean |diff|
0.0076, flipped 0.14). Also reported: the camera rotation angle and principal-point offset per scene.
A wrong K (or a wrong depth conversion) shifts or scales the render against the crop; the phase-
correlation shift (px) measures it directly. Run on standard scenes too, as the baseline distribution.
"""
import argparse, json, os
import numpy as np
import cv2
from stim_f1_print import Renderer, make_sequence, RES
from gen_twins import good_frames, load_src, load_excluded

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj_root", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--split_csv", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ex = load_excluded(a.split_csv)
    r = Renderer()
    res = []
    for sc in [l.strip() for l in open(a.scenes) if l.strip()]:
        sd = os.path.join(a.traj_root, sc)
        if not os.path.exists(os.path.join(sd, "cams.json")):
            continue
        cams, good = good_frames(sd, ex)
        if not good:
            continue
        fid = sorted(good)[len(good) // 2]
        rgb, z = load_src(sd, fid)
        K0 = np.asarray(cams["K"])
        o, m = make_sequence(r, rgb, z, K0, s=0.0, noise=0.0, seed=1)
        f0 = o["scene"][2][0]
        f_r = m["K"][0][0]; side = int(round(RES * K0[0, 0] / f_r))
        cy, cx = int(K0[1, 2]), int(K0[0, 2])
        crop = rgb[cy - side // 2: cy - side // 2 + side, cx - side // 2: cx - side // 2 + side]
        crop = cv2.resize(crop, (RES, RES), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        Rk = np.asarray(cams.get("R_k", np.eye(3)))
        res.append({"scene": sc, "fid": fid, "rot_deg": float(np.degrees(np.arccos(np.clip((np.trace(Rk) - 1) / 2, -1, 1)))),
                    "pp_offset_px": [float(K0[0, 2] - 512), float(K0[1, 2] - 384)], "skew_rel": cams.get("K_skew_rel", 0.0),
                    "frame0_vs_crop_meanabs": float(np.abs(f0 - crop).mean()),
                    "frame0_vs_crop_flipped_meanabs": float(np.abs(f0[::-1] - crop).mean()),
                    # sub-pixel misalignment between render and crop (phase correlation, px; ~0 if K and depth are right)
                    "shift_px": [float(x) for x in cv2.phaseCorrelate(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float64),
                                                                       cv2.cvtColor(f0.astype(np.float32), cv2.COLOR_RGB2GRAY).astype(np.float64))[0]]})
        print(json.dumps(res[-1]), flush=True)
        if len(res) >= a.n:
            break
    json.dump(res, open(a.out, "w"), indent=1)
