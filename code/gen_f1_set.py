"""Generate F1 (scene vs flat print) sequences from Hypersim RGB-D frames, plus unit tests.

Unit tests (run with --test): (1) frame 0 of 'print' equals frame 0 of 'scene' (same reference
camera); (2) frame 0 matches a direct crop/resize of the source photo (orientation and
intrinsics are right); (3) at s = 0 the two classes are identical in every frame (pure rotation),
so the SKE ideal-observer d' must be ~0.
"""
import argparse, glob, json, os
import numpy as np
import cv2
from stim_f1_print import Renderer, make_sequence, save_sequence, RES


def load_frame(p):
    """Hypersim frames may contain up to 2% invalid (NaN/inf) depth; fill each invalid pixel with
    its nearest valid neighbour so that no vertex is NaN (a NaN median broke the cameras before)."""
    from scipy.ndimage import distance_transform_edt
    z = np.load(p)
    d = z["z"].astype(np.float32)
    bad = ~np.isfinite(d) | (d <= 0)
    if bad.any():
        idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
        d = d[tuple(idx)]
    return z["rgb"], d, z["K"]


def unit_tests(renderer, frames, out):
    rgb, z, K0 = load_frame(frames[0])
    res = {}
    seq0, meta0 = make_sequence(renderer, rgb, z, K0, s=0.0, noise=0.0, seed=1)
    seqs, metas = make_sequence(renderer, rgb, z, K0, s=0.08, noise=0.0, seed=1)
    a = seqs["scene"][2][0]; b = seqs["print"][2][0]
    res["frame0_scene_vs_print_maxabs"] = float(np.abs(a - b).max())
    res["frame0_scene_vs_print_mean"] = float(np.abs(a - b).mean())
    res["s0_all_frames_meanabs"] = float(np.mean([np.abs(x - y).mean() for x, y in zip(seq0["scene"][2], seq0["print"][2])]))
    res["s0_dprime_ske_at_sigma_2_255"] = float(np.sqrt(sum(((x - y) ** 2).sum() for x, y in zip(seq0["scene"][2], seq0["print"][2]))) / (2 / 255))
    res["s008_dprime_ske_at_sigma_2_255"] = float(np.sqrt(sum(((x - y) ** 2).sum() for x, y in zip(seqs["scene"][2], seqs["print"][2]))) / (2 / 255))
    # direct crop of the source at the render FoV (frame 0 has identity pose)
    h0, w0 = z.shape
    f_r = meta0["K"][0][0]; f0 = K0[0, 0]
    side = int(round(RES * f0 / f_r))
    cy, cx = int(K0[1, 2]), int(K0[0, 2])
    crop = rgb[cy - side // 2: cy - side // 2 + side, cx - side // 2: cx - side // 2 + side]
    crop = cv2.resize(crop, (RES, RES), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    res["frame0_vs_source_crop_meanabs"] = float(np.abs(a - crop).mean())
    res["frame0_vs_source_crop_flipped_meanabs"] = float(np.abs(a[::-1] - crop).mean())
    sheet = np.concatenate([np.concatenate([(x * 255).astype(np.uint8) for x in seqs[c][2]], 1) for c in ["scene", "print"]], 0)
    cv2.imwrite(os.path.join(out, "unit_test_sheet_s008.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(out, "unit_test_crop_vs_frame0.png"),
                cv2.cvtColor(np.concatenate([(a * 255).astype(np.uint8), (crop * 255).astype(np.uint8)], 1), cv2.COLOR_RGB2BGR))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--n_scenes", type=int, default=30)
    ap.add_argument("--levels", default="0,0.01,0.02,0.04,0.08,0.16,0.32,0.64")
    ap.add_argument("--seeds", type=int, default=1)
    # fixed generator (advisor D, 21 Oct): defaults reproduce the pilot generator byte for byte
    ap.add_argument("--disc_thresh", type=float, default=None, help="drop rubber-sheet triangles (+ scene backdrop)")
    ap.add_argument("--texture", action="store_true", help="texture-mapped colours instead of vertex colours")
    ap.add_argument("--shared_mask", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    frames = sorted(glob.glob(os.path.join(a.frames, "*.npz")))
    r = Renderer()
    if a.test:
        res = unit_tests(r, frames, a.out)
        print(json.dumps(res, indent=1))
        json.dump(res, open(os.path.join(a.out, "unit_tests.json"), "w"), indent=1)
    else:
        levels = [float(x) for x in a.levels.split(",")]
        lst, io = [], {}
        rng = np.random.default_rng(0)
        pick = [frames[i] for i in rng.choice(len(frames), min(a.n_scenes, len(frames)), replace=False)]
        for fp in pick:
            rgb, z, K0 = load_frame(fp)
            name = os.path.basename(fp)[:-4]
            for s in levels:
                for seed in range(a.seeds):
                    tag = f"s{s:.4f}/{name}_r{seed}"
                    out, meta = make_sequence(r, rgb, z, K0, s=s, seed=seed + 17, disc_thresh=a.disc_thresh,
                                              texture=a.texture, shared_mask=a.shared_mask)
                    # guard: finite cameras and no blank frames (each frame keeps at least half of the
                    # reference frame's contrast); a failing scene is skipped and logged, not fatal
                    ok = np.all(np.isfinite(np.array([c["t_cw"] for c in meta["cams"]])))
                    for c_ in ["scene", "print"]:
                        sd0 = float(np.std(out[c_][2][0]))
                        ok = ok and sd0 > 1e-3 and min(float(np.std(f_)) for f_ in out[c_][2]) > 0.5 * sd0
                    if not ok:
                        print("SKIP", tag, flush=True)
                        continue
                    save_sequence(out, meta, a.out, tag)
                    lst += [os.path.join(a.out, c, tag) for c in ["scene", "print"]]
                    io.setdefault(f"{s:.4f}", []).append(meta["dprime_ske"])
            print(name, flush=True)
        open(os.path.join(a.out, "list_f1.txt"), "w").write("\n".join(lst) + "\n")
        json.dump({k: {"dprime_ske_mean": float(np.mean(v)), "dprime_ske_median": float(np.median(v)), "n": len(v)}
                   for k, v in io.items()}, open(os.path.join(a.out, "ideal_observer_f1.json"), "w"), indent=1)
