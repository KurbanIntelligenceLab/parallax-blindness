"""Generate the T5b F3 control sets (inverted face, non-face cap, ICT identities) with the pilot's
levels, seeds, cameras, lights and noise (stim_f3_face.py __main__ loop), one condition per call.

Layout: <out>/s{s:.4f}/{convex,hollow}/{cond}_r{seed:03d}/{00..03.png, gt_depth.npz, meta.json}, plus
list_f3.txt, ideal_observer_f3.json (SKE d' as in the pilot) and condition.json (geometry
parameters, identity coefficients). Item names carry the condition so that lists can be pooled.
Pairing: for a given (s, seed) every condition uses the same camera path (seed + 31), light
(pilot rng(0) stream) and noise field (seed + 4242) as the pilot upright face.
"""
import argparse, json, os
import numpy as np
import cv2
from stim_f1_print import Renderer
from stim_f3_controls import build_condition, make_object_sequence, pilot_lights


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--cond", required=True, help="upright | inverted | nonface | idNN")
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", default="0,0.005,0.01,0.02,0.04,0.08,0.16")
    ap.add_argument("--seeds", type=int, default=25)
    ap.add_argument("--noise", type=float, default=2 / 255)
    ap.add_argument("--texture_only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r = Renderer()
    v, f, alb, info = build_condition(a.cond, r, a.mesh, a.model_dir)
    json.dump({"cond": a.cond, "texture_only": a.texture_only, "noise": a.noise, "n_verts": len(v), **info},
              open(os.path.join(a.out, "condition.json"), "w"), indent=1, default=float)
    levels = [float(x) for x in a.levels.split(",")]
    lights = pilot_lights(levels, a.seeds)
    lst, io = [], {}
    for s in levels:
        for seed in range(a.seeds):
            clean = {}
            for cls in ["convex", "hollow"]:
                fr, dp, cl, meta = make_object_sequence(r, v, f, s, cls, lights[(s, seed)], albedo=alb, noise=a.noise,
                                                        seed=seed + 31, texture_only=a.texture_only)
                meta["condition"] = a.cond
                d = os.path.join(a.out, f"s{s:.4f}", cls, f"{a.cond}_r{seed:03d}")
                os.makedirs(d, exist_ok=True)
                for k, im in enumerate(fr):
                    cv2.imwrite(os.path.join(d, f"{k:02d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
                np.savez_compressed(os.path.join(d, "gt_depth.npz"), depth=np.stack(dp))
                json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
                lst.append(d); clean[cls] = cl
            io.setdefault(f"{s:.4f}", []).append(float(np.sqrt(sum(((x - y) ** 2).sum() for x, y in zip(clean["convex"], clean["hollow"]))) / a.noise))
        print(a.cond, s, flush=True)
    open(os.path.join(a.out, "list_f3.txt"), "w").write("\n".join(lst) + "\n")
    json.dump({k: {"dprime_ske_mean": float(np.mean(x)), "n": len(x)} for k, x in io.items()},
              open(os.path.join(a.out, "ideal_observer_f3.json"), "w"), indent=1)
