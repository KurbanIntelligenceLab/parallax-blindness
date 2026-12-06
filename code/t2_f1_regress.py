"""Regression test: the current stim_f1_print.make_sequence (disc_thresh=None, the default) must
reproduce the pilot F1 stimuli on disk (stimuli/f1_pilot, generated 20 Oct by gen_f1_set.py with
seed 0 + 17) byte for byte: PNG frames and GT depth of both classes."""
import json, os, sys
import numpy as np
import cv2
from stim_f1_print import Renderer, make_sequence
from gen_f1_set import load_frame

root, frames_dir = sys.argv[1], sys.argv[2]
tags = [l.strip() for l in sys.argv[3].split(",")]
r = Renderer()
res = []
for tag in tags:                                    # e.g. s0.0800/ai_001_001_0000_r0
    lvl, name = tag.split("/")
    src = os.path.join(frames_dir, name.rsplit("_r", 1)[0] + ".npz")
    rgb, z, K0 = load_frame(src)
    s = json.load(open(os.path.join(root, "scene", tag, "meta.json")))["s"]
    out, meta = make_sequence(r, rgb, z, K0, s=s, seed=0 + 17)
    row = {"tag": tag}
    for cls in ["scene", "print"]:
        d = os.path.join(root, cls, tag)
        disk = [cv2.cvtColor(cv2.imread(os.path.join(d, f"{k:02d}.png")), cv2.COLOR_BGR2RGB) for k in range(len(out[cls][0]))]
        row[f"{cls}_png_max_absdiff"] = int(max(np.abs(a.astype(int) - b.astype(int)).max() for a, b in zip(disk, out[cls][0])))
        row[f"{cls}_png_n_pixels_diff"] = int(sum((a != b).any(-1).sum() for a, b in zip(disk, out[cls][0])))
        row[f"{cls}_png_mean_absdiff_01"] = float(np.mean([np.abs(a.astype(int) - b.astype(int)).mean() / 255 for a, b in zip(disk, out[cls][0])]))
        gd = np.load(os.path.join(d, "gt_depth.npz"))["depth"]
        row[f"{cls}_depth_max_absdiff"] = float(np.abs(gd.astype(np.float32) - np.stack(out[cls][1]).astype(np.float32)).max())
    old = json.load(open(os.path.join(root, "scene", tag, "meta.json")))
    row["dprime_ske_disk"], row["dprime_ske_now"] = old["dprime_ske"], meta["dprime_ske"]
    row["cams_equal"] = old["cams"] == meta["cams"]
    res.append(row)
    print(json.dumps(row), flush=True)
