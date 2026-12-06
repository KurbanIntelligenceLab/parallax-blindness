"""D9 pure-rotation eval control (pre-registered 21 Oct 03:18; reported at Gate 2, not a gate item).

Eval-volume source frames (the F1-heldout-v2 frames), pilot generator (rubber sheets kept, noise
2/255, seed 17), no baseline (C = 0) and a total rotation of 2, 5, 10 or 20 deg about one random axis
over the 4 frames. Scene and print give the same images, so the only correct reading is "no evidence":
the model should keep its prior (3D). Expected P(reported 3D) >= 0.9 for base and fine-tuned models.
Layout: <out>/{scene,print}/rot{deg:02d}/<frame>_r0/ (as F1), list_rot.txt with both classes.
"""
import argparse, glob, os
import numpy as np
from stim_f1_print import Renderer, make_sequence, save_sequence
from gen_f1_set import load_frame

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--degs", default="2,5,10,20")
    a = ap.parse_args()
    r = Renderer()
    lst = []
    for fp in sorted(glob.glob(os.path.join(a.frames, "*.npz"))):
        rgb, z, K0 = load_frame(fp)
        name = os.path.basename(fp)[:-4]
        for d in [float(x) for x in a.degs.split(",")]:
            out, meta = make_sequence(r, rgb, z, K0, s=0.0, seed=17, rot_only_deg=d)
            tag = f"rot{int(d):02d}/{name}_r0"
            save_sequence(out, meta, a.out, tag)
            lst += [os.path.join(a.out, c, tag) for c in ["scene", "print"]]
        print(name, flush=True)
    open(os.path.join(a.out, "list_rot.txt"), "w").write("\n".join(lst) + "\n")
    print(len(lst), "sequences")
