"""Training-side h2σ2 pre-processing of a twin root (advisor 21 Oct, CO3D reverse noise cue; likely H.264 temporal
correlation shared by real adjacent video frames but not by the warped prints): every frame of BOTH classes of every
pair goes through photo_aug.eval_denoise_renoise (NL-means h = 2 + fresh noise 2/255, seeded per sequence), i.e. the
locked eval processing, before the training jitter / noise-JPEG step. GT depth and meta are copied unchanged; the
index_*.jsonl rows are rewritten to the new directories (all other keys unchanged).
Usage: twin_renoise.py --src <twin root> --out <new twin root> [--h 2 --sigma 2]"""
import argparse, glob, json, os
from multiprocessing import Pool
from eval_renoise import do

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--h", type=float, default=2); ap.add_argument("--sigma", type=float, default=2)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    src = a.src.rstrip("/"); out = a.out.rstrip("/")
    os.makedirs(out, exist_ok=True)
    idx = sorted(glob.glob(os.path.join(src, "index_*.jsonl")))
    rows = {f: [json.loads(l) for l in open(f)] for f in idx}
    dirs = sorted({r[k] for rs in rows.values() for r in rs for k in ("scene_dir", "print_dir")})
    assert all(d.startswith(src + "/") for d in dirs), "pair dirs outside the source root"
    with Pool(a.workers) as p:
        done = p.map(do, [(d, src, out, a.h, a.sigma) for d in dirs], chunksize=8)
    for f, rs in rows.items():
        with open(os.path.join(out, os.path.basename(f)), "w") as g:
            for r in rs:
                g.write(json.dumps({**r, "scene_dir": r["scene_dir"].replace(src, out, 1), "print_dir": r["print_dir"].replace(src, out, 1),
                                    "renoise": {"h": a.h, "sigma": a.sigma}}) + "\n")
    print(len(idx), "index files,", sum(len(r) for r in rows.values()), "pairs,", len(done), "sequences ->", out)
