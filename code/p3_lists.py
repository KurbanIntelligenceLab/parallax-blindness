"""P3 sequence lists: OOD-real v2 scene twins (real TUM / ETH3D SLAM frames, 4 views, GT depth and cameras), split by
physical scene as P2 (dev = 6 scenes for every tuning choice, test = the rest), a fixed random sample per baseline s."""
import glob, os, sys
import numpy as np
from ood_scenes import ood_scene

R = "<project_root>"
DEV = {"tum-fr1-desk", "tum-fr2-coke", "tum-fr3-cabinet", "eth-cables", "eth-table", "eth-sfmlabroom"}


def main(out_dir, n_dev=40, n_test=120, svals=("0.0200", "0.0800", "0.3200")):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    for s in svals:
        seqs = sorted(glob.glob(f"{R}/stimuli/f1_ood_v2_rn/traj/scene/s{s}/*"))
        sc = [ood_scene(os.path.basename(p).rsplit("_", 1)[0]) for p in seqs]
        for split, n in (("dev", n_dev), ("test", n_test)):
            pool = [p for p, c in zip(seqs, sc) if (c in DEV) == (split == "dev")]
            pick = sorted(rng.choice(len(pool), min(n, len(pool)), replace=False))
            open(f"{out_dir}/ood_{split}_s{s}.txt", "w").write("\n".join(pool[i] for i in pick) + "\n")
            print(split, s, len(pool), len(pick), len({ood_scene(os.path.basename(pool[i]).rsplit('_', 1)[0]) for i in pick}))


if __name__ == "__main__":
    main(sys.argv[1])
