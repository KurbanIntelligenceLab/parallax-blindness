"""Paired scene bootstrap of the relative change (ft/base - 1) of an ETH3D G2.c metric (setting pi3_kf5 = kf5; or rand10)."""
import json, sys
import numpy as np
def per_scene(path, setting, key):
    rows = [r for r in json.load(open(path))["rows"] if r["setting"] == setting and r.get(key) is not None]
    sc = {}
    for r in rows:
        sc.setdefault(r["scene"], []).append(r[key])
    return {k: float(np.mean(v)) for k, v in sc.items()}
def paired(base, ft, setting="pi3_kf5", key="depth_absrel", n_boot=2000, seed=0):
    b, f = per_scene(base, setting, key), per_scene(ft, setting, key)
    sc = sorted(set(b) & set(f)); B = np.array([b[s] for s in sc]); F = np.array([f[s] for s in sc])
    rng = np.random.default_rng(seed); n = len(sc)
    bs = [F[i].mean() / B[i].mean() - 1 for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    return {"n_scenes": n, "base": float(B.mean()), "ft": float(F.mean()), "rel_change": float(F.mean() / B.mean() - 1), "ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
if __name__ == "__main__":
    for key in sys.argv[3:] or ["depth_absrel", "depthcam_icp_overall"]:
        print(key, json.dumps(paired(sys.argv[1], sys.argv[2], key=key)))
