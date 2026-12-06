"""H1 on the real-flat sets of A6 / A6b: frozen RBA-select (final) vs the frozen hybrid (hybrid_eval.py, LOG 24 Oct 00:56),
switch decisions only, from the decision-free refine_ba.py fields (rba_raw). Reads only the small members of each npz.
Usage: hybrid_realflat.py --pick dev.json --out out.json DIR [DIR ...]   (one row per window: dir, seq_dir, s, final, hybrid)"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_eval import add_fields, flat_of
from rigor_tables import flat_final


def _one(f):
    z = np.load(f, allow_pickle=True)
    sd = str(z["seq_dir"]).rstrip("/") if "seq_dir" in z.files else f
    if "rba_hyp" not in z.files:
        return dict(file=os.path.basename(f), seq_dir=sd, has_rba=0)
    info = np.full((3, 4), np.nan); a = np.asarray(z["rba_info"], np.float64).reshape(-1, 4); info[:min(len(a), 3)] = a[:3]
    cs = np.full((3, 6), np.nan)
    if "cls_stats" in z.files:
        c = np.asarray(z["cls_stats"], np.float64).reshape(-1, 6); cs[:min(len(c), 3)] = c[:3]
    rg = np.full((9, 2), np.nan); r = np.asarray(z["rba_regions"], np.float64).reshape(-1, 2); rg[:min(len(r), 9)] = r[:9]
    s = np.nan
    try:
        s = float(json.load(open(sd + "/meta.json")).get("s", np.nan))
    except Exception:
        pass
    return dict(file=os.path.basename(f), seq_dir=sd, has_rba=1, s=s, hyp=np.asarray(z["rba_hyp"], np.float64).reshape(8).tolist(),
                info=info.tolist(), cls_stats=cs.tolist(), regions=rg.tolist(), gate_saved=int(z["rba_gate"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+"); ap.add_argument("--pick", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    dev = json.load(open(a.pick)); L = dev["logistic"]; cfg = dev["pick"]["cfg"]
    model = (np.array(L["mu"]), np.array(L["sd"]), np.array(L["w"]), L["b"])
    out = []
    for d in a.dirs:
        files = sorted(glob.glob(os.path.join(d, "*.npz")))
        with Pool(a.workers) as pool:
            rows = pool.map(_one, files, chunksize=16)
        ok = [r for r in rows if r["has_rba"]]
        if ok:
            T = {k: np.array([r[k] for r in ok]) for k in ("hyp", "info", "cls_stats", "regions", "gate_saved")} | {"n": len(ok)}
            T["lr0"], T["lrm"] = T["hyp"][:, 5], T["hyp"][:, 6]; T["rot"] = np.nanmax(T["info"][:, :, 1], axis=1)
            T = add_fields(T)
            # stereo windows have fewer than 3 frame pairs (NaN rows) and gate_of's median would close the gate: use the saved gate
            mism = int((T["g"] != (T["gate_saved"] == 1)).sum())
            T["g"] = T["gate_saved"] == 1; T["final"] = flat_final(T, g=T["g"])
            fh, ff = flat_of(T, cfg, model), T["final"]
            for r, h, f_, g in zip(ok, fh, ff, T["g"]):
                r.update(final=int(f_), hybrid=int(h), gate=int(g))
        for r in rows:
            out.append(dict(dir=d, seq_dir=r["seq_dir"], s=r.get("s", None), has_rba=r["has_rba"], final=r.get("final", 0),
                            hybrid=r.get("hybrid", 0), gate=r.get("gate", 0), gate_saved=r.get("gate_saved", -1)))
        n = len(ok); nf = sum(r.get("final", 0) for r in ok); nh = sum(r.get("hybrid", 0) for r in ok)
        mism = mism if ok else 0
        print(f"[realflat] {d}: files {len(files)} with rba {n}; final {nf}, hybrid {nh}; recomputed-gate mismatch {mism} (saved gate used)", flush=True)
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
