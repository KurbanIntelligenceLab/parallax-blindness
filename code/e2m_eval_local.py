"""E2M glue, run off the cluster (FREEZE_E2 section 11.8, author decision 9 Nov: "do the evaluation in another environment").

On the cluster the frozen glue spends hours opening small files (the VGGT self-test took 3 h 27 min on 9 Nov; 3 min on 29 Oct).
Two I/O-bound steps of e2_eval.run_e2 are replaced here; everything else is the frozen e2_eval.py (md5 0ea21424) on the same
small inputs (tables, camera joins, merged harness report, K1 rows):
  1. gpu_check: the GPU type of every row comes from the job logs of the runs that wrote them (each job prints nvidia-smi;
     --gpu_names is the list of names found), instead of opening every RBA npz for its `gpu` member;
  2. rot_control: the total rotation angle of each rotation-control sequence comes from the table's `rot_max` field (rigor_extract
     copies it from the sequence's meta.json) instead of reading 3,520 meta.json files; the angle only bins the descriptive
     by_bin counts, not the verdict.
COPIES = processed copy only, as e2m_eval.py. Self-test: on VGGT's E2 inputs the processed copy (except the gpu-check record)
and the whole rotation control, by_bin included, must equal e2.json exactly.
Usage: e2m_eval_local.py run|selftest --table_rn --table_rot --report --cams_rn --cams_rot --list_rn --gpu_names F
                         [--k1_rows_rn ...] --out OUT.json [--ref e2.json]"""
import argparse, json, os, sys
from argparse import Namespace
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e2_eval as G                                        # noqa: E402

G.COPIES = (("e2", "f1_e2_rn/traj/"),)
GPU_NAMES = []


def rot_control_local(Zr, cams):
    """e2_eval.rot_control with the angle from the table (rot_max) instead of meta.json; all other lines identical."""
    n = len(Zr["item"])
    R = {k: v for k, v in Zr.items() if isinstance(v, np.ndarray) and len(v) == n} | {"n": n}
    R["lr0"], R["lrm"] = R["hyp"][:, 5], R["hyp"][:, 6]
    G.add_cams(R, cams)
    deg = np.asarray(R["rot_max"], float)
    g, _ = G.gate_f9(R, 0.0, "min2nf")
    fk, ff = G.flat_final(R, g=g), G.flat_final(R)
    bins = (("[0,5)", (deg >= 0) & (deg < 5)), ("[5,10)", (deg >= 5) & (deg < 10)), ("[10,20]", (deg >= 10) & (deg <= 20)))
    tab = {}
    for c in ("scene", "print"):
        for bn, bm in bins:
            m = (R["cls"] == c) & bm
            tab[f"{c}/{bn}"] = dict(n=int(m.sum()), flat_k2=int(fk[m].sum()), flat_frozen=int(ff[m].sum()), gate_k2=int(g[m].sum()))
    return dict(n=n, cams_missing=R["cams_missing"], flat_k2=int(fk.sum()), flat_frozen=int(ff.sum()),
                share_flat_k2=float(fk.mean()) if n else None, by_bin=tab)


def gpu_check_local(rba_dir, fnames, workers):
    bad = [g for g in GPU_NAMES if g != G.GPU]
    return dict(n=len(fnames), n_other=len(bad), examples=bad[:5], source=f"job logs ({len(GPU_NAMES)} jobs), not per-file")


G.rot_control = rot_control_local
G.gpu_check = gpu_check_local


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "selftest"])
    for k in ("table_rn", "table_rot", "report", "cams_rn", "cams_rot", "list_rn", "out", "ref", "gpu_names"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--k1_rows_rn", nargs="*", default=[])
    a = ap.parse_args()
    GPU_NAMES.extend([l.strip() for l in open(a.gpu_names) if l.strip()])
    if not GPU_NAMES:
        raise SystemExit("no GPU names from the job logs")
    G.run_e2(Namespace(table_rn=a.table_rn, table_raw=None, table_rot=a.table_rot, report=a.report, cams_rn=a.cams_rn,
                       cams_raw=None, cams_rot=a.cams_rot, list_rn=a.list_rn, list_raw=None, k1_rows_rn=a.k1_rows_rn,
                       k1_rows_raw=[], rba_dir="(not read: section 11.8)", out=a.out, workers=1))
    if a.mode == "selftest":
        mine, ref = json.load(open(a.out)), json.load(open(a.ref))
        cm = {k: v for k, v in mine["copies"]["e2"].items() if k != "gpu"}
        cr = {k: v for k, v in ref["copies"]["e2"].items() if k != "gpu"}
        d1, d2 = G.tree_diff(cm, cr), G.tree_diff(mine["rotation_control"], ref["rotation_control"])
        ok = not d1 and not d2
        print(f"[selftest-local] diffs e2 copy (gpu record excluded) {len(d1)} {d1[:5]}; rotation control incl. by_bin {len(d2)} {d2[:5]}; PASS={ok}")
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
