"""E2M glue: the frozen E2 glue (e2_eval.py, md5 0ea21424) for the six other models on ScanNet++ (FREEZE_E2 section 11).

The six models run on the processed copy and the rotation control only (the raw copy was secondary in the prereg and is not run),
so e2_eval.run_e2 is called with its COPIES restricted to the processed copy ("e2", f1_e2_rn/traj/). No line of the frozen glue
changes and no parameter is added: tables + harness rows -> K2 decision (gate_f9 min2nf + flat_final) -> measures -> prereg
verdict, exactly as for VGGT.
Self-test (unit test before use): on VGGT's stored E2 inputs, the 'e2' copy and the rotation control written by this wrapper must
equal those of the E2 read (e2.json, job 12524610) exactly (tree comparison, 0 differences).

Usage: e2m_eval.py run --table_rn T --table_rot T --report R --cams_rn C --cams_rot C --list_rn L --rba_dir D
                       [--k1_rows_rn a.jsonl ...] --out OUT.json
       e2m_eval.py selftest --ref e2.json <same flags, VGGT's E2 inputs>"""
import argparse, json, os, sys
from argparse import Namespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e2_eval as G                                        # noqa: E402

G.COPIES = (("e2", "f1_e2_rn/traj/"),)                     # processed copy only; everything else is the frozen glue


def ns(a):
    return Namespace(table_rn=a.table_rn, table_raw=None, table_rot=a.table_rot, report=a.report, cams_rn=a.cams_rn, cams_raw=None,
                     cams_rot=a.cams_rot, list_rn=a.list_rn, list_raw=None, k1_rows_rn=a.k1_rows_rn, k1_rows_raw=[],
                     rba_dir=a.rba_dir, out=a.out, workers=a.workers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "selftest"])
    for k in ("table_rn", "table_rot", "report", "cams_rn", "cams_rot", "list_rn", "rba_dir", "out", "ref"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--k1_rows_rn", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    a = ap.parse_args()
    G.run_e2(ns(a))
    if a.mode == "selftest":
        mine, ref = json.load(open(a.out)), json.load(open(a.ref))
        d_copy = G.tree_diff(mine["copies"]["e2"], ref["copies"]["e2"])
        d_rot = G.tree_diff(mine["rotation_control"], ref["rotation_control"])
        ok = not d_copy and not d_rot and list(mine["copies"]) == ["e2"]
        print(f"[selftest] diffs e2 copy {len(d_copy)} {d_copy[:5]}; rotation control {len(d_rot)} {d_rot[:5]}; PASS={ok}")
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
