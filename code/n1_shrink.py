"""Keep only the small decision-free RBA-select fields of refine_ba.py outputs (the members rigor_extract.py reads, plus the
base run's gpu string) and delete the full copies (their depth maps duplicate the base outputs).
Usage: n1_shrink.py --in_dir $S/n1/rba_full/<model> --out_dir $S/n1/rba/<model> --list SHARD_LIST"""
import argparse, os
import numpy as np

KEEP = ("rba_gate", "rba_hyp", "rba_hyp_params", "rba_regions", "rba_regions_cost", "rba_lam_se", "rba_params", "rba_info",
        "rba_decision", "cls_stats", "ra_flag", "ra_runtime_s", "ra_pose_err", "runtime_s", "seq_dir", "gpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True); ap.add_argument("--out_dir", required=True); ap.add_argument("--list", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True); n = 0
    for sd in (l.strip() for l in open(a.list) if l.strip()):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        f = os.path.join(a.in_dir, key + ".npz")
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        np.savez_compressed(os.path.join(a.out_dir, key + ".npz"), **{k: z[k] for k in KEEP if k in z.files})
        os.remove(f); n += 1
    print(f"[n1_shrink] {n} files -> {a.out_dir}")


if __name__ == "__main__":
    main()
