"""Prepare the relief-richness curve (R_review_rba section 3: print flattening at fixed scene cost for K in {1, 4, 9, 16, 36} region gains).
Needs a GPU (refine_ba.py runs RAFT), so it is prepared here and runs on Quartz H100 (cluster consistency rule): writes the sequence lists and
prints the sbatch commands (DRY RUN; nothing is submitted). Runs use the current $S/code_src/refine_ba.py (md5 d869e06e) with
--decision select --lr_thresh inf --regions G for G = 2, 4, 6 (K = 4, 16, 36); K = 9 (G = 3) and K = 1 (single gain, rba_hyp) already exist.
Lists: dev = all 2,230 ooddev sequences; test = OOD v2 processed sequences at s in {0.02, 0.04, 0.08, 0.16} of every 4th item (crc32(item) % 4 == 0).
Usage: rigor_richness_prep.py --lists $S/lists --out_lists $S/lists [--mod 4]; then run the printed sbatch lines on Quartz; evaluate with
rigor_tables.py --section richness (after rigor_extract.py --kmax 36 on the outputs)."""
import argparse, os, re, zlib

ap = argparse.ArgumentParser()
ap.add_argument("--lists", required=True); ap.add_argument("--out_lists", required=True); ap.add_argument("--mod", type=int, default=4)
a = ap.parse_args()
S = "<scratch_root>"
dev = [l.strip() for l in open(os.path.join(a.lists, "ooddev_base_vggt.txt")) if l.strip()]
test_all = [l.strip() for l in open(os.path.join(a.lists, "ood_v2_rn_vggt.txt")) if l.strip()]
test = []
for l in test_all:
    m = re.search(r"/s(\d\.\d+)/([^/]+)$", l.rstrip("/"))
    if m and round(float(m.group(1)), 4) in (0.02, 0.04, 0.08, 0.16) and zlib.crc32(m.group(2).encode()) % a.mod == 0:
        test.append(l)
os.makedirs(a.out_lists, exist_ok=True)
open(os.path.join(a.out_lists, "rich_dev.txt"), "w").write("\n".join(dev) + "\n")
open(os.path.join(a.out_lists, "rich_test.txt"), "w").write("\n".join(test) + "\n")
print(f"dev {len(dev)} sequences, test {len(test)} sequences (of {len(test_all)})")
for G in (2, 4, 6):
    for nm, lst, root, n in (("dev", "rich_dev.txt", "base_dev", 4), ("test", "rich_test.txt", "base", 8)):
        print(f"LIST={os.path.abspath(a.out_lists)}/{lst} IN_ROOT={S}/outputs/harness/{root} OUT_ROOT={S}/outputs/rigor/rich_G{G}_{nm} MODEL=vggt "
              f"EXTRA='--decision select --lr_thresh inf --regions {G}' P=6 sbatch --array=0-{n - 1} {S}/ops/slurm_rigor/rich_pack.sbatch   # Quartz, h100-single")
