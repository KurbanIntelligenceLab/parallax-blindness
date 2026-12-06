import sys, numpy as np
sys.path.insert(0, "<local_root>/pilot/src")
from rigor_tables import load_table, sub, is_scene
from h13_table1_k2 import flat_k2
D = "<local_root>/ops/reports/scratch_results/rigor"
rng = np.random.default_rng(0)
out = open(sys.argv[1], "w")
for m in ["mapanything", "cut3r", "dust3r", "vggt"]:
    T = load_table(f"{D}/tables/test_{m}.npz", f"{D}/base/report_v3_{m}.json")
    S = sub(T, (T["set"] == "oodeth") & is_scene(T) & (T["s"] == 0))
    fl = flat_k2(S)
    fi, nf = np.flatnonzero(fl), np.flatnonzero(~fl)
    k = max(len(fi), 150)
    pick_nf = rng.choice(nf, min(k, len(nf)), replace=False)
    for i in fi: out.write(f"{m}\t{S['fname'][i]}\t1\n")
    for i in pick_nf: out.write(f"{m}\t{S['fname'][i]}\t0\n")
    print(m, "flat", len(fi), "unflat sampled", len(pick_nf), flush=True)
