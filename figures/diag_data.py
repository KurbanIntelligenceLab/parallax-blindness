"""Data loaders of the diagnosis figures (Figs. 2 and 3), moved out of the old fig2_analysis.py on 2 Nov 2026.

Old docstring (data sources, unchanged): (a) Do they use parallax?  (b) Do they know?  (c) Can they tell?

Final size TEXT_W x 1.55 in. Run:  .venv/bin/python -I fig2_analysis.py   (prints every plotted number)

(a) Share of print twins read as 3D (relief ratio q > 0.5) against the camera shift s, real-frame twins (OOD v2, processed
    copy; TUM + ETH3D pooled by item count, POOL below), seven models, plus the classical statistic on the same print sequences.
    Models:    ops/reports/scratch_results/rigor/base/report_v3_<model>.json, f1_oodtum_rows / f1_oodeth_rows
               (per item and s: q of the print twin; P(3D) = mean(q > 0.5); equals per_s[].p3d_print, asserted).
    Classical: the SIFT off-plane fraction of the print sequence (pilot/src/classical_stats.py, 'off_plane': share of
               fundamental-matrix inliers that a RANSAC homography does not explain), saved per sequence as sift_opf in
               rigor/tables/test_vggt.npz (model independent). 'Reads 3D' = off_plane >= tau_c, tau_c = 0.1259
               (gate_stat_selection_v1d.json; the 95th percentile of off_plane over rendered training prints, select_gate_stat.py;
               the value behind the harness' classical_override). The statistic is undefined (too few matches) on some
               sequences; those are left out of the denominator (CLASSICAL_NAN = 'valid', as in the T5c d' of the classical
               test). 'flat' counts them as not 3D instead (the LOG convention 'NaN = not detected').
    The classical line starts at s = 0.01: at s = 0 there is no parallax, the test calls scenes flat too, so its value
               there (9.6 %) says nothing. s = 0 is marked by a light band. The grey note 'scenes: 91-100% read as 3D' is
               the same statistic on the scene twins (GT relief >= 0.02, s > 0, TUM 97.7-100 %, ETH3D 91.4-97.9 %, where defined).
    NOT used: the reports' <set>_classical_override. It is a hybrid, not the classical statistic: q is replaced by 0
               when the classical test says planar, otherwise the model's own q is kept (harness_report.f1_metrics), so
               it depends on the model and needs the model's q > 0.5 as well.
(b) Linear probe AUROC (print vs scene twin) by block, s = 0.04, summary f0_patch, global (cross-frame) block of each layer:
    probe_layers/fit_{vggt,pi3}.json (trained), probe_layers/e4/fit_{vggt,pi3}_rand{0,1}.json (random weights), output
    scores 'ref' (confidence, depth flatness) inside fit_{vggt,pi3}.json.
(c) Camera compensation, N2 (ops/reports/n1/n2_compensation.csv, all seven models, TUM + ETH3D pooled): the median
    predicted / true camera translation on prints divided by the same median on scenes, per shift s.
"""
import sys

sys.path.insert(0, '<local_root>/paper/latex/figures/src')
import figstyle  # noqa: E402

figstyle.setup()

import json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

plt.rcParams.update({'lines.scale_dashes': False, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
                     'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'mathtext.cal': 'Arial',
                     'savefig.bbox': 'standard', 'savefig.pad_inches': 0.0})

C = figstyle.C
ROOT = '<local_root>/'
RIGOR = ROOT + 'ops/reports/scratch_results/rigor/'
PROBE = ROOT + 'ops/reports/probe_layers/'
OUT = ROOT + 'paper/latex/figures/'
W, H = figstyle.TEXT_W, 1.55
CLASSICAL_NAN = 'valid'          # 'valid': leave undefined sequences out; 'flat': count them as not 3D
POOL = ('tum', 'eth')            # data sets pooled in (a), by item count; ('tum',) or ('eth',) draws one set

KEYS = ['vggt', 'pi3', 'pi3x', 'mapanything', 'da3', 'cut3r', 'dust3r']       # file names, Table 1 order
NAMES = dict(zip(KEYS, figstyle.MODELS))
MARK = {k: figstyle.MODEL_MARKERS[NAMES[k]] for k in KEYS}
LEVELS = [0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32]


def mix(hex_color, other, a):
    """Mix a colour with another one: a = 0 gives the colour, a = 1 gives `other`."""
    c, o = np.array(to_rgb(hex_color)), np.array(to_rgb(other))
    return tuple((1 - a) * c + a * o)


# one shade per model, dark to vermillion (Table 1 order); the marker carries the identity as well
SHADE = {k: mix(C['base'], '#000000', 0.5 * (1 - i / 6)) for i, k in enumerate(KEYS)}
GREY_TXT = mix(C['flipped'], C['ink'], 0.35)         # secondary notes
CL_TXT = mix(C['classical'], '#000000', 0.4)         # label of the classical line, in the colour of the line (darkened for legibility)


# ======================================================================================================================
# data (a)
def load_a():
    tau = json.load(open(RIGOR + 'gate_stat_selection_v1d.json'))['candidates']['off_plane']['tau']
    Z = np.load(RIGOR + 'tables/test_vggt.npz', allow_pickle=True)
    item, cls, s_arr, proc, sift = (Z[k] for k in ['item', 'cls', 's', 'proc', 'sift_opf'])
    opf = {}
    for i in range(len(item)):
        if proc[i] == 'rn' and cls[i] == 'print':
            opf[(str(item[i]), round(float(s_arr[i]), 4))] = float(sift[i])

    sets = {'tum': 'oodtum', 'eth': 'oodeth'}
    k_mod = {}                                   # (model, set) -> number of prints read as 3D per s
    n_mod = {}                                   # (model, set) -> number of prints per s
    k_cl, n_cl_valid, n_cl_all = {}, {}, {}      # set -> classical counts per s
    for m in KEYS:
        rep = json.load(open(RIGOR + f'base/report_v3_{m}.json'))
        for ds, key in sets.items():
            rows = rep[f'f1_{key}_rows']
            k, n = np.zeros(7), np.zeros(7)
            kc, nv, na = np.zeros(7), np.zeros(7), np.zeros(7)
            for j, s in enumerate(LEVELS):
                for it, d in rows.items():
                    kk = next((x for x in d if abs(float(x) - s) < 1e-9), None)
                    if kk is None or 'print' not in d[kk]:
                        continue
                    q = d[kk]['print']
                    if q != q:
                        continue
                    n[j] += 1
                    k[j] += q > 0.5
                    if m == 'vggt':
                        t = opf.get((it, round(s, 4)), np.nan)
                        na[j] += 1
                        if t == t:
                            nv[j] += 1
                            kc[j] += t >= tau
            ps = [r['p3d_print'] for r in rep[f'f1_{key}']['per_s']]
            assert np.allclose(k / n, ps, atol=1e-12), (m, ds)       # same numbers as the report's own per_s
            k_mod[m, ds], n_mod[m, ds] = k, n
            if m == 'vggt':
                k_cl[ds], n_cl_valid[ds], n_cl_all[ds] = kc, nv, na
    for m in KEYS:                                # every model has the same print items
        for ds in sets:
            assert np.allclose(n_mod[m, ds], n_mod['vggt', ds])
    pooled = {m: sum(k_mod[m, d] for d in POOL) / sum(n_mod[m, d] for d in POOL) for m in KEYS}
    den = (n_cl_valid if CLASSICAL_NAN == 'valid' else n_cl_all)
    classical = sum(k_cl[d] for d in POOL) / sum(den[d] for d in POOL)
    return dict(pooled=pooled, classical=classical, tau=tau, k_mod=k_mod, n_mod=n_mod, k_cl=k_cl,
                n_cl_valid=n_cl_valid, n_cl_all=n_cl_all)


# ======================================================================================================================
# data (b)
def glob_curve(fn, level='0.04', summary='f0_patch'):
    d = json.load(open(fn))
    pr = d['levels'][level]['probe'][summary]
    n = len(d['blocks']) // 2
    return np.array([pr[f'global{l:02d}']['auroc'] for l in range(n)]), d['levels'][level].get('ref')


def load_b():
    out = {}
    for key, name in [('vggt', 'VGGT'), ('pi3', 'π³')]:
        g, ref = glob_curve(PROBE + f'fit_{key}.json')
        ctrl = [glob_curve(PROBE + f'e4/fit_{key}_rand{r}.json')[0] for r in (0, 1)]
        g0, _ = glob_curve(PROBE + f'fit_{key}.json', level='0.0')
        out[name] = dict(probe=g, ref=ref, ctrl=ctrl, s0=g0)
    return out


# (c): N2, ops/reports/n1/n2_compensation.csv; ratio = median predicted / true translation, prints over scenes
import csv  # noqa: E402
N2_LEVELS = [0.01, 0.02, 0.04, 0.08, 0.16]


def load_c():
    r = {}
    for row in csv.DictReader(open(ROOT + 'ops/reports/n1/n2_compensation.csv')):
        if row['set'] == 'tum+eth' and row['s'] != 's>=0.04':
            r[row['model'], float(row['s']), row['twin']] = float(row['ratio_med'])
    return {m: np.array([r[m, x, 'print'] / r[m, x, 'scene'] for x in N2_LEVELS]) for m in KEYS}


TRANS = load_c()

A = load_a()
B = load_b()

