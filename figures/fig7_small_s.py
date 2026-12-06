"""Fig. 7: print P(3D) versus camera shift s, below and above the small-motion limit (Sec. 5.5).

Data: ops/reports/N3_data/fig5_n3b.csv, rows with source "primary" (TUM: mocap rotation + phone-gyroscope error model;
ETH3D: the rig's real gyroscope). The secondary "TUM phone x2.9" rows are not plotted. Shaded bands are the 95% CIs
(scene-cluster bootstrap) stored in the CSV (print_lo, print_hi). Prints the plotted numbers as a table.
Run: python -I fig7_small_s.py   (writes ../fig7_small_s.pdf and ../fig7_small_s.png, 300 dpi preview)
"""
import sys
sys.path.insert(0, '<local_root>/paper/latex/figures/src')
import figstyle
figstyle.setup()
import csv
import collections
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams['savefig.bbox'] = 'standard'          # keep the canvas exactly COL_W wide
mpl.rcParams.update({'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'mathtext.cal': 'Arial'})
C = figstyle.C
ROOT = '<local_root>'
CSV = f'{ROOT}/ops/reports/N3_data/fig5_n3b.csv'
OUT = f'{ROOT}/paper/latex/figures'

# ------------------------------------------------------------------ data
rows = [r for r in csv.DictReader(open(CSV)) if r['source'].startswith('primary')]
D = collections.defaultdict(dict)
for r in rows:
    D[(r['set'], r['rule'])][float(r['s'])] = {k: float(r[k]) for k in
        ('print_p3d', 'print_lo', 'print_hi', 'print_flat', 'scene_flat', 'n_print', 'n_scene')}
SVALS = [0.0, 0.01, 0.02, 0.04, 0.08]
# csv rule -> (label, colour role, marker, line style)
RULES = [('base', 'Base', C['base'], 'o', '-'),
         ('frozen (ref)', 'RBA-select', C['ours'], 's', '-'),
         ('gyro mode', 'Gyroscope mode', C['aux'], '^', '-'),
         ('GT-rotation oracle (rot0)', 'GT rotation', C['oracle'], 'D', (0, (3, 1.2)))]
SETS = [('oodtum', 'TUM (phone noise model)'), ('oodeth', 'ETH3D (real gyroscope)')]

# s = 0 sanity check: none of the plotted rules flattens anything on this subset
for st, _ in SETS:
    for key, name, *_ in RULES:
        d = D[(st, key)][0.0]
        assert d['print_flat'] == 0 and d['scene_flat'] == 0, (st, key, d)

# ------------------------------------------------------------------ figure
W, H = figstyle.COL_W, 1.40
fig = plt.figure(figsize=(W, H))


def axes_in(x0, y0, w, h):
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


AY0, AH = 0.34, 0.88
AX = {'oodtum': (0.36, 1.00), 'oodeth': (1.47, 0.95)}
INK, FS = C['ink'], 6
axes = {st: axes_in(AX[st][0], AY0, AX[st][1], AH) for st, _ in SETS}
x = np.arange(len(SVALS))
for st, title in SETS:
    ax = axes[st]
    for key, name, col, mk, ls in RULES:
        d = D[(st, key)]
        y = [d[s]['print_p3d'] for s in SVALS]
        ax.fill_between(x, [d[s]['print_lo'] for s in SVALS], [d[s]['print_hi'] for s in SVALS], color=col, alpha=0.13, lw=0, zorder=1)
        ax.plot(x, y, ls=ls, color=col, lw=0.9, zorder=3)
        ax.plot(x, y, mk, color=col, ms=2.6, mew=0, zorder=4)
    ax.set_xlim(-0.7, 4.15)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(['0', '.01', '.02', '.04', '.08'])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(['0', '.5', '1'] if st == 'oodtum' else [])
    ax.set_title(title, fontsize=6.5, color=INK, pad=2)
    # s = 0: nothing is flattened (print_flat = scene_flat = 0 for every plotted rule)
    ax.plot([0, 0], [0, 0.80], ls=(0, (1, 1.5)), color=INK, lw=0.5, zorder=0)
    ax.text(-0.38, 0.40, 'Nothing flattened', rotation=90, ha='center', va='center', fontsize=FS, color=INK)
axes['oodtum'].set_ylabel('Prints read as 3D', labelpad=1.5)

# the step from RBA-select to the gyroscope mode at s = 0.02 on TUM (0.52 -> 0.16, see the printed table)
t = D[('oodtum', 'frozen (ref)')][0.02]['print_p3d']
g = D[('oodtum', 'gyro mode')][0.02]['print_p3d']
axes['oodtum'].annotate('', xy=(2.0, g + 0.045), xytext=(2.0, t - 0.045), zorder=5,
                        arrowprops=dict(arrowstyle='-|>', lw=0.6, color=INK, mutation_scale=4, shrinkA=0, shrinkB=0))

# end-of-line labels (right of the ETH3D panel), dodged by hand; leaders drawn explicitly
ay = {'base': 0.76, 'frozen (ref)': 0.27, 'gyro mode': 0.155, 'GT-rotation oracle (rot0)': 0.04}
for key, name, col, mk, ls in RULES:
    yend = D[('oodeth', key)][0.08]['print_p3d']
    axes['oodeth'].plot([4.14, 4.40], [yend, ay[key]], '-', color=col, lw=0.6, clip_on=False, zorder=2, solid_capstyle='butt')
    axes['oodeth'].text(4.46, ay[key], name, ha='left', va='center', fontsize=FS, color=INK, zorder=6)
fig.text((AX['oodtum'][0] + AX['oodeth'][0] + AX['oodeth'][1]) / 2 / W, 0.015 / H, 'Camera shift $s$',
         ha='center', va='bottom', fontsize=7, color=INK)

fig.savefig(f'{OUT}/fig7_small_s.pdf')
fig.savefig(f'{OUT}/fig7_small_s.png', dpi=300)

# ------------------------------------------------------------------ plotted numbers
print('Fig. 5 numbers: print P(3D) [95% CI], n prints; source', os.path.relpath(CSV, ROOT))
for st, title in SETS:
    print(f'\n{title}')
    print(f'{"rule":16s}' + ''.join(f'{"s=" + str(s):>22s}' for s in SVALS))
    for key, name, *_ in RULES:
        print(f'{name:16s}' + ''.join(f'{D[(st, key)][s]["print_p3d"]:>8.3f} [{D[(st, key)][s]["print_lo"]:.2f},{D[(st, key)][s]["print_hi"]:.2f}]' for s in SVALS))
    print(f'{"n prints":16s}' + ''.join(f'{int(D[(st, "base")][s]["n_print"]):>22d}' for s in SVALS))
    print(f'{"n scenes":16s}' + ''.join(f'{int(D[(st, "base")][s]["n_scene"]):>22d}' for s in SVALS))
    for key, name, *_ in RULES[1:]:
        print(f'  flattened (prints / real scenes), {name}: ' +
              ', '.join(f's={s:g}: {D[(st, key)][s]["print_flat"]:.2f}/{D[(st, key)][s]["scene_flat"]:.3f}' for s in SVALS))
