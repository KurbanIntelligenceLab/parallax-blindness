"""Fig. 4: how rich must the alternative be? Prints read as 3D at s >= 0.04 against the number K of regional gains.

K = 1 is one global gain, K = 9 the frozen 3x3 grid; each K is evaluated at the operating point (tau, lambda_max) that its own
development set selects. TUM circles, ETH3D squares, bars are 95% scene-cluster CIs. "per point" is free depth per point, i.e. the
classical per-point off-plane statistic on RAFT: no threshold of it passes the development criterion (R9 sec. 1 and 3), so it has no
value and is drawn as hollow markers at the top.
Data: ops/reports/R9_data/richness.csv (point estimates; the test subset of R9b, s in {0.04, 0.08, 0.16}, so the absolute values
differ from the full test) and fig4_derived.RICH (absolute CIs, derived by fig4_derive.py from the saved tables; the point estimates
there equal the csv, which this script asserts again). The K = 9 marker is the dev-picked point (tau = 2000), like the other K; the
frozen rule (tau = 5000) is listed in the printed table.
Run: python -I fig5_principle.py   (writes ../fig5_principle.pdf and ../fig5_principle.png, 300 dpi preview; prints the plotted numbers)
"""
import sys
sys.path.insert(0, '<local_root>/paper/latex/figures/src')
import figstyle
figstyle.setup()
import csv
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
import fig4_derived as DER

mpl.rcParams['savefig.bbox'] = 'standard'          # keep the canvas exactly COL_W wide
mpl.rcParams.update({'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'mathtext.cal': 'Arial'})
C = figstyle.C
ROOT = '<local_root>'
CSV = f'{ROOT}/ops/reports/R9_data/richness.csv'
OUT = f'{ROOT}/paper/latex/figures'

SETS = ['oodtum', 'oodeth']
MK = {'oodtum': 'o', 'oodeth': 's'}
KS = ['1', '4', '9', '16', '36']

# point estimates from the csv must equal the ones the CIs were derived around
rich_csv = {r['K']: r for r in csv.DictReader(open(CSV))}
for k in KS + ['9 (frozen)']:
    for st, col in (('oodtum', 'TUM'), ('oodeth', 'ETH')):
        assert abs(DER.RICH[(k, st)]['print_hi'] - float(rich_csv[k][f'test_{col}_print_p3d'])) < 6e-5, (k, st)

# ------------------------------------------------------------------ figure
W, H = figstyle.COL_W, 1.35
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0.40 / W, 0.36 / H, 2.80 / W, 0.93 / H])
INK, FS, MS = C['ink'], 6, 3.4
GREY = (*mpl.colors.to_rgb(INK), 0.7)              # the ink colour at 70%: the grey of small notes


def note(x, y, s, ha='left', va='center', color=INK, **kw):
    return ax.text(x, y, s, ha=ha, va=va, fontsize=FS, color=color, zorder=6, **kw)


for st, dx in zip(SETS, (-0.14, 0.14)):
    pts = [(i + dx, DER.RICH[(k, st)]['print_hi'], DER.RICH[(k, st)]['lo'], DER.RICH[(k, st)]['hi']) for i, k in enumerate(KS)]
    x, y = [p[0] for p in pts], [p[1] for p in pts]
    ax.plot(x, y, '-', color=C['ours'], lw=0.7, zorder=2)
    ax.errorbar(x, y, yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]], fmt='none', ecolor=C['ours'], elinewidth=0.7, capsize=0, zorder=2)
    ax.plot(x, y, MK[st], color=C['ours'], ms=MS, mew=0, zorder=3)
    ax.plot([5.6 + 1.5 * dx], [0.585], MK[st], mfc='white', mec=C['ours'], ms=MS, mew=0.8, zorder=3, clip_on=False)   # per point: no value

ax.set_xlim(-0.6, 6.9)
ax.set_ylim(0, 0.64)
ax.set_xticks([0, 1, 2, 3, 4, 5.6])
ax.set_xticklabels(KS + ['Per point'])
ax.set_yticks([0, 0.2, 0.4])
ax.set_ylabel('Prints read as 3D', labelpad=2)
ax.set_xlabel('Number of regional gains $K$', labelpad=1.5)

ax.add_patch(plt.Rectangle((1.6, 0), 0.8, 0.30, color=C['ours'], alpha=0.10, lw=0, zorder=0))     # the frozen choice, K = 9
note(2.0, 0.055, 'Frozen', ha='center', color=C['ours'])
note(0.8, 0.60, '$s\\geq0.04$')
note(5.6, 0.495, 'No admissible threshold', ha='center', color=GREY)                            # right under the hollow markers
ax.plot([3.95], [0.045], 'o', color=C['ours'], ms=MS, mew=0, clip_on=False)                      # dataset key, lower right
note(4.15, 0.045, 'TUM')
ax.plot([5.0], [0.045], 's', color=C['ours'], ms=MS, mew=0, clip_on=False)
note(5.2, 0.045, 'ETH3D')

os.makedirs(OUT, exist_ok=True)
fig.savefig(f'{OUT}/fig5_principle.pdf')
fig.savefig(f'{OUT}/fig5_principle.png', dpi=300)

# ------------------------------------------------------------------ plotted numbers
print('Fig. 4: prints read as 3D (P(3D)) at s>=0.04 [95% CI], each K at the operating point its development set picks')
print('        (test subset of R9b: 307 TUM / 621 ETH3D prints at s in {0.04, 0.08, 0.16}; 17 / 20 scene clusters)')
print(f'{"K":12s}{"tau, lam_max":>16s}{"TUM":>24s}{"ETH3D":>24s}   scene cost TUM / ETH (points)')
for k in KS + ['9 (frozen)']:
    t, e = DER.RICH[(k, 'oodtum')], DER.RICH[(k, 'oodeth')]
    print(f'{k:12s}{"%g, %g" % (t["tau"], t["lam_max"]):>16s}{t["print_hi"]:>10.3f} [{t["lo"]:.3f},{t["hi"]:.3f}]{e["print_hi"]:>10.3f} [{e["lo"]:.3f},{e["hi"]:.3f}]'
          f'   {100 * t["cost"]:.2f} / {100 * e["cost"]:.2f}')
print('per point: no admissible threshold (hollow markers at the top, no value)   [9 (frozen) is listed, not plotted]')
