"""F9: fit-check fixes (a) and (c) of A6 section 5 as an offline rule on the saved decision-free RBA fields.

Pre-registered in ops/LOG.md (24 Oct 11:39, [F9][PRE-REG]). Nothing here changes refine_ba.py, rba_apply.py or a constant of the frozen
rule; the rule is re-evaluated from the fields of refine_ba.py --decision select --lr_thresh inf --regions 3 (rba_info, rba_hyp,
rba_regions) plus the model cameras' focal and per-frame rotation (f9_extract_cams.py).

  usable frame k  : >= 30 RAFT matches  <=>  rho_k = rba_info[k, 1] > 0 (refine_ba sets the rotation misfit to 0 below 30 matches;
                    a frame without matches has a NaN fit error)
  (a)             : fewer than 2 usable frames -> no_evidence, gate closed; the fit check runs on the usable frames only
                    rule "literal" (default, as pre-registered 24 Oct 11:39): need >= 2 usable frames
                    rule "min2nf"  (decision K2, 24 Oct 16:39): need >= min(2, nf) usable frames, nf = number of non-reference frames
                    of the window (finite rba_info[:, 0]); identical to "literal" whenever nf >= 2 (OOD v2: nf = 3), a two-frame input
                    (nf = 1) then needs its single frame to be usable
  (c)             : D_k = f0 * theta_k + rho_k (px); frame k fits iff e_k <= max(1.5 px, c * D_k); fit_ok iff the median over
                    usable frames of e_k / max(1.5 px, c * D_k) <= 1 (c = 0: the old check on usable frames)
  gate            : any usable frame carries evidence (rho > 0.8 and rho > e + 0.3, unchanged) AND fit_ok
  switch          : gate AND LR0 > 5000 AND LR0 >= LR-1 AND max 3x3 region gain < 0.3 (regions >= 100 points), unchanged

Usage (python f9_fitcheck.py ...):
  selftest   --data DIR --cams_dev F --cams_test F      reproduce the frozen numbers, check the join and the c = 0 equivalence
  dev        --data DIR --cams_dev F --out dev.json     grid + pre-registered pick on ooddev
  test       --data DIR --cams_test F --pick dev.json --rotctrl NPZ --out test.json   applied once to OOD v2 test
  secondary  --fc DIR --pick dev.json --out sec.json    A6 / A6b / G2.c from the saved fields (already seen, not clean evidence)
  k2         --data DIR --cams_dev F --cams_test F --fc DIR --rotctrl NPZ --f9_data DIR --out k2_min2nf.json
             decision K2: literal vs min(2, nf) at c = 0 on dev, OOD v2 test, rotctrl and the secondary sets; checks that the nf = 3 sets
             reproduce dev.json / test.json / secondary.json (literal) and that min(2, nf) leaves them unchanged
DIR is laid out as for hybrid_eval.py (tables/dev_vggt.npz, tables/test_vggt.npz, base/report_*_vggt.json)."""
import argparse, gzip, json, os, sys, warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rigor_tables import load_table, sub, rmax_of, flat_final, gate_of, ROT_ABS, ROT_MARGIN, FIT_MAX, TAU, LAM_MAX, MIN_PTS
from hybrid_eval import evaluate, paired, masks

GRID = [0.0, 0.01, 0.02, 0.03, 0.05]
SCENE_BUDGET = 0.005          # criterion (i): scene drop <= frozen + 0.5 pt (and <= 0.02, the house criterion)
TIE = 0.002


# ----------------------------------------------------------------------------------------------------------------------
def add_cams(T, npz):
    """Join the model focal and per-frame rotation (f9_extract_cams.py) to a rigor table by the npz base name."""
    Z = np.load(npz)
    idx = {str(f): i for i, f in enumerate(Z["fname"])}
    j = np.array([idx.get(str(f), -1) for f in T["fname"]])
    ok = j >= 0
    T["focal"] = np.where(ok, Z["focal"][np.maximum(j, 0)], np.nan)
    T["cam_rot"] = np.where(ok[:, None], Z["rot_deg"][np.maximum(j, 0)], np.nan)
    T["cams_missing"] = int((~ok).sum())
    return T


def usable_of(T):
    rot, fit = T["info"][:, :, 1], T["info"][:, :, 2]
    return np.isfinite(rot) & (rot > 0) & np.isfinite(fit)


def disp_of(T):
    """D_k = f0 * theta_k + rho_k (px), [n, K]."""
    return T["focal"][:, None] * np.radians(T["cam_rot"]) + T["info"][:, :, 1]


def nf_of(T):
    """Number of non-reference frames of each window: rows of rba_info with a finite frame index (NaN rows are padding)."""
    return np.isfinite(T["info"][:, :, 0]).sum(1)


RULES = ("literal", "min2nf")


def gate_f9(T, c, rule="literal"):
    """(gate, outcome) of the F9 rule; outcome in open / poor_fit / no_evidence. rule: "literal" = >= 2 usable frames, "min2nf" = >= min(2, nf)."""
    assert rule in RULES, rule
    rot, fit = T["info"][:, :, 1], T["info"][:, :, 2]
    use = usable_of(T)
    n_use = use.sum(1)
    need = 2 if rule == "literal" else np.minimum(2, nf_of(T))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        evid = (rot > ROT_ABS) & (rot > fit + ROT_MARGIN) & use
        thr = np.maximum(FIT_MAX, c * disp_of(T))
        ratio = np.where(use, fit / thr, np.nan)
        med = np.nanmedian(ratio, axis=1)
    fit_ok = med <= 1.0
    ev = evid.any(1)
    g = (n_use >= need) & ev & fit_ok
    outcome = np.where(g, "open", np.where((n_use < need) | ~ev, "no_evidence", "poor_fit"))
    return g, outcome


def outcome_frozen(T):
    rot, fit = T["info"][:, :, 1], T["info"][:, :, 2]
    ev = ((rot > ROT_ABS) & (rot > fit + ROT_MARGIN)).any(1)
    g = gate_of(T)
    return g, np.where(g, "open", np.where(ev, "poor_fit", "no_evidence"))


def flat_f9(T, c, rule="literal"):
    return flat_final(T, g=gate_f9(T, c, rule)[0])


# ----------------------------------------------------------------------------------------------------------------------
def load_dev(a):
    return add_cams(load_table(f"{a.data}/tables/dev_vggt.npz", f"{a.data}/base/report_dev_v3_vggt.json", dev=True), a.cams_dev)


def load_test(a):
    return add_cams(load_table(f"{a.data}/tables/test_vggt.npz", f"{a.data}/base/report_v3_vggt.json"), a.cams_test)


def abstain_per_s(T, outcome):
    """Share of windows by s that are open / poor_fit / no_evidence, prints and real 3D scenes (GT relief >= 0.02)."""
    pr, sc = masks(T)
    out = {}
    for nm, m in (("print", pr), ("scene", sc)):
        d = {}
        for s in sorted(set(T["s"][m])):
            mm = m & (T["s"] == s)
            d[str(s)] = {k: float(np.mean(outcome[mm] == k)) for k in ("open", "poor_fit", "no_evidence")} | {"n": int(mm.sum())}
        out[nm] = d
    return out


def metrics(T, flat):
    e, q3 = evaluate(T, flat)
    return e, q3


def cmd_selftest(a):
    T = load_dev(a)
    ref = evaluate(T, flat_final(T))[0]
    print(f"[dev] n {T['n']} cams missing {T['cams_missing']}; frozen: prints {ref['print_hi']:.3f} drop {ref['scene_drop_pooled']:.3f} / {ref['scene_drop_worst']:.3f} "
          f"s0 scenes flat {ref['s0_scene_flat']}  (LOG 23 Oct 03:30: 0.229, 0.013 / 0.028)")
    use = usable_of(T); all3 = use.sum(1) == 3
    g0 = gate_f9(T, 0.0)[0]; go = gate_of(T)
    print(f"[dev] windows with 3 usable frames {int(all3.sum())} of {T['n']}; F9 (c = 0) gate equals the frozen gate on them: {bool((g0[all3] == go[all3]).all())}; "
          f"windows with < 3 usable frames {int((~all3).sum())}, gate differs on {int((g0[~all3] != go[~all3]).sum())}")
    fin = np.isfinite(T["info"][:, :, 2])
    print(f"[dev] frames with a finite fit: {int(fin.sum())}, of them rho == 0 (< 30 matches): {int((fin & (T['info'][:, :, 1] == 0)).sum())}; NaN fit frames: {int((~fin & np.isfinite(T['info'][:, :, 0])).sum())}")
    print(f"[dev] D_k px (usable frames): median {np.nanmedian(np.where(use, disp_of(T), np.nan)):.1f}, focal median {np.nanmedian(T['focal']):.0f}")
    U = load_test(a)
    print(f"[test] n {U['n']} cams missing {U['cams_missing']}; sets {sorted(set(U['set']))}")
    use = usable_of(U); all3 = use.sum(1) == 3
    g0 = gate_f9(U, 0.0)[0]; go = gate_of(U)
    print(f"[test] windows with 3 usable frames {int(all3.sum())} of {U['n']}; F9 (c = 0) gate equals the frozen gate on them: {bool((g0[all3] == go[all3]).all())} (unit test only; no F9 test outcome is read before the dev pick is logged)")
    for st in sorted(set(U["set"])):
        S_ = sub(U, U["set"] == st); e = evaluate(S_, flat_final(S_))[0]
        print(f"  {st:11s} n {S_['n']:5d} frozen prints>=.04 {e['print_hi']:.3f} drop {e['scene_drop_pooled']:.4f} / {e['scene_drop_worst']:.4f} s0 {e['s0_scene_flat']}")


def dev_row(T, ref, c, g_old, rule="literal"):
    """One row of the dev grid: the F9 rule with c (and the given reading of (a)) on ooddev, with the pre-registered admissibility criteria."""
    g, oc = gate_f9(T, c, rule)
    flat = flat_final(T, g=g)
    e, _ = evaluate(T, flat)
    adm = dict(i=bool(e["scene_drop_pooled"] <= min(0.02, ref["scene_drop_pooled"] + SCENE_BUDGET) + 1e-12),
               ii=bool(e["scene_drop_worst"] <= 0.05 + 1e-12), iii=bool(e["s0_scene_flat"] <= ref["s0_scene_flat"]),
               iv=bool(e["print_hi"] <= ref["print_hi"] + 1e-12))
    return dict(c=c, admissible=bool(all(adm.values())), crit=adm, opened=int((g & ~g_old).sum()), closed=int((g_old & ~g).sum()),
                flat=int(flat.sum()), flat_frozen=int(flat_final(T).sum()), only_f9=int((flat & ~flat_final(T)).sum()), only_frozen=int((flat_final(T) & ~flat).sum()),
                abstain=abstain_per_s(T, oc), **{k: v for k, v in e.items() if k != "per_s"}, per_s=e["per_s"])


def cmd_dev(a):
    T = load_dev(a)
    assert T["cams_missing"] == 0, T["cams_missing"]
    ref, _ = evaluate(T, flat_final(T))
    g_old, oc_old = outcome_frozen(T)
    print(f"[dev] n {T['n']}; frozen: prints {ref['print_hi']:.3f} drop {ref['scene_drop_pooled']:.4f} / {ref['scene_drop_worst']:.4f} s0 {ref['s0_scene_flat']}")
    rows = []
    for c in GRID:
        r = dev_row(T, ref, c, g_old)
        rows.append(r)
        e, adm = r, r["crit"]
        print(f"[dev] c {c:<5g} prints {e['print_hi']:.3f} drop {e['scene_drop_pooled']:.4f} / {e['scene_drop_worst']:.4f} s0 {e['s0_scene_flat']} | gates opened {r['opened']} closed {r['closed']} "
              f"flat +{r['only_f9']} -{r['only_frozen']} | crit i {adm['i']} ii {adm['ii']} iii {adm['iii']} iv {adm['iv']} -> {'ADMISSIBLE' if r['admissible'] else 'no'}")
    adm = [r for r in rows if r["admissible"]]
    pick = None
    if adm:
        best = min(r["print_hi"] for r in adm)
        pick = min((r for r in adm if r["print_hi"] <= best + TIE), key=lambda r: r["c"])
    out = dict(frozen={k: v for k, v in ref.items() if k != "per_s"}, frozen_per_s=ref["per_s"], frozen_abstain=abstain_per_s(T, oc_old), rows=rows, pick=None if pick is None else dict(c=pick["c"], print_hi=pick["print_hi"],
               scene_drop_pooled=pick["scene_drop_pooled"], scene_drop_worst=pick["scene_drop_worst"]), grid=GRID, n=T["n"])
    print(f"[dev] PICK c = {pick['c'] if pick else None}" + (f" (prints {pick['print_hi']:.3f}, drop {pick['scene_drop_pooled']:.4f} / {pick['scene_drop_worst']:.4f})" if pick else " -> F9 rejected"))
    json.dump(out, open(a.out, "w"), indent=1, default=float)


def apply_sets(T, c, out, rule="literal", verbose=True):
    """Apply the F9 rule with c to every set of a rigor table: per-s tables, paired scene-cluster bootstrap, gates, abstention."""
    for st in sorted(set(T["set"])):
        U = sub(T, T["set"] == st)
        g_old, oc_old = outcome_frozen(U); g_new, oc_new = gate_f9(U, c, rule)
        fl = {"base": np.zeros(U["n"], bool), "frozen": flat_final(U), "f9": flat_final(U, g=g_new)}
        ev = {k: evaluate(U, v) for k, v in fl.items()}
        pr, sc = masks(U); s = U["s"]
        mk = {"prints_s>=0.04": pr & (s >= 0.04), "prints_0<s<0.04": pr & (s > 0) & (s < 0.04), "scenes_s>0": sc & (s > 0), "scenes_s=0": sc & (s == 0)}
        pc = {}
        for nm, m in mk.items():
            if m.any():
                pc[nm] = {"f9-frozen": paired(U, ev["f9"][1], ev["frozen"][1], m), "f9-base": paired(U, ev["f9"][1], ev["base"][1], m)}
        out["sets"][st] = dict(n=U["n"], eval={k: v[0] for k, v in ev.items()}, paired=pc,
                               switched=dict(only_f9=int((fl["f9"] & ~fl["frozen"]).sum()), only_frozen=int((fl["frozen"] & ~fl["f9"]).sum())),
                               gates=dict(opened=int((g_new & ~g_old).sum()), closed=int((g_old & ~g_new).sum()), open_frozen=int(g_old.sum()), open_f9=int(g_new.sum())),
                               abstain_frozen=abstain_per_s(U, oc_old), abstain_f9=abstain_per_s(U, oc_new))
        e = out["sets"][st]["eval"]
        if not verbose:
            continue
        print(f"== {st} n {U['n']}  F9-only flat {out['sets'][st]['switched']['only_f9']}  frozen-only flat {out['sets'][st]['switched']['only_frozen']}  gates opened {out['sets'][st]['gates']['opened']} closed {out['sets'][st]['gates']['closed']}")
        for k in ("base", "frozen", "f9"):
            print(f"  {k:7s} prints>=.04 {e[k]['print_hi']:.3f}  drop {e[k]['scene_drop_pooled']:.4f} / {e[k]['scene_drop_worst']:.4f}  s0 scene flat {e[k]['s0_scene_flat']}  | "
                  + " ".join(f"{x}:{v['print']:.2f}/{v['scene']:.2f}" for x, v in e[k]["per_s"].items() if v["print"] is not None and v["scene"] is not None))
        for nm, d in pc.items():
            h, b = d["f9-frozen"], d["f9-base"]
            print(f"  {nm:16s} f9-frozen {h['diff']:+.4f} [{h['ci'][0]:+.4f},{h['ci'][1]:+.4f}]  f9-base {b['diff']:+.4f} [{b['ci'][0]:+.4f},{b['ci'][1]:+.4f}]  n {h['n']}")
    return out


def rotctrl_table(npz, cams_test, c, rule="literal", verbose=True):
    """f1_rotctrl (pure-rotation controls): flattened windows and open gates by class x angle, frozen vs F9."""
    Z = dict(np.load(npz)); n = len(Z["item"])
    R = {k: v for k, v in Z.items() if len(v) == n} | {"n": n}
    R["lr0"], R["lrm"] = R["hyp"][:, 5], R["hyp"][:, 6]
    add_cams(R, cams_test)
    ang = np.array([sd.split("/f1_rotctrl/")[1].split("/")[1] for sd in R["seq_dir"]])
    g_old, _ = outcome_frozen(R); g_new, _ = gate_f9(R, c, rule)
    ff, fn = flat_final(R), flat_final(R, g=g_new)
    tab = {}
    for cl in ("scene", "print"):
        for gname in sorted(set(ang)):
            m = (R["cls"] == cl) & (ang == gname)
            tab[f"{cl}/{gname}"] = dict(n=int(m.sum()), frozen=int(ff[m].sum()), f9=int(fn[m].sum()), gate_frozen=int(g_old[m].sum()), gate_f9=int(g_new[m].sum()))
    if verbose:
        print("[rotctrl] cams missing", R["cams_missing"], " ".join(f"{k}: frozen {v['frozen']} f9 {v['f9']} gate {v['gate_frozen']}->{v['gate_f9']} / {v['n']}" for k, v in tab.items()))
    return tab


def cmd_test(a):
    dev = json.load(open(a.pick))
    if dev["pick"] is None:
        print("[test] F9 was rejected on dev: nothing to apply"); return
    c = dev["pick"]["c"]
    T = load_test(a)
    assert T["cams_missing"] == 0, T["cams_missing"]
    out = dict(c=c, sets={})
    apply_sets(T, c, out)
    if a.rotctrl and os.path.exists(a.rotctrl):
        out["rotctrl"] = rotctrl_table(a.rotctrl, a.cams_test, c)
    json.dump(out, open(a.out, "w"), indent=1, default=float)


# ----------------------------------------------------------------------------------------------------------------------
def table_from_fc(rows):
    """Mini table (the fields flat_final / gate_f9 need) from the rows of fc_<label>.json.gz (a6c_fitcheck_extract.py)."""
    K = max(len(r["info"]) for r in rows)
    n = len(rows)
    T = dict(n=n, info=np.full((n, K, 4), np.nan), hyp=np.full((n, 8), np.nan), regions=np.full((n, 9, 2), np.nan), focal=np.full(n, np.nan), cam_rot=np.full((n, K), np.nan))
    for i, r in enumerate(rows):
        a = np.array(r["info"], float).reshape(-1, 4); T["info"][i, :len(a)] = a
        T["hyp"][i] = r["hyp"]
        g = np.array(r["regions"], float).reshape(-1, 2); T["regions"][i, :min(9, len(g))] = g[:9]
        T["focal"][i] = r["focal"]; rd = np.array(r["rot_deg"], float); T["cam_rot"][i, :len(rd)] = rd
    T["lr0"], T["lrm"] = T["hyp"][:, 5], T["hyp"][:, 6]
    return T


def load_fc(d, label):
    z = json.load(gzip.open(os.path.join(d, f"fc_{label}.json.gz"), "rt"))
    return {r["key"]: r for r in z["rows"] if "error" not in r and r.get("info")}


def cmd_secondary(a):
    dev = json.load(open(a.pick))
    c = dev["pick"]["c"] if dev["pick"] else None
    out = secondary_data(a.fc, c)
    json.dump(out, open(a.out, "w"), indent=1, default=float)


def secondary_data(fc_dir, c, rule="literal", verbose=True):
    """A6 / A6b / G2.c from the saved fields (a6_data/fitcheck), the whole grid of c under the given reading of (a)."""
    pr = print if verbose else (lambda *x, **k: None)
    D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ops", "reports", "a6_data")
    from a6_common import seq_key
    sets = {}
    for lab in ("ntex_rn", "ntex_raw"):
        rows = json.load(open(os.path.join(D, f"{lab}.json")))["rows"]
        sets[lab] = dict(fc=lab, rows=[dict(sd=r["sd"], level=r["s"], group=r["src"]) for r in rows])
    ark = json.load(open(os.path.join(D, "ark_eval.json")))["rows"]
    for v in ("sq", "ns"):
        sets[f"ark_{v}"] = dict(fc=f"ark_{v}", rows=[dict(sd=r["sd"], level=r["level"], group=r["scene"], rel=r["r_out"]) for r in ark[v]])
    sets["co3d"] = dict(fc="co3d", rows=[dict(sd=r["sd"], level=r["s"], group=r["src"]) for r in json.load(open(os.path.join(D, "co3d_eval.json")))["rows"]])
    out = {}
    for name, s_ in sets.items():
        fc = load_fc(fc_dir, s_["fc"])
        rows = [(r, fc[seq_key(r["sd"])]) for r in s_["rows"] if seq_key(r["sd"]) in fc]
        T = table_from_fc([f for _, f in rows])
        lev = np.array([r["level"] for r, _ in rows])
        g_old, oc_old = outcome_frozen(T)
        ff = flat_final(T)
        res = dict(n=T["n"], frozen_flat=int(ff[lev > 0].sum()), nf={str(k): int(v) for k, v in zip(*np.unique(nf_of(T), return_counts=True))})
        for cc in GRID:
            g, oc = gate_f9(T, cc, rule); fl = flat_final(T, g=g)
            res[f"c{cc:g}"] = dict(flat=int(fl[lev > 0].sum()), only_f9=int((fl & ~ff & (lev > 0)).sum()), only_frozen=int((ff & ~fl & (lev > 0)).sum()),
                                    outcomes={k: int(((oc == k) & (lev > 0)).sum()) for k in ("open", "poor_fit", "no_evidence")},
                                    by_s={str(x): dict(n=int((lev == x).sum()), flat=float(fl[lev == x].mean()), poor_fit=float((oc[lev == x] == "poor_fit").mean()), open=float((oc[lev == x] == "open").mean())) for x in sorted(set(lev[lev > 0]))})
        res["frozen_outcomes"] = {k: int(((oc_old == k) & (lev > 0)).sum()) for k in ("open", "poor_fit", "no_evidence")}
        res["frozen_by_s"] = {str(x): dict(n=int((lev == x).sum()), flat=float(ff[lev == x].mean()), poor_fit=float((oc_old[lev == x] == "poor_fit").mean()), open=float((oc_old[lev == x] == "open").mean())) for x in sorted(set(lev[lev > 0]))}
        if name.startswith("ark") and "rel" in rows[0][0]:
            rel = np.array([r["rel"] for r, _ in rows])
            for key in ["frozen"] + [f"c{cc:g}" for cc in GRID]:
                fl = ff if key == "frozen" else flat_final(T, g=gate_f9(T, float(key[1:]), rule)[0])
                sel = fl & (lev > 0)
                res.setdefault("ark_flat_room_relief", {})[key] = dict(n=int(sel.sum()), min_room_relief=float(rel[sel].min()) if sel.any() else None)
        out[name] = res
        pick_txt = f"c={c:g} flat {res[f'c{c:g}']['flat']} (+{res[f'c{c:g}']['only_f9']} -{res[f'c{c:g}']['only_frozen']})" if c is not None else "no pick"
        pr(f"{name:8s} n {T['n']:5d} s>0 frozen flat {res['frozen_flat']:4d} outcomes {res['frozen_outcomes']} | pick {pick_txt}; "
              + " ".join(f"c{cc:g}: {res[f'c{cc:g}']['flat']}" for cc in GRID))
    # 3DVI: stereo pairs (nf = 1, 455) and 3-frame multi-view builds (nf = 2, 255); flattened frames by category
    d3 = json.load(open(os.path.join(D, "3dvi_eval.json")))["rows"]
    out["3dvi"] = {}
    for grp, lab in (("stereo", "3dvi_ms"), ("multi", "3dvi_multi")):
        fc = load_fc(fc_dir, lab)
        rows = [(r, fc[seq_key(r["sd"])]) for r in d3[grp] if seq_key(r["sd"]) in fc]
        T = table_from_fc([f for _, f in rows])
        cats = np.array([r["cat"] for r, _ in rows])
        ff = flat_final(T)
        res = {"n": T["n"], "frozen": {c_: [int(ff[cats == c_].sum()), int((cats == c_).sum())] for c_ in sorted(set(cats))},
               "nf": {str(k): int(v) for k, v in zip(*np.unique(nf_of(T), return_counts=True))},
               "frozen_outcomes": {k: int((outcome_frozen(T)[1] == k).sum()) for k in ("open", "poor_fit", "no_evidence")}}
        for cc in GRID:
            g_, oc_ = gate_f9(T, cc, rule)
            fl = flat_final(T, g=g_)
            res[f"c{cc:g}"] = {c_: [int(fl[cats == c_].sum()), int((cats == c_).sum())] for c_ in sorted(set(cats))}
            res[f"c{cc:g}_outcomes"] = {k: int((oc_ == k).sum()) for k in ("open", "poor_fit", "no_evidence")}
            res[f"c{cc:g}_same_flat_as_frozen"] = bool((fl == ff).all())
        out["3dvi"][grp] = res
        pr(f"3dvi {grp:7s} n {T['n']} flattened frozen {int(ff.sum())} | " + " ".join(f"c{cc:g}: {sum(v[0] for v in res[f'c{cc:g}'].values())}" for cc in GRID) + " | frozen by category " + str(res["frozen"]))
    # G2.c: wide-baseline sequences with 2-15 frames each: one mini table per sequence (padding to 15 frames would turn the median NaN)
    try:
        fc = load_fc(fc_dir, "g2c")
        names = [k.split("__")[-1] for k in fc]
        g2 = {"frozen": dict(flat=[], outcomes={})}
        for cc in GRID:
            g2[f"c{cc:g}"] = dict(flat=[], outcomes={})
        for nm, row in zip(names, fc.values()):
            T = table_from_fc([row])
            g2["frozen"]["outcomes"][nm] = str(outcome_frozen(T)[1][0])
            if flat_final(T)[0]:
                g2["frozen"]["flat"].append(nm)
            for cc in GRID:
                g, oc = gate_f9(T, cc, rule)
                g2[f"c{cc:g}"]["outcomes"][nm] = str(oc[0])
                if flat_final(T, g=g)[0]:
                    g2[f"c{cc:g}"]["flat"].append(nm)
        out["g2c"] = g2
        from collections import Counter
        g2["nf"] = {nm: int(nf_of(table_from_fc([row]))[0]) for nm, row in zip(names, fc.values())}
        pr("g2c frozen flat", g2["frozen"]["flat"], dict(Counter(g2["frozen"]["outcomes"].values())))
        for cc in GRID:
            pr(f"g2c c{cc:g} flat", g2[f"c{cc:g}"]["flat"], dict(Counter(g2[f"c{cc:g}"]["outcomes"].values())))
    except FileNotFoundError:
        pass
    return out


# ----------------------------------------------------------------------------------------------------------------------
# K2 (author decision 24 Oct 16:39): fix (a) written as ">= min(2, nf) usable frames". Everything else as in F9, c = 0.
def _jr(x):
    return json.loads(json.dumps(x, default=float))


def tree_diff(a, b, path="", tol=0.0, out=None):
    """Paths where two JSON trees differ (NaN == NaN; numbers within tol). Every key of a must exist in b; b may have extra keys."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k not in b:
                out.append(f"{path}/{k}: missing in b")
            else:
                tree_diff(a[k], b[k], f"{path}/{k}", tol, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: len {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                tree_diff(x, y, f"{path}[{i}]", tol, out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not ((a != a and b != b) or abs(a - b) <= tol):
            out.append(f"{path}: {a} vs {b}")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
    return out


def _hist(T):
    return {str(k): int(v) for k, v in zip(*np.unique(nf_of(T), return_counts=True))}


def cmd_k2(a):
    C = 0.0
    chk = {}
    out = dict(rule="K2: fix (a) as >= min(2, nf) usable frames; c = 0 (fix (a) alone); every other constant of the frozen rule unchanged", c=C)

    # ---- dev (ooddev): nf = 3 everywhere, so both readings must give the same gate
    T = load_dev(a); assert T["cams_missing"] == 0
    ref, _ = evaluate(T, flat_final(T)); g_old, _ = outcome_frozen(T)
    gl, ol = gate_f9(T, C, "literal"); gm, om = gate_f9(T, C, "min2nf")
    rl, rm = dev_row(T, ref, C, g_old, "literal"), dev_row(T, ref, C, g_old, "min2nf")
    dev_json = json.load(open(os.path.join(a.f9_data, "dev.json")))
    d_lit = tree_diff(_jr(rl), dev_json["rows"][0]); d_min = tree_diff(_jr(rm), dev_json["rows"][0])
    chk["dev"] = dict(nf=_hist(T), gate_equal=bool((gl == gm).all()), outcome_equal=bool((ol == om).all()), flat_equal=bool((flat_final(T, g=gl) == flat_final(T, g=gm)).all()),
                      literal_row_equals_dev_json=not d_lit, min2nf_row_equals_dev_json=not d_min, diffs=d_lit[:5] + d_min[:5])
    out["dev"] = dict(n=T["n"], nf=_hist(T), literal=_jr(rl), min2nf=_jr(rm))
    print(f"[dev] nf {_hist(T)}; gate equal {chk['dev']['gate_equal']}; literal row == dev.json c0 row: {not d_lit}; min2nf row == dev.json c0 row: {not d_min}")

    # ---- OOD v2 test: nf = 3, both readings must reproduce test.json (the F9 test)
    U = load_test(a); assert U["cams_missing"] == 0
    test_json = json.load(open(os.path.join(a.f9_data, "test.json")))
    res = {}
    for rule in RULES:
        o = dict(c=C, sets={}); apply_sets(U, C, o, rule, verbose=False)
        o["rotctrl"] = rotctrl_table(a.rotctrl, a.cams_test, C, rule, verbose=False)
        res[rule] = _jr(o)
    gl, ol = gate_f9(U, C, "literal"); gm, om = gate_f9(U, C, "min2nf")
    chk["test"] = dict(nf=_hist(U), gate_equal=bool((gl == gm).all()), outcome_equal=bool((ol == om).all()), flat_equal=bool((flat_final(U, g=gl) == flat_final(U, g=gm)).all()),
                       literal_equals_test_json=not tree_diff(res["literal"], test_json), min2nf_equals_test_json=not tree_diff(res["min2nf"], test_json),
                       diffs=(tree_diff(res["literal"], test_json) + tree_diff(res["min2nf"], test_json))[:8])
    out["test"] = dict(nf=_hist(U), n=U["n"], min2nf=res["min2nf"], literal_equals_test_json=chk["test"]["literal_equals_test_json"])
    print(f"[test] nf {_hist(U)}; gate equal {chk['test']['gate_equal']}; flat equal {chk['test']['flat_equal']}; literal == test.json: {chk['test']['literal_equals_test_json']}; "
          f"min2nf == test.json: {chk['test']['min2nf_equals_test_json']}; diffs {chk['test']['diffs']}")
    for st, v in res["min2nf"]["sets"].items():
        e = v["eval"]
        print(f"   {st:11s} prints>=.04 base {e['base']['print_hi']:.3f} frozen {e['frozen']['print_hi']:.3f} min2nf {e['f9']['print_hi']:.3f}  extra flat {v['switched']['only_f9']} ({v['switched']['only_frozen']})  gates +{v['gates']['opened']} -{v['gates']['closed']}")
    print("   rotctrl min2nf:", {k: (v["frozen"], v["f9"]) for k, v in res["min2nf"]["rotctrl"].items()})

    # ---- secondary (already seen): literal vs min(2, nf), c = 0 only
    old = json.load(open(os.path.join(a.f9_data, "secondary.json")))
    lit = _jr(secondary_data(a.fc, C, "literal", verbose=False)); mn = _jr(secondary_data(a.fc, C, "min2nf", verbose=False))
    chk["secondary"] = dict(literal_equals_secondary_json=not tree_diff(old, lit), diffs=tree_diff(old, lit)[:8])
    print(f"[secondary] literal re-run == secondary.json: {chk['secondary']['literal_equals_secondary_json']} {chk['secondary']['diffs']}")

    sec = {}
    for name in ("ntex_rn", "ntex_raw", "ark_sq", "ark_ns", "co3d"):
        L, M = lit[name], mn[name]
        n_pos = sum(L["frozen_outcomes"].values())
        sec[name] = dict(n=L["n"], n_s_pos=n_pos, nf=L["nf"], frozen_flat=L["frozen_flat"], literal_flat=L["c0"]["flat"], min2nf_flat=M["c0"]["flat"],
                         min2nf_only_f9=M["c0"]["only_f9"], min2nf_only_frozen=M["c0"]["only_frozen"],
                         poor_fit_pct=dict(frozen=100 * L["frozen_outcomes"]["poor_fit"] / n_pos, literal=100 * L["c0"]["outcomes"]["poor_fit"] / n_pos, min2nf=100 * M["c0"]["outcomes"]["poor_fit"] / n_pos),
                         outcomes=dict(frozen=L["frozen_outcomes"], literal=L["c0"]["outcomes"], min2nf=M["c0"]["outcomes"]),
                         by_s={s_: dict(frozen_poor_fit=L["frozen_by_s"][s_]["poor_fit"], literal_poor_fit=L["c0"]["by_s"][s_]["poor_fit"], min2nf_poor_fit=M["c0"]["by_s"][s_]["poor_fit"],
                                        frozen_flat=L["frozen_by_s"][s_]["flat"], literal_flat=L["c0"]["by_s"][s_]["flat"], min2nf_flat=M["c0"]["by_s"][s_]["flat"]) for s_ in L["frozen_by_s"]},
                         identical_literal_min2nf=bool(L["c0"] == M["c0"]))
        if "ark_flat_room_relief" in M:
            sec[name]["ark_flat_room_relief"] = dict(frozen=M["ark_flat_room_relief"]["frozen"], min2nf=M["ark_flat_room_relief"]["c0"])
        print(f"[secondary] {name:8s} nf {L['nf']} s>0 flat frozen {L['frozen_flat']} literal {L['c0']['flat']} min2nf {M['c0']['flat']}; poor-fit % {sec[name]['poor_fit_pct']['frozen']:.1f} / {sec[name]['poor_fit_pct']['literal']:.1f} / {sec[name]['poor_fit_pct']['min2nf']:.1f}")
    sec["3dvi"] = {}
    for grp in ("stereo", "multi"):
        L, M = lit["3dvi"][grp], mn["3dvi"][grp]
        tot = lambda d: sum(v[0] for v in d.values())
        sec["3dvi"][grp] = dict(n=L["n"], nf=L["nf"], frozen_flat=tot(L["frozen"]), literal_flat=tot(L["c0"]), min2nf_flat=tot(M["c0"]),
                                by_category=dict(frozen=L["frozen"], literal=L["c0"], min2nf=M["c0"]),
                                outcomes=dict(frozen=L["frozen_outcomes"], literal=L["c0_outcomes"], min2nf=M["c0_outcomes"]),
                                same_flat_windows_as_frozen=dict(literal=L["c0_same_flat_as_frozen"], min2nf=M["c0_same_flat_as_frozen"]))
        print(f"[secondary] 3dvi {grp:6s} nf {L['nf']} n {L['n']} flattened frozen {tot(L['frozen'])} literal {tot(L['c0'])} min2nf {tot(M['c0'])}; by category frozen {L['frozen']} min2nf {M['c0']}; outcomes frozen {L['frozen_outcomes']} literal {L['c0_outcomes']} min2nf {M['c0_outcomes']}; same flattened windows as frozen: literal {L['c0_same_flat_as_frozen']} min2nf {M['c0_same_flat_as_frozen']}")
    from collections import Counter
    G = {k: dict(flat=mn["g2c"][k]["flat"], outcomes=dict(Counter(mn["g2c"][k]["outcomes"].values()))) for k in ("frozen", "c0")}
    G["literal_c0"] = dict(flat=lit["g2c"]["c0"]["flat"], outcomes=dict(Counter(lit["g2c"]["c0"]["outcomes"].values())))
    G["nf"] = dict(Counter(mn["g2c"]["nf"].values()))
    G["outcomes_identical_literal_min2nf"] = lit["g2c"]["c0"]["outcomes"] == mn["g2c"]["c0"]["outcomes"]
    sec["g2c"] = G
    print("[secondary] g2c nf", G["nf"], "frozen", G["frozen"], "literal c0", G["literal_c0"], "min2nf c0", G["c0"], "identical:", G["outcomes_identical_literal_min2nf"])
    out["secondary"] = sec
    out["checks"] = chk
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    ok = all(chk[k][x] for k, x in (("dev", "gate_equal"), ("dev", "min2nf_row_equals_dev_json"), ("test", "gate_equal"), ("test", "min2nf_equals_test_json"), ("secondary", "literal_equals_secondary_json")))
    print("[k2] all checks pass:", ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest", "dev", "test", "secondary", "k2"])
    ap.add_argument("--data"); ap.add_argument("--cams_dev"); ap.add_argument("--cams_test"); ap.add_argument("--pick"); ap.add_argument("--rotctrl")
    ap.add_argument("--fc"); ap.add_argument("--out"); ap.add_argument("--f9_data")
    a = ap.parse_args()
    {"selftest": cmd_selftest, "dev": cmd_dev, "test": cmd_test, "secondary": cmd_secondary, "k2": cmd_k2}[a.mode](a)


if __name__ == "__main__":
    main()
