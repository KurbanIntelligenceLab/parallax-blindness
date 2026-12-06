# Catching and Repairing Parallax Blindness in Feed-Forward 3D Reconstruction

Code for the paper by Ömer Bıçakcıoğlu, Mehmet M. Dalkilic and Hasan Kurban.

**Paper:** arXiv link added here once the preprint is announced.

Feed-forward 3D reconstruction models read a flat print of a scene as the scene itself, even when the
camera motion shows the plane. The paper measures this with twin sequences (a real scene and a flat print
of it, filmed with the same camera motion) and repairs it at test time with **RBA-select**, a training-free
test in which the model's relief and a plane, each with its own cameras, compete to explain the optical flow.

## What is here

| Folder | Contents |
|---|---|
| `code/` | All experiment code: twin construction, model runners, RBA-select, evaluation harness, baselines, analyses, Slurm launchers |
| `figures/` | The scripts that draw every figure of the paper, with their shared helpers |

**Not included.** Benchmark data (TUM RGB-D, ETH3D, ScanNet++, ARKitScenes, CO3D, Hypersim, 3DVI,
OULU-NPU, POT-210) is not redistributed; obtain each from its source under its own license. Our phone
captures of real rooms are not released. Model weights, third-party model code and intermediate outputs are
not included.

**Paths.** Storage locations in the code are placeholders: `<project_root>`, `<scratch_root>`,
`<project_dir>`, `<scratch_dir>`, `<local_root>` and `<home>`. Slurm files use `--account=<account>`.
Point them to your own directories before running.

## Setup

`pip install -r requirements.txt`, then install the models you want to evaluate from their own repositories
(the eight models of the paper: VGGT, VGGT-Ω, π³, Pi3X, MapAnything, Depth Anything 3, CUT3R and DUSt3R;
MASt3R only for the check that excludes it).
RAFT optical flow is used for the flow measurements.

## Entry points

- **Twin sequences.** `rgbd_to_traj.py` converts TUM and ETH3D recordings to the trajectory layout, and
  `gen_twins.py --type traj --real_depth` builds the scene and print twins. `e2_scannetpp_adapter.py` feeds
  ScanNet++ into the same path. `eval_renoise.py` applies the denoise and re-noise step, and `ood_scenes.py`
  defines the scene clusters used by the bootstrap.
- **RBA-select.** `refine_ba.py --decision select --lr_thresh inf --regions 3` fits the model's relief and
  the plane and writes the decision-free fields. The frozen rule (τ = 5000, regional threshold 0.3, cells of
  at least 100 points) is `rigor_tables.flat_final`, also applied by `rba_apply.py --rule region`. The fit
  check (K2) is `f9_fitcheck.gate_f9(T, 0, "min2nf")`. Plane-twin selection (K1) is `rba_fullseq.py full
  --twins`, then `select --cue cost --horizon nan`.
- **Evaluation harness.** `run_models.py` → `harness_report.py` (with `analyze_all.py` and `score.py`) →
  `rigor_extract.py` → `rigor_tables.py`. `e2_eval.py` and `e2m_eval.py` run the whole chain and are the best
  reference for the final pipeline.

## Paper results and the scripts behind them

Numbering follows the arXiv version. "(not confirmed)" marks an entry we did not trace to its source file.

| Paper item | Scripts (`code/` unless noted) |
|---|---|
| Table 1, models read prints as 3D | `t5c_threshold.py`, `t5a_summary.py`, `h13_table1_k2.py`, `tta_test3r_eval.py` (VGGT-Ω cells: not confirmed) |
| Table 2, self-checks | `n1_infer.py`, `n1_signals.py`, `n1_tables.py` |
| Table 3, baselines | `baseline_eval.py`, `c5_gated.py`, `prior_ba.py`, `vggt_ba_baseline.py`, `r12_eval.py`, `rigor_tables.py` |
| Table 4, cameras | `h4_cams.py`, `h4_rows_pool.py` |
| Table 5, real surfaces and rooms | `h12_real_flat.py`, `a6_flat_eval.py`, `a6_3dvi.py`, `a6b_arkit_eval.py`, `e1b_eval.py`, `e1c_eval.py`, `e1d_eval.py`, `ingest_captures.py` |
| Section 3, diagnosis and probes | `gen_twins.py`, `run_models.py`, `n1_*.py`, `n2_plot.py`, `probe_layers.py`, `probe_fit.py`, `e4_*.py` |
| Section 4, method | `refine_ba.py`, `rba_fullseq.py`, `f9_fitcheck.py`, `n3_gyro.py` |
| Section 5 and Table S1, fresh ScanNet++ test | `e2_eval.py`, `e2m_eval.py`; window length `e3_eval.py` |
| Supp. A, development set and freeze | `rba_sweep.py`, `rba_test_eval.py`, `rigor_tables.py` |
| Supp. B and Table S2, twin sets and audits | `gen_twins.py`, `shortcut_audit.py`, `noise_audit.py`, `eval_renoise.py` |
| Supp. C and Table S5, ablation | `d8_ablation.py`, `rba_fullseq.py`, `f8_eval.py`, `f8b_eval.py` |
| Table S4, rendered and real-frame prints | `t5a_summary.py`, `t5c_threshold.py`, `rigor_tables.py` |
| Table S8, per-model self-checks | `n1_tables.py` |
| Supp. E, other matchers | `refine_ba_match.py`, `r12_eval.py` |
| Supp. F, abstention and window length | `f9_fitcheck.py`, `e3_eval.py`, `d11_eval.py` |
| Supp. G, extensions | `hybrid_eval.py`, `rba_region*.py`, `a1b_arkit_eval.py`, `e1g_phone.py`, `e1g_fit.py`, `n3_gyro.py`, `h14b/`, `h14c_rot_variant.py` |
| Supp. H, analysis details | `train_twins.py`, `vggt_lora.py`, `r2b_*.py`, `tta_test3r_*.py`, `run_vggt_omega.py`, `d7_fit.py`, `clip_motion.py` |
| Tables S6, S7, S9 | `rigor_tables.py` (not confirmed) |
| Figures 1-5 | `figures/fig1_teaser.py`, `fig2_diagnosis_v3.py`, `fig3_know_tell_v7.py`, `fig4_method_v2.py`, `fig6_qualitative_v2.py` |
| Figures S1-S6 | `figures/fig5_principle.py`, `figS_d1_curves_v3.py`, `fig7_small_s.py`, `fig6_qualitative_v2.py`, `figS_phone_setup.py`, `figS_phone_twins.py` |

Some figure-script docstrings still carry the figure numbers of earlier drafts. `figures/anon_photos.py`
records how people, names and logos were blurred in our own photos before they entered a figure.

Scripts that are not in the table are exploratory checks or earlier variants. They are kept so that every
logged run can be traced.

## Citation

The BibTeX entry is added here once the arXiv identifier exists.

## License

MIT (see `LICENSE`). Datasets and third-party models keep their own licenses.
