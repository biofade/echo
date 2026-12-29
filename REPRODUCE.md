# ECHO v6.3 — REPRODUCTION MAP

This file maps **Main Figures 1–6, Table 1, Supplementary Figures S1–S3 and Supplementary Tables S1–S11** to the exact script, input(s) and output(s). Scripts live under `scripts/` in this repository (cleaned, de-identified copies); data files are in the Zenodo deposit (`ECHO_ZENODO_DEPOSIT_v1.0/processed_data/`; sheet-level data in `Supplementary_Data_1.xlsx`). Source paths in historical scripts were rewritten to portable placeholders; set up the original workspace tree (or point at `ECHO_ZENODO_DEPOSIT_v1.0/processed_data/` + `master_tables/`) before running historical analysis scripts. **The only clean-room-runnable entry points are `echo_score.py` + `examples/run_smoke_test.py` (verified in `reports/github_cleanroom_smoketest.md`).**

## 0. Frozen-core lock and clean-room smoke test
- `echo/echo63_core.py` SHA-256 `fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6` (asserted start/end of every release script).
- Clean-room commands (outside project tree, `PYTHONPATH` unset):
  - `python examples/run_smoke_test.py` → core SHA okay + 2 examples bit-exact ≤1e-12
  - `python echo_score.py --pdb examples/abituzumab_fv.pdb --buffer PBS_74`
  - `python echo_score.py --pdb examples/vhh_idx00.pdb --buffer ACSINS_LOW`
- Reference values: abituzumab from `echo_v63/phase2_jain137_v63.csv` (`PBS74_nat_HH_*`), VHH IDX_00 from `echo_v63_final/task4_vhh_scores.csv` (`ACSINS_LOW_*_nat`). Receipt: Zenodo `reports/github_cleanroom_smoketest.md`.

## 1. Main Figures 1–6 (07_PUBLICATION_FIGURES; Source Data in NC pack)
| Figure / panel | Data (plot-ready in Source Data) | Generating script | Key inputs | Output |
|---|---|---|---|---|
| **Fig 1a** SCOPe 710 natural σ calibration | `Fig1a_SCOPe_Histogram` | `scripts/02_main_benchmarks/task4_clean_publication_figures.py::fig1` | `echo_v63/natural_soluble_v63.csv`, `echo_v5/natural_soluble_v5.csv` | `Fig1_calibration_decoys_robustness.svg/.png` |
| **Fig 1b** 50–1,300 aa size invariance | `Fig1b_SizeCurve` | same | `echo_v63/fig1_size_curve_v63.csv`, `echo_v5/fig1_size_curve_v5.csv`, `phase0_unit_tests.json` | same |
| **Fig 1c** 54,000-orientation minimal-push decoys + slabs | `Fig1c_DecoyScatter` | same | `echo_v63/phase1_decoy_calibration.csv`, `phase1_decoys_summary.json` | same |
| **Fig 1d** 0.5 Å perturbation + R_foot sweep | `Fig1d_Perturbation`, `Fig1d_RadiusSweep` | same | `echo_v63/phase2_summary.json`, `phase2_perturbation_v63.csv`, `phase2_radius_sweep_v63.csv` | same |
| **Fig 2a** 32 real-SPR same-KD reversals | `Fig2a_SPR_Reversals` | `task4_clean_publication_figures.py::fig2` | `echo_ncs/phase3_same_kd_reversal_pairs.csv` (64 pairs; 32 plotted flagged) | `Fig2_macro_laplace_spr_and_davis.svg/.png` |
| **Fig 2b** Davis 68-drug canonical horizon scatter | `Fig2b_Davis_Scatter` | same | `echo_v63_blind/completion/davis68_sign_audited.csv`, `task3_davis_sign_audit.json` | same |
| **Fig 2c** WT_ONLY 10/100/1,000 nM bias/fold sweep | `Fig2c_ConcentrationSweep` | same | same (`scenario=LIT_PRIMARY_WT_ONLY`, pan_control=0) | same |
| **Fig 2d** target-definition sensitivity (WT_ONLY/ALL_442/ARGMIN) | `Fig2d_TargetSensitivity` | same | same | same |
| **Fig 3a** Gate-8 progression v4→v6.3 | `Fig3a_Progression` | `task4_clean_publication_figures.py::fig3` | `echo_v63/phase2_summary.json` (`progression_v4_v5_v6_v61_v62_v63`) | `Fig3_local_benchmarks_jain_makowski_paper2.svg/.png` |
| **Fig 3b** HIC head-to-head | `Fig3b_HIC_HeadToHead` | same | same + `phase2_jain137_v63.csv` (H_NO_A columns) | same |
| **Fig 3c** Makowski 206 vs OVA binding | `Fig3c_Makowski206` | same | `echo_v63/phase3_makowski_v63.csv`, `phase3_makowski_v63_summary.json` | same |
| **Fig 3d** Paper 2 target-FE partial correlations | `Fig3d_Paper2_Partial` | same | `echo_v63/phase3_paper2_v63_summary.json` | same |
| **Fig 3e** Paper 2 top-10% low-SEC enrichment | `Fig3e_Paper2_OR` | same | same | same |
| **Fig 3f** v6.3 Gate-7/8/9 scorecard | `Fig3f_Scorecard` | same (hardcoded from frozen summaries) | summaries listed above | same |
| **Fig 4a** GDPa1 STRICT + GDPa3 assay heatmaps | `Fig4a_Heatmaps` | `scripts/02_main_benchmarks/task6_publication_figures.py::fig4` | `echo_v63_blind/phase1_summary.json` (`headline_rows`) | `Fig4_external_blind_and_double_dissociation.svg/.png` |
| **Fig 4b** blind multi-flag AUROC vs modern baselines | `Fig4b_MultiFlag_AUROC` | same | `echo_v63_final/task1_metrics.csv` | same |
| **Fig 4c** double dissociation GDPa1 strict | `Fig4c_DoubleDissociation_GDPa1` | same | `task1_metrics.csv`; G1/G4 extended rows in `S4d_DoubleDissociation` | same |
| **Fig 4d** double dissociation GDPa3 | `Fig4d_DoubleDissociation_GDPa3` | same | same | same |
| **Fig 4e/4f (κ/λ-ready)** light-chain subgroup data | `Fig4e_Subgroup_KappaLambda` | G1/G4 analysis (`task_g1_analysis.py`, `task_g4_interaction.py`) | `S4a_GDPa1_244_GDPa3_80` (`lc_subtype`), `S9a_KappaLambda`, `S9c_G1_KappaLambda_PLMs`, `S4d_DoubleDissociation` | tables for new Fig. 4f |
| **Fig 5a** VHH index48 PSR + FACS library160 | `Fig5a_VHH_index48`, `Fig5a_VHH_FACS` | `task6_publication_figures.py::fig5` | `echo_v63_final/task4_vhh_metrics.csv`, `task4_vhh_scores.csv`; G1 VHH baselines merged in `S5b_VHH_48_156` | `Fig5_cross_scaffold_vhh_and_3d_pk.svg/.png` |
| **Fig 5b–d** Tg32 rapid AUROC, CL ρ, t½ ρ | `Fig5b_Tg32_Rapid`, `Fig5c_Tg32_CL`, `Fig5d_Tg32_t12` | same | `echo_v63_final/task3_tg32_3d_metrics.csv`, `task3_summary.json`; G4 dual-threshold in `S5c` | same |
| **Fig 5e** Tg32 scorecard | `Fig5e_Scorecard` | same | summaries + `S5c_Tg32_DualThreshold` | same |
| **Fig 6a** CDR R_LSE_A paired drop (20 designs) | `Fig6a_Desticking_Drop` | `task6_publication_figures.py::fig6` | `echo_v63/phase3_desticking_v63.csv` | `Fig6_closed_loop_desticking_and_refolding.svg/.png` |
| **Fig 6b** pI guardrail | `Fig6b_pI_Guardrail` | same | same | same |
| **Fig 6c** de novo refolding CDR-H3 RMSD | `Fig6c_Refold_RMSD` | same | `echo_v63_final/task2_refolding_audit.csv` | same |
| **Fig 6d** refolded ΔR_LSE_A persistence | `Fig6d_Refold_DeltaR` | same | `phase3_desticking_v63.csv` + `task2_refolding_audit.csv` | same |
| **Fig 6e** independent MPNN ΔLL on refolded backbones | `Fig6e_Refold_MPNN` | same | `echo_v63_final/task2_refolded_mpnn.csv` | same |
| **Fig 6f** independent refolding scorecard | `Fig6f_Scorecard` | same | summaries | same |

**G1/G2/G3/G4 updates reflected in Source Data / ledger (not all are separate panels in the current six-figure layout):** ESM-2 650M/AbLang2 zero-shot and supervised OOD (G1), Fig6 naturalness (G1), VHH MPNN/SolMPNN (G1), G2 Boltz-1/OpenMM complex audit (G2), 4-model ABodyBuilder2 ensemble (G3), formal 15-row interaction and Tg32 dual-threshold (G4), Davis censoring (G4), AC-SINS v3.2 status (G4), unified CPU/GPU throughput (G4).

## 2. Main Table 1
- Built by `scripts/echo_v63_release_pack/build_table1.py` (not in the GitHub repo; part of the release-pack builder) from `task_g1_per_antibody_scores.csv` + `S4b_Benchmark_Summary`; 15 method rows × 9 endpoint columns (all 135 AUROCs filled; 72/72 cells with published S4b values match to 4 dp). Complete table, n map, probe variants and definitions: `MANUSCRIPT_NUMBERS_LEDGER.json` Section A / `Source_Data_Main_Figs_1_to_6.xlsx`.

## 3. Supplementary Figures S1–S3 (Source Data workbook `Source_Data_Supp_Figs_S1_to_S3.xlsx`)
| Supp Fig | Sheets | Data | Key scripts / inputs |
|---|---|---|---|
| **S1** Ablation + zero-fit composite | `FigS1a_Ablation_7subset`, `FigS1b_PhaseCorrelations_3x3`, `FigS1c_ClassicalComposites` | 7-subset LSE ablation across 4 cohorts; 3×3 phase correlation matrices (SCOPe/Jain/GDPa1/GDPa3/Tg32); 9 composites paired Δ & 95% CI | `scripts/04_cpu_audits/task2_ablation_and_simple_composite.py`; master `S8_Ablation_Composite` |
| **S2** Robustness + throughput | `FigS2a_Overlap131`, `FigS2b_ABB2_vs_ABB3`, `FigS2c_CPU_GPU_Throughput`, `FigS2d_FixedBudget` | 131 Jain↔GDPa1 overlap quadrant values & consensus AUROC; ABB2 vs ABB3 coordinates (131+30); 13-row unified throughput; fixed-budget AUPRC/P@20%/OR enrichment curves | `scripts/04_cpu_audits/task3_subgroups_and_reproducibility.py`, `task5_consistency_and_throughput.py`, `task4_practical_and_pareto_screening.py`; G4 `task_g4_throughput.py`; master `S9b`, `S11a`, `S11c`, `S11e`, `S10a`, `S10b` |
| **S3** Fig6 deep audit | `FigS3a_Paired_WT_vs_Mut`, `FigS3b_CoCrystal_Distances`, `FigS3c_Boltz_OpenMM` | 20-mAb paired slope coordinates (ESM-2 650M masked PLL, ESM-2 650M supervised probe, AbLang2 masked PLL, TAP_PSH, SAP10, TAP_risk_z); 44 mapped co-crystal d_min; 9-mAb Boltz-1 & OpenMM deltas stratified 0_direct vs 1_2_direct | `scripts/04_cpu_audits/task1_fig6_independent_audit.py`, `task1_cocrystal_audit.py`; `scripts/05_gpu_audits_and_tables/task_g2_*.py`; master `S7a`, `S7c`, `S7e`, `S7b`, `S6b` |

## 4. Supplementary Tables S1–S11 → 41 data sheets (`Supplementary_Data_1.xlsx`)
| Group | Sheets (rows) | Producer(s) | Key inputs |
|---|---|---|---|
| **S1** calibration / size / perturbation | `S1a_SCOPe710` 710, `S1b_SizeInvariance` 14, `S1c_SizeCurve_Sweep` 24, `S1d_Perturbation_0p5A` 24, `S1e_RadiusSweep` 7 | `scripts/01_core_and_calibration/phase1_natural_v63.py`, `prepare_size_curve_v63.py`, `phase1_decoys_and_slabs.py`, `phase2_jain137_v63.py` | SCOPe 710 PDBs, synthetic size curves, decoy calibrations |
| **S2** SPR / Davis | `S2a_SPR_64Pairs` 64, `S2b_Davis_201WT` 201, `S2c_Davis_Censoring` 27, `S2c2_Davis_Censoring_Audit` 1,818 | `scripts/02_main_benchmarks/task5_davis_sign_reproduce.py`; `scripts/05_gpu_audits_and_tables/task_g4_davis_censoring.py` | `echo_ncs` SPR; Davis 68×442 kinome; canonical sign audit |
| **S3** local benchmarks | `S3a_Jain137` 137, `S3b_Makowski206` 206, `S3c_Paper2_1167` 1,167 | `scripts/01_core_and_calibration/phase2_jain137_v63.py`, `phase3_makowski_paper2_v63.py`, `phase3_mpnn_audit_v63.py` | Jain 2017, Makowski 2022, Paper2 mini-proteins |
| **S4** external blind + PLM + interaction | `S4a_GDPa1_244_GDPa3_80` 324, `S4b_Benchmark_Summary` 768, `S4b2_ESM2_35M_Spearman_NoCI` 27, `S4c_Paired_HeadToHead` 688, `S4d_DoubleDissociation` 15 | G1 (`task_g1_analysis.py`, `task_g1_esm650_masked_pll.py`, `task_g1_ablang2_masked_pll.py`), G4 `task_g4_interaction.py`; `scripts/03_plm_baselines/task2_esm2_supervised_ood.py` | GDPa1/GDPa3 blind; ESM-2 35M/650M, AbLang2, MPNN, TAP, charge; 15 formal interaction contrasts |
| **S5** Tg32 / VHH / AC-SINS | `S5a_Tg32_43` 43, `S5b_VHH_48_156` 204, `S5c_Tg32_DualThreshold` 24, `S5d_GDPa3_ACSINS_v32` 80 | `scripts/02_main_benchmarks/task3_tg32_pk_metrics.py`, `task4_metrics.py`; G1 VHH MPNN; G4 `task_g4_tg32_dual.py`, `task_g4_gdpa3_acsins.py` | Tg32 43 true-3D; VHH 48+156; dual CL>5.4/>7.68; gated AC-SINS v3.2 status |
| **S6/S6b** Fig6 redesign + naturalness | `S6_Fig6_20Designs` 20, `S6b_G1_Fig6_Naturalness` 23 | `scripts/01_core_and_calibration/phase3_desticking_v63.py`; G1 Fig6 naturalness | 20 clinical mAbs, 5-step trajectories, 40 refolds; ESM-2 650M/AbLang2 naturalness |
| **S7** independent evaluators + G2 | `S7a_Fig6_IndependentScores` 20, `S7b_CoCrystal_PerMab` 20, `S7c_CoCrystal_Interface` 100, `S7d_Fig6_PairedStats` 14, `S7e_G2_ComplexPreservation` 18 | `scripts/04_cpu_audits/task1_fig6_independent_audit.py`, `task1_cocrystal_audit.py`; G2 `task_g2_boltz_prep.py`, `task_g2_openmm.py`, `task_g2_boltz_metrics.py`, `task_g2_openmm_metrics.py` | 20 designs; 9 primary co-crystals / 44 mapped mutations; 18 Boltz + 18 OpenMM minimisations |
| **S8** ablation & composites | `S8_Ablation_Composite` 622 | `scripts/04_cpu_audits/task2_ablation_and_simple_composite.py` | 7-subset LSE ablation; 3×3 phase correlations; 9 zero-fit composites |
| **S9** κ/λ + overlap + G1 PLM | `S9a_KappaLambda` 40, `S9b_CrossPlatform_Overlap` 131, `S9c_G1_KappaLambda_PLMs` 184, `S9d_G1_PLM_Correlations` 49 | `scripts/04_cpu_audits/task3_subgroups_and_reproducibility.py`; G1 κ/λ & correlations | light-chain subtype; Jain↔GDPa1 131 overlap; PLM correlations |
| **S10** fixed-budget + Pareto | `S10a_FixedBudget` 32, `S10b_JointPareto` 48 | `scripts/04_cpu_audits/task4_practical_and_pareto_screening.py` | budget curves, AUPRC, P@20%, OR enrichment, joint Tier1×Tier2 |
| **S11** consistency / ensemble / throughput | `S11a_CrossPredictor_Consistency` 133, `S11b_CPU_Throughput` 16, `S11c_ABB2_GDPa3_Validation` 30, `S11d_G3_Ensemble` 738, `S11d2_G3_Ensemble_Headline` 8, `S11e_G4_UnifiedThroughput` 13 | `scripts/04_cpu_audits/task5_consistency_and_throughput.py`; G3 `task_g3_ensemble.py`, `task_g3_predict.py`, `task_g3_score.py`; G4 `task_g4_throughput.py` | ABB3 vs ABB2; CPU/GPU benchmark; ABB2 GDPa3; 4-model ensemble; unified 13-row throughput |

## 5. Statistical conventions / caveats
- All CIs: 5,000 paired case-bootstrap (percentile), two-sided sign/permutation tests; seed 20261229 (G1–G4) / 20261228 (some 35M PLM bootstrap rows); no multiplicity correction.
- Core SHA checks at start and end of every production script; original source directories read-only.
- n=20 for Fig6 naturalness; VHH 156 FACS is a label-blind sample; 4 H3-regex failures; GDPa3 v3.2 AC-SINS inaccessible (HF gated HTTP 401); G3 MD not run (OpenMM CPU-only; benchmark expected 103–688 CPU-h); G2 Boltz-1 single-sequence/no-MSA and OpenMM minimisation-only.
- Full numbers, exact n/n_pos, CIs, p-values and cross-checks: `MANUSCRIPT_NUMBERS_LEDGER.json/.md`; facts for Reporting Summary/Code Checklist in the NC submission pack.
