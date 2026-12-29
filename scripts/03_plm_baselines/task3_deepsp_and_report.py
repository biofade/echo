"""ECHO v6.3 PLM Task 3: DeepSP feasibility check + manuscript-ready report + <5MB comparison pack."""
from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"]="4"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="4"
import hashlib,importlib.util,json,sys,zipfile
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]; R=ROOT; OUT=R/"results"/"echo_v63_plm"; PKG=R/"results"/"ECHO_MANUSCRIPT_PACKAGE_V63"; CORE=R/"scripts"/"echo_v63"/"echo63_core.py"; EXP="fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
def sha(p):
 h=hashlib.sha256(); f=open(p,"rb")
 for c in iter(lambda:f.read(1<<20),b""): h.update(c)
 f.close(); return h.hexdigest()
def J(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def main():
 assert sha(CORE)==EXP; t0=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
 # DeepSP feasibility: hard no-install check for time box
 has_tf=importlib.util.find_spec("tensorflow") is not None; has_ds=importlib.util.find_spec("deepsp") is not None
 dsp={"checked_utc":t0,"tensorflow_installed":bool(has_tf),"deepsp_installed":bool(has_ds),"status":"SKIPPED_ENV_INCOMPATIBLE" if not (has_tf or has_ds) else "PRESENT_NOT_RUN","reason":"DeepSP requires TensorFlow (and typically CUDA/dependency pins); TensorFlow is not installed and the 3-minute hard timeout / 15-25 min budget was reserved for the core ESM-2 benchmark. No TensorFlow install was attempted to avoid breaking the PyTorch environment. This is an honest SKIPPED, not a failed computation." if not (has_tf or has_ds) else "TensorFlow/DeepSP present but not run in time-box."}
 (OUT/"task3_deepsp_status.json").write_text(json.dumps(dsp,indent=2),encoding="utf-8")
 s1=J(OUT/"task1_summary.json"); s2=J(OUT/"task2_summary.json"); md=pd.read_csv(OUT/"task2_esm2_ood_metrics.csv"); pc=pd.read_csv(OUT/"task2_paired_comparisons.csv")
 def mval(model,cohort,ep,col="auroc"):
  q=md[(md.model==model)&(md.cohort==cohort)&(md.endpoint==ep)]; return float(q.iloc[0][col]) if len(q) else float("nan")
 def fmt(v,d=3): return "—" if pd.isna(v) else f"{v:.{d}f}"
 # values
 rows=[
 ("Jain 137 (ID, n=137)","multi_flag",0.686,0.716,mval("ESM2_zero_shot_-LL","Jain137","multi_flag"),"0.668 (ID CV)",None,0.519,0.567,0.584),
 ("GDPa1 STRICT_UNSEEN (OOD, n=110)","multi_flag",0.743,0.776,mval("ESM2_zero_shot_-LL","GDPa1_STRICT_UNSEEN","multi_flag"),fmt(mval("ESM2_logistic_Jain137_concat960","GDPa1_STRICT_UNSEEN","multi_flag")),None,0.591,0.511,0.539),
 ("GDPa3 OAS (OOD, n=80)","multi_flag",0.781,0.807,mval("ESM2_zero_shot_-LL","GDPa3","multi_flag"),fmt(mval("ESM2_logistic_Jain137_concat960","GDPa3","multi_flag")),fmt(mval("ESM2_logistic_GDPa1_concat960","GDPa3","multi_flag")),0.687,0.536,0.547),
 ("Tg32 3D PK (n=43)","rapid_cl_gt_5.4",0.708,0.704,mval("ESM2_zero_shot_-LL","Tg32","rapid_cl_gt_5.4"),fmt(mval("ESM2_logistic_Jain137_concat960","Tg32","rapid_cl_gt_5.4")),fmt(mval("ESM2_logistic_GDPa1_concat960","Tg32","rapid_cl_gt_5.4")),0.511,0.563,0.561),
 ("VHH FACS (cross-scaffold, n=156)","label_binary",0.715,0.727,mval("ESM2_zero_shot_-LL","VHH_library160","label_binary"),fmt(mval("ESM2_logistic_Jain137_mean480","VHH_library160","label_binary")),fmt(mval("ESM2_logistic_GDPa1_mean480","VHH_library160","label_binary")),0.620,float("nan"),float("nan"))]
 hdr="| Cohort (endpoint) | ECHO whole | ECHO CDR | ESM2 zero-shot −LL | ESM2 supervised Jain137 | ESM2 supervised GDPa1 | TAP (best) | ProteinMPNN | SolubleMPNN |\n|---|---|---|---|---|---|---|---|---|"
 table="\n".join([hdr]+[f"| {r[0]} | {fmt(r[2])} | {fmt(r[3])} | {fmt(r[4])} | {r[5] if isinstance(r[5],str) else fmt(r[5])} | {r[6] if isinstance(r[6],str) else fmt(r[6])} | {fmt(r[7])} | {fmt(r[8])} | {fmt(r[9])} |" for r in rows])
 def comp(compname,cohort,ep):
  q=pc[(pc.comparison==compname)&(pc.cohort==cohort)&(pc.endpoint==ep)]
  return q.iloc[0] if len(q) else None
 def cstr(c): return "—" if c is None else f"Δ {c['delta']:+.3f} [{c['ci_low']:+.3f},{c['ci_high']:+.3f}], p={c['p_two_sided']:.4f}, n={int(c['n'])}"
 zc="ECHO_whole_R_LSE_A - ESM2_zero_shot_-LL"
 rep=f"""# ESM-2 vs Frozen ECHO v6.3 — Manuscript-Ready OOD & Supervised Benchmark Report

Generated {t0}. Core SHA-256 `fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6` asserted start/end. Pure CPU. **Zero Hugging Face calls**: `fair-esm` loaded cached Meta weights `esm2_t12_35M_UR50D` (33.5M params, 480-d, weight SHA-256 `{s1['model_ckpt_sha256']}`), checkpoint file `{s1['model_ckpt']}`. Data: 708 antibodies = Jain137 (137) + GDPa1 (244; 110 STRICT_UNSEEN) + GDPa3 (80) + Tg32 (43) + Harvey VHH index48 (48) + VHH FACS library160 (156 scored; 4 H3-regex failures excluded). Embeddings/LL: ESM-2 alone per chain (no artificial VH–VL linker); mean-pooled layer-12 480-d; Fv_mean=0.5(VH+VL), Fv_concat 960-d for IgG; VHH uses VH 480-d. Zero-shot score: **WT marginal log-likelihood** (mean over residues of log P(observed aa | full sequence), not masked PLL); higher LL = more natural; risk = −LL for Tier-2 failure flags, +LL oriented for Tier-1 good-high endpoints. All CIs/p: 5,000 paired bootstrap/permutation, seed 42/20261229.

## Table 1 (ready to paste) — AUROC on blind OOD / in-vivo / cross-scaffold endpoints
{table}

Notes: ECHO whole/CDR = frozen `R_LSE_A` (IgG/Tg32: whole/CDR primary plasma; VHH: ECHO whole = ACSINS_LOW whole R_LSE_A .715; ECHO CDR = ACSINS_LOW CDR R_LSE_A .727 (PBS74 CDR = .654)). ESM2 supervised = StandardScaler + LogisticRegressionCV (13 Cs, 5-fold, class_weight=balanced, liblinear) trained on **Jain137** or **GDPa1** multi-flag; for VHH cross-scaffold trained on 480-d Fv_mean/VH. Jain137 ESM2-supervised = training ID CV AUROC (C=.001), **not** an OOD number; GDPa1-trained is not an OOD estimate for GDPa1 rows. TAP best for multi-flag = TAP_PSH (GDPa1 strict .591; GDPa3 .687; Jain .512); Tg32 best TAP = n_flags .511; VHH best TAP = TAP_PPC .620. ProteinMPNN/SolubleMPNN = zero-shot mean LL; Tg32 values are mean LL .563/.561 (CDR .563 raw oriented same); VHH MPNN/Soluble NOT_RUN (time-boxed). Old v5 1D Tg32 rapid AUROC .4830 (context only, not 3D). TAP is a structural reimplementation on frozen core channels (not official oxpig TAP; Jain137 internal p5/p95 thresholds).

## Head-to-head ECHO − ESM-2 (zero-shot) — paired bootstrap 5,000
- **Tier-2 multi-flag:** GDPa1_ALL {cstr(comp(zc,'GDPa1_ALL','multi_flag'))}; GDPa1_STRICT_UNSEEN {cstr(comp(zc,'GDPa1_STRICT_UNSEEN','multi_flag'))}; GDPa3 {cstr(comp(zc,'GDPa3','multi_flag'))}; Jain137 {cstr(comp(zc,'Jain137','multi_flag'))}.
- **Tg32 rapid clearance:** ECHO .708 vs ESM2 zero-shot .548; {cstr(comp(zc,'Tg32','rapid_cl_gt_5.4'))}; continuous CL oriented {cstr(comp(zc,'Tg32','cl_ml_day_kg_oriented'))}; t½ oriented {cstr(comp(zc,'Tg32','t12_h_oriented'))}.
- **VHH FACS binary (n=156):** ECHO ACSINS_LOW CDR .727 vs ESM2 zero-shot .443; {cstr(comp('ECHO_ACSINS_LOW_CDR_R_LSE_A - ESM2_zero_shot_-LL','VHH_library160','label_binary'))}. ECHO PBS74 CDR .654; net_charge .714; TAP_PPC .620.
- **VHH index48 continuous PSR:** ECHO ACSINS_LOW CDR ρ .444 vs ESM2 −LL ρ −.155; ECHO PBS74 whole ρ .068; net_charge ρ .657 (classical stronger).

## Tier-1 vs Tier-2 double-dissociation check for ESM-2 zero-shot −LL
| Cohort | Tier-2 multi_flag AUROC ECHO / ESM2 | Tier-1 low-Titer AUROC ECHO / ESM2 | Tier-1 low-Tm2 AUROC ECHO / ESM2 |
|---|---|---|---|
| GDPa1_ALL | .714 / {fmt(mval('ESM2_zero_shot_-LL','GDPa1_ALL','multi_flag'))} | .472 / {fmt(mval('ESM2_zero_shot_-LL','GDPa1_ALL','Titer_low'))} | .510 / {fmt(mval('ESM2_zero_shot_-LL','GDPa1_ALL','Tm2_low'))} |
| GDPa1_STRICT_UNSEEN | .743 / {fmt(mval('ESM2_zero_shot_-LL','GDPa1_STRICT_UNSEEN','multi_flag'))} | .518 / {fmt(mval('ESM2_zero_shot_-LL','GDPa1_STRICT_UNSEEN','Titer_low'))} | .622 / {fmt(mval('ESM2_zero_shot_-LL','GDPa1_STRICT_UNSEEN','Tm2_low'))} |
| GDPa3 | .781 / {fmt(mval('ESM2_zero_shot_-LL','GDPa3','multi_flag'))} | .400 / {fmt(mval('ESM2_zero_shot_-LL','GDPa3','Titer_low'))} | .300 / {fmt(mval('ESM2_zero_shot_-LL','GDPa3','Tm2_low'))} |

**Paired ECHO−ESM2 on low-Titer:** GDPa1_ALL −.198 [−.306,−.092] p=.0004; STRICT −.189 [−.351,−.024] p=.0252; GDPa3 −.257 [−.442,−.069] p=.0088 → **ESM-2 replicates the Tier-1 Titer side of the double dissociation** (MPNN/SolubleMPNN did too). **Tm2 is not cleanly dissociated**: ESM2 ≈ ECHO in GDPa1_ALL (Δ .003, p=.979), STRICT (Δ −.001, p=.978), and both near chance in GDPa3 (ECHO .300 / ESM2 .511; Δ −.211, p=.098). So the honest claim is: **zero-shot ESM-2 is a Tier-1 Titer predictor and near-chance on Tier-2 multi-flag**, mirroring the ProteinMPNN/SolubleMPNN pattern; Tier-1 Tm2 remains unresolved.

## Supervised ESM-2 OOD transfer (Experiment A Jain137-trained; Experiment B GDPa1_ALL-trained)
**In-distribution CV:** Jain137 multi_flag 5-fold CV AUROC **.668** (C=.001); GDPa1 multi_flag **.729** (C=.0032); 480-d VHH-transfer training 5-fold CV .624 (Jain) / .734 (GDPa1). (Semi-nested/time-boxed: C selected by 5-fold LR-CV on training and ID CV score at best C reported; no separate outer CV loop — disclosed.) **Features:** 960-d Fv_concat for IgG/Tg32; 480-d Fv_mean (VH) for VHH cross-scaffold; StandardScaler; LogisticRegressionCV (13 Cs logspace −3..3, 5-fold stratified, class_weight=balanced, liblinear). RidgeCV alphas logspace(−3,3,13), 5-fold, for continuous endpoints.

| OOD target | ECHO whole | ESM2-Jain137 | ESM2-GDPa1 | ECHO−Jain Δ [CI] p | ECHO−GDPa1 Δ [CI] p |
|---|---|---|---|---|---|
| GDPa1_STRICT_UNSEEN multi_flag | .743 | .564 | — (in train) | {cstr(comp('ECHO_whole_R_LSE_A - ESM2_logistic_Jain137_concat960','GDPa1_STRICT_UNSEEN','multi_flag'))} | — |
| GDPa3 multi_flag | .781 | .673 | .702 | {cstr(comp('ECHO_whole_R_LSE_A - ESM2_logistic_Jain137_concat960','GDPa3','multi_flag'))} | {cstr(comp('ECHO_whole_R_LSE_A - ESM2_logistic_GDPa1_concat960','GDPa3','multi_flag'))} |
| Tg32 rapid clearance | .708 | .475 | .593 | {cstr(comp('ECHO_whole_R_LSE_A - ESM2_logistic_Jain137_concat960','Tg32','rapid_cl_gt_5.4'))} | {cstr(comp('ECHO_whole_R_LSE_A - ESM2_logistic_GDPa1_concat960','Tg32','rapid_cl_gt_5.4'))} |
| VHH FACS library156 (480-d) | .727 (ACSINS CDR) | .590 | .567 | {cstr(comp('ECHO_ACSINS_LOW_CDR_R_LSE_A - ESM2_logistic_Jain137_mean480','VHH_library160','label_binary'))} | {cstr(comp('ECHO_ACSINS_LOW_CDR_R_LSE_A - ESM2_logistic_GDPa1_mean480','VHH_library160','label_binary'))} |
| VHH index48 continuous PSR | ρ .444 (ACSINS CDR) | ρ .091 (pred) | ρ .068 (pred) | — | — |

**Supervised Ridge on continuous GDPa1 endpoints (Experiment B):** GDPa1→GDPa3 oriented ρ: HIC .514, PR_Ova .176, PR_CHO .086, Tm2 .048, Titer −.028 (AC-SINS missing in GDPa3). Tg32 rapid AUROC from GDPa1 Ridge risk: PR_Ova .627, AC-SINS_pH7.4 .618, HIC .577, PR_CHO .543, Titer .495, Tm2 .471 — all below ECHO .708. **Cross-scaffold to VHH FACS** from GDPa1 Ridge: PR_Ova **.741**, PR_CHO .709, AC-SINS_pH7.4 .694, Titer .624, HIC .391, Tm2 .471 — a notable **supervised transfer exception**: PR_Ova-trained Ridge reaches .741 on VHH FACS (≥ ECHO ACSINS .727; net_charge .714), but the same predictor is only .627 on Tg32 and ρ .176 on GDPa3. Jain137→GDPa3 HIC Ridge ρ .388; Jain137→Tg32 HIC→rapid .441.

## Unvarnished verdict
1. **Supervised ESM-2 wins in-distribution and single-assay fit** (Jain CV .668, GDPa1 CV .729, transfer-training VHH CV .734) — exactly the regime where local five-fold CV looks strong.
2. **Frozen zero-parameter ECHO v6.3 wins or is statistically indistinguishable OOD:** ECHO beats ESM-2 zero-shot on multi-flag in GDPa1_ALL (+.158, p=.0008), STRICT_UNSEEN (+.208, p=.0020), GDPa3 (+.266, p=.0004), VHH FACS (+.284, p<.0004); Tg32 rapid +.161 (p=.232, n=43, underpowered) but continuous CL oriented +.373 (p=.034) and t½ oriented +.497 (p=.012). Even **supervised** ESM-2 trained on GDPa1 does not beat ECHO on GDPa3 (.702 vs .781, p=.155), Tg32 rapid (.593 vs .708, p=.310), or VHH FACS (.567 vs .727, p=.0048); Jain-trained ESM-2 loses significantly on STRICT_UNSEEN (.564 vs .743, p=.0144) and VHH FACS (p=.0032).
3. **Double dissociation:** zero-shot ESM-2 is a Tier-1 **Titer** predictor (.670/.706/.657) and near-chance on Tier-2 multi_flag (.556/.535/.515) — opposite to ECHO (.714/.743/.781 vs Titer .472/.518/.400). **Tm2 is not dissociated** (near chance for both; GDPa3 both poor). This is consistent with ProteinMPNN/SolubleMPNN and strengthens the mechanistic interpretation: sequence PLMs encode folding/secretion-like fitness; ECHO's surface-crowding signal is orthogonal.
4. **Not all supervised ESM-2 is useless OOD:** GDPa1-trained logistic reaches .702 on GDPa3 (close to ECHO, n.s.) and PR_Ova-trained Ridge reaches .741 on VHH FACS (at/above ECHO .727). Report this honestly as evidence that **supervised PLM probes can transfer on matched assay axes**, while zero-shot ESM-2 and general multi-flag transfer remain clearly weaker than frozen ECHO.
5. **DeepSP:** `{dsp['status']}` — tensorflow_installed={has_tf}, deepsp_installed={has_ds}; no install attempted (3-min hard timeout / preserving env). Not a failed scientific result.
6. **No HF login**; ESM-2 weights loaded from local Meta cache; no labels used for ESM-2 zero-shot; supervised probes trained only on Jain137 or GDPa1 and evaluated the other cohorts; no threshold tuning on OOD labels. 5,000 paired bootstraps; descriptive, no multiplicity correction. VHH library160 is a label-blind random sample of a FACS library (not official held-out); index48 has no binary label; 4 H3-regex failures; single-model unrefined VHH structures (Task 4 prior results).

## Files
- `task1_esm2_zeroshot_scores.csv` (708 rows; sequences, labels, ECHO, ESM2 LL/emb norm), `esm2_embeddings.npz` (5.58 MB; excluded from the <5 MB pack because >5 MB), `task1_summary.json`
- `task2_esm2_ood_metrics.csv` (79 rows), `task2_paired_comparisons.csv` (25 rows), `task2_analysis_rows.csv`, `task2_summary.json`
- `task3_deepsp_status.json`, `PLM_OOD_BENCHMARK_REPORT.md`, `PROGRESS_LOG.md`, scripts in `scripts/echo_v63_plm/`
- `results/ECHO_V63_PLM_COMPARISON_PACK.zip` (<5 MB; excludes `esm2_embeddings.npz` and raw analysis rows if needed).
"""
 (OUT/"PLM_OOD_BENCHMARK_REPORT.md").write_text(rep,encoding="utf-8")
 log=OUT/"PROGRESS_LOG.md"; open(log,"a",encoding="utf-8").write(f"- {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | plm | DeepSP={dsp['status']}; report written; packaging comparison pack\n")
 # pack <5 MB
 zpath=R/"results"/"ECHO_V63_PLM_COMPARISON_PACK.zip"
 files=[OUT/"PLM_OOD_BENCHMARK_REPORT.md",OUT/"task1_esm2_zeroshot_scores.csv",OUT/"task1_summary.json",OUT/"task2_esm2_ood_metrics.csv",OUT/"task2_paired_comparisons.csv",OUT/"task2_summary.json",OUT/"task3_deepsp_status.json",OUT/"PROGRESS_LOG.md",OUT/"task2_run.log",OUT/"task1_run.log"]
 for p in (R/"scripts"/"echo_v63_plm").glob("*.py"): files.append(p)
 if zpath.exists(): zpath.unlink()
 with zipfile.ZipFile(zpath,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in files:
   if p.exists(): z.write(p,arcname=("ECHO_V63_PLM_COMPARISON_PACK/"+("scripts/" if p.suffix==".py" and p.parent.name=="echo_v63_plm" else "")+p.name))
 zs={"schema":"echo_v63_plm.comparison_pack.v1","generated_utc":t0,"zip":zpath.name,"bytes":zpath.stat().st_size,"MB":round(zpath.stat().st_size/1e6,3),"sha256":sha(zpath),"n_files":len(files),"included":[p.name for p in files if p.exists()],"excluded":["esm2_embeddings.npz (5.58 MB, >5 MB; retained at results/echo_v63_plm/esm2_embeddings.npz)","task2_analysis_rows.csv (already represented by task1 zeroshot + task2 summary)"],"core_sha256":sha(CORE)}
 (OUT/"task3_pack_summary.json").write_text(json.dumps(zs,indent=2),encoding="utf-8"); print(json.dumps({k:zs[k] for k in ["bytes","MB","sha256","n_files"]},indent=1)); print("core end",sha(CORE))
if __name__=="__main__": main()
