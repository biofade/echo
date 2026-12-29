# ECHO v6.3 — surface-crowding developability scorer (frozen core, CPU-only release)

**ECHO v6.3** is a fast, interpretable, structure-based developability scorer for antibodies and nanobodies. It computes a dilute-solution, single-frame **surface-crowding risk** from an Fv / VHH PDB using a frozen 7-phase stick model and a natural-domain calibration prior. It requires **no training on developability labels**, no model weights, no GPU and no network access.

- **Frozen core:** `echo/echo63_core.py` — SHA-256 `fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6` (asserted at core load and in the smoke test).
- **Release version:** v1.0 · 2026-12-29 · code MIT; processed data & structures CC-BY-4.0.
- **Archival deposit / DOI:** [10.5281/zenodo.25751763](https://doi.org/10.5281/zenodo.25751763) — published Zenodo record (v1.0, 2026-12-29).
- **Full data, 41-table master workbook, Source Data and numbers ledger:** see the Zenodo deposit [10.5281/zenodo.25751763](https://doi.org/10.5281/zenodo.25751763) and the NC submission pack.

## 1-minute quickstart (no install beyond 5 small CPU packages)

```bash
git clone https://github.com/biofade/echo.git && cd echo
python -m pip install -r requirements.txt        # numpy, scipy, pandas, psutil, gemmi; CPU only
python examples/run_smoke_test.py                 # asserts core SHA + bit-exact scores on 2 examples (~2 s)
python echo_score.py --pdb examples/abituzumab_fv.pdb --buffer PBS_74
python echo_score.py --pdb examples/vhh_idx00.pdb --buffer ACSINS_LOW --out vhh_scores.json
```

`examples/run_smoke_test.py` asserts the frozen-core SHA-256 and **max |diff| ≤ 1e-12** against the stored reference for two examples: an IgG Fv (`abituzumab_fv.pdb`, PBS_74) and a VHH nanobody (`vhh_idx00.pdb`, ACSINS_LOW).

### CLI

```text
python echo_score.py --pdb STRUCTURE.pdb --buffer {PBS_74,HIC_AS15,ACSINS_LOW} [--vh-chain H] [--vl-chain L]
                     [--cdr | --no-cdr] [--json OUT.json | --out OUT.json] [--quiet] [--version]
```

Higher `R_*` = more risk-like; `R_ECHO` (= `R_LSE_A`, Set A = anion, hyd_em, self_em) is the primary whole-Fv / CDR aggregator. `echo_score.py` reports **natural-prior-standardised** scores (SCOPe 710 mean/SD), suitable for any single PDB; cohort/scaffold-standardised scores in the paper are for benchmark comparison only and are not applied to arbitrary inputs. See `echo/README.md`-style conventions in the main report and `DATA_DICTIONARY.md` in the Zenodo deposit.

## Table 1 summary — AUROC (risk-oriented; full table in the manuscript & Source Data)

| Method | Jain137 | GDPa1_ALL | STRICT | GDPa3 | Tg32>5.4 | Tg32>7.68 | VHH FACS | GDPa1 LowTiter | GDPa3 LowTiter |
|---|---|---|---|---|---|---|---|---|---|
| ECHO whole | 0.686 | 0.714 | 0.743 | 0.781 | 0.708 | 0.745 | 0.715 | 0.472 | 0.400 |
| ECHO CDR | 0.716 | 0.740 | 0.776 | 0.807 | 0.704 | 0.773 | 0.727 | 0.477 | 0.413 |
| ESM-2 35M (WT-LL) | 0.562 | 0.556 | 0.535 | 0.515 | 0.547 | 0.435 | 0.443 | 0.670 | 0.657 |
| ESM-2 650M (masked PLL) | 0.469 | 0.435 | 0.440 | 0.540 | 0.495 | 0.447 | 0.506 | 0.705 | 0.594 |
| ESM-2 650M (WT-LL) | 0.484 | 0.481 | 0.530 | 0.545 | 0.459 | 0.486 | 0.552 | 0.701 | 0.683 |
| AbLang2 (masked PLL) | 0.447 | 0.457 | 0.476 | 0.554 | 0.294 | 0.319 | 0.548 | 0.498 | 0.545 |
| ProteinMPNN | 0.567 | 0.572 | 0.511 | 0.536 | 0.525 | 0.502 | 0.482 | 0.630 | 0.599 |
| SolubleMPNN | 0.584 | 0.587 | 0.539 | 0.547 | 0.534 | 0.558 | 0.496 | 0.620 | 0.602 |
| TAP_PSH | 0.512 | 0.561 | 0.591 | 0.687 | 0.326 | 0.347 | 0.478 | 0.505 | 0.480 |
| Net Charge | 0.629 | 0.628 | 0.692 | 0.680 | 0.527 | 0.481 | 0.714 | 0.461 | 0.439 |
| Simple_Charge_SAP10 (SCOPe710) | 0.603 | 0.689 | 0.730 | 0.737 | 0.679 | 0.625 | 0.585 | 0.496 | 0.458 |
| ESM-2 650M GDPa1 probe | 0.731 | 0.755 | 0.810 | 0.743 | 0.606 | 0.486 | 0.626 | 0.445 | 0.347 |
| ESM-2 650M Jain probe | 0.616 | 0.676 | 0.630 | 0.627 | 0.602 | 0.463 | 0.678 | 0.437 | 0.388 |
| AbLang2 GDPa1 probe | 0.738 | 0.692 | 0.697 | 0.694 | 0.649 | 0.688 | 0.661 | 0.413 | 0.432 |
| AbLang2 Jain probe | 0.550 | 0.674 | 0.699 | 0.639 | 0.706 | 0.699 | 0.730 | 0.426 | 0.497 |


Key reading: **zero-shot PLM scaling does not rescue Tier-2**: ESM-2 650M masked PLL is .435/.440/.540 on GDPa1_ALL/STRICT/GDPa3 and AbLang2 masked PLL is .457/.476/.554 (Tg32 >5.4 .294), versus ECHO .714/.743/.781; **28/28 paired PLM−ECHO ΔAUROC are negative**. Supervised probes can transfer on matched axes (e.g. ESM-2 650M GDPa1→GDPa3 .743; AbLang2 Jain→VHH FACS .730; ESM-2 650M Ridge PR-Ova→VHH FACS .736) but do not beat ECHO on general multi-flag. ECHO's Tier-1 Titer is near chance while PLM/MPNN predict Titer — the double dissociation is formal (15/15 interaction contrasts >0, all p≤.0104). ECHO remains a **single-frame surface-crowding proxy**; it cannot observe kinetics, transient states, or replace SPR/BLI binding validation.

## Repository map

```text
echo_score.py                 standalone reviewer CLI (--pdb/--buffer/--cdr/--json/--out)
echo/                         frozen core + dependency chain + frozen parameters/prior (SHA-256 locked)
examples/                     abituzumab_fv.pdb, vhh_idx00.pdb, expected_outputs.json, run_smoke_test.py
scripts/01_core_and_calibration/      core, calibration, SCOPe/decoy/perturbation, benchmarks, Fig6 closed loop
scripts/02_main_benchmarks/           final modern baselines, refolding, Tg32 PK, VHH, Davis canonical sign, figures
scripts/03_plm_baselines/             ESM-2 35M zero-shot / supervised OOD benchmark (prior stage)
scripts/04_cpu_audits/                NC-boost: co-crystal audit, independent Fig6 scores, ablation/composites, κ/λ, fixed-budget/Pareto, ABB2 validation, throughput
scripts/05_gpu_audits_and_tables/     GPU final: ESM-2 650M + AbLang2, VHH MPNN, G2 Boltz/OpenMM complexes, G3 4-model ensemble, G4 audits, master Excel builder/validator
REPRODUCE.md                  exact map: Main Figs 1–6, Table 1, Supp Figs S1–S3, Supp Tables S1–S11 → script + input + output
requirements.txt / environment.yml    minimal CPU runtime / conda spec
LICENSE                       MIT (code)
CITATION.cff                  GitHub citation metadata
SHA256SUMS.txt                SHA-256 for every file in this repository
```

## What is *not* in this repository (by design)

- No raw label workbooks, no bulk PDB/model archives, no embeddings/weights (see Zenodo deposit for processed data & generated structures; third-party raw coordinates remain at RCSB PDB under CC0).
- No scratch/debug/timing/probe/SSH/remote orchestration scripts. The full exclusion audit is in the release pack (`excluded_files_audit.csv`); staged copies of historical analysis scripts have host-specific absolute paths replaced by portable placeholders and were **not** used for the clean-room CLI smoke test. The runnable `echo/` + `echo_score.py` path contains **zero** absolute paths and zero network calls.
- The original manuscript-stage workspace is read-only; nothing in `scripts/echo_v63*` or `results/echo_v63*` was modified.

## Reproducibility

See `REPRODUCE.md` for the master map to every main figure panel, Table 1 cell and supplementary table, and for the exact input → script → output chain. Full runtimes/environment are in the Zenodo deposit's `reports/ENV_INVENTORY.json` and `GPU_BOOST_AND_MASTER_REPORT.md`. The two bundled examples are sufficient to verify the frozen scorer; full benchmark reproduction requires the archived processed tables in the Zenodo deposit.

## Citation

If you use ECHO v6.3, please cite: **Le Yu (2026), ECHO v6.3: frozen surface-crowding developability scorer for antibodies and nanobodies, Zenodo, `10.5281/zenodo.25751763`**, this repository, and the associated manuscript. `CITATION.cff` provides structured metadata for GitHub's "Cite this repository" button; the archived deposit is delivered as 19 ZIP chunks (see `README_CHUNKED_UPLOAD.md` inside the record).

## Author & contact

**Le Yu** — Shanghai Jiao Tong University School of Medicine, Pudong Campus, 100 Tianxiong Road, Pudong New Area, Shanghai 201318, China.  
Corresponding e-mail: **biofader@sjtu.edu.cn**

## License & provenance

- **Code:** MIT (`LICENSE`).
- **Processed data and generated structures:** CC-BY-4.0 (see Zenodo deposit `LICENSE_DATA_CC_BY_4.0.txt` and `structures/provenance_and_licensing.csv`).
- **Third-party experimental structures:** RCSB PDB coordinates are CC0 public domain; 9 primary co-crystals are attributed by PDB ID in `structures/provenance_and_licensing.csv`.
- **No experimental labels were used to fit ECHO v6.3.** The frozen core and natural prior were locked before the external blind cohorts were opened; external validation is descriptive (no multiplicity correction).

**Honest boundaries:** expected ECHO score changes after 5-mutant redesign are not validated by zero-shot sequence naturalness (ESM-2 650M/AbLang2 prefer WT; ECHO prefers mutants; naturalness is orthogonal); single-frame proxies cannot observe kinetics/transient states; 4-model ABB2 structural ensemble did not significantly improve Tg32 whole-Fv ranking; Boltz-1 single-sequence complex predictions are uneven and ipilimumab drives the direct-contact signal; OpenMM was minimisation-only (CPU, no CUDA); GDPa3 v3.2 AC-SINS was gated/inaccessible (HTTP 401). Read the reports before quoting numbers.
