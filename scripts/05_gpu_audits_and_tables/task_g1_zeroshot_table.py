"""G1 tidy zero-shot score table (for downstream G4 joins).

Merges ESM-2 650M strict masked PLL / WT LL and AbLang2 paired strict masked PLL / WT LL
with ECHO, labels, baseline MPNN/Sol (including newly filled VHH MPNN/Sol), and ESM-2 35M
zero-shot LL into a single tidy table covering all 708 cohort antibodies + 40 Fig6 refolds.

Writes results/echo_v63_gpu_final/task_g1_plm_zeroshot_scores.csv
All PLM values are per-residue mean log-likelihood (NOT sums); higher = more natural;
risk orientation = -value. Join key: row_id (cohort::antibody_id); cohort+antibody_id also unique.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task_g1_common as C


def main():
    h0 = C.assert_core("start")
    rows = C.load_rows(include_fig6=True)
    esm = pd.read_csv(C.OUT / "task_g1_esm650_per_antibody.csv")
    abl = pd.read_csv(C.OUT / "task_g1_ablang2_per_antibody.csv")
    vm = pd.read_csv(C.OUT / "task_g1_vhh_mpnn.csv")
    assert len(esm) == len(rows) == len(abl), (len(esm), len(rows), len(abl))
    assert (esm.row_id.values == rows.row_id.values).all()
    assert (abl.row_id.values == rows.row_id.values).all()
    df = rows.copy()
    for c in esm.columns:
        if c not in ("cohort", "row_id", "antibody_id", "state"):
            df[c] = esm[c].values
    for c in abl.columns:
        if c not in ("cohort", "row_id", "antibody_id", "state"):
            df[c] = abl[c].values
    # VHH MPNN/Sol fill for the 204 scored VHH rows
    vmap = vm.set_index("vhh_id")
    isv = df.cohort.isin(["VHH_index48", "VHH_library160"])
    for c, src in [("MPNN_LL_mean", "MPNN_LL_mean"), ("SolMPNN_LL_mean", "SolMPNN_LL_mean"),
                   ("MPNN_LL_cdr_mean", "MPNN_LL_cdr_mean"), ("SolMPNN_LL_cdr_mean", "SolMPNN_LL_cdr_mean"),
                   ("MPNN_LL_H_mean", "MPNN_LL_H_mean"), ("SolMPNN_LL_H_mean", "SolMPNN_LL_H_mean")]:
        df.loc[isv, c] = df.loc[isv, "antibody_id"].map(vmap[src])
    keep = ["cohort", "row_id", "antibody_id", "state", "antibody_name",
            "sequence_VH", "sequence_VL", "len_VH", "len_VL", "strict_unseen", "lc_subtype"]
    keep += ["ESM650_masked_PLL_H", "ESM650_masked_PLL_L", "ESM650_masked_PLL_mean",
             "ESM650_masked_PLL_residue_weighted", "ESM650_WT_LL_H", "ESM650_WT_LL_L",
             "ESM650_WT_LL_mean", "ESM650_WT_LL_residue_weighted",
             "AbLang2_masked_PLL_paired", "AbLang2_masked_PLL_VH", "AbLang2_masked_PLL_VL",
             "AbLang2_masked_PLL_mean", "AbLang2_masked_PLL_residue_weighted",
             "AbLang2_WT_LL_paired", "AbLang2_WT_LL_VH", "AbLang2_WT_LL_VL",
             "AbLang2_WT_LL_mean", "AbLang2_WT_LL_residue_weighted",
             "ESM2_35M_LL_mean", "ESM2_35M_LL_residue_weighted"]
    keep += ["multi_flag", "label_binary", "rapid_cl_gt_5.4", "rapid_cl_gt_7.68", "cl_ml_day_kg", "t12_h",
             "biorep_average", "tier1_low_Tm2", "tier1_low_Titer", "PR_Ova",
             "echo_whole_R_LSE_A", "echo_cdr_R_LSE_A", "echo_PBS74_whole_R_LSE_A", "echo_PBS74_cdr_R_LSE_A",
             "echo_ACSINS_whole_R_LSE_A", "echo_ACSINS_cdr_R_LSE_A", "echo_HIC_whole_R_LSE_A", "echo_HIC_cdr_R_LSE_A",
             "TAP_PSH", "MPNN_LL_mean", "SolMPNN_LL_mean", "MPNN_LL_cdr_mean", "SolMPNN_LL_cdr_mean",
             "net_charge_pH74", "pI", "GRAVY", "SAP_R5"]
    out = df[[c for c in keep if c in df.columns]].copy()
    out.to_csv(C.OUT / "task_g1_plm_zeroshot_scores.csv", index=False, float_format="%.8g")
    msg = (f"G1 tidy zero-shot table written rows={len(out)} cols={len(out.columns)}; "
           f"ESM650 mPLL finite={int(out['ESM650_masked_PLL_mean'].notna().sum())}; "
           f"AbLang2 mPLL finite={int(out['AbLang2_masked_PLL_mean'].notna().sum())}")
    C.log(msg)
    C.assert_core("end")
    print("WROTE", C.OUT / "task_g1_plm_zeroshot_scores.csv", out.shape)


if __name__ == "__main__":
    main()
