import json
from pathlib import Path
import pandas as pd
import numpy as np

R = Path("results")
d = json.loads((R / "echo_v63_blind/phase1_summary.json").read_text(encoding="utf-8"))
print("overlap_counts:", json.dumps(d["overlap_counts"], indent=1)[:1500])
print("definitions.multi_flag:", json.dumps(d["definitions"].get("multi_flag"), indent=1)[:1200])
print("tier1_boundary:", json.dumps(d["tier1_boundary"], indent=1)[:1200])
print("definitions.statistics:", json.dumps(d["definitions"].get("statistics"), indent=1)[:1200])
print("definitions.sign:", json.dumps(d["definitions"].get("sign_convention"), indent=1)[:800])
print("definitions.baselines:", json.dumps(d["definitions"].get("baselines"), indent=1)[:800])
print("provenance:", json.dumps(d["provenance"], indent=1)[:2000])
print("caveats:", d["caveats"])

# score tables
g1 = pd.read_csv(R / "echo_v63_blind/phase1_gdpa1_scores.csv", low_memory=False)
g3 = pd.read_csv(R / "echo_v63_blind/phase1_gdpa3_scores.csv", low_memory=False)
j = pd.read_csv(R / "echo_v63/phase2_jain137_v63.csv", low_memory=False)
print("\nrows", len(g1), len(g3), len(j))
for nm, df in [("g1", g1), ("g3", g3), ("j", j)]:
    print(nm, "status" in df.columns, df["status"].value_counts(dropna=False).to_dict() if "status" in df.columns else "no status")
print("g1 strict_unseen:", g1["strict_unseen"].value_counts(dropna=False).to_dict(), "has_pdb", g1["has_pdb"].value_counts(dropna=False).to_dict())
print("g3 strict_unseen:", g3["strict_unseen"].value_counts(dropna=False).to_dict())
print("g1 multi_flag", g1["multi_flag"].value_counts(dropna=False).to_dict(), "n_flags", g1["n_flags"].value_counts(dropna=False).to_dict())
print("g3 multi_flag", g3["multi_flag"].value_counts(dropna=False).to_dict(), "n_flags", g3["n_flags"].value_counts(dropna=False).to_dict())
print("j multi_flag", j["multi_flag"].value_counts(dropna=False).to_dict(), "n_flags", j["n_flags"].value_counts(dropna=False).to_dict())
print("j cdr_available", j["cdr_available"].value_counts(dropna=False).to_dict())

# label availability
lab1 = ["PR_Ova", "PR_CHO", "HIC", "SMAC", "AC-SINS_pH6.0", "AC-SINS_pH7.4", "Tm2", "Titer"]
print("\ng1 label nonnull:", {c: int(g1[c].notna().sum()) for c in lab1})
print("g3 label nonnull:", {c: int(g3[c].notna().sum()) for c in lab1 if c in g3})
jlab = ["PSR", "BVP", "CIC", "AC_SINS", "HIC", "ELISA", "SMAC"]
print("j label nonnull:", {c: int(j[c].notna().sum()) for c in jlab if c in j})

# jain PDB & model_file
print("\nj model_file head:", j["model_file"].head(3).tolist())
print("j antibody head:", j["antibody"].head(3).tolist())
print("g1 pdb_path head:", g1["pdb_path"].head(3).tolist(), "pdb_name", g1["pdb_name"].head(3).tolist())
print("g3 pdb_path head:", g3["pdb_path"].head(3).tolist(), "pdb_name", g3["pdb_name"].head(3).tolist())
print("g3 key/antibody_name:", g3[["antibody_id", "antibody_name", "key", "pdb_name", "has_pdb"]].head(5).to_string())

# gdpa3 raw labels
raw3 = pd.read_csv("data_cache/echo_v63_blind/github/mads_capstone_mAb_machine/data/test_data/cleaned_holdout_data.csv", nrows=5)
print("\ncleaned_holdout cols:", list(raw3.columns))
for c in ["binder", "Tm2", "Titer", "HIC", "PR_Ova", "PR_CHO", "SMAC", "AC-SINS_pH6.0", "AC-SINS_pH7.4"]:
    if c in raw3.columns: print("  raw3", c, raw3[c].tolist())
seqs = pd.read_csv("data_cache/echo_v63_blind/github/mads_capstone_mAb_machine/data/test_data/heldout-set-sequences.csv", nrows=5) if Path("data_cache/echo_v63_blind/github/mads_capstone_mAb_machine/data/test_data/heldout-set-sequences.csv").exists() else None
print("\nheldout-set-sequences:", None if seqs is None else list(seqs.columns))
if seqs is not None: print(seqs.head(3).to_string())
import os
for root, dirs, files in os.walk("data_cache/echo_v63_blind/github/mads_capstone_mAb_machine/data/test_data"):
    print(root, files[:20])
