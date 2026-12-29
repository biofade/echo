"""ECHO v6.1 synthetic 50-1300 aa shell + solid-globule curve."""
import os
os.environ["OMP_NUM_THREADS"]="2"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="2"
import json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/"scripts"/"echo_v63")); sys.path.insert(0,str(ROOT/"scripts"/"echo_v5")); sys.path.insert(0,str(ROOT/"scripts"/"echo_v4"))
import echo63_core as e6, phase0_v5_unit_tests as p5
from progress_v63 import log
RES=ROOT/"results"/"echo_v63"; prior=json.loads((RES/"natural_prior_v63.json").read_text(encoding="utf-8")); rng=np.random.default_rng(20261229); rows=[]; t0=time.time()
for kind in ["shell","globule"]:
    for N in [50,100,200,400,800,1300]:
        for rep in range(2):
            pts=p5._sphere(N,rng) if kind=="shell" else p5._make_globule(N,rng); aa=p5._shell_aa(N,rng); st=p5._shell_builder(pts,aa); ex=e6.exposure_v63(st); f=e6.v63_fields(st,prior,env="PBS_74",cap_c_term=False,prot_mode="HH",expo=ex)
            rows.append({"kind":kind,"N":N,"rep":rep,"sigma_prot_hot":f["sigma_prot_hot"],"Psi_prot":f["Psi_prot_em_hot"],"Psi_anion":f["Psi_anion_hot"],"Psi_hyd_em":f["Psi_hyd_em_hot"],"rowsum_mean":float(f["rowsum"].mean()),"Neff_median":float(np.nanmedian(f["Neff"])),"max_w":f["max_w"]})
            print(kind,N,rep,round(f["sigma_prot_hot"],3),flush=True)
pd.DataFrame(rows).to_csv(RES/"fig1_size_curve_v63.csv",index=False); log(f"v63 size curve DONE {len(rows)} rows wall={time.time()-t0:.1f}s","phase1")
