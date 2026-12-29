"""ECHO v6.2 Phase 1a: SCOPe 710 natural calibration (PBS_74 HH, primary EM-ASP)."""
from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"]="2"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="2"
import json,math,sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"/"echo_v63")); sys.path.insert(0,str(ROOT/"scripts"/"echo_v4")); sys.path.insert(0,str(ROOT/"scripts"/"echo_v5"))
import echo4_core as e4, echo63_core as e6
from progress_v63 import log
RES=ROOT/"results"/"echo_v63"; CACHE=ROOT/"data_cache"/"echo_v63"/"natural"; RES.mkdir(parents=True,exist_ok=True); CACHE.mkdir(parents=True,exist_ok=True)
PDB_SRC=Path(r"<LOCAL_PATH>/dsh\work\phase0_rem_polyreactivity\data\scope_1242\pdb"); MANIFEST=ROOT/"results"/"echo_ncs"/"natural_soluble_manifest.csv"; PRIOR_PATH=RES/"natural_prior_v63.json"; _PRIOR=None
def _load(row): return e4.load_structure(PDB_SRC/f"{str(row['pdb']).upper()}.pdb",chain_ids=[str(row["chain"])],domain_chain=str(row["chain"]),domain_seq=str(row["sequence"]))
def exposure_worker(row):
    sid=str(row["sid"]); p=CACHE/f"{sid}.npz"
    try:
        st=_load(row); ex=e6.exposure_v61(st); ps=e6.protonation_v61(st,7.4,.15,298.15,False,ex,"HH"); c=e6.channels_v61(st,7.4,ps); s=ex["s_surf"]
        np.savez_compressed(p,s=s,s65=ex["s_bur65"],is_dis=ex["is_disulfide"],sw=float(s.sum()),sum_c=s@c,sum_cc=(c.T*s)@c)
        return {"sid":sid,"status":"ok"}
    except Exception as exc: return {"sid":sid,"status":"error","error":f"{type(exc).__name__}: {exc}"}
def init_worker(path):
    global _PRIOR; _PRIOR=json.loads(Path(path).read_text(encoding="utf-8"))
def fields_worker(row):
    sid=str(row["sid"])
    try:
        st=_load(row); ex=e6.exposure_v61(st); f=e6.v63_fields(st,_PRIOR,env="PBS_74",cap_c_term=False,prot_mode="HH",expo=ex)
        out={"sid":sid,"status":"ok"}
        for c in e6.PHASES: out["stick_"+c]=float(f["stick_"+c]); out["Psi_"+c+"_hot"]=float(f["Psi_"+c+"_hot"])
        for k in ["sigma_prot_hot","net_charge","mu_bar_anion"]: out[k]=float(f[k]); out["h_EM_mean"]=float(np.mean(f["h_EM"])); out["h_ww_mean"]=float(np.mean(f["h_ww"]))
        out["tr_iters"]=int(f["tr_iters"]); out["tr_converged"]=bool(f["tr_converged"]); out["Neff_median"]=float(np.nanmedian(f["Neff"])); out["max_w"]=float(f["max_w"])
        return out
    except Exception as exc: return {"sid":sid,"status":"error","error":f"{type(exc).__name__}: {exc}"}
def run(workers=4):
    t0=time.time(); man=pd.read_csv(MANIFEST); rows=man.to_dict("records"); log(f"Phase1 v63 natural: {len(man)} SCOPe domains; R=7.5 dr=2.0, EM-ASP primary, HH", "phase1")
    todo=[r for r in rows if not (CACHE/f"{r['sid']}.npz").exists()]; res=[]
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i,f in enumerate(as_completed([ex.submit(exposure_worker,r) for r in todo]),1):
                res.append(f.result())
                if i%200==0: log(f"v63 exposure {i}/{len(todo)}","phase1")
    sw=0.; sc=np.zeros(6); scc=np.zeros((6,6)); n_ok=0
    for r in rows:
        p=CACHE/f"{r['sid']}.npz"
        if not p.exists(): continue
        z=np.load(p); sw+=float(z["sw"]); sc+=z["sum_c"]; scc+=z["sum_cc"]; n_ok+=1
    mu=sc/sw; Sig=scc/sw-np.outer(mu,mu); Sig=0.5*(Sig+Sig.T); ev,evec=np.linalg.eigh(Sig); Sig=(evec*np.clip(ev,0,None))@evec.T; Sig=0.5*(Sig+Sig.T)
    prior={"schema":"echo_v63.natural_prior.v1","generated_utc":datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),"n_domains":int(n_ok),"n_pdb":int(man.pdb.nunique()),"mu_prot":mu.tolist(),"Sigma_prot":Sig.tolist(),"channel_names":["hyd","aro","don","acc","pos","neg"],"M_PHYS":e6.M_PHYS.tolist(),"environment":"PBS_74 pH7.4 I0.15 T298.15 HH cap_c_term=False","constants":{"R_foot":7.5,"dr":2.0,"A_bur_patch":640.0,"tau":1.0,"kappa_surf":14.0,"kappa_bur":6.5,"self_mode":"patch_to_patch"}}
    tmp=RES/"_natural_prior_partial.json"; tmp.write_text(json.dumps(prior,indent=2),encoding="utf-8"); log(f"v63 natural moments: n={n_ok}, sw={sw:.1f}, mu={np.round(mu,3).tolist()}","phase1")
    global _PRIOR; _PRIOR=prior; frows=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=init_worker,initargs=(str(tmp),)) as ex:
        for i,f in enumerate(as_completed([ex.submit(fields_worker,r) for r in rows]),1):
            frows.append(f.result())
            if i%200==0: log(f"v63 fields {i}/{len(rows)}","phase1")
    df=pd.DataFrame([x for x in frows if x.get("status")=="ok"]).merge(man[["sid","pdb","chain","length","resolution_A"]],on="sid",how="left")
    prior["phase_reference"]={}
    for c in e6.PHASES:
        v=df["stick_"+c].to_numpy(float); ref={"mean":float(v.mean()),"sd":float(v.std(ddof=1)),"p50":float(np.percentile(v,50)),"p75":float(np.percentile(v,75)),"p90":float(np.percentile(v,90)),"p95":float(np.percentile(v,95)),"n":len(v)}; prior["phase_reference"][c]=ref; df["R_"+c]=(v-ref["mean"])/ref["sd"]
    for sn,cols in e6.SETS.items():
        rc=np.column_stack([df["R_"+c] for c in cols]); df[f"R_LSE_{sn}_nat"]=np.log(np.exp(rc).mean(axis=1)); H=np.logaddexp(0.0,rc).sum(axis=1); df[f"H_NO_{sn}_nat"]=H; df[f"P_fail_{sn}_nat"]=-np.expm1(-H)
    sg=df.sigma_prot_hot.to_numpy(float); prior["sigma_prot_hot"]={"mean":float(sg.mean()),"sd":float(sg.std(ddof=1)),"median":float(np.median(sg)),"percentiles":{str(p):float(np.percentile(sg,p)) for p in [1,5,25,50,75,90,95,99]},"frac_below_sigma_crit":float((sg<e6.SIGMA_CRIT).mean()),"n_above":int((sg>=e6.SIGMA_CRIT).sum())}
    prior["size_invariance"]={col:float(spearmanr(df[col],df.length).statistic) for col in ["sigma_prot_hot","R_LSE_A_nat","H_NO_A_nat","R_LSE_B_nat","H_NO_B_nat","R_LSE_C_nat","H_NO_C_nat"]+["R_"+c for c in e6.PHASES]}
    for sn in ["A","B","C"]:
        prior[f"R_LSE_{sn}_nat"]={"mean":float(df[f"R_LSE_{sn}_nat"].mean()),"sd":float(df[f"R_LSE_{sn}_nat"].std(ddof=1)),"p90":float(np.percentile(df[f"R_LSE_{sn}_nat"],90))}
        prior[f"H_NO_{sn}_nat"]={"mean":float(df[f"H_NO_{sn}_nat"].mean()),"sd":float(df[f"H_NO_{sn}_nat"].std(ddof=1)),"p90":float(np.percentile(df[f"H_NO_{sn}_nat"],90))}
    si=prior["size_invariance"]; ss=prior["sigma_prot_hot"]; g4=bool(len(df)==710 and ss["frac_below_sigma_crit"]>=.95 and .30<=ss["median"]<=2.50 and abs(si["sigma_prot_hot"])<.25 and abs(si["R_LSE_A_nat"])<.25 and abs(si["H_NO_A_nat"])<.25)
    prior["gate4_pass"]=g4; df.to_csv(RES/"natural_soluble_v63.csv",index=False)
    if tmp.exists(): tmp.unlink()
    PRIOR_PATH.write_text(json.dumps(prior,indent=2),encoding="utf-8")
    log(f"v63 natural DONE n={len(df)} err={len(frows)-len(df)} sigma median={ss['median']:.3f} frac<crit={ss['frac_below_sigma_crit']:.3f} rho(sig,len)={si['sigma_prot_hot']:+.3f} rho(LSE_A,len)={si['R_LSE_A_nat']:+.3f} rho(H_NO_A,len)={si['H_NO_A_nat']:+.3f} gate4={g4} wall={time.time()-t0:.1f}s","phase1")
    print(json.dumps({"n":len(df),"sigma":ss,"size":si,"gate4":g4},indent=1))
    return prior,df
if __name__=="__main__": run(4)
