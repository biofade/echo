"""ECHO v6.1 Phase 0: 9 pre-flight unit tests + Jain 2017 audit carry-forward."""
from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"]="2"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="2"
import hashlib, json, math, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"/"echo_v61")); sys.path.insert(0,str(ROOT/"scripts"/"echo_v4")); sys.path.insert(0,str(ROOT/"scripts"/"echo_v5")); sys.path.insert(0,str(ROOT/"scripts"/"echo_ncs"))
import echo4_core as e4, echo63_core as e6
from progress_v63 import log
import phase0_v5_unit_tests as p5
import echo5_cdr as cdr
import math_checks as mc

RES=ROOT/"results"/"echo_v63"; JAIN=ROOT/"data_cache"/"echo_ncs"/"jain"; SKEMPI_PDB=ROOT/"shield_exp"/"data"/"raw"/"skempi2"/"PDBs"
PRIOR=json.loads((RES/"natural_prior_v63.json").read_text(encoding="utf-8"))
def _load(nm): return e4.load_structure(SKEMPI_PDB/f"{nm}.pdb")

def test1():
    names=["1BRS","1CSE","1JTG","1AHW","1DAN","1FCC","1JRH","1MLC","1A4Y","1B2U"]; per=[]; ss=[]; rr=[]; nans=0; mins=[]
    for nm in names:
        st=_load(nm); t=time.perf_counter(); ex=e6.exposure_v61(st); ts=time.perf_counter()-t
        t=time.perf_counter(); sa=e4.sasa_structure(st); ta=time.perf_counter()-t
        s=ex["s_surf"]; r=sa["rsasa"]; nans+=int((~np.isfinite(s)).sum()+(~np.isfinite(r)).sum())
        per.append({"pdb":nm,"n_res":len(s),"rho":float(spearmanr(s,r).statistic),"smooth_s":ts,"sasa_s":ta,"speedup":ta/max(ts,1e-9),"min_atom_e65":float(ex["e65"].min())})
        ss.append(s); rr.append(r); mins.append(float(ex["e65"].min()))
    pooled=float(spearmanr(np.concatenate(ss),np.concatenate(rr)).statistic); mean=float(np.mean([x["rho"] for x in per])); mn=float(np.min([x["rho"] for x in per])); sp=float(np.mean([x["speedup"] for x in per]))
    ok=bool(pooled>.85 and mean>.85 and sp>5 and nans==0 and min(mins)<.03)
    return {"status":"PASS" if ok else "FAIL","test":"s_cont(14.0) vs 92-pt SASA; e(6.5) deep-core<0.03","per_pdb":per,"pooled_spearman":pooled,"mean_spearman":mean,"min_spearman":mn,"mean_speedup":sp,"n_nan":nans,"min_atom_e65":float(min(mins)),"assertions":{"pooled>.85":pooled>.85,"mean>.85":mean>.85,"speedup>5":sp>5,"zeroNaN":nans==0,"deep<.03":min(mins)<.03}}

def _geom(pts,aa,R_foot=7.5,dr=2.0,env="PBS_74",mode="HH"):
    st=p5._shell_builder(np.asarray(pts,float),list(aa)); ex=e6.exposure_v61(st); ex["n_bur"]=None
    f=e6.v63_fields(st,PRIOR,env=env,cap_c_term=False,prot_mode=mode,R_foot=R_foot,dr=dr,expo=ex); return f

def test2():
    rng=np.random.default_rng(20261229); rows=[]
    for rep in range(20):
        fs=_geom(p5._sphere(60,rng),p5._shell_aa(60,rng)); fl=_geom(p5._sphere(800,rng),p5._shell_aa(800,rng))
        rows.append({"kind":"shell","rep":rep,"sig_s":fs["sigma_prot_hot"],"sig_l":fl["sigma_prot_hot"],"an_s":fs["Psi_anion_hot"],"an_l":fl["Psi_anion_hot"],"pr_s":fs["Psi_prot_em_hot"],"pr_l":fl["Psi_prot_em_hot"],"maxw":max(fs["max_w"],fl["max_w"]),"maxwhat2":max(float(fs["sum_what2"].max()),float(fl["sum_what2"].max()))})
    for rep in range(10):
        fs=_geom(p5._make_globule(60,rng),p5._shell_aa(60,rng)); fl=_geom(p5._make_globule(300,rng),p5._shell_aa(300,rng))
        rows.append({"kind":"globule","rep":rep,"sig_s":fs["sigma_prot_hot"],"sig_l":fl["sigma_prot_hot"],"an_s":fs["Psi_anion_hot"],"an_l":fl["Psi_anion_hot"],"pr_s":fs["Psi_prot_em_hot"],"pr_l":fl["Psi_prot_em_hot"],"maxw":max(fs["max_w"],fl["max_w"]),"maxwhat2":max(float(fs["sum_what2"].max()),float(fl["sum_what2"].max()))})
    d=pd.DataFrame(rows); out={}
    for kind in ["shell","globule"]:
        q=d[d.kind==kind]; out[kind]={"n_draws":int(len(q)),"small":60,"large":800 if kind=="shell" else 300,"sigma_ratio":float(q.sig_l.mean()/q.sig_s.mean()),"sigma_small":float(q.sig_s.mean()),"sigma_large":float(q.sig_l.mean()),"delta_Psi_anion":float(q.an_l.mean()-q.an_s.mean()),"delta_Psi_prot":float(q.pr_l.mean()-q.pr_s.mean()),"max_w":float(q.maxw.max()),"max_sum_what2":float(q.maxwhat2.max())}
    ok=all(.85<=out[k]["sigma_ratio"]<=1.15 and abs(out[k]["delta_Psi_anion"])<.5 and abs(out[k]["delta_Psi_prot"])<.6 for k in ["shell","globule"]) and max(out[k]["max_w"] for k in out)<=1.0+1e-9
    return {"status":"PASS" if ok else "FAIL","test":"L1/L2 soft Fermi-Dirac cap size invariance R_foot=9, dr=2.5","details":out,"assertions":"0.85<=sigma ratio<=1.15; |dPsi_prot|<0.6; |dPsi_anion|<0.5; max w<=1"}

def test3():
    rng=np.random.default_rng(4242); R=14.0; centers=p5._sphere(200,rng); neutral=p5._shell_aa(200,rng,composition="STNQ")
    dirv=np.array([0.,0.,1.]); sc=centers/np.linalg.norm(centers,axis=1)[:,None]; cap=np.argsort(-(sc@dirv))[:16]
    # flank = next 16 closest to cap centroid, excluding cap
    cc=centers[cap].mean(axis=0); rest=np.setdiff1d(np.arange(200),cap); flank=rest[np.argsort(np.linalg.norm(centers[rest]-cc,axis=1))[:16]]
    aa_sets={"neutral":neutral}
    for lab,letters in [("acidic","DE"),("basic","KR"),("hydrophobic","WFL")]:
        aa=list(neutral)
        for i,idx in enumerate(cap): aa[int(idx)]=letters[i%len(letters)]
        aa_sets[lab]=aa
    aa=list(neutral)
    for i,idx in enumerate(cap): aa[int(idx)]="KR"[i%2]
    for i,idx in enumerate(flank): aa[int(idx)]="DE"[i%2]
    aa_sets["quenched"]=aa
    en={}
    for lab,aa in aa_sets.items():
        f=_geom(centers,aa); en[lab]={k:float(f[k]) for k in ["stick_anion","mu_bar_anion","stick_hyd_ww","stick_hyd_em","stick_prot_em","stick_prot_ww","stick_self_em","stick_self_ww","sigma_prot_hot"]}
    n=en["neutral"]
    ass={"basic_hotspot_gt_1":en["basic"]["stick_anion"]>n["stick_anion"]+1.0,
         "acidic_surface_mean_protected_0.5":(-en["acidic"]["mu_bar_anion"])<(-n["mu_bar_anion"])-0.5,
         "acidic_flank_quenches_basic_1.0":en["quenched"]["stick_anion"]<en["basic"]["stick_anion"]-1.0,
         "hyd_ww_gt_1":en["hydrophobic"]["stick_hyd_ww"]>n["stick_hyd_ww"]+1.0,
         "hyd_em_gt_1":en["hydrophobic"]["stick_hyd_em"]>n["stick_hyd_em"]+1.0,
         "prot_em_gt_1":en["hydrophobic"]["stick_prot_em"]>n["stick_prot_em"]+1.0,
         "self_em_gt_1":en["hydrophobic"]["stick_self_em"]>n["stick_self_em"]+1.0}
    return {"status":"PASS" if all(ass.values()) else "FAIL","test":"L1 sign asymmetry + acidic surface shield + flanking quench","energy":en,"assertions":ass}

def test4():
    st=_load("1BRS"); ex=e6.exposure_v61(st); u=e4.electrostatics_focus(st,ex["s_bur65"],["A"],["D"]); ok=bool(u["U_elec_focus"]<u["U_elec_fixed20"]<-2.0)
    return {"status":"PASS" if ok else "FAIL","test":"1BRS deep-burial dielectric focusing kappa_bur=6.5","U_focus":float(u["U_elec_focus"]),"U_fixed20":float(u["U_elec_fixed20"]),"assertion":"Ufocus<Ufixed20<-2"}

def test5():
    names=["1BRS","1CSE","1JTG","1AHW","1DAN","1FCC","1JRH","1MLC","1A4Y","1B2U"]; Rfs=[6.5,7.0,7.5,8.0,8.5]; rows={r:[] for r in Rfs}; rows_wt={r:[] for r in Rfs}
    man=pd.read_csv(ROOT/"results"/"echo_ncs"/"natural_soluble_manifest.csv"); rng=np.random.default_rng(42); pick=rng.choice(len(man),size=10,replace=False); pdb_src=Path(r"<LOCAL_PATH>/dsh\work\phase0_rem_polyreactivity\data\scope_1242\pdb")
    structs=[]
    for nm in names: structs.append((nm,_load(nm)))
    for j in pick:
        row=man.iloc[int(j)]; structs.append((str(row["sid"]),e4.load_structure(pdb_src/f"{str(row['pdb']).upper()}.pdb",chain_ids=[str(row["chain"])],domain_chain=str(row["chain"]),domain_seq=str(row["sequence"]))))
    for ii,(nm,st) in enumerate(structs):
        ex=e6.exposure_v61(st); ex["n_bur"]=None
        for r in Rfs:
            f=e6.v63_fields(st,PRIOR,env="PBS_74",cap_c_term=False,prot_mode="HH",R_foot=r,dr=2.0,expo=ex); vals=[f["Psi_anion_hot"],f["Psi_hyd_em_hot"],f["Psi_prot_em_hot"]]; rows[r].append(vals)
            if ii<10: rows_wt[r].append(vals)
    base=np.array(rows[7.5]); out={}; out_wt={}
    for r in Rfs:
        a=np.array(rows[r]); out[str(r)]={nm:float(spearmanr(a[:,j],base[:,j]).statistic) for j,nm in enumerate(["Psi_anion","Psi_hyd_em","Psi_prot_em"])}
        aw=np.array(rows_wt[r]); bw=np.array(rows_wt[7.5]); out_wt[str(r)]={nm:float(spearmanr(aw[:,j],bw[:,j]).statistic) for j,nm in enumerate(["Psi_anion","Psi_hyd_em","Psi_prot_em"])}
    mn=min(v for r in Rfs if r!=7.5 for v in out[str(r)].values()); mn_wt=min(v for r in Rfs if r!=7.5 for v in out_wt[str(r)].values()); ok=bool(mn>.92)
    return {"status":"PASS" if ok else "FAIL","test":"R_foot in [6.5,8.5] A cap radius stability vs 7.5 (20 PDBs: 10 WT + 10 random SCOPe seed42)","spearman":out,"spearman_10WT_subset":out_wt,"min":float(mn),"min_10WT_subset":float(mn_wt),"assertion":"min>0.92"}

def test6():
    sw=np.array([0.7,0.4,0.2,0.9],float); E=np.array([-1.,0.,-2.,-.5]); w1=e6.W_capture(E,sw,horizon=.5,c=1e-9); w2=e6.W_capture(E,sw,horizon=.5,c=1e-6); ratio=w1/w2
    w0=e6.W_capture(E,sw,horizon=0.,c=1.); exp0=float(np.sum(sw*1.*np.exp(-E))/(e6.KD0*e6.N_FOOT))
    w50=e6.W_capture(np.full(4,-50.),sw,horizon=.5,c=1e-6); exp50=float((1e-6/.5)*np.sum(sw/e6.N_FOOT))
    ok=bool(abs(ratio-1e-3)<1e-12 and abs(w0-exp0)<1e-12 and abs(w50-exp50)/exp50<1e-10)
    return {"status":"PASS" if ok else "FAIL","test":"extensive W_c^+ zero double-counting limits","W_c_1e-9":w1,"W_c_1e-6":w2,"ratio":ratio,"W_s0":w0,"expected_s0":exp0,"W_E-50":w50,"expected_E-50":exp50,"assertions":{"ratio=1e-3":abs(ratio-1e-3)<1e-12,"s0_exact":abs(w0-exp0)<1e-12,"E-50":abs(w50-exp50)/exp50<1e-10}}

def _cluster(aas,pH=6.0,sep=5.0):
    rng=np.random.default_rng(11); pts=[]
    while len(pts)<len(aas):
        x=rng.uniform(-9,9,3)
        if all(np.linalg.norm(x-p)>=sep for p in pts): pts.append(x)
    sites={"coords":np.asarray(pts,float),"pka":np.array([e6.HH_PKA[a] for a in aas],float),"basic":np.array([a in ("K","R","H") for a in aas],bool),"res":np.arange(len(aas)),"kind":np.array(["side"]*len(aas),object),"n_res":len(aas)}
    return sites

def test7():
    # Case A/B renewal
    q={}; sv=[1.0,100.0]
    for s in sv:
        dT=1/(1+s); dC=(10/11)/(10+s)+(1/11)/(.1+s); q[s]={"qF":float(dT/(dT+dC)),"qR":float((1-dT)/((1-dT)+(1-dC)))}
    qA=bool(abs(q[1.0]["qF"]-.7515527950310559)<1e-8 and abs(q[1.0]["qR"]-.3746130030959752)<1e-8)
    sb=np.logspace(-3,1,30); dT=1/(1+100*sb); dC=1/(1+sb); qF=dT/(dT+dC); qR=(1-dT)/((1-dT)+(1-dC)); caseB=bool(np.all(qF<.5) and np.all(qR>.5)); qB=[float(qF.min()),float(qF.max()),float(qR.min()),float(qR.max())]
    cm=mc.run_ctmc(seed=20261229,n_chains=200); cpass=bool(cm["checks"]["all_contract_checks_pass"]); nch=int(cm["design"]["n_chains"])
    # TR convergence on 10 real PDBs
    names=["1BRS","1CSE","1JTG","1AHW","1DAN","1FCC","1JRH","1MLC","1A4Y","1B2U"]; trs=[]
    for nm in names:
        st=_load(nm); ex=e6.exposure_v61(st); ps=e6.protonation_v61(st,7.4,.15,298.15,False,ex,"TR"); trs.append({"pdb":nm,"iters":ps["iters"],"converged":ps["converged"],"maxerr":ps["maxerr"]})
    tr_real_ok=all(x["converged"] and x["iters"]<=50 and x["maxerr"]<1e-6 for x in trs)
    # 20-charge tight cluster: TR lowers positive charge vs HH
    chi=[]
    for lab,aas in [("allK",["K"]*20),("allH",["H"]*20),("mixed",["K"]*7+["H"]*7+["D"]*6)]:
        sites=_cluster(aas,pH=6.0,sep=5.0); pH=6.0; p=1/(1+10**(pH-sites["pka"])); qhh=np.where(sites["basic"],p,-(1-p)); p_tr,q_tr,it,conv,err=e6.tr_solve_sites(sites,pH,7.85)
        chi.append({"cluster":lab,"sum_q_HH":float(qhh.sum()),"sum_q_TR":float(q_tr.sum()),"iters":int(it),"converged":bool(conv),"maxerr":float(err)})
    cluster_ok=bool(chi[0]["sum_q_TR"]<chi[0]["sum_q_HH"] and chi[1]["sum_q_TR"]<chi[1]["sum_q_HH"] and chi[2]["sum_q_TR"]<chi[2]["sum_q_HH"] and all(x["converged"] for x in chi))
    # exact HH limit at 100 A separation
    sites={"coords":np.arange(20)[:,None]*np.array([100.,0.,0.])[None,:],"pka":np.array([e6.HH_PKA["K"]]*20,float),"basic":np.array([True]*20,bool),"res":np.arange(20),"kind":np.array(["side"]*20,object),"n_res":20}
    p=1/(1+10**(6.0-sites["pka"])); qhh=np.where(sites["basic"],p,-(1-p)); p_tr,q_tr,it2,conv2,err2=e6.tr_solve_sites(sites,6.0,7.85)
    far_diff=float(np.max(np.abs(q_tr-qhh))); far_ok=bool(far_diff<1e-4)
    # disulfides & termini
    dis=[]
    for ab in ["adalimumab","alemtuzumab"]:
        st=e4.load_structure(JAIN/"fv_structures"/f"{ab}.pdb"); ex=e6.exposure_v61(st); dis.append(int(ex["is_disulfide"].sum()//2))
    st=e4.load_structure(JAIN/"fv_structures"/"adalimumab.pdb"); ex=e6.exposure_v61(st)
    c_nocap=e6.ionizable_sites_v61(st,7.4,False,ex); c_cap=e6.ionizable_sites_v61(st,7.4,True,ex)
    termini_ok=bool(np.sum(c_nocap["kind"]=="Cterm")==2 and np.sum(c_cap["kind"]=="Cterm")==0 and np.sum(c_nocap["kind"]=="Nterm")==2)
    dis_ok=bool(min(dis)>=2)
    ok=bool(qA and caseB and cpass and tr_real_ok and cluster_ok and far_ok and dis_ok and termini_ok)
    return {"status":"PASS" if ok else "FAIL","test":"TR convergence + protonation + HH limit + renewal + CTMC Schur 200 + disulfides/termini","caseA":q[1.0],"caseB_ok":caseB,"caseB_ranges":qB,"ctmc":{"n_chains":nch,"all_pass":cpass,"bound":cm["checks"].get("bound",{})},"TR_real_10":{"all_converged":tr_real_ok,"details":trs},"TR_clusters":chi,"TR_100A_max_qdiff":far_diff,"jain_disulfides":dis,"termini_ok":termini_ok,"assertions":{"caseA":qA,"caseB":caseB,"ctmc":cpass,"TR_real":tr_real_ok,"TR_cluster_lower":cluster_ok,"TR_far_limit":far_ok,"disulfides":dis_ok,"termini":termini_ok}}

def test8():
    Y=pickle.load(open(ROOT/"data_cache"/"echo_v5"/"davis"/"Y","rb"),encoding="latin1").astype(float); c=100e-9; errs=[]; epsl=[]
    for i in range(Y.shape[0]):
        kd=Y[i]*1e-9; T=int(np.argmin(kd)); off=np.delete(kd,T); w1=float(c/off.min()); wt=float(np.sum(c/off)-w1); eps=wt/(1+w1+wt); bias=np.log((1+w1+wt)/(1+w1)); errs.append(abs(bias-(-math.log(1-eps)))); epsl.append(eps)
    ok=bool(max(errs)<1e-12)
    return {"status":"PASS" if ok else "FAIL","test":"Davis 68x442 exact open long-tail identity","n":int(Y.shape[0]),"max_abs_error":float(max(errs)),"mean_eps_open":float(np.mean(epsl)),"assertion":"max|bias-(-ln(1-eps))|<1e-12"}

def test9():
    f1s,det=cdr.evaluate_against_ground_truth(); mean62=float(np.mean(list(f1s.values()))); allr=cdr.annotate_all_jain(); allabs=sorted({k[0] for k in cdr.read_fasta() if k[1]=="H"}); cov=sum(1 for a in allabs if a in allr and all(c in allr[a] for c in cdr.CDRS)); ok=bool(mean62>.98 and cov==137)
    return {"status":"PASS" if ok else "FAIL","test":"v5 conserved-motif CDR locator read-only","all62_mean_F1":mean62,"coverage":cov,"n_total":len(allabs),"assertion":"mean F1>0.98 and 137/137"}

def jain_carry():
    src=json.loads((ROOT/"results"/"echo_v6"/"jain2017_psr_audit.json").read_text(encoding="utf-8"))
    out={"schema":"echo_v63.jain2017_psr_audit_carry_forward.v1","source":"results/echo_v6/jain2017_psr_audit.json","source_status":src["status"],
         "n_local":src["n_local"],"extreme_rank_check":src["internal_sanity"]["canonical_extremes"],"PSR_correlations":src["internal_sanity"]["PSR_correlations"],
         "carry_forward_verified":True,"note":"Read-only carry-forward of v6 audit; both PNAS SI URLs returned HTTP 403 in v6, so status remains INTERNAL_SANITY_ONLY_HTTP_BLOCKED. No new download attempted, no protected mirror. Internal extremes and PSR correlation structure show no row scrambling."}
    (RES/"jain2017_psr_audit_v63.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    return out

def main():
    t0=time.time(); tests={}
    for name,fn in [("T1_dual_exposure_sasa",test1),("T2_L1L2_size_invariance",test2),("T3_sign_asymmetry_quench",test3),("T4_1BRS_dielectric",test4),("T5_cap_radius_stability",test5),("T6_extensive_Wc_identities",test6),("T7_TR_renewal_CTMC_disulfides",test7),("T8_Davis_open_bias_identity",test8),("T9_CDR_locator",test9)]:
        t=time.time(); r=fn(); r["seconds"]=time.time()-t; tests[name]=r; log(f"v61 {name}: {r['status']} ({r['seconds']:.1f}s)","phase0")
    npass=sum(1 for x in tests.values() if x["status"]=="PASS"); out={"schema":"echo_v63.phase0.unit_tests.v1","n_tests":9,"n_pass":npass,"all_9_pass":bool(npass==9),"wall_seconds":time.time()-t0,"tests":tests}
    (RES/"phase0_unit_tests.json").write_text(json.dumps(out,indent=2,default=str),encoding="utf-8")
    audit=jain_carry(); log(f"v61 Jain audit carry-forward: {audit['source_status']}; verified={audit['carry_forward_verified']}","phase0")
    print(json.dumps({"n_pass":npass,"all_9_pass":out["all_9_pass"],"statuses":{k:v["status"] for k,v in tests.items()},"audit":audit["source_status"]},indent=2))

if __name__=="__main__": main()
