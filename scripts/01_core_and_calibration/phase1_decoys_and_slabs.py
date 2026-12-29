"""ECHO v6.3 Phase 1b: clean minimal-push 54,000-orientation rigid decoys + slabs.

Fix 3: accessible convex patch selection, local 12 A neighbour outward normals,
decoy exposed tip placement at r_k+4.5 n_k, minimal push ONLY until
min distance(target_patch_16 anchors, decoy tip atoms) >= 3.8 A (no global ejection).
"""
from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"]="2"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="2"
import json,math,sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr,pearsonr
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/"scripts"/"echo_v63")); sys.path.insert(0,str(ROOT/"scripts"/"echo_v4"))
import echo4_core as e4, echo63_core as e6
from progress_v63 import log
RES=ROOT/"results"/"echo_v63"; PDB_SRC=Path(r"<LOCAL_PATH>/dsh\work\phase0_rem_polyreactivity\data\scope_1242\pdb"); MANIFEST=ROOT/"results"/"echo_ncs"/"natural_soluble_manifest.csv"
CUT=4.5; CLEAR=3.8

def _load(row): return e4.load_structure(PDB_SRC/f"{str(row['pdb']).upper()}.pdb",chain_ids=[str(row["chain"])],domain_chain=str(row["chain"]),domain_seq=str(row["sequence"]))
def _basis(n):
    n=n/max(np.linalg.norm(n),1e-12); ref=np.array([0.,0.,1.]) if abs(n[2])<.85 else np.array([0.,1.,0.]); e1=np.cross(n,ref); e1/=max(np.linalg.norm(e1),1e-12); e2=np.cross(n,e1); e2/=max(np.linalg.norm(e2),1e-12); return e1,e2
def _rotate(a,b,th):
    a=a/max(np.linalg.norm(a),1e-12); b=b/max(np.linalg.norm(b),1e-12); v=np.cross(a,b); c=float(a@b)
    if np.linalg.norm(v)<1e-10: R0=np.eye(3) if c>0 else np.diag([1.,-1.,-1.])
    else:
        s=np.linalg.norm(v); K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); R0=np.eye(3)+K+K@K*((1-c)/(s*s))
    Kb=np.array([[0,-b[2],b[1]],[b[2],0,-b[0]],[-b[1],b[0],0]]); return (np.eye(3)+math.sin(th)*Kb+(1-math.cos(th))*(Kb@Kb))@R0

def local_geometry(sc,s_surf):
    """Return per-anchor local outward normals and convex-accessible flags."""
    n=len(sc); D=np.linalg.norm(sc[:,None,:]-sc[None,:,:],axis=2); com=(s_surf@sc)/max(s_surf.sum(),1e-300)
    normals=np.zeros((n,3)); occ=np.zeros(n,float)
    for k in range(n):
        nb=np.where((D[k]<=12.0)&(D[k]>1e-6))[0]
        if len(nb)<3: normals[k]=sc[k]-com; continue
        nv=sc[k]-sc[nb].mean(axis=0); nv/=max(np.linalg.norm(nv),1e-12)
        if np.dot(sc[k]-com,nv)<0: nv=-nv
        normals[k]=nv
        rel=sc[nb]-sc[k]; proj=rel@nv; perp=np.linalg.norm(rel-np.outer(proj,nv),axis=1)
        occ[k]=float(np.sum((proj>2.0)&(perp<6.0)))
    return normals,occ

def pick_centers(sc,s_surf,normals,occ,n_pick=10):
    """Accessible convex exposed surface anchors: s>=P70, zero outward occlusion; ranked by s_cont*smoothness."""
    s=np.asarray(s_surf,float); ok=(s>=np.percentile(s,70))&(occ<=0)
    cand=np.where(ok)[0]
    if len(cand)<n_pick:
        cand=np.where((s>=np.percentile(s,55))&(occ<=1))[0]
    if len(cand)<n_pick:
        cand=np.argsort(-(s-np.minimum(occ,5)*0.05))[:max(n_pick,min(20,len(s)))]
    score=s[cand]-0.02*occ[cand]
    order=cand[np.argsort(-score)]
    out=[]
    for k in order:
        if all(np.linalg.norm(sc[k]-sc[j])>4.0 for j in out):
            out.append(int(k))
        if len(out)>=n_pick: break
    if len(out)<n_pick:
        for k in np.argsort(-s):
            if int(k) not in out: out.append(int(k))
            if len(out)>=n_pick: break
    return out[:n_pick]

def _patch(st,f,center,normals):
    sc=e6._anchor_positions(st); n=len(sc); d=np.linalg.norm(sc-sc[center],axis=1)
    g=1.0/(1.0+np.exp((d-e6.R_FOOT)/e6.DR)); top=np.argsort(-g)[:min(64,n)]; w=g[top]/max(g[top].sum(),1e-300); what=w/np.sqrt((w*w).sum()+1e-12)
    c=e6.channels_v61(st,f["pH"],{"q_side":f["q_side"]})[top]
    near16=np.argsort(d)[:16]
    atoms=st["coords"][np.isin(st["atom_res"],near16)]
    return {"center":int(center),"top":top,"center_pos":sc[center].copy(),"normal":normals[center].copy(),"pos":sc[top].copy(),"c":c,"w":w,"what":what,
            "clash_pos":sc[near16].copy(),"atom_coords":atoms,"gcap":g[top],
            "mu_anion_k":float(f["mu_anion"][center]),"sigma_k":float(f["sigma_k_prot"][center]),"mu_hyd_em_k":float(f["mu_hyd_em"][center]),"mu_hyd_ww_k":float(f["mu_hyd_ww"][center]),
            "gEM_top":f["gEM"][top].copy(),"A_top":f["A_EM"][top].copy(),"h_ww_top":f["h_ww"][top].copy(),"s_center":float(f["s_eff"][center])}

def make_patches(row,prior_path):
    prior=json.loads(Path(prior_path).read_text(encoding="utf-8")); st=_load(row); ex=e6.exposure_v61(st); f=e6.v63_fields(st,prior,env="PBS_74",cap_c_term=False,prot_mode="HH",expo=ex)
    sc=e6._anchor_positions(st); normals,occ=local_geometry(sc,ex["s_surf"]); centers=pick_centers(sc,ex["s_surf"],normals,occ,10)
    return st,f,normals,centers,[_patch(st,f,c,normals) for c in centers]
_BG=None
def bg_worker(args):
    row,prior_path=args
    try:
        st,f,normals,centers,patches=make_patches(row,prior_path)
        return {"sid":str(row["sid"]),"patches":patches,"centers":centers}
    except Exception as exc:
        import traceback; return {"sid":str(row["sid"]),"error":f"{type(exc).__name__}: {exc}","trace":traceback.format_exc()[-500:]}

def target_worker(args):
    row,prior_path,bg,n_rot,seed=args; t0=time.time()
    try:
        st,f,normals,centers,tps=make_patches(row,prior_path); sc=e6._anchor_positions(st); s=f["s_eff"]
        c_all=e6.channels_v61(st,f["pH"],{"q_side":f["q_side"]}); V=c_all@e6.M_PHYS; G=V@np.asarray(f["prior"] if False else json.loads(Path(prior_path).read_text(encoding="utf-8"))["Sigma_prot"],float)@V.T
        dm=np.linalg.norm(sc[:,None,:]-sc[None,:,:],axis=2); Kenv=np.exp(-(dm**2)/(2*e6.XI_ENV**2))
        ps=e6.protonation_v61(st,f["pH"],f["I"],f["T_K"],False,None,"HH")
        t_an=time.perf_counter(); analytic=[]
        for cc in centers:
            what=f["what"][cc]; analytic.append(math.sqrt(max(float(e6.N_FOOT*(what@(Kenv*G)@what)),0.0)))
        analytic_time=time.perf_counter()-t_an; ttree=cKDTree(st["coords"]); rows=[]
        for pi,(tp,cc) in enumerate(zip(tps,centers)):
            nB=tp["normal"]; tc=tp["center_pos"]; e1,e2=_basis(nB); grid=np.arange(-32.,32.001,2.); sl=np.array([tc+CUT*nB+gx*e1+gy*e2 for gx in grid for gy in grid]); sq=np.full(len(sl),-.25)
            dsl=np.linalg.norm(sc[:,None,:]-sl[None,:,:],axis=2); phi_slab=e6.ELL_B*np.sum(sq[None,:]/np.sqrt(dsl**2+4.)*np.exp(-dsl/f["lambda_D_eff"]),axis=1)
            mu_slab=float(np.sum(ps["q"]*phi_slab[ps["sites"]["res"]])) if len(ps["q"]) else float("nan")
            z=sc[:,2]-tc[2]; # local wall contact using axial distance along nB
            axial=(sc-tc)@nB; contact=np.exp(-((CUT-axial)**2)/(2*2.5**2))
            mu_hyd_slab=float(-e6.N_FOOT*np.sum(tp["w"]*tp["h_ww_top"]*contact[tp["top"]]))
            mu_hyd_em_slab=float(-e6.A_BUR_PATCH*np.sum(tp["w"]*tp["gEM_top"]*contact[tp["top"]])/max(np.sum(tp["w"]*tp["A_top"]*contact[tp["top"]]),1e-8))
            energies=[]; energies_what=[]; pmeans=[]; pushes=[]
            for b in range(len(bg)):
                dp=bg[b][pi%len(bg[b])]; Xpos=dp["pos"]-dp["center_pos"]; Xatom=dp["atom_coords"]-dp["center_pos"]; cross=tp["c"]@e6.M_PHYS@dp["c"].T
                for k in range(n_rot):
                    R=_rotate(dp["normal"],-nB,k*2*math.pi/n_rot); push=0.
                    while push<12.0:
                        tip=tc+(CUT+push)*nB; aw=Xatom@R.T+tip; dmin=float(np.linalg.norm(tp["clash_pos"][:,None,:]-aw[None,:,:],axis=2).min())
                        if dmin>=CLEAR: break
                        push+=0.25
                    pushes.append(push); pos_w=Xpos@R.T+tip; dmat=np.linalg.norm(tp["pos"][:,None,:]-pos_w[None,:,:],axis=2)
                    fcut=np.where(dmat<3.,1.,np.where(dmat>15.,0.,.5*(1.+np.cos(math.pi*(dmat-3.)/12.)))); gauss=np.exp(-(dmat**2+4.)/64.)
                    energies.append(float(e6.N_FOOT*np.sum(np.outer(tp["w"],dp["w"])*fcut*gauss*cross))); energies_what.append(float(e6.N_FOOT*np.sum(np.outer(tp["what"],dp["what"])*fcut*gauss*cross)))
                pmeans.append(float(np.mean(energies[-n_rot:])))
            energies=np.asarray(energies); rows.append({"target":str(row["sid"]),"pdb":str(row["pdb"]),"center":int(cc),"is_hotspot":pi<5,"center_s_cont":float(s[cc]),"analytic_sigma_k":analytic[pi],"empirical_decoy_sd":float(energies.std(ddof=1)),"empirical_decoy_sd_what":float(np.std(energies_what,ddof=1)),"empirical_decoy_mean":float(energies.mean()),"empirical_sd_decoy_means":float(np.std(pmeans,ddof=1)),"n_orientations":int(len(energies)),"n_decoys":int(len(bg)),"mean_push_A":float(np.mean(pushes)),"max_push_A":float(np.max(pushes)),"mu_anion_k":float(f["mu_anion"][cc]),"mu_anion_slab":mu_slab,"mu_hyd_ww_k":float(f["mu_hyd_ww"][cc]),"mu_hyd_em_k":float(f["mu_hyd_em"][cc]),"mu_hyd_ww_slab":mu_hyd_slab,"mu_hyd_em_slab":mu_hyd_em_slab,"sigma_k_used":float(f["sigma_k_prot"][cc])})
        return {"sid":str(row["sid"]),"rows":rows,"analytic_time_s":float(analytic_time),"seconds":time.time()-t0}
    except Exception as exc:
        import traceback; return {"sid":str(row["sid"]),"error":f"{type(exc).__name__}: {exc}","trace":traceback.format_exc()[-800:]}

def run(workers=4,n_targets=30,n_bg=30,n_rot=6):
    t_all=time.time(); prior_path=RES/"natural_prior_v63.json"; prior=json.loads(prior_path.read_text(encoding="utf-8")); man=pd.read_csv(MANIFEST).reset_index(drop=True); rng=np.random.default_rng(20261230); perm=rng.permutation(len(man)); tgt=man.iloc[perm[:n_targets]].reset_index(drop=True); bg=man.iloc[perm[n_targets:n_targets+n_bg]].reset_index(drop=True)
    log(f"v63 decoys: {n_targets}x10x{n_bg}x{n_rot}={n_targets*10*n_bg*n_rot}; local 12A normals; accessible convex patches; tip placement at r_k+4.5n; minimal clearance >=3.8 A; R=7.5 dr=2.0; A_bur=640", "phase1")
    t0=time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex: bgs=[f.result() for f in [ex.submit(bg_worker,(r,str(prior_path))) for _,r in bg.iterrows()]]
    if any(b.get("error") for b in bgs): raise RuntimeError(str([b for b in bgs if b.get("error")][:2]))
    bp=[b["patches"] for b in bgs]; log(f"v63 decoy backgrounds ready {time.time()-t0:.1f}s","phase1")
    rows=[]; atot=0.; t0=time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs=[ex.submit(target_worker,(r,str(prior_path),bp,n_rot,20261230)) for _,r in tgt.iterrows()]
        for i,f in enumerate(as_completed(futs),1):
            res=f.result()
            if res.get("error"): log(f"v63 decoy error {res.get('sid')}: {res['error']} {res.get('trace','')[-300:]}","phase1")
            else: rows.extend(res["rows"]); atot+=res["analytic_time_s"]
            if i%5==0: log(f"v63 decoy targets {i}/{len(tgt)} ({time.time()-t0:.1f}s)","phase1")
    dock=time.time()-t0; df=pd.DataFrame(rows).sort_values(["target","center"]).reset_index(drop=True); df.to_csv(RES/"phase1_decoy_calibration.csv",index=False)
    if len(df)==0: raise RuntimeError("no decoy rows")
    rho=float(spearmanr(df.analytic_sigma_k,df.empirical_decoy_sd).statistic); pear=float(pearsonr(df.analytic_sigma_k,df.empirical_decoy_sd).statistic); rho_what=float(spearmanr(df.analytic_sigma_k,df.empirical_decoy_sd_what).statistic)
    slab=float(spearmanr(df.mu_anion_k,df.mu_anion_slab).statistic); hww=float(spearmanr(df.mu_hyd_ww_k,df.mu_hyd_ww_slab).statistic); hem=float(spearmanr(df.mu_hyd_em_k,df.mu_hyd_em_slab).statistic); speedup=dock/max(atot,1e-9)
    sub=df[df.mean_push_A<3.0]; rho_sub=float(spearmanr(sub.analytic_sigma_k,sub.empirical_decoy_sd).statistic) if len(sub)>5 else float("nan")
    summ={"schema":"echo_v63.phase1.decoys.v1","generated_utc":datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),"wall_seconds":time.time()-t_all,"n_targets":int(len(tgt)),"n_background_domains":int(len(bg)),"n_patches":int(len(df)),"n_orientations_total":int(df.n_orientations.sum()),"n_rotations":int(n_rot),"n_decoys_per_patch":int(n_bg),
          "spearman_analytic_sigma_vs_empirical_sd":rho,"pearson_sigma":pear,"spearman_analytic_sigma_vs_empirical_sd_what":rho_what,"n_push_lt_3":int(len(sub)),"spearman_subset_push_lt_3":rho_sub,"empirical_decoy_sd_mean":float(df.empirical_decoy_sd.mean()),"spearman_mu_anion_vs_slab":slab,"spearman_mu_hyd_ww_vs_slab":hww,"spearman_mu_hyd_em_vs_slab":hem,"analytic_time_s_pure_matvec":float(atot),"explicit_dock_time_s":float(dock),"runtime_speedup_explicit_over_analytic":float(speedup),"mean_push_A":float(df.mean_push_A.mean()),"max_push_A":float(df.max_push_A.max()),
          "gate5":{"mean_push_lt_3.5":bool(df.mean_push_A.mean()<3.5),"rho_decoy_gt_0.78":bool(rho>.78),"rho_slab_anion_gt_0.85":bool(slab>.85),"speedup_gt_500x":bool(speedup>500.),"rho_slab_hyd_ww_reported":hww,"rho_slab_hyd_em_reported":hem},
          "design":"v6.3 Fix 3: 10 accessible convex exposed anchors/protein (s>=P70, zero outward occlusion); local 12A neighbor-centroid outward normals; decoy exposed tip j* at r_k+4.5 n_k; minimal push along n_k only until min distance(target_16_anchor, decoy_tip_atoms)>=3.8 A; 6 rolls; 30 non-homologous decoys; energy 16*sum w_ti w_dj fcut gauss cross (v4/v5 L1 protocol); analytic sigma L2 what; R=7.5 dr=2.0; A_bur=640; HH; lambdaD 7.85",
          "slab_design":"polyanion 65x65 grid +-32A at 4.5A along local normal, q=-0.25, lambdaD 7.85; primary explicit energy=sum_m q_m phi_slab(r_m) over HH ionizable sites; hydro slab neutral wall 4.5A Gaussian 2.5A; EM and WW both reported.",
          "caveats":["rigid residue-anchor docking, not MD; hydrophobic slabs reported only; push trajectory recorded per patch"]}
    (RES/"phase1_decoys_summary.json").write_text(json.dumps(summ,indent=2),encoding="utf-8")
    log(f"v63 decoys DONE: patches={len(df)} ori={summ['n_orientations_total']} push={df.mean_push_A.mean():.2f}A rho={rho:.3f} what={rho_what:.3f} slab={slab:.3f} hww={hww:.3f} hem={hem:.3f} speedup={speedup:.0f}x wall={time.time()-t_all:.1f}s","phase1")
    print(json.dumps({k:v for k,v in summ.items() if k not in ['design','slab_design','caveats']},indent=1)[:2400]); return summ,df
if __name__=="__main__": run(4)
