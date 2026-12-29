"""ECHO v6.1 canonical local-freeze core.

L1/L2-decoupled soft Fermi-Dirac contact cap (R_foot=9, dr=2.5, kappa_surf=14,
kappa_bur=6.5), raw zero-point smooth pH-titrated WW1996, L1 area-normalized
EM-ASP 1986 comparator, HH + Tanford-Roxby self-consistent protonation,
4 intensive phases, LSE and Noisy-OR multi-phase aggregators over Sets A/B/C.
Read-only reuse: echo_v4_core for PDB IO/SASA/mutator; echo_v5_cdr for CDR.
"""
from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"]="2"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="2"
import math, sys
from pathlib import Path
from typing import Dict, Optional
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"/"echo_v4")); sys.path.insert(0,str(ROOT/"scripts"/"echo_v5"))
import echo4_core as e4

KAPPA_SURF=14.0; KAPPA_BUR=6.5
R_FOOT=7.5; DR=2.0; XI_ENV=3.8; N_FOOT=16.0; A_BUR_PATCH=640.0; SELF_MODE="patch_to_patch"
M_EFF=500.0; SIGMA_CRIT=math.sqrt(2.0*math.log(M_EFF))  # 3.525509
TAU=1.0; TAU_HYD=1.0; TAU_ANION=1.0; Z0_NOISYOR=0.0
ELL_B=7.14; CM_CDH=3.04; CM_CDH_310=3.07
TR_DAMP=0.35; TR_MAX_ITER=50; TR_TOL=1e-6
KON0=1.0; KD0=1.0
M_PHYS=e4.M_PHYS

WW_WOCT_KCAL={
    'W':-2.09,'F':-1.71,'L':-1.25,'I':-1.12,'Y':-0.71,'M':-0.67,'V':-0.46,
    'C':-0.02,'P':0.14,'T':0.25,'S':0.46,'A':0.50,'Q':0.77,'N':0.85,'G':1.15,
    'R':1.81,'K':2.80,
    'H0':0.11,'Hp':2.33,'D0':0.43,'Dm':3.64,'E0':0.11,'Em':3.63,
}
# Eisenberg-McLachlan 1986 ASP in cal/mol/A^2 (converted to kBT/A^2 with RT)
EM_ASP_CAL={'C':16.0,'S':21.0,'S_disulfide':10.0,'N_O':-6.0,'Ominus':-24.0,'Nplus':-50.0,'Nplus_guan':-25.0}
VDW={'C':1.70,'N':1.55,'O':1.52,'S':1.80,'P':1.80}
HH_PKA={'K':10.5,'R':12.5,'H':6.0,'D':3.9,'E':4.3,'Nterm':7.7,'Cterm':3.1}
ENVIRONMENTS={
    "PBS_74":{"pH":7.4,"I":0.15,"T_K":298.15},
    "HIC_AS15":{"pH":7.0,"I":4.50,"T_K":298.15},
    "ACSINS_LOW":{"pH":6.0,"I":0.02,"T_K":298.15},
}
SETS={"A":["anion","hyd_em","self_em"],"B":["anion","prot_em","self_em"],"C":["anion","hyd_ww","self_ww"]}
PHASES=["anion","hyd_em","hyd_ww","prot_em","prot_ww","self_em","self_ww"]
PRIMARY_SET="A"; PRIMARY_AGG="LSE"; PRIMARY_PROT="HH"; PRIMARY_ENV="PBS_74"

load_structure=e4.load_structure; sasa_structure=e4.sasa_structure
mutate_structure=e4.mutate_structure; perturb_structure=e4.perturb_structure; refresh_structure=e4.refresh_structure
electrostatics_focus=e4.electrostatics_focus

def lambda_D_eff(I: float, T_K: float) -> float:
    c=CM_CDH_310 if T_K>=305.0 else CM_CDH
    return float(max(c/math.sqrt(max(I,1e-12)),2.0))

def hh_charge_sidechain(aa: str, pH: float) -> float:
    aa=str(aa).upper()
    if aa=='K': return +1.0/(1.0+10.0**(pH-10.5))
    if aa=='R': return +1.0/(1.0+10.0**(pH-12.5))
    if aa=='H': return +1.0/(1.0+10.0**(pH-6.0))
    if aa=='D': return -1.0/(1.0+10.0**(3.9-pH))
    if aa=='E': return -1.0/(1.0+10.0**(4.3-pH))
    return 0.0

def hh_terminus(pH: float):
    return +1.0/(1.0+10.0**(pH-7.7)), -1.0/(1.0+10.0**(3.1-pH))

def h_surf_ww(aa: str, p_prot=None, pH: float=7.4, T_K: float=298.15) -> float:
    """Raw zero-point (NO Gly subtraction) smooth pH-titrated WW1996 scale."""
    RT=0.001987204*T_K; aa=str(aa).upper()
    if aa=='H':
        fp=float(p_prot) if p_prot is not None else 1.0/(1.0+10.0**(pH-6.0))
        dG=fp*WW_WOCT_KCAL['Hp']+(1.0-fp)*WW_WOCT_KCAL['H0']
    elif aa=='D':
        fp=float(p_prot) if p_prot is not None else 1.0/(1.0+10.0**(pH-3.9))
        dG=(1.0-fp)*WW_WOCT_KCAL['Dm']+fp*WW_WOCT_KCAL['D0']
    elif aa=='E':
        fp=float(p_prot) if p_prot is not None else 1.0/(1.0+10.0**(pH-4.3))
        dG=(1.0-fp)*WW_WOCT_KCAL['Em']+fp*WW_WOCT_KCAL['E0']
    else:
        dG=WW_WOCT_KCAL.get(aa,WW_WOCT_KCAL['G'])
    h_raw=-dG/RT
    return float(1.2*math.tanh(0.25*h_raw/1.2))

def _softmin(weights, value, tau=1.0):
    w=np.asarray(weights,float); x=np.asarray(value,float); ok=w>0; w=w[ok]; x=x[ok]
    if len(w)==0: return float("nan")
    return float(-tau*(logsumexp(np.log(w)-x/tau)-logsumexp(np.log(w))))

def _softmax(weights, value, tau=0.5):
    w=np.asarray(weights,float); x=np.asarray(value,float); ok=w>0; w=w[ok]; x=x[ok]
    if len(w)==0: return float("nan")
    return float(tau*(logsumexp(np.log(w)+x/tau)-logsumexp(np.log(w))))

def _anchor_positions(st): return e4._anchor_positions(st)

def exposure_v61(st: Dict) -> Dict[str,object]:
    coords=np.asarray(st["coords"],float); atom_res=np.asarray(st["atom_res"],int)
    n_at=len(coords); n_res=len(st["recs"]); n_bur=np.zeros(n_at,float)
    tree=cKDTree(coords); pairs=tree.query_pairs(9.0,output_type="ndarray")
    if len(pairs):
        i=pairs[:,0].astype(int); j=pairs[:,1].astype(int)
        keep=~((atom_res[i]==atom_res[j])&(atom_res[i]>=0)); i,j=i[keep],j[keep]
        d=np.linalg.norm(coords[i]-coords[j],axis=1)
        val=1.0/(1.0+np.exp((d-4.8)/0.6))
        np.add.at(n_bur,i,val); np.add.at(n_bur,j,val)
    e14=np.exp(-n_bur/KAPPA_SURF); e65=np.exp(-n_bur/KAPPA_BUR)
    s14=np.full(n_res,np.nan); s65=np.full(n_res,np.nan)
    for k in range(n_res):
        m=atom_res==k
        if m.any(): s14[k]=float(np.mean(e14[m])); s65[k]=float(np.mean(e65[m]))
    bcomp=1.0-s65
    is_dis=np.zeros(n_res,bool); sg_idx={}
    for k,r in enumerate(st["recs"]):
        if str(r["aa1"]).upper()=="C":
            for nm,xyz in zip(r.get("atom_names",[]),r.get("atom_coords",[])):
                if nm=="SG": sg_idx[k]=np.asarray(xyz,float); break
    ks=sorted(sg_idx)
    for a in range(len(ks)):
        for b in range(a+1,len(ks)):
            if np.linalg.norm(sg_idx[ks[a]]-sg_idx[ks[b]])<2.3:
                is_dis[ks[a]]=True; is_dis[ks[b]]=True
    chains=[]
    for r in st["recs"]:
        if r["chain"] not in chains: chains.append(r["chain"])
    terms=[]
    for ch in chains:
        idx=[i for i,r in enumerate(st["recs"]) if r["chain"]==ch]
        if not idx: continue
        first,last=idx[0],idx[-1]
        def find(k,names):
            for nm,xyz in zip(st["recs"][k].get("atom_names",[]),st["recs"][k].get("atom_coords",[])):
                if nm in names: return np.asarray(xyz,float)
            return np.asarray(st["recs"][k]["ca"],float)
        terms.append({"chain":ch,"first":int(first),"last":int(last),"N_xyz":find(first,{"N"}),"C_xyz":find(last,{"OXT","C"})})
    return {"n_bur":n_bur,"e14":e14,"e65":e65,"s_surf":s14,"s_bur65":s65,"b_comp":bcomp,
            "is_disulfide":is_dis,"termini":terms,"n_res":n_res}

def ionizable_sites_v61(st: Dict, pH: float, cap_c_term: bool, expo: Dict):
    """All HH/TR ionizable sites: K,R,H,D,E side chains + free N-term + free C-term."""
    side_atom={"K":"NZ","R":"CZ","H":"NE2","D":"CG","E":"CD"}; recs=st["recs"]
    coords=[]; pka=[]; basic=[]; res=[]; kind=[]
    for i,r in enumerate(recs):
        aa=str(r["aa1"]).upper()
        if aa in side_atom:
            xyz=None
            for nm,xx in zip(r.get("atom_names",[]),r.get("atom_coords",[])):
                if nm==side_atom[aa]: xyz=np.asarray(xx,float); break
            if xyz is None: xyz=np.asarray(r.get("sc",r["ca"]),float)
            coords.append(xyz); pka.append(HH_PKA[aa]); basic.append(aa in ("K","R","H")); res.append(i); kind.append("side")
    for t in expo["termini"]:
        coords.append(t["N_xyz"]); pka.append(HH_PKA["Nterm"]); basic.append(True); res.append(t["first"]); kind.append("Nterm")
        if not cap_c_term:
            coords.append(t["C_xyz"]); pka.append(HH_PKA["Cterm"]); basic.append(False); res.append(t["last"]); kind.append("Cterm")
    return {"coords":np.asarray(coords,float).reshape(-1,3),"pka":np.asarray(pka,float),"basic":np.asarray(basic,bool),
            "res":np.asarray(res,int),"kind":np.asarray(kind,dtype=object),"n_res":len(recs)}

def tr_solve_sites(sites: Dict, pH: float, lam_D: float, damp: float=TR_DAMP, max_iter: int=TR_MAX_ITER, tol: float=TR_TOL):
    """Tanford-Roxby Picard iteration with damping; returns p, q, iterations, converged, maxerr."""
    ln10=math.log(10.0); pKa=sites["pka"]; basic=sites["basic"]; coords=sites["coords"]; n=len(pKa)
    p=1.0/(1.0+np.exp(np.clip(ln10*(pH-pKa),-40,40)))
    q=np.where(basic,p,-(1.0-p)); it=0; err=float("nan"); conv=False
    if n<=1: return p,q,0,True,0.0
    d=np.linalg.norm(coords[:,None,:]-coords[None,:,:],axis=2)
    K=ELL_B*np.exp(-d/max(lam_D,1e-9))/np.sqrt(d*d+4.0); np.fill_diagonal(K,0.0)
    for it in range(1,max_iter+1):
        phi=K@q
        p_new=1.0/(1.0+np.exp(np.clip(ln10*(pH-pKa)+phi,-40.0,40.0)))
        p=(1.0-damp)*p+damp*p_new
        q_new=np.where(basic,p,-(1.0-p)); err=float(np.max(np.abs(q_new-q))); q=q_new
        if err<tol: conv=True; break
    return p,q,it,conv,err

def protonation_v61(st: Dict, pH: float, I: float, T_K: float, cap_c_term: bool, expo: Optional[Dict]=None, prot_mode: str="HH"):
    if expo is None: expo=exposure_v61(st)
    sites=ionizable_sites_v61(st,pH,cap_c_term,expo); n_res=len(st["recs"])
    ln10=math.log(10.0); mode=str(prot_mode).upper()
    if mode=="TR":
        lam=lambda_D_eff(I,T_K); p,q,it,conv,err=tr_solve_sites(sites,pH,lam)
    else:
        p=1.0/(1.0+np.exp(np.clip(ln10*(pH-sites["pka"]),-40.0,40.0))); q=np.where(sites["basic"],p,-(1.0-p)); it=0; conv=True; err=0.0
    p_bulk=1.0/(1.0+np.exp(np.clip(ln10*(pH-sites["pka"]),-40.0,40.0)))
    p_res=np.full(n_res,np.nan); q_side=np.zeros(n_res); q_res=np.zeros(n_res)
    for j in range(len(p)):
        r=int(sites["res"][j]); q_res[r]+=float(q[j])
        if sites["kind"][j]=="side":
            q_side[r]+=float(q[j])
            if str(st["recs"][r]["aa1"]).upper() in ("H","D","E"): p_res[r]=float(p[j])
    for i,r in enumerate(st["recs"]):
        aa=str(r["aa1"]).upper()
        if aa in ("H","D","E") and not np.isfinite(p_res[i]): p_res[i]=float(1.0/(1.0+10.0**(pH-HH_PKA[aa])))
    return {"mode":mode,"pH":pH,"I":I,"T_K":T_K,"sites":sites,"p":p,"q":q,"p_res":p_res,"q_side":q_side,"q_res":q_res,
            "iters":int(it),"converged":bool(conv),"maxerr":float(err),"lambda_D_eff":lambda_D_eff(I,T_K)}

def channels_v61(st: Dict, pH: float, prot_state: Dict) -> np.ndarray:
    c=e4._channels(st).copy()
    c[:,4]=np.maximum(prot_state["q_side"],0.0); c[:,5]=np.maximum(-prot_state["q_side"],0.0)
    return c

def em_g_A_v61(st: Dict, expo: Dict, pH: float, T_K: float, p_res=None):
    """Return residue EM g_i (kBT) and smooth exposed area A_i (A^2), L1 area-normalized phase."""
    RT=0.001987204*T_K; cal=EM_ASP_CAL; ar=np.asarray(st["atom_res"],int); e14=expo["e14"]; is_dis=expo["is_disulfide"]
    n_res=len(st["recs"]); g=np.zeros(n_res,float); A=np.zeros(n_res,float)
    for i,r in enumerate(st["recs"]):
        aa=str(r["aa1"]).upper(); pp=float(p_res[i]) if (p_res is not None and np.isfinite(p_res[i])) else None
        if aa in ("D","E"):
            fp=pp if pp is not None else float(1.0/(1.0+10.0**(pH-HH_PKA[aa]))); fm=1.0-fp
        elif aa in ("K","R","H"):
            fp=pp if pp is not None else float(1.0/(1.0+10.0**(pH-HH_PKA[aa]))); fm=0.0
        else: fp=0.0; fm=0.0
        idxs=np.where(ar==i)[0]
        for pos_j,j in enumerate(idxs):
            nm=str(r["atom_names"][pos_j]) if pos_j<len(r.get("atom_names",[])) else ""
            el=str(r["atom_elements"][pos_j]).upper() if pos_j<len(r.get("atom_elements",[])) else str(st.get("elements",["C"]*len(ar))[j]).upper()
            if nm in ("OD1","OD2","OE1","OE2"): s_cal=fm*cal['Ominus']+(1.0-fm)*cal['N_O']
            elif nm=="NZ" and aa=="K": s_cal=fp*cal['Nplus']+(1.0-fp)*cal['N_O']
            elif nm in ("NH1","NH2") and aa=="R": s_cal=fp*cal['Nplus_guan']+(1.0-fp)*cal['N_O']
            elif nm in ("ND1","NE2") and aa=="H": s_cal=fp*cal['Nplus_guan']+(1.0-fp)*cal['N_O']
            elif el=="C": s_cal=cal['C']
            elif el=="S": s_cal=cal['S_disulfide'] if is_dis[i] else cal['S']
            elif el in ("N","O","P"): s_cal=cal['N_O']
            else: s_cal=cal['N_O']
            rv=VDW.get(el,1.7); Aa=0.25*4.0*math.pi*(rv+1.4)**2*float(e14[j]); A[i]+=Aa; g[i]+=(s_cal/(1000.0*RT))*Aa
    return g,A

def contact_cap_v61(st: Dict, s_surf: np.ndarray, R_foot: float=R_FOOT, dr: float=DR):
    sc=_anchor_positions(st); d=np.linalg.norm(sc[:,None,:]-sc[None,:,:],axis=2)
    gcap=1.0/(1.0+np.exp((d-R_foot)/dr)); s=np.asarray(s_surf,float).copy(); s[~np.isfinite(s)]=0.0
    s_eff=np.where(s>=1e-5,s,0.0); W=s_eff[:,None]*gcap
    w=W/(W.sum(axis=1)[:,None]+1e-12)
    what=w/np.sqrt((w*w).sum(axis=1)[:,None]+1e-12)
    Neff=1.0/np.maximum((w*w).sum(axis=1),1e-300)
    return {"gcap":gcap,"W":W,"w":w,"what":what,"s_eff":s_eff,"rowsum":W.sum(axis=1),"Neff":Neff,"sc":sc,
            "max_w":float(w.max()),"sum_w2":(w*w).sum(axis=1),"sum_what2":(what*what).sum(axis=1)}

def W_capture(E: np.ndarray, s_weights: np.ndarray, horizon: float, c: float, kon0=1.0, KD0=1.0, Nbar: float=N_FOOT) -> float:
    """Extensive open capture weight W_c^+ = sum_k s_k/Nbar / (s/(kon0 c)+KD0/c exp(E_k))."""
    E=np.asarray(E,float); sw=np.asarray(s_weights,float); ok=sw>0; E=E[ok]; sw=sw[ok]
    if len(E)==0: return float("nan")
    t1=horizon/(max(kon0,1e-300)*max(c,1e-300)); t2=(KD0/max(c,1e-300))*np.exp(np.clip(E,-700,700))
    return float(np.sum(sw/Nbar/(t1+t2)))

def v63_fields(st: Dict, prior: Dict, env="PBS_74", cap_c_term: bool=False, prot_mode: str="HH",
               R_foot: float=R_FOOT, dr: float=DR, center_mask=None, expo: Optional[Dict]=None,
               prot_state: Optional[Dict]=None, capture_c: float=1e-6) -> Dict[str,object]:
    E=ENVIRONMENTS[env] if isinstance(env,str) else env
    pH=float(E["pH"]); I=float(E["I"]); TK=float(E["T_K"]); lam=lambda_D_eff(I,TK); mode=str(prot_mode).upper()
    if expo is None: expo=exposure_v61(st)
    if prot_state is None: prot_state=protonation_v61(st,pH,I,TK,cap_c_term,expo,mode)
    s=expo["s_surf"]; n_res=len(s); cp=contact_cap_v61(st,s,R_foot,dr); gcap=cp["gcap"]; w=cp["w"]; what=cp["what"]; s_eff=cp["s_eff"]
    active=s_eff>0
    cmask=(np.asarray(center_mask,bool)&active) if center_mask is not None else active.copy()
    if cmask.sum()==0: cmask=active.copy()
    cw=s_eff[cmask]; cw=cw/cw.sum()
    coords=prot_state["sites"]["coords"]; qs=prot_state["q"]
    if len(qs)>0:
        dd=np.linalg.norm(cp["sc"][:,None,:]-coords[None,:,:],axis=2)
        phi=ELL_B*np.sum(qs[None,:]/np.sqrt(dd**2+4.0)*np.exp(-dd/lam),axis=1)
    else: phi=np.zeros(n_res)
    mu_anion=-(w@phi); Psi_anion=_softmin(cw,mu_anion[cmask],TAU)
    sw=float(s_eff.sum()); mu_bar_anion=float((s_eff@mu_anion)/max(sw,1e-300))
    # WW comparator (raw zero-point smooth)
    h=np.array([h_surf_ww(r["aa1"],float(prot_state["p_res"][i]) if str(r["aa1"]).upper() in ("H","D","E") else None,pH,TK) for i,r in enumerate(st["recs"])],float)
    h_ww=N_FOOT*(w@h); mu_hyd_ww=-h_ww; Psi_hyd_ww=_softmin(cw,mu_hyd_ww[cmask],TAU)
    # PRIMARY atomic L1 area-normalized EM-ASP at A_bur_patch=320 A^2 parity
    gEM,Ai=em_g_A_v61(st,expo,pH,TK,prot_state["p_res"])
    h_em=A_BUR_PATCH*(gcap@gEM)/(gcap@Ai+1e-8); mu_hyd_em=-h_em; Psi_hyd_em=_softmin(cw,mu_hyd_em[cmask],TAU)
    # neutral proteome: primary EM and WW comparator
    c=channels_v61(st,pH,prot_state)
    mu_p=np.asarray(prior.get("mu_prot",prior.get("mu_prot_HH")),float); Sig_p=np.asarray(prior.get("Sigma_prot",prior.get("Sigma_prot_HH")),float)
    V=c@M_PHYS; t1=V@mu_p; base=N_FOOT*(w@t1)
    mu_prot_em=base-h_em; mu_prot_ww=base-h_ww
    G=V@Sig_p@V.T; sc=cp["sc"]; Kenv=np.exp(-((np.linalg.norm(sc[:,None,:]-sc[None,:,:],axis=2))**2)/(2.0*XI_ENV**2))
    var=N_FOOT*np.einsum("ki,ij,kj->k",what,Kenv*G,what,optimize=True); var=np.maximum(var,0.0); sig=np.sqrt(var)
    sig_hot=_softmax(cw,sig[cmask],0.5)
    eeff_em=np.where(sig<SIGMA_CRIT,mu_prot_em-0.5*sig**2-math.log(M_EFF),mu_prot_em-sig*SIGMA_CRIT)
    eeff_ww=np.where(sig<SIGMA_CRIT,mu_prot_ww-0.5*sig**2-math.log(M_EFF),mu_prot_ww-sig*SIGMA_CRIT)
    Psi_prot_em=_softmin(cw,eeff_em[cmask],TAU); Psi_prot_ww=_softmin(cw,eeff_ww[cmask],TAU)
    # self association: patch-to-patch homotypic (v6.3 Fix 2B)
    cbar=w@c  # local L1 composition vector for each patch center
    base_self=N_FOOT*np.einsum("ki,ij,kj->k",cbar,M_PHYS,cbar,optimize=True)
    mu_self_em_chem=base_self-h_em; mu_self_ww_chem=base_self-h_ww
    Psi_self_em_chem=_softmin(cw,mu_self_em_chem[cmask],TAU); Psi_self_ww_chem=_softmin(cw,mu_self_ww_chem[cmask],TAU)
    mu_an_c=mu_anion[cmask]
    phi_max_pos=float(max(0.0,np.max(-mu_an_c))) if len(mu_an_c) else 0.0
    phi_max_neg=float(max(0.0,np.max(mu_an_c))) if len(mu_an_c) else 0.0
    dip=math.sqrt(phi_max_pos*phi_max_neg)
    Psi_self_em=float(Psi_self_em_chem-dip); Psi_self_ww=float(Psi_self_ww_chem-dip)
    W={}
    for nm,Earr in [("anion",mu_anion),("hyd_em",mu_hyd_em),("hyd_ww",mu_hyd_ww),("prot_em",eeff_em),("prot_ww",eeff_ww),("self_em",mu_self_em_chem),("self_ww",mu_self_ww_chem)]:
        W[nm]=W_capture(Earr[cmask],s_eff[cmask],1.0,capture_c)
    out={"n_res":int(n_res),"n_centers":int(cmask.sum()),"pH":pH,"I":I,"T_K":TK,"lambda_D_eff":lam,"prot_mode":mode,
         "R_foot":float(R_foot),"dr":float(dr),"cap_c_term":bool(cap_c_term),
         "s_surf":s,"s_bur65":expo["s_bur65"],"b_comp":expo["b_comp"],"is_disulfide":expo["is_disulfide"],
         "n_disulfides":int(expo["is_disulfide"].sum()//2),"h_surf":h,"h_ww":h_ww,"h_EM":h_em,"p_res":prot_state["p_res"],
         "tr_iters":prot_state["iters"],"tr_converged":prot_state["converged"],"tr_maxerr":prot_state["maxerr"],
         "gcap":gcap,"w":w,"what":what,"s_eff":s_eff,"rowsum":cp["rowsum"],"Neff":cp["Neff"],"max_w":cp["max_w"],
         "sum_w2":cp["sum_w2"],"sum_what2":cp["sum_what2"],"center_mask":cmask,
         "phi":phi,"mu_anion":mu_anion,"mu_bar_anion":mu_bar_anion,"Psi_anion_hot":float(Psi_anion),"stick_anion":float(-Psi_anion),
         "mu_hyd":mu_hyd_em,"mu_hyd_em":mu_hyd_em,"Psi_hyd_em_hot":float(Psi_hyd_em),"stick_hyd_em":float(-Psi_hyd_em),
         "mu_hyd_ww":mu_hyd_ww,"Psi_hyd_ww_hot":float(Psi_hyd_ww),"stick_hyd_ww":float(-Psi_hyd_ww),
         "gEM":gEM,"A_EM":Ai,"mu_prot_em":mu_prot_em,"mu_prot_ww":mu_prot_ww,"mu_prot":mu_prot_em,
         "E_eff_prot_em":eeff_em,"E_eff_prot_ww":eeff_ww,"E_eff_prot":eeff_em,
         "Psi_prot_em_hot":float(Psi_prot_em),"stick_prot_em":float(-Psi_prot_em),"Psi_prot_ww_hot":float(Psi_prot_ww),"stick_prot_ww":float(-Psi_prot_ww),
         "Psi_prot_hot":float(Psi_prot_em),"stick_prot":float(-Psi_prot_em),
         "sigma_k_prot":sig,"sigma_prot_hot":float(sig_hot),
         "mu_self":mu_self_em_chem,"mu_self_em_chem":mu_self_em_chem,"mu_self_ww_chem":mu_self_ww_chem,"cbar":cbar,"base_self_patch":base_self,
         "Psi_self_em_chem_hot":float(Psi_self_em_chem),"Psi_self_ww_chem_hot":float(Psi_self_ww_chem),
         "mu_self_em":mu_self_em_chem,"mu_self_ww":mu_self_ww_chem,
         "Psi_self_em_hot":float(Psi_self_em),"stick_self_em":float(-Psi_self_em),
         "Psi_self_ww_hot":float(Psi_self_ww),"stick_self_ww":float(-Psi_self_ww),
         "Psi_self_hot":float(Psi_self_em),"stick_self":float(-Psi_self_em),
         "phi_max_pos":phi_max_pos,"phi_max_neg":phi_max_neg,"W_capture":W,"capture_c":capture_c,
         "net_charge":float(np.sum(prot_state["q_res"])),"net_charge_sidechain":float(np.sum(prot_state["q_side"])),
         "q_res":prot_state["q_res"],"q_side":prot_state["q_side"]}
    return out

def stick_dict(f: Dict) -> Dict[str,float]:
    return {c:float(f["stick_"+c]) for c in PHASES}

def standardize_natural(f: Dict, nat: Dict) -> Dict[str,float]:
    ref=nat["phase_reference"]; out={}
    for c in PHASES:
        out[f"R_{c}"]=(float(f["stick_"+c])-float(ref[c]["mean"]))/float(ref[c]["sd"])
    for sn,cols in SETS.items():
        rc=np.array([out[f"R_{c}"] for c in cols])
        out[f"R_LSE_{sn}"]=float(logsumexp(rc)-math.log(len(cols)))
        h=float(np.sum(np.logaddexp(0.0,rc-Z0_NOISYOR))); out[f"H_NO_{sn}"]=h; out[f"P_fail_{sn}"]=float(-math.expm1(-h))
    return out

def standardize_scaffold(sticks: Dict[str,float], medians: Dict[str,float], nat: Dict) -> Dict[str,float]:
    ref=nat["phase_reference"]; out={}
    for c in PHASES:
        out[f"R_{c}_scaf"]=(float(sticks[c])-float(medians[c]))/float(ref[c]["sd"])
    for sn,cols in SETS.items():
        rc=np.array([out[f"R_{c}_scaf"] for c in cols])
        out[f"R_LSE_{sn}_scaf"]=float(logsumexp(rc)-math.log(len(cols)))
        h=float(np.sum(np.logaddexp(0.0,rc-Z0_NOISYOR))); out[f"H_NO_{sn}_scaf"]=h; out[f"P_fail_{sn}_scaf"]=float(-math.expm1(-h))
    return out

def score_v63(st: Dict, nat: Dict, env="PBS_74", cap_c_term: bool=False, prot_mode: str="HH", R_foot=R_FOOT, dr=DR, center_mask=None) -> Dict:
    f=v63_fields(st,nat,env=env,cap_c_term=cap_c_term,prot_mode=prot_mode,R_foot=R_foot,dr=dr,center_mask=center_mask)
    f.update(standardize_natural(f,nat)); return f

def scaffold_medians(fields_list, prot_mode=None) -> Dict[str,float]:
    return {c:float(np.median([float(f["stick_"+c]) for f in fields_list])) for c in PHASES}

# backward-compatible aliases for copied scripts
v62_fields=v63_fields; score_v62=score_v63; v61_fields=v63_fields; score_v61=score_v63; exposure_v61=exposure_v61; protonation_v61=protonation_v61; channels_v61=channels_v61; contact_cap_v61=contact_cap_v61; em_g_A_v61=em_g_A_v61


v63_exposure=exposure_v61

exposure_v63=exposure_v61; protonation_v63=protonation_v61; channels_v63=channels_v61; contact_cap_v63=contact_cap_v61; em_g_A_v63=em_g_A_v61
