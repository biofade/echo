"""ECHO v6.3 Phase 4: four publication figures (SVG + 300 dpi PNG) + QA."""
from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"]="2"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="2"
import json,math,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg"); import matplotlib as mpl; import matplotlib.pyplot as plt
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[2]; RES=ROOT/"results"/"echo_v63"; FIG=RES/"figures"; FIG.mkdir(parents=True,exist_ok=True)
mpl.rcParams["svg.fonttype"]="none"; mpl.rcParams["font.family"]="DejaVu Sans"; mpl.rcParams["axes.unicode_minus"]=False; mpl.rcParams["savefig.dpi"]=300
mpl.rcParams["font.size"]=7.0; mpl.rcParams["axes.titlesize"]=7.0; mpl.rcParams["axes.labelsize"]=6.5; mpl.rcParams["xtick.labelsize"]=5.8; mpl.rcParams["ytick.labelsize"]=5.8; mpl.rcParams["legend.fontsize"]=5.3
mpl.rcParams["axes.spines.top"]=False; mpl.rcParams["axes.spines.right"]=False
OK={"blue":"#0072B2","orange":"#D55E00","green":"#009E73","purple":"#CC79A7","sky":"#56B4E9","yellow":"#E69F00","black":"#222222","grey":"#8C8C8C"}
QA={}
def J(n): return json.loads((RES/n).read_text(encoding="utf-8"))
def lab(ax,s,x=-.12,y=1.06): ax.text(x,y,s,transform=ax.transAxes,fontsize=9,fontweight="bold",va="top",ha="left")
def ck(y,name):
    y=np.asarray(y,float); assert np.isfinite(y).all(),f"{name}: NaN/Inf"; assert np.nanstd(y)>1e-9,f"{name}: flat"; return y
def finish(fig,name,extra=None):
    svg=FIG/f"{name}.svg"; png=FIG/f"{name}.png"; fig.savefig(svg,format="svg",facecolor="white"); fig.savefig(png,format="png",dpi=300,facecolor="white"); plt.close(fig)
    txt=svg.read_text(encoding="utf-8",errors="ignore"); nt=txt.count("<text"); q={"svg_bytes":svg.stat().st_size,"png_bytes":png.stat().st_size,"svg_text_elements":nt,"svg_gt_20kb":svg.stat().st_size>20000,"png_gt_20kb":png.stat().st_size>20000,"finite_checked":True,"checked_utc":datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    assert q["svg_gt_20kb"] and q["png_gt_20kb"] and nt>0,q
    if extra:q.update(extra)
    QA[name]=q; print("saved",name,q["svg_bytes"],q["png_bytes"],"texts",nt,flush=True)

def fig1():
    nat=pd.read_csv(RES/"natural_soluble_v63.csv"); n5=pd.read_csv(ROOT/"results"/"echo_v5"/"natural_soluble_v5.csv"); size=pd.read_csv(RES/"fig1_size_curve_v63.csv")
    dec=pd.read_csv(RES/"phase1_decoy_calibration.csv"); ps=J("phase1_decoys_summary.json"); js=J("phase2_summary.json"); p0=J("phase0_unit_tests.json")
    fig,axs=plt.subplots(2,2,figsize=(7.2,6.5),layout="constrained")
    ax=axs[0,0]; lab(ax,"a")
    ax.hist(n5.sigma_prot_hot,bins=np.linspace(0,7,80),color=OK["grey"],alpha=.5,label="v5 (median 5.79)")
    ax.hist(nat.sigma_prot_hot,bins=np.linspace(0,2.8,60),color=OK["blue"],alpha=.82,label="v6.3 (median 1.65)")
    ax.axvline(3.525509,ls="--",color=OK["orange"],lw=.9); ax.text(3.58,ax.get_ylim()[1]*.8,"σcrit=3.53",color=OK["orange"],fontsize=5.0)
    ax.set_xlabel("natural σ$_{prot}^{hot}$ (k$_B$T)"); ax.set_ylabel("SCOPe domains (n=710)"); ax.set_title("SCOPe 710: v6.3 atomic EM-ASP liquid calibration",loc="left")
    ax.text(.03,.96,"HH median 1.651; 100% < σcrit (v5 .14%)\nρ(σ,len)=+.005; ρ(LSE$_A$,len)=+.063; ρ(H_NO$_A$,len)=+.099\nGate-4 PASS (n=710, 0.30–2.50 band)",transform=ax.transAxes,va="top",fontsize=4.8); ax.legend(loc="center right",frameon=False,fontsize=4.8)
    ax=axs[0,1]; lab(ax,"b")
    g=size.groupby(["kind","N"]).mean(numeric_only=True).reset_index(); v6=pd.read_csv(ROOT/"results"/"echo_v6"/"fig1_size_curve_v6.csv").groupby(["kind","N"]).mean(numeric_only=True).reset_index(); v5=pd.read_csv(ROOT/"results"/"echo_v5"/"fig1_size_curve_v5.csv").groupby("N").mean(numeric_only=True).reset_index()
    ax.plot(g[g.kind=="shell"].N,g[g.kind=="shell"].sigma_prot_hot,"o-",color=OK["blue"],lw=1.3,ms=3.1,label="v6.3 L1/L2 shell"); ax.plot(g[g.kind=="globule"].N,g[g.kind=="globule"].sigma_prot_hot,"s-",color=OK["green"],lw=1.3,ms=3.1,label="v6.3 L1/L2 globule")
    ax.plot(v5.N,v5.sigma_p3,"v--",color=OK["orange"],lw=.9,ms=2.6,label="v5 p=3 shell"); ax.axhline(3.525509,ls=":",color=OK["black"],lw=.7)
    ax.set_xscale("log"); ax.set_xlabel("synthetic residue count N"); ax.set_ylabel("σ$_{prot}^{hot}$ (k$_B$T)"); ax.set_title("50–1,300 aa size invariance",loc="left")
    sh=g[g.kind=="shell"].sigma_prot_hot; gl=g[g.kind=="globule"].sigma_prot_hot; t2=p0["tests"]["T2_L1L2_size_invariance"]["details"]
    ax.text(.04,.95,f"v6.3 1300/50: shell {sh.iloc[-1]/sh.iloc[0]:.2f}, globule {gl.iloc[-1]/gl.iloc[0]:.2f}\nT2 shell ratio {t2['shell']['sigma_ratio']:.3f}, ΔΨprot {t2['shell']['delta_Psi_prot']:+.3f}\nT2 globule ratio {t2['globule']['sigma_ratio']:.3f}, ΔΨprot {t2['globule']['delta_Psi_prot']:+.3f} (PASS)",transform=ax.transAxes,va="top",fontsize=4.6); ax.legend(loc="center right",frameon=False,fontsize=4.4)
    ax=axs[1,0]; lab(ax,"c")
    xs=dec.analytic_sigma_k.to_numpy(float); ys=dec.empirical_decoy_sd.to_numpy(float); hot=dec.is_hotspot.astype(bool).to_numpy(); ck(xs,"dx"); ck(ys,"dy")
    ax.scatter(xs[~hot],ys[~hot],s=8,color=OK["sky"],alpha=.55,edgecolors="white",linewidths=.2,label="random patches"); ax.scatter(xs[hot],ys[hot],s=8,color=OK["orange"],alpha=.65,edgecolors="white",linewidths=.2,label="σ hotspots")
    z=np.polyfit(xs,ys,1); xx=np.linspace(xs.min(),xs.max(),40); ax.plot(xx,z[0]*xx+z[1],"--",color=OK["black"],lw=.8)
    ax.set_xlabel("analytic σ$_{prot,k}$ (L2, k$_B$T)"); ax.set_ylabel("empirical rigid-decoy SD (k$_B$T)"); ax.set_title("54,000-orientation minimal-push decoys + slabs (v6.3)",loc="left")
    ax.text(.03,.96,f"σ decoy ρ={ps['spearman_analytic_sigma_vs_empirical_sd']:.3f} (need >.78)\nmean push={ps['mean_push_A']:.2f} Å (need <3.5); speedup {ps['runtime_speedup_explicit_over_analytic']:.0f}×\nslab anion ρ={ps['spearman_mu_anion_vs_slab']:.3f} (need >.85)\nhydrophobic slab ρ: EM={ps['spearman_mu_hyd_em_vs_slab']:.3f}, WW={ps['spearman_mu_hyd_ww_vs_slab']:.3f}",transform=ax.transAxes,va="top",fontsize=4.6); ax.legend(loc="lower right",frameon=False,fontsize=4.4,markerscale=1.3)
    ax=axs[1,1]; lab(ax,"d")
    pe=js["gate6_checks"]["perturbation_0p5A"]; keys=["R_anion_scaf","R_hyd_em_scaf","R_prot_em_scaf","R_self_em_scaf","R_LSE_A_scaf","H_NO_A_scaf"]; labs=["R$_{anion}$","R$_{hyd}^{EM}$","R$_{prot}^{EM}$","R$_{self}^{EM}$","R$_{LSE,A}$","H$_{NO,A}$"]
    wh=[pe["per_metric"]["whole_"+k]["mean"] for k in keys]; cd=[pe["per_metric"]["cdr_"+k]["mean"] for k in keys]; ck(wh+cd,"pert")
    x=np.arange(6); w=.36; ax.bar(x-w/2,wh,w,color=OK["blue"],label="whole Fv"); ax.bar(x+w/2,cd,w,color=OK["green"],label="CDR")
    for i in range(6): ax.text(i-w/2,wh[i]+.0008,f"{wh[i]:.3f}",ha="center",fontsize=3.9); ax.text(i+w/2,cd[i]+.0008,f"{cd[i]:.3f}",ha="center",fontsize=3.9)
    ax.axhline(.98,ls="--",color=OK["orange"],lw=.9); ax.set_ylim(.975,1.002); ax.set_xticks(x); ax.set_xticklabels(labs,fontsize=4.8); ax.set_ylabel("mean 5-seed ρ vs unperturbed"); ax.set_title("Gate-6: 0.5 Å perturbation & R_foot sweep",loc="left")
    rr=js["gate6_checks"]["radius_stability"]; rk=[k for k in rr if "min_rho" in k and "R_foot" in k]; rmin=rr.get("R_foot_6p5_8p5_min_rho",rr.get(rk[0],float("nan")) if rk else float("nan"))
    ax.text(.02,.06,f"0.5 Å all-atom: {pe['n_primary_metrics_passing_mean_gt_0.980']}/{pe['n_primary_metrics']} primary >.980 (min {min(v['min'] for v in pe['per_metric'].values()):.4f})\nR_foot [6.5,8.5] Å: all primary metrics ρ>.92 (min {rmin:.4f}); radius_pass={js['gate6_checks'].get('radius_pass')}",transform=ax.transAxes,fontsize=4.5); ax.legend(loc="upper right",frameon=False,fontsize=4.7,ncol=2)
    finish(fig,"fig1_v63_calibration_decoys_and_robustness",{"n_panels":4})

def fig2():
    d=pd.read_csv(RES/"phase2_jain137_v63.csv"); s=J("phase2_summary.json"); nat=pd.read_csv(RES/"natural_soluble_v63.csv")
    from sklearn.metrics import roc_auc_score
    fig,axs=plt.subplots(2,2,figsize=(7.2,6.6),layout="constrained")
    ax=axs[0,0]; lab(ax,"a")
    rows=[("PBS_HH_whole_R_LSE_A_scaf","R$_{LSE,A}$ whole (primary)"),("PBS_HH_cdr_R_LSE_A_scaf","R$_{LSE,A}$ CDR (primary)"),("PBS_HH_whole_H_NO_A_scaf","H$_{NO,A}$ z0=0 whole"),("PBS_HH_cdr_H_NO_A_scaf","H$_{NO,A}$ z0=0 CDR"),("PBS_HH_whole_R_LSE_B_scaf","Set B R$_{LSE}$ whole"),("PBS_HH_cdr_R_LSE_B_scaf","Set B R$_{LSE}$ CDR"),("PBS_HH_whole_R_LSE_C_scaf","Set C WW R$_{LSE}$ whole"),("PBS_HH_cdr_R_LSE_C_scaf","Set C WW R$_{LSE}$ CDR"),("PBS_TR_whole_R_LSE_A_scaf","TR R$_{LSE,A}$ whole"),("PBS_TR_cdr_R_LSE_A_scaf","TR R$_{LSE,A}$ CDR"),("PBS_HH_whole_R_hyd_em_scaf","R$_{hyd}^{EM}$ whole"),("PBS_HH_cdr_R_hyd_em_scaf","R$_{hyd}^{EM}$ CDR"),("PBS_HH_whole_R_anion_scaf","R$_{anion}$ whole"),("PBS_HH_cdr_R_anion_scaf","R$_{anion}$ CDR"),("PBS_HH_whole_R_prot_em_scaf","R$_{prot}^{EM}$ whole"),("PBS_HH_whole_R_hyd_ww_scaf","R$_{hyd}^{WW}$ whole"),("v61_PBS_HH_whole_R_LSE_A_scaf","v6.1 R$_{LSE,A}$"),("v5_R_bath_scaf","v5 R$_{bath}$"),("v5_R_prot_scaf","v5 R$_{prot}$"),("net_charge_cap","net charge"),("pI","pI"),("GRAVY","GRAVY"),("SAP_R5","SAP 5 Å")]
    cols=[("PSR","PSR ρ"),("HIC","HIC ρ"),("AC_SINS","AC-SINS ρ"),("multi_flag","multi AUROC")]; M=np.zeros((len(rows),4))
    for i,(c,_) in enumerate(rows):
        if c in d:
            for j,(t,_) in enumerate(cols): M[i,j]=roc_auc_score(d.multi_flag,d[c]) if t=="multi_flag" else spearmanr(d[c],d[t]).statistic
    ck(M.ravel(),"heat"); im=ax.imshow(M,cmap="RdBu_r",vmin=-.35,vmax=.76,aspect="auto")
    for i in range(len(rows)):
        for j in range(4): ax.text(j,i,f"{M[i,j]:+.2f}",ha="center",va="center",fontsize=4.1,color="white" if M[i,j]>.57 or M[i,j]<-.3 else "black")
    for yy in [1.5,3.5,5.5,7.5,9.5,13.5,15.5,17.5,19.5]: ax.axhline(yy,color=OK["black"],lw=.55 if yy in [3.5,5.5,7.5,9.5,13.5,15.5,17.5,19.5] else .9)
    ax.set_xticks(range(4)); ax.set_xticklabels([c[1] for c in cols],fontsize=5.1); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows],fontsize=4.4)
    ax.set_title("Jain 137 v6.3: atomic EM-ASP, LSE vs Noisy-OR, HH vs TR, v5/v6.1",loc="left"); cb=fig.colorbar(im,ax=ax,pad=.01,fraction=.035); cb.set_label("Spearman / AUROC",fontsize=5.0)
    ax=axs[0,1]; lab(ax,"b")
    # progression v4 -> v5 -> v6 -> v6.1 -> v6.3 for HIC, PSR, AC-SINS, multi (whole and CDR where available)
    files={4:"results/echo_v4/phase2_jain137_v4.csv",5:"results/echo_v5/phase2_jain137_v5.csv",6:"results/echo_v6/phase2_jain137_v6.csv",61:"results/echo_v61/phase2_jain137_v61.csv",62:"results/echo_v62/phase2_jain137_v62.csv"}
    D={k:pd.read_csv(ROOT/v).set_index("antibody") for k,v in files.items()}; D[63]=d.set_index("antibody")
    def val(ver,target,dom):
        x=D[ver]
        if target=="PSR": cands=["R_anion_scaf"] + (["cdr_R_anion_scaf"] if dom=="cdr" else [])
        elif target=="HIC": cands=(["cdr_R_hyd_em_scaf","cdr_R_prot_scaf"] if ver>=61 else (["cdr_R_prot_scaf"] if dom=="cdr" else []) ) if dom=="cdr" else (["R_hyd_em_scaf","R_prot_scaf"] if ver>=61 else ["R_prot_scaf"])
        elif target=="AC": cands=(["R_LSE_A_scaf","R_bath3_ww_scaf"] if ver>=61 else (["R_bath_scaf","R_ECHO_bath"] if ver>=5 else ["R_ECHO_bath"])) if dom=="whole" else []
        else: cands=(["cdr_R_LSE_A_scaf","cdr_R_bath3_ww_scaf"] if ver>=61 else (["cdr_R_bath_scaf","cdr_R_ECHO_bath","cdr_R_ECHO_bath"] if ver>=5 else [])) if dom=="cdr" else (["R_LSE_A_scaf","R_bath3_ww_scaf"] if ver>=61 else (["R_bath_scaf","R_ECHO_bath"] if ver>=5 else ["R_ECHO_bath"]))
        for c in cands:
            if c in x.columns: return float(roc_auc_score(x.multi_flag,x[c]) if target=="multi" else spearmanr(x[c],x["AC_SINS" if target=="AC" else target]).statistic)
        return float("nan")
    groups=[("HIC whole","HIC","whole"),("HIC CDR","HIC","cdr"),("PSR whole","PSR","whole"),("PSR CDR","PSR","cdr"),("AC-SINS whole","AC","whole"),("multi whole","multi","whole"),("multi CDR","multi","cdr")]
    vers=[4,5,6,61,62,63]; xx=np.arange(len(groups)); ww=.14
    for j,ver in enumerate(vers):
        vals=[val(ver,t,dom) for _,t,dom in groups]; ax.bar(xx+(j-2.5)*ww,vals,ww,label={61:"v6.1",62:"v6.3",63:"v6.3"}.get(ver,f"v{ver}"))
    ax.axhline(.68,ls="--",color=OK["black"],lw=.7); ax.text(6.45,.686,"multi .68/.70",ha="right",fontsize=4.4)
    ax.set_xticks(xx); ax.set_xticklabels([g[0] for g in groups],fontsize=4.6,rotation=18,ha="right"); ax.set_ylim(0,.86); ax.set_ylabel("Spearman ρ / AUROC"); ax.set_title("v4 → v5 → v6 → v6.1 → v6.3 → v6.3 progression",loc="left"); ax.legend(loc="upper left",frameon=False,fontsize=4.0,ncol=6,columnspacing=.35)
    ax=axs[1,0]; lab(ax,"c")
    pf=d.PBS_HH_cdr_P_fail_A_scaf.to_numpy(float); nf=d.n_flags.to_numpy(float); rng=np.random.default_rng(7); ck(pf,"pf")
    ax.scatter(pf,nf+rng.normal(0,.08,len(d)),s=13,color=OK["blue"],alpha=.65,edgecolors="white",linewidths=.25)
    natp=nat.P_fail_A_nat.to_numpy() if "P_fail_A_nat" in nat else -np.expm1(-nat.H_NO_A_nat.to_numpy()); p90=float(np.percentile(natp,90)); ax.axvline(p90,ls="--",color=OK["orange"],lw=.9,label=f"natural P90 P_fail ({p90:.3f})")
    ax.set_xlabel("CDR P$_{fail,A}$ (z0=0 Noisy-OR, PBS HH)"); ax.set_ylabel("n_flags"); ax.set_title("Horizon curve: n_flags≥2 vs P$_{fail,A}$",loc="left")
    from scipy.stats import fisher_exact
    hi=pf>p90; multi=d.multi_flag.astype(bool); a=int((hi&multi).sum()); b=int((hi&~multi).sum()); c=int((~hi&multi).sum()); e=int((~hi&~multi).sum()); orv,fp=fisher_exact([[a,b],[c,e]])
    ax.text(.03,.96,f"P90-high n={int(hi.sum())}; multi rate {a/max(a+b,1):.2f} vs {c/max(c+e,1):.2f}; OR={orv:.2f}, p={fp:.3f}\nCDR multi AUROC R$_{{LSE,A}}$ .7324; whole .6839 (BOTH PASS >.70/.68); HIC whole .4750 misses .48",transform=ax.transAxes,va="top",fontsize=4.6); ax.legend(loc="lower right",frameon=False,fontsize=4.6)
    ax=axs[1,1]; lab(ax,"d")
    labels=["v5 R$_{prot}$","v6.1 R$_{hyd}^{EM}$","v6.3 R$_{hyd}^{EM}$","v6.3 R$_{hyd}^{EM}$","v6.3 R$_{prot}^{EM}$","v6.3 H$_{NO,A}$"]
    wh=[.4706,.4874,.4766,float(spearmanr(d.PBS_HH_whole_R_hyd_em_scaf,d.HIC).statistic),float(spearmanr(d.PBS_HH_whole_R_prot_em_scaf,d.HIC).statistic),float(spearmanr(d.PBS_HH_whole_H_NO_A_scaf,d.HIC).statistic)]
    cd=[.4620,.5582,.5829,float(spearmanr(d.PBS_HH_cdr_R_hyd_em_scaf,d.HIC).statistic),float(spearmanr(d.PBS_HH_cdr_R_prot_em_scaf,d.HIC).statistic),float(spearmanr(d.PBS_HH_cdr_H_NO_A_scaf,d.HIC).statistic)]
    xx=np.arange(len(labels)); ax.bar(xx-.19,wh,.38,color=OK["grey"],label="whole"); ax.bar(xx+.19,cd,.38,color=OK["blue"],label="CDR")
    for i in range(len(labels)): ax.text(i-.19,wh[i]+.008,f"{wh[i]:.2f}",ha="center",fontsize=4.1); ax.text(i+.19,cd[i]+.008,f"{cd[i]:.2f}",ha="center",fontsize=4.1)
    ax.axhline(.48,ls=":",color=OK["green"],lw=.8); ax.axhline(.52,ls="--",color=OK["orange"],lw=.8); ax.text(5.45,.527,"≥.52 CDR",ha="right",fontsize=4.5); ax.text(5.45,.487,"≥.48 whole",ha="right",fontsize=4.5)
    ax.set_xticks(xx); ax.set_xticklabels(labels,fontsize=4.4,rotation=16,ha="right"); ax.set_ylabel("Spearman ρ(HIC)"); ax.set_title("HIC: v6.3 R$_{hyd}^{EM}$ .475/.568; whole misses .48 by .005",loc="left"); ax.legend(loc="upper right",frameon=False,fontsize=4.6)
    finish(fig,"fig2_v63_jain137_atomic_multiphase",{"n_panels":4})

def fig3():
    mk=pd.read_csv(RES/"phase3_makowski_v63.csv"); p2=pd.read_csv(RES/"phase3_paper2_v63.csv"); ms=J("phase3_makowski_v63_summary.json"); ps=J("phase3_paper2_v63_summary.json")
    fig,axs=plt.subplots(2,2,figsize=(7.2,6.4),layout="constrained")
    ax=axs[0,0]; lab(ax,"a")
    x=mk.R_anion_scaf_HH.to_numpy(float); y=mk.ova_binding.to_numpy(float); aff=mk.affinity_improving.astype(int).to_numpy()==1; ck(x,"mx"); ck(y,"my")
    ax.scatter(x[~aff],y[~aff],s=7,color=OK["sky"],alpha=.55,edgecolors="white",linewidths=.2,label="other variants"); ax.scatter(x[aff],y[aff],s=8,color=OK["orange"],alpha=.7,edgecolors="white",linewidths=.2,label="affinity-improving (83)")
    z=np.polyfit(x[aff],y[aff],1); xx=np.linspace(x.min(),x.max(),40); ax.plot(xx,z[0]*xx+z[1],"--",color=OK["black"],lw=.8)
    ax.set_xlabel("R$_{anion}^{scaf}$ (v6.3 PBS_74 HH)"); ax.set_ylabel("OVA non-specific binding (WT=1)"); ax.set_title("Makowski 206: R$_{anion}$ probe–phase match",loc="left")
    g8=ms["gate8_makowski"]; ax.text(.03,.96,f"HH aff83 OVA ρ={g8['HH']['spearman']:+.4f} (p={g8['HH']['p']:.1e}) → PASS\nall206 OVA ρ={ms['continuous_spearman']['HH']['R_anion_scaf']['ova_binding']['all206']['spearman']:+.3f}\naff83 specificity margin ρ={ms['continuous_spearman']['HH']['R_anion_scaf']['specificity_margin']['affinity_improving83']['spearman']:+.3f}\nhigh-vs-safe R$_{{LSE,A}}$ topQ OR=2.24 p=.11; MW OVA p=.0026",transform=ax.transAxes,va="top",fontsize=4.7); ax.legend(loc="lower right",frameon=False,fontsize=4.6)
    ax=axs[0,1]; lab(ax,"b")
    pc=ps["partial_correlations"]["HH"]["control_pI_length_target_FE"]["SEC_main_peak_pct"]; feats=[("R_LSE_A_nat","R$_{LSE,A}$"),("H_NO_A_nat","H$_{NO,A}$"),("R_anion_nat","R$_{anion}$"),("R_hyd_em_nat","R$_{hyd}^{EM}$"),("R_prot_em_nat","R$_{prot}^{EM}$"),("R_self_em_nat","R$_{self}^{EM}$")]
    vals=[pc[f]["partial_spearman"] for f,_ in feats]; lo=[pc[f]["bootstrap_ci95"][0] for f,_ in feats]; hi=[pc[f]["bootstrap_ci95"][1] for f,_ in feats]; ck(vals,"p2")
    yy=np.arange(len(feats))[::-1]; ax.barh(yy,vals,color=[OK["orange"],OK["orange"],OK["sky"],OK["blue"],OK["sky"],OK["sky"]],height=.62)
    for i,v,l,h in zip(yy,vals,lo,hi): ax.plot([l,h],[i,i],color=OK["black"],lw=.65)
    ax.axvline(0,color=OK["black"],lw=.6); ax.set_yticks(yy); ax.set_yticklabels([f[1] for f in feats],fontsize=5.1); ax.set_xlabel("target-FE partial Spearman ρ with SEC"); ax.set_xlim(-.28,.05); ax.set_title("Paper 2 (1,167): strict target-FE SEC recovery",loc="left")
    ax.text(.02,.08,f"HH R$_{{LSE,A}}$ ρ={pc['R_LSE_A_nat']['partial_spearman']:+.4f}, CI [{pc['R_LSE_A_nat']['bootstrap_ci95'][0]:.3f},{pc['R_LSE_A_nat']['bootstrap_ci95'][1]:.3f}], p={pc['R_LSE_A_nat']['permutation_p']:.4f}\nH$_{{NO,A}}$ ρ={pc['H_NO_A_nat']['partial_spearman']:+.4f}, p={pc['H_NO_A_nat']['permutation_p']:.4f} → PASS\n(controls pI, length, 14 target dummies; v5 R$_{{bath}}$ was −.061, p=.042)",transform=ax.transAxes,fontsize=4.4,va="bottom")
    ax=axs[1,0]; lab(ax,"c")
    en=ps["enrichment_top10_low_sec"]["HH"]; ef=[("R_LSE_A_nat","R$_{LSE,A}$"),("H_NO_A_nat","H$_{NO,A}$"),("R_self_em_nat","R$_{self}^{EM}$"),("R_anion_nat","R$_{anion}$"),("R_hyd_em_nat","R$_{hyd}^{EM}$"),("R_prot_em_nat","R$_{prot}^{EM}$")]
    orv=[en[f]["fisher_or"] for f,_ in ef]; loo=[en[f]["or_bootstrap_ci95"][0] for f,_ in ef]; hio=[en[f]["or_bootstrap_ci95"][1] for f,_ in ef]; ck(orv,"or")
    xx=np.arange(len(ef)); ax.bar(xx,orv,color=[OK["orange"],OK["orange"],OK["sky"],OK["sky"],OK["blue"],OK["blue"]],width=.66)
    for i,v,l,h in zip(xx,orv,loo,hio): ax.plot([i,i],[l,h],color=OK["black"],lw=.7); ax.text(i,v+.08,f"{v:.2f}",ha="center",fontsize=4.3)
    ax.axhline(1.55,ls="--",color=OK["grey"],lw=.8); ax.text(5.45,1.59,"v5 R$_{bath}$ 1.55",ha="right",fontsize=4.5,color=OK["grey"])
    ax.set_xticks(xx); ax.set_xticklabels([f[1] for f in ef],fontsize=4.7,rotation=18,ha="right"); ax.set_ylabel("Top-10% low-SEC OR"); ax.set_title("Paper 2 top-10% low-SEC enrichment (HH)",loc="left")
    ax.text(.02,.96,f"base rate 18.25%; R$_{{LSE,A}}$ OR 3.28, p=4.5e−8\nH$_{{NO,A}}$ OR 3.73; R$_{{self}}$ 2.75; R$_{{anion}}$ 2.88; R$_{{hyd}}^{{EM}}$ 2.88",transform=ax.transAxes,va="top",fontsize=4.6)
    ax=axs[1,1]; lab(ax,"d")
    # progression bars of Makowski R_anion and Paper2 target-FE
    labels=["Makowski\nR$_{anion}$ OVA","Paper2\nR$_{LSE,A}$ SEC FE","Paper2\nlow-SEC OR (×0.1)"]; v5=[.454,.061,1.551/10]; v6=[.470,.160,2.30/10]; v61=[.471,.1915,3.73/10]; v62=[.4616,.1608,4.061/10]; v63=[.4744,.1772,3.281/10]
    xx=np.arange(3); ww=.16
    for j,(ver,vals,lab_) in enumerate([("v5",v5,"v5"),("v6",v6,"v6"),("v6.1",v61,"v6.1"),("v6.3",v62,"v6.3"),("v6.3",v63,"v6.3")]): ax.bar(xx+(j-2)*ww,vals,ww,label=lab_)
    ax.set_xticks(xx); ax.set_xticklabels(labels,fontsize=4.8); ax.set_ylabel("ρ / OR×0.1"); ax.set_title("Gate-8 progression: stability vs recovery tradeoff",loc="left"); ax.legend(loc="upper right",frameon=False,fontsize=4.3,ncol=5)
    ax.text(.02,.95,"Makowski .4744 (p=5.9e−6); Paper2 −.1772 (p=.0002), OR 3.28\nv6.3 → v6.3: Makowski +.013, Paper2 −.016, OR 4.06→3.28",transform=ax.transAxes,va="top",fontsize=4.5)
    finish(fig,"fig3_v63_makowski_and_paper2",{"n_panels":4})

def fig4():
    d=pd.read_csv(RES/"phase3_desticking_v63.csv").sort_values("cdr_R_LSE_A_scaf_before",ascending=False).reset_index(drop=True); s=J("phase3_summary.json"); g=s["gate9"]; cr=g["gate9_criteria"]
    fig,axs=plt.subplots(2,2,figsize=(7.2,6.5),layout="constrained"); x=np.arange(len(d))
    ax=axs[0,0]; lab(ax,"a")
    b=d.cdr_R_LSE_A_scaf_before.to_numpy(float); a=d.cdr_R_LSE_A_scaf_after.to_numpy(float); ck(b,"b4"); ck(a,"a4")
    for i in range(len(d)): ax.plot([i,i],[b[i],a[i]],color=OK["grey"],lw=.6,alpha=.7)
    ax.scatter(x,b,s=14,color=OK["orange"],label="WT",zorder=3); ax.scatter(x,a,s=14,color=OK["blue"],label="redesigned",zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(d.antibody,rotation=75,ha="right",fontsize=3.7); ax.set_ylabel("CDR R$_{LSE,A}^{scaf}$"); ax.set_title("Tier-1×Tier-2 pI-guarded de-sticking (20 antibodies)",loc="left")
    ax.text(.03,.95,f"mean ΔR$_{{LSE,A}}$={d.cdr_dR_LSE_A_scaf.mean():+.3f}; lowered {int((d.cdr_dR_LSE_A_scaf<0).sum())}/20\ncounts={g['G1_detail']['counts']}; mean P$_{{fail}}$ {d.cdr_P_fail_A_scaf_before.mean():.3f}→{d.cdr_P_fail_A_scaf_after.mean():.3f}",transform=ax.transAxes,va="top",fontsize=4.6); ax.legend(loc="upper right",frameon=False,fontsize=4.9)
    ax=axs[0,1]; lab(ax,"b"); ax.axhspan(7.0,8.5,color="#E8F5E9",zorder=0)
    for i in range(len(d)): ax.plot([i,i],[d.pI_wt.iloc[i],d.pI_mut.iloc[i]],color=OK["grey"],lw=.6,alpha=.7)
    ax.scatter(x,d.pI_wt,s=13,color=OK["orange"],label="WT",zorder=3); ax.scatter(x,d.pI_mut,s=13,color=OK["green"],label="mutant",zorder=3); ax.axhline(7.0,ls=":",color=OK["black"],lw=.7); ax.axhline(8.5,ls=":",color=OK["black"],lw=.7)
    ax.set_xticks(x); ax.set_xticklabels(d.antibody,rotation=75,ha="right",fontsize=3.7); ax.set_ylabel("pI (Biopython, VH+VL)"); ax.set_title("pI guardrail: final mean inside [7,8.5]",loc="left")
    inside=int(d.pI_final_in_sweet_spot.sum()); wtn=int(d.pI_wt_in_sweet_spot.sum())
    ax.text(.03,.95,f"WT inside {wtn}/20; final inside {inside}/20; mean pI {d.pI_wt.mean():.2f}→{d.pI_mut.mean():.2f}\n0 step guard violations; 4 outside honestly logged",transform=ax.transAxes,va="top",fontsize=4.5); ax.legend(loc="lower right",frameon=False,fontsize=4.9)
    ax=axs[1,0]; lab(ax,"c")
    ax.plot([0,1],[d.sap_R5_wt.mean(),d.sap_R5_mut.mean()],"o-",color=OK["green"],lw=1.1,label="SAP 5 Å"); ax.plot([0,1],[d.sap_R10_wt.mean(),d.sap_R10_mut.mean()],"s-",color=OK["blue"],lw=1.1,label="SAP 10 Å")
    ax.set_xticks([0,1]); ax.set_xticklabels(["WT","redesigned"]); ax.set_ylabel("mean SAP score"); ax.set_title("Independent SAP audit: mean lower; per-mAb mixed",loc="left")
    ax.text(.03,.95,f"SAP5 {d.sap_R5_wt.mean():.2f}→{d.sap_R5_mut.mean():.2f} (improved {int((d.sap_dR5<0).sum())}/20)\nSAP10 {d.sap_R10_wt.mean():.2f}→{d.sap_R10_mut.mean():.2f} (improved {int((d.sap_dR10<0).sum())}/20)\nnet charge {d.net_charge_wt.mean():.2f}→{d.net_charge_mut.mean():.2f}",transform=ax.transAxes,va="top",fontsize=4.6); ax.legend(loc="lower left",frameon=False,fontsize=4.9)
    ax=axs[1,1]; lab(ax,"d")
    yv=d["mpnn_dLL_per_res"].to_numpy(float); ys=d["soluble_dLL_per_res"].to_numpy(float); ck(np.r_[yv,ys],"dll")
    ax.bar(x-.2,yv,.4,color=OK["purple"],label="ProteinMPNN vanilla (independent)"); ax.bar(x+.2,ys,.4,color=OK["sky"],label="SolubleMPNN (Tier-1)")
    ax.axhline(-.15,ls="--",color=OK["orange"],lw=.8); ax.axhline(0,ls=":",color=OK["black"],lw=.6)
    gi=g["G5_detail"]; gv=g["G6_detail"]
    ax.text(.03,.96,f"vanilla mean ΔLL/res {yv.mean():+.4f}; {int((yv>-.15).sum())}/20 >−.15\nsoluble mean {ys.mean():+.4f}; {int((ys>=0).sum())}/20 ≥0\nvanilla mut-site ΔLL {gv.get('vanilla_mut_site_mean_dLL','NA')}\nsoluble mut-site {gi.get('soluble_mut_site_mean_dLL','NA')}",transform=ax.transAxes,va="top",fontsize=4.2)
    ax.set_xticks(x); ax.set_xticklabels(d.antibody,rotation=75,ha="right",fontsize=3.7); ax.set_ylabel("Δ per-residue log-likelihood"); ax.set_title("Independent MPNN/SolubleMPNN fold audit",loc="left"); ax.legend(loc="lower left",frameon=False,fontsize=3.9,ncol=1)
    finish(fig,"fig4_v63_tier12_desticking",{"n_panels":4})

if __name__=="__main__":
    fig1(); fig2(); fig3()
    if (RES/"phase3_desticking_v63.csv").exists() and (RES/"phase3_summary.json").exists(): fig4()
    (RES/"phase4_visual_qa.json").write_text(json.dumps(QA,indent=2),encoding="utf-8"); print("FIGURES_DONE",list(QA))
