"""ECHO v6.3 PLM Task 2: zero-shot ESM-2 vs ECHO, supervised ESM-2 OOD probes, 5000 bootstrap/permutation."""
from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"]="4"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="4"
import hashlib,json,sys,time,warnings
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd
from scipy.stats import spearmanr,rankdata
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV,RidgeCV,LogisticRegression
from sklearn.model_selection import StratifiedKFold,KFold,cross_val_predict
warnings.filterwarnings("ignore")
ROOT=Path(__file__).resolve().parents[2]; R=ROOT; PKG=R/"results"/"ECHO_MANUSCRIPT_PACKAGE_V63"; OUT=R/"results"/"echo_v63_plm"
CORE=R/"scripts"/"echo_v63"/"echo63_core.py"; EXPECT="fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"; SEED=42; NB=5000; RNG=np.random.default_rng(20261229)
def sha(p):
 h=hashlib.sha256(); f=open(p,"rb")
 for c in iter(lambda:f.read(1<<20),b""): h.update(c)
 f.close(); return h.hexdigest()
def log(m):
 s=f"[{datetime.now().strftime('%H:%M:%S')}] {m}"; print(s,flush=True); open(OUT/"PROGRESS_LOG.md","a",encoding="utf-8").write(f"- {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | plm | {m}\n")
def auc(y,s):
 y=np.asarray(y,float); s=np.asarray(s,float); m=np.isfinite(y)&np.isfinite(s); y=y[m]; s=s[m]
 n1=int((y==1).sum()); n0=len(y)-n1
 if len(y)<5 or n1==0 or n0==0: return np.nan
 r=rankdata(s); return float((r[y==1].sum()-n1*(n1+1)/2)/(n1*n0))
def sprho(x,y):
 x=np.asarray(x,float); y=np.asarray(y,float); m=np.isfinite(x)&np.isfinite(y); x=x[m]; y=y[m]
 if len(x)<5: return np.nan
 rx=rankdata(x); ry=rankdata(y)
 return float(np.corrcoef(rx,ry)[0,1])
def _auc_vec(Y,S):
 n1=Y.sum(1); n0=Y.shape[1]-n1
 r=rankdata(S,axis=1); num=(r*Y).sum(1)-n1*(n1+1)/2
 out=np.full(Y.shape[0],np.nan); ok=(n1>0)&(n0>0); out[ok]=num[ok]/(n1[ok]*n0[ok]); return out
def _rho_vec(Y,S):
 ry=rankdata(Y,axis=1); rs=rankdata(S,axis=1); ry=ry-ry.mean(1,keepdims=True); rs=rs-rs.mean(1,keepdims=True)
 den=np.sqrt((ry*ry).sum(1)*(rs*rs).sum(1)); out=np.full(Y.shape[0],np.nan); ok=den>0; out[ok]=(ry[ok]*rs[ok]).sum(1)/den[ok]; return out
def boot_metric(y,s,kind,nb=NB):
 y=np.asarray(y,float); s=np.asarray(s,float); m=np.isfinite(y)&np.isfinite(s); y=y[m]; s=s[m]; n=len(y)
 idxs=RNG.integers(0,n,(nb,n)); Y=y[idxs]; S=s[idxs]
 vals=_auc_vec(Y,S) if kind=="auroc" else _rho_vec(Y,S); v=vals[np.isfinite(vals)]
 return (float(np.mean(v)),float(np.quantile(v,.025)),float(np.quantile(v,.975))) if len(v) else (np.nan,np.nan,np.nan)
def paired(y,a,b,kind,nb=NB):
 y=np.asarray(y,float); a=np.asarray(a,float); b=np.asarray(b,float); m=np.isfinite(y)&np.isfinite(a)&np.isfinite(b); y=y[m]; a=a[m]; b=b[m]; n=len(y)
 if n<5: return (np.nan,np.nan,np.nan,np.nan,0)
 def fn(yy,ss):
  Y=np.atleast_2d(yy); S=np.atleast_2d(ss); out=_auc_vec(Y,S) if kind=="auroc" else _rho_vec(Y,S); return out if np.ndim(yy)>1 else out[0]
 obs=fn(y,a)-fn(y,b); rng=np.random.default_rng(SEED); idx=rng.integers(0,n,(nb,n)); Y=y[idx]; A=a[idx]; B=b[idx]
 da=fn(Y,A); db=fn(Y,B); ds=da-db; ds=ds[np.isfinite(ds)]
 p=min(1.0,float(2*min(np.mean(ds<=0),np.mean(ds>=0))))
 return (float(obs),float(np.quantile(ds,.025)),float(np.quantile(ds,.975)),p,len(ds))
def main():
 t0=time.time(); h0=sha(CORE); assert h0==EXPECT
 log(f"START Task2 ESM2 supervised OOD; core {h0[:12]}")
 df=pd.read_csv(OUT/"task1_esm2_zeroshot_scores.csv"); npz=np.load(OUT/"esm2_embeddings.npz",allow_pickle=True); rid=npz["row_id"].astype(str); eidx={k:i for i,k in enumerate(rid)}
 assert all(r in eidx for r in df.row_id); XCON=npz["Fv_concat"]; XMEAN=npz["Fv_mean"]
 X=np.zeros((len(df),960),np.float32)
 for i,r in df.iterrows(): X[i]=XCON[eidx[r.row_id]] if r.len_VL>0 else 0
 XM=np.zeros((len(df),480),np.float32)
 for i,r in df.iterrows(): XM[i]=XMEAN[eidx[r.row_id]]
 # map task1 tier1 low flags
 t1=pd.read_csv(PKG/"04_EXTERNAL_BLIND_AND_MODERN_BASELINES"/"task1_modern_baselines_scores.csv")
 def s1(ds,aid,cols):
  for c in cols:
   k=(ds,aid,c)
   if k not in s1.cache: s1.cache[k]=np.nan
  return [s1.cache[(ds,aid,c)] for c in cols]
 s1.cache={}
 for _,r in t1.iterrows():
  for c in ["tier1_low_Tm2","tier1_low_Titer"]: s1.cache[(r.dataset,r.antibody_id,c)]=r.get(c,np.nan)
 df["tier1_low_Tm2"]=[s1.cache.get((r.cohort,r.antibody_id,"tier1_low_Tm2"),np.nan) for _,r in df.iterrows()]
 df["tier1_low_Titer"]=[s1.cache.get((r.cohort,r.antibody_id,"tier1_low_Titer"),np.nan) for _,r in df.iterrows()]
 # masks/cohorts
 def mco(co): return (df.cohort==co).values
 mJ=mco("Jain137"); m1=mco("GDPa1"); m1s=m1&(df.strict_unseen.values.astype(bool)); m3=mco("GDPa3"); mT=mco("Tg32"); mV=mco("VHH_library160"); mI=mco("VHH_index48")
 # save analysis-ready csv (normalized ids/features labels not embeddings)
 df.to_csv(OUT/"task2_analysis_rows.csv",index=False)
 metrics=[]; comps=[]
 def add(model,fam,cohort,endpoint,n,npos,auroc=None,rho=None,ci=None,note=""):
  metrics.append({"model":model,"family":fam,"cohort":cohort,"endpoint":endpoint,"n":int(n),"n_pos":None if npos is None else int(npos),"auroc":auroc,"auroc_ci_low":None if ci is None else ci[0],"auroc_ci_high":None if ci is None else ci[1],"spearman_oriented":rho,"note":note})
 # ---------- zero-shot ESM2 vs ECHO: Tier2 multi_flag ----------
 z=-df.ESM2_LL_mean.values.astype(float)
 for co,mask in [("GDPa1_ALL",m1),("GDPa1_STRICT_UNSEEN",m1s),("GDPa3",m3),("Jain137",mJ)]:
  e=df.echo_whole_R_LSE_A.values; ec=df.echo_cdr_R_LSE_A.values; y=df.multi_flag.values.astype(float)
  mm=mask&np.isfinite(y); yy=y[mm]; es=e[mm]; ecs=ec[mm]; zs=z[mm]
  for nm,sc in [("ECHO_whole_R_LSE_A",es),("ECHO_CDR_R_LSE_A",ecs),("ESM2_zero_shot_-LL",zs)]:
   mv=np.isfinite(sc); au=auc(yy[mv],sc[mv]); ci=boot_metric(yy[mv],sc[mv],"auroc"); add(nm,"zero_shot_ECHO" if nm.startswith("ECHO") else "zero_shot_ESM2",co,"multi_flag",mv.sum(),int(yy[mv].sum()),au,None,ci,"risk orientation; higher=more bad" if nm.startswith("ECHO") else "ESM2 zero-shot LL risk = -LL")
  # paired ECHO - ESM2
  mv=np.isfinite(es)&np.isfinite(zs); obs,lo,hi,p,kk=paired(yy[mv],es[mv],zs[mv],"auroc"); comps.append({"comparison":"ECHO_whole_R_LSE_A - ESM2_zero_shot_-LL","cohort":co,"endpoint":"multi_flag","metric":"auroc_delta","delta":obs,"ci_low":lo,"ci_high":hi,"p_two_sided":p,"n":int(mv.sum()),"n_boot_valid":kk})
 # ---------- zero-shot ESM2 vs ECHO: Tier1 Titer/Tm2 & double dissociation ----------
 for co,mask in [("GDPa1_ALL",m1),("GDPa1_STRICT_UNSEEN",m1s),("GDPa3",m3)]:
  for ep,lowcol in [("Titer","tier1_low_Titer"),("Tm2","tier1_low_Tm2")]:
   lo=df[lowcol].values.astype(float); raw=df[ep].values.astype(float); e=df.echo_whole_R_LSE_A.values
   mm=mask&np.isfinite(lo); yy=lo[mm]; es=e[mm]; zs=z[mm]; raws=raw[mm]
   for nm,sc in [("ECHO_whole_R_LSE_A",es),("ESM2_zero_shot_-LL",zs)]:
    mv=np.isfinite(sc); au=auc(yy[mv],sc[mv]); ci=boot_metric(yy[mv],sc[mv],"auroc")
    add(nm,"zero_shot_ECHO" if nm.startswith("ECHO") else "zero_shot_ESM2",co,f"{ep}_low",mv.sum(),int(yy[mv].sum()),au,None,ci,"low endpoint (=bad) binary; risk score ECHO / -LL")
   mv=np.isfinite(es)&np.isfinite(zs); obs,lo_,hi,p,kk=paired(yy[mv],es[mv],zs[mv],"auroc"); comps.append({"comparison":"ECHO_whole_R_LSE_A - ESM2_zero_shot_-LL","cohort":co,"endpoint":f"{ep}_low","metric":"auroc_delta","delta":obs,"ci_low":lo_,"ci_high":hi,"p_two_sided":p,"n":int(mv.sum()),"n_boot_valid":kk})
   for nm,sc in [("ECHO_whole_R_LSE_A",es),("ESM2_zero_shot_-LL",zs)]:
    mv=np.isfinite(sc)&np.isfinite(raws); rho=sprho(sc[mv],-raws[mv]); add(nm,"zero_shot_ECHO" if nm.startswith("ECHO") else "zero_shot_ESM2",co,f"{ep}_oriented_rho",mv.sum(),None,None,rho,None,"oriented rho(risk, -raw) so positive=correctly ranks low endpoint as bad")
 # Tg32 zero-shot
 eT=df.echo_whole_R_LSE_A.values; ecT=df.echo_cdr_R_LSE_A.values; rapid=df["rapid_cl_gt_5.4"].values.astype(float)
 for nm,sc in [("ECHO_whole_R_LSE_A",eT),("ECHO_CDR_R_LSE_A",ecT),("ESM2_zero_shot_-LL",z)]:
  m=mT&np.isfinite(rapid)&np.isfinite(sc); au=auc(rapid[m],sc[m]); ci=boot_metric(rapid[m],sc[m],"auroc"); add(nm,"zero_shot_ECHO" if nm.startswith("ECHO") else "zero_shot_ESM2","Tg32","rapid_cl_gt_5.4",m.sum(),int(rapid[m].sum()),au,None,ci,"rapid CL binary risk")
 m=mT&np.isfinite(rapid)&np.isfinite(eT)&np.isfinite(z); obs,lo_,hi,p,kk=paired(rapid[m],eT[m],z[m],"auroc"); comps.append({"comparison":"ECHO_whole_R_LSE_A - ESM2_zero_shot_-LL","cohort":"Tg32","endpoint":"rapid_cl_gt_5.4","metric":"auroc_delta","delta":obs,"ci_low":lo_,"ci_high":hi,"p_two_sided":p,"n":int(m.sum()),"n_boot_valid":kk})
 for ep,dirn in [("cl_ml_day_kg",1),("t12_h",-1)]:
  raw=df[ep].values.astype(float)
  for nm,sc in [("ECHO_whole_R_LSE_A",eT),("ESM2_zero_shot_-LL",z)]:
   m=mT&np.isfinite(raw)&np.isfinite(sc); rho=sprho(sc[m],raw[m]*dirn); add(nm,"zero_shot_ECHO" if nm.startswith("ECHO") else "zero_shot_ESM2","Tg32",f"{ep}_oriented",m.sum(),None,None,rho,None,"oriented rho(risk, direction) with direction=+CL / -t12")
  for ep2 in ["cl_ml_day_kg","t12_h"]:
   raw2=df[ep2].values.astype(float); d2=1 if ep2=="cl_ml_day_kg" else -1; m=mT&np.isfinite(raw2)&np.isfinite(eT)&np.isfinite(z); obs,lo_,hi,p,kk=paired(raw2[m]*d2,eT[m],z[m],"spearman"); comps.append({"comparison":"ECHO_whole_R_LSE_A - ESM2_zero_shot_-LL","cohort":"Tg32","endpoint":ep2+"_oriented","metric":"spearman_delta","delta":obs,"ci_low":lo_,"ci_high":hi,"p_two_sided":p,"n":int(m.sum()),"n_boot_valid":kk})
 # VHH zero-shot FACS + index
 for cohort,mask,ep,echocol in [("VHH_library160",mV,"label_binary","echo_ACSINS_cdr_R_LSE_A")]:
  y=df[ep].values.astype(float); e=df[echocol].values; epbs=df.echo_PBS74_cdr_R_LSE_A.values
  for nm,sc in [("ECHO_ACSINS_LOW_CDR_R_LSE_A",e),("ECHO_PBS74_CDR_R_LSE_A",epbs),("ESM2_zero_shot_-LL",z)]:
   m=mask&np.isfinite(y)&np.isfinite(sc); au=auc(y[m],sc[m]); ci=boot_metric(y[m],sc[m],"auroc"); add(nm,"zero_shot_ECHO" if nm.startswith("ECHO") else "zero_shot_ESM2",cohort,"label_binary",m.sum(),int(y[m].sum()),au,None,ci,"FACS high-vs-low polyreactivity; ECHO high=risk; ESM2 -LL=risk")
  m=mask&np.isfinite(y)&np.isfinite(e)&np.isfinite(z); obs,lo_,hi,p,kk=paired(y[m],e[m],z[m],"auroc"); comps.append({"comparison":"ECHO_ACSINS_LOW_CDR_R_LSE_A - ESM2_zero_shot_-LL","cohort":cohort,"endpoint":"label_binary","metric":"auroc_delta","delta":obs,"ci_low":lo_,"ci_high":hi,"p_two_sided":p,"n":int(m.sum()),"n_boot_valid":kk})
 yI=df.biorep_average.values.astype(float); eI=df.echo_ACSINS_cdr_R_LSE_A.values; eIpb=df.echo_PBS74_whole_R_LSE_A.values
 for nm,sc in [("ECHO_ACSINS_LOW_CDR_R_LSE_A",eI),("ECHO_PBS74_whole_R_LSE_A",eIpb),("ESM2_zero_shot_-LL",z)]:
  m=mI&np.isfinite(yI)&np.isfinite(sc); rho=sprho(sc[m],yI[m]); add(nm,"zero_shot_ECHO" if nm.startswith("ECHO") else "zero_shot_ESM2","VHH_index48","biorep_average",m.sum(),None,None,rho,None,"continuous PSR; ECHO oriented rho; ESM2 -LL vs PSR (higher=worse)")
 for nm,sc in [("ECHO_ACSINS_LOW_CDR_R_LSE_A",eI),("ESM2_zero_shot_-LL",z)]:
  m=mI&np.isfinite(yI)&np.isfinite(sc); rho=sprho(sc[m],yI[m]); comps.append({"comparison":"ECHO_ACSINS_LOW_CDR_R_LSE_A - ESM2_zero_shot_-LL","cohort":"VHH_index48","endpoint":"biorep_average","metric":"spearman_delta","delta":rho if False else None,"n":int(m.sum())})
 log("starting supervised probes")
 def logit_fit(Xtr,ytr,Xte):
  if len(np.unique(ytr))<2: return np.full(len(Xte),np.nan),np.nan,np.nan
  # Fast semi-nested protocol: inner 5-fold LogisticRegressionCV selects C on training; outer 5-fold CV at selected C; final refit.
  selector=Pipeline([("sc",StandardScaler()),("clf",LogisticRegressionCV(Cs=np.logspace(-3,3,13),cv=StratifiedKFold(5,shuffle=True,random_state=SEED),scoring="roc_auc",solver="liblinear",class_weight="balanced",max_iter=5000,random_state=SEED))])
  selector.fit(Xtr,ytr); clf=selector.named_steps["clf"]; C=float(clf.C_[0])
  sc=clf.scores_[1]; best=int(np.argmax(sc.mean(0))); idauc=float(np.mean(sc[:,best]))  # 5-fold CV AUROC at best C (C selected on training; no outer loop)
  return selector.predict_proba(Xte)[:,1],idauc,C
 def ridge_fit(Xtr,ytr,Xte):
  m=np.isfinite(ytr); Xtr=Xtr[m]; ytr=ytr[m]
  pipe=Pipeline([("sc",StandardScaler()),("reg",RidgeCV(alphas=np.logspace(-3,3,13),cv=KFold(5,shuffle=True,random_state=SEED)))])
  oof=cross_val_predict(pipe,Xtr,ytr,cv=KFold(5,shuffle=True,random_state=SEED)); idrho=sprho(oof,ytr)
  pipe.fit(Xtr,ytr); return pipe.predict(Xte),idrho,float(pipe.named_steps["reg"].alpha_)
 # Experiment A: Jain -> OOD; B: GDPa1 -> OOD
 for train_name,ctr in [("Jain137","Jain137"),("GDPa1","GDPa1")]:
  mtr=(df.cohort==ctr).values; ytr=df.multi_flag.values.astype(float); mtr2=mtr&np.isfinite(ytr)
  # A1/B1 960 concat IgG targets
  predsJ={}; idauc=None
  for tgt,mask in [("GDPa1_STRICT_UNSEEN",m1s),("GDPa3",m3),("Tg32",mT)]:
   if train_name=="GDPa1" and tgt=="GDPa1_STRICT_UNSEEN": continue
   pr,idauc,C=logit_fit(X[mtr2],ytr[mtr2],X[mask]); predsJ[tgt]=pr
   if tgt=="Tg32":
    rapid=df["rapid_cl_gt_5.4"].values.astype(float); ys=rapid[mask]; mv=np.isfinite(ys); au=auc(ys[mv],pr[mv]); ci=boot_metric(ys[mv],pr[mv],"auroc"); add(f"ESM2_logistic_{train_name}_concat960","supervised_ESM2",tgt,"rapid_cl_gt_5.4",mv.sum(),int(ys[mv].sum()),au,None,ci,f"train={train_name} multi_flag; ID CV AUROC={idauc:.3f}; C={C:g}")
   else:
    y=df.multi_flag.values.astype(float); ys=y[mask]; mv=np.isfinite(ys); au=auc(ys[mv],pr[mv]); ci=boot_metric(ys[mv],pr[mv],"auroc"); add(f"ESM2_logistic_{train_name}_concat960","supervised_ESM2",tgt,"multi_flag",mv.sum(),int(ys[mv].sum()),au,None,ci,f"train={train_name} multi_flag; ID CV AUROC={idauc:.3f}; C={C:g}")
  # paired vs ECHO on each OOD (Logistic)
  for tgt,mask,ep,good in [("GDPa1_STRICT_UNSEEN",m1s,"multi_flag",False),("GDPa3",m3,"multi_flag",False),("Tg32",mT,"rapid_cl_gt_5.4",False)]:
   if train_name=="GDPa1" and tgt=="GDPa1_STRICT_UNSEEN": continue
   y=df[ep].values.astype(float); e=df.echo_whole_R_LSE_A.values; pr=predsJ[tgt]; ys=y[mask]; es=e[mask]; mv=np.isfinite(ys)&np.isfinite(es); obs,lo_,hi,p,kk=paired(ys[mv],es[mv],pr[mv],"auroc"); comps.append({"comparison":f"ECHO_whole_R_LSE_A - ESM2_logistic_{train_name}_concat960","cohort":tgt,"endpoint":ep,"metric":"auroc_delta","delta":obs,"ci_low":lo_,"ci_high":hi,"p_two_sided":p,"n":int(mv.sum()),"n_boot_valid":kk})
  # A2/B2 480 mean cross-scaffold to VHH FACS + index48 continuous
  yv=df.label_binary.values.astype(float); mtrm=mtr&np.isfinite(yv); # Jain has no label_binary! train on multi_flag instead: ytr multi_flag
  prV,idaucV,Cv=logit_fit(XM[mtr2],ytr[mtr2],XM[mV]); yvs=yv[mV]; mvv=np.isfinite(yvs); au=auc(yvs[mvv],prV[mvv]); ci=boot_metric(yvs[mvv],prV[mvv],"auroc"); add(f"ESM2_logistic_{train_name}_mean480","supervised_ESM2","VHH_library160","label_binary",mvv.sum(),int(yvs[mvv].sum()),au,None,ci,f"train={train_name} multi_flag on 480-d Fv_mean/VH; ID CV AUROC={idaucV:.3f}; C={Cv:g}")
  e=df.echo_ACSINS_cdr_R_LSE_A.values; es=e[mV]; mvv=mvv&np.isfinite(es); obs,lo_,hi,p,kk=paired(yvs[mvv],es[mvv],prV[mvv],"auroc"); comps.append({"comparison":f"ECHO_ACSINS_LOW_CDR_R_LSE_A - ESM2_logistic_{train_name}_mean480","cohort":"VHH_library160","endpoint":"label_binary","metric":"auroc_delta","delta":obs,"ci_low":lo_,"ci_high":hi,"p_two_sided":p,"n":int(mvv.sum()),"n_boot_valid":kk})
  # index48 continuous: Spearman prediction vs biorep (fit same 480-d model, predict index48)
  yI=df.biorep_average.values.astype(float); prI,idI,ci_=logit_fit(XM[mtr2],ytr[mtr2],XM[mI]); yis=yI[mI]; mvi=np.isfinite(yis); rhoI=sprho(prI[mvi],yis[mvi]); add(f"ESM2_logistic_{train_name}_mean480","supervised_ESM2","VHH_index48","biorep_average_pred_rho",mvi.sum(),None,None,rhoI,None,f"train={train_name} multi_flag; prediction vs continuous PSR; ID CV AUROC={idI:.3f}; C={ci_:g}")
 # Ridge continuous probes GDPa1 -> GDPa3, Tg32 PK, VHH
 for train_name,ctr in [("Jain137","Jain137"),("GDPa1","GDPa1")]:
  mtr=(df.cohort==ctr).values; Xtr_use=X if train_name!="Jain137" else X
  for ep in ["Titer","Tm2","PR_Ova","PR_CHO","HIC","AC-SINS_pH7.4"]:
   ytr=df[ep].values.astype(float); mtr2=mtr&np.isfinite(ytr)
   if mtr2.sum()<20: continue
   for tgt,mask in [("GDPa3",m3),("Tg32",mT),("VHH_library160",mV)]:
    if train_name=="GDPa1" and tgt=="GDPa1_STRICT_UNSEEN": continue
    Xte=(XM[mask] if tgt=="VHH_library160" else X[mask])
    if tgt=="VHH_library160":
     yv=df.label_binary.values.astype(float); yvs=yv[mask]; mvv=np.isfinite(yvs); pr,idrho,alpha=ridge_fit(XM[mtr2],ytr[mtr2],XM[mask]); au=auc(yvs[mvv],pr[mvv]); ci=boot_metric(yvs[mvv],pr[mvv],"auroc"); add(f"ESM2_ridge_{train_name}_{ep}_mean480","supervised_ESM2","VHH_library160",f"{ep}->label_binary",mvv.sum(),int(yvs[mvv].sum()),au,None,ci,f"train={train_name} {ep} on 480-d mean; ID CV rho={idrho:.3f}; alpha={alpha:g}")
    elif tgt=="Tg32":
     rapid=df["rapid_cl_gt_5.4"].values.astype(float); rs=rapid[mask]; mvv=np.isfinite(rs); pr,idrho,alpha=ridge_fit(X[mtr2],ytr[mtr2],X[mask]); au=auc(rs[mvv],pr[mvv]); ci=boot_metric(rs[mvv],pr[mvv],"auroc")
     # also CL/t12 correlation of prediction
     rCL=sprho(pr,df.cl_ml_day_kg.values[mask]); rt12=sprho(pr,-df.t12_h.values[mask])
     add(f"ESM2_ridge_{train_name}_{ep}_concat960","supervised_ESM2","Tg32",f"{ep}->rapid_cl_gt_5.4",mvv.sum(),int(rs[mvv].sum()),au,None,ci,f"train={train_name} {ep}; ID CV rho={idrho:.3f}; rho(CL)={rCL:.3f}; rho(oriented t12)={rt12:.3f}; alpha={alpha:g}")
    else:
     yt=df[ep].values.astype(float); yts=yt[mask]; mvv=np.isfinite(yts); pr,idrho,alpha=ridge_fit(X[mtr2],ytr[mtr2],X[mask]); rho=sprho(pr[mvv],yts[mvv]); add(f"ESM2_ridge_{train_name}_{ep}_concat960","supervised_ESM2","GDPa3",f"{ep}_oriented",mvv.sum(),None,None,rho,None,f"train={train_name} {ep}; ID CV rho={idrho:.3f}; alpha={alpha:g}")
 log("supervised probes done; saving metrics/comps")
 md=pd.DataFrame(metrics); md.to_csv(OUT/"task2_esm2_ood_metrics.csv",index=False)
 cd=pd.DataFrame(comps); cd.to_csv(OUT/"task2_paired_comparisons.csv",index=False)
 # headline extraction
 def M(model,cohort,ep): 
  q=md[(md.model==model)&(md.cohort==cohort)&(md.endpoint==ep)]; return q.iloc[0].to_dict() if len(q) else None
 def C(comp,cohort,ep):
  q=cd[(cd.comparison==comp)&(cd.cohort==cohort)&(cd.endpoint==ep)]; return q.iloc[0].to_dict() if len(q) else None
 summary={"schema":"echo_v63_plm.task2_supervised_ood.v1","generated_utc":datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),"core_sha256_start":h0,"core_sha256_end":sha(CORE),"n_rows":len(df),"embeddings":"esm2_t12_35M_UR50D 480-d mean-pool, layer 12; WT marginal LL (not masked)","zero_shot_headline":{
  "GDPa1_ALL_multi_flag":{m:M(m,"GDPa1_ALL","multi_flag") for m in ["ECHO_whole_R_LSE_A","ECHO_CDR_R_LSE_A","ESM2_zero_shot_-LL"]},
  "GDPa1_STRICT_UNSEEN_multi_flag":{m:M(m,"GDPa1_STRICT_UNSEEN","multi_flag") for m in ["ECHO_whole_R_LSE_A","ECHO_CDR_R_LSE_A","ESM2_zero_shot_-LL"]},
  "GDPa3_multi_flag":{m:M(m,"GDPa3","multi_flag") for m in ["ECHO_whole_R_LSE_A","ECHO_CDR_R_LSE_A","ESM2_zero_shot_-LL"]},
  "Jain137_multi_flag":{m:M(m,"Jain137","multi_flag") for m in ["ECHO_whole_R_LSE_A","ECHO_CDR_R_LSE_A","ESM2_zero_shot_-LL"]},
  "Tg32_rapid":{m:M(m,"Tg32","rapid_cl_gt_5.4") for m in ["ECHO_whole_R_LSE_A","ECHO_CDR_R_LSE_A","ESM2_zero_shot_-LL"]},
  "VHH156_FACS":{m:M(m,"VHH_library160","label_binary") for m in ["ECHO_ACSINS_LOW_CDR_R_LSE_A","ECHO_PBS74_CDR_R_LSE_A","ESM2_zero_shot_-LL"]},
  "VHH48_index_ACSINS_rho":{m:M(m,"VHH_index48","biorep_average") for m in ["ECHO_ACSINS_LOW_CDR_R_LSE_A","ECHO_PBS74_whole_R_LSE_A","ESM2_zero_shot_-LL"]}},
  "tier1_double_dissociation_ESM2":{co:{ep:{m:M(m,co,ep) for m in ["ECHO_whole_R_LSE_A","ESM2_zero_shot_-LL"]} for ep in ["Titer_low","Tm2_low"]} for co in ["GDPa1_ALL","GDPa1_STRICT_UNSEEN","GDPa3"]},
  "paired_comparisons_headline":[C("ECHO_whole_R_LSE_A - ESM2_zero_shot_-LL",co,"multi_flag") for co in ["GDPa1_ALL","GDPa1_STRICT_UNSEEN","GDPa3","Jain137"] if C("ECHO_whole_R_LSE_A - ESM2_zero_shot_-LL",co,"multi_flag")]+[C("ECHO_whole_R_LSE_A - ESM2_zero_shot_-LL","Tg32","rapid_cl_gt_5.4"),C("ECHO_ACSINS_LOW_CDR_R_LSE_A - ESM2_zero_shot_-LL","VHH_library160","label_binary")],
  "supervised_summary":[r for r in md.to_dict("records") if r["family"]=="supervised_ESM2"],
  "supervised_paired_comparisons":cd.to_dict("records"),
  "metrics_csv":"task2_esm2_ood_metrics.csv","paired_csv":"task2_paired_comparisons.csv","analysis_rows":"task2_analysis_rows.csv","notes":["ESM2 zero-shot risk = -ESM2_LL_mean (mean of VH/VL chain mean LL); ECHO risk = echo_whole_R_LSE_A (whole); VHH ECHO primary shown = ACSINS_LOW CDR + PBS74 CDR.","Supervised: StandardScaler+LogisticRegressionCV(Cs=logspace(-3,3,13), 5-fold stratified, class_weight=balanced, liblinear) selects C and reports 5-fold CV AUROC at best C on training (semi-nested/time-boxed: no separate outer CV loop; disclosed); final refit on all training rows. RidgeCV(alphas=logspace(-3,3,13), 5-fold) continuous; ID rho from outer cross_val_predict.","Experiment A trains Jain137; Experiment B trains GDPa1_ALL; GDPa1_STRICT_UNSEEN is OOD only for Jain-trained (it is IN the GDPa1_ALL training set; not reported as OOD for B).","VHH library160 labels: 156 (78 high/78 low); index48 has no binary label (continuous PSR only).","All 5000 paired bootstrap; two-sided sign p with finite resamples (minimum nonzero p≈0.0004); p values are descriptive, no multiplicity correction."]}
 (OUT/"task2_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
 log(f"DONE Task2 metrics={len(md)} comparisons={len(cd)} seconds={time.time()-t0:.1f}")
if __name__=="__main__": main()
