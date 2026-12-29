"""ECHO v6.3 PLM benchmark Task 1: ESM-2 (35M) embeddings + WT marginal LL across 5 cohorts.
Zero HF login: fair-esm loads cached Meta weights. Pure CPU. Core SHA locked.
"""
from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"]="4"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="4"
import hashlib,json,sys,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]; R=ROOT
PKG=R/"results"/"ECHO_MANUSCRIPT_PACKAGE_V63"; OUT=R/"results"/"echo_v63_plm"; OUT.mkdir(parents=True,exist_ok=True)
CORE=R/"scripts"/"echo_v63"/"echo63_core.py"; EXPECT="fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
def sha(p):
 h=hashlib.sha256(); f=open(p,"rb")
 for c in iter(lambda:f.read(1<<20),b""): h.update(c)
 f.close(); return h.hexdigest()
def log(msg):
 s=f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"; print(s,flush=True)
 with open(OUT/"PROGRESS_LOG.md","a",encoding="utf-8") as f: f.write(f"- {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | plm | {msg}\n")
def assert_core(where):
 h=sha(CORE)
 if h!=EXPECT: raise SystemExit(f"CORE SHA MISMATCH at {where}: {h}")
 return h
AA3={"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M","SEC":"U","PYL":"O"}
def pdb_seq(path):
 out={}
 for l in open(path,errors="ignore"):
  if l.startswith("ATOM") and l[12:16].strip()=="CA":
   ch=l[21]; aa=AA3.get(l[17:20].strip())
   if aa: out.setdefault(ch,[]).append(aa)
 return {k:"".join(v) for k,v in out.items()}
def main():
 t0=time.time(); h0=assert_core("start"); log(f"START Task1 ESM2 extract; core OK {h0[:12]}")
 # ---------------- load cohorts ----------------
 t1=pd.read_csv(PKG/"04_EXTERNAL_BLIND_AND_MODERN_BASELINES"/"task1_modern_baselines_scores.csv")
 g1=pd.read_csv(PKG/"04_EXTERNAL_BLIND_AND_MODERN_BASELINES"/"phase1_gdpa1_scores.csv").set_index("antibody_id")
 g3=pd.read_csv(PKG/"04_EXTERNAL_BLIND_AND_MODERN_BASELINES"/"phase1_gdpa3_scores.csv").set_index("antibody_id")
 tg=pd.read_csv(PKG/"05_CROSS_SCAFFOLD_VHH_AND_3D_PK"/"task3_tg32_3d_scores.csv")
 vh=pd.read_csv(PKG/"05_CROSS_SCAFFOLD_VHH_AND_3D_PK"/"task4_vhh_scores.csv")
 rows=[]; seqs={}; meta={}
 ECHO6=["echo_whole_R_LSE_A","echo_cdr_R_LSE_A","echo_whole_R_hyd_em","echo_cdr_R_hyd_em","echo_whole_R_anion","echo_cdr_R_anion"]
 # Jain137: sequences from PDB (raw CA order); ECHO/labels from task1 scores
 for _,r in t1[t1.dataset=="Jain137"].sort_values("antibody_id").iterrows():
  aid=str(r.antibody_id); ss=pdb_seq(r.pdb_path); vhh=ss.get("H",""); vll=ss.get("L","")
  key=("Jain137",aid); sid=f"Jain137::{aid}"
  row={"cohort":"Jain137","row_id":sid,"antibody_id":aid,"antibody_name":aid,"pdb_name":r.pdb_name,"sequence_VH":vhh,"sequence_VL":vll,"len_VH":len(vhh),"len_VL":len(vll),"strict_unseen":False}
  for e in ECHO6: row[e]=r.get(e,np.nan)
  for e in ["multi_flag","PR_Ova","PR_CHO","HIC","AC-SINS_pH6.0","AC-SINS_pH7.4","Tm2","Titer","PSR","CIC","BVP","AC_SINS","ELISA"]: row[e]=r.get(e,np.nan)
  row["TAP_PSH"]=r.get("TAP_PSH",np.nan); row["TAP_n_flags"]=r.get("TAP_n_flags",np.nan); row["MPNN_LL_mean"]=r.get("MPNN_LL_mean",np.nan); row["SolMPNN_LL_mean"]=r.get("SolMPNN_LL_mean",np.nan)
  rows.append(row); seqs[sid]=("Jain137",vhh,vll,None)
 # GDPa1 + GDPa3 from task1 scores, sequences from phase1 files
 for ds,src in [("GDPa1",g1),("GDPa3",g3)]:
  for _,r in t1[t1.dataset==ds].sort_values("antibody_id").iterrows():
   aid=str(r.antibody_id); ss=src.loc[aid]; vhh=str(ss["vh_protein_sequence"]); vll=str(ss["vl_protein_sequence"])
   # sanity: match raw task1 sequence length if available; report any issue
   key=("GDPa1" if ds=="GDPa1" else "GDPa3",aid); sid=f"{ds}::{aid}"
   row={"cohort":ds,"row_id":sid,"antibody_id":aid,"antibody_name":r.antibody_name,"pdb_name":r.pdb_name,"sequence_VH":vhh,"sequence_VL":vll,"len_VH":len(vhh),"len_VL":len(vll),"strict_unseen":bool(r.strict_unseen) if ds=="GDPa1" else True}
   for e in ECHO6: row[e]=r.get(e,np.nan)
   for e in ["multi_flag","PR_Ova","PR_CHO","HIC","AC-SINS_pH6.0","AC-SINS_pH7.4","Tm2","Titer","PSR","CIC","BVP","AC_SINS","ELISA"]: row[e]=r.get(e,np.nan)
   row["TAP_PSH"]=r.get("TAP_PSH",np.nan); row["TAP_n_flags"]=r.get("TAP_n_flags",np.nan); row["MPNN_LL_mean"]=r.get("MPNN_LL_mean",np.nan); row["SolMPNN_LL_mean"]=r.get("SolMPNN_LL_mean",np.nan)
   rows.append(row); seqs[sid]=(ds,vhh,vll,None)
 # Tg32: heavy/light + PK labels + ECHO 3D primary plasma whole/CDR R_LSE_A
 for i,r in tg.iterrows():
  aid=str(r.get("row_id",f"tg32_{i+1:02d}")); sid=f"Tg32::{aid}"; vhh=str(r["heavy"]); vll=str(r["light"])
  row={"cohort":"Tg32","row_id":sid,"antibody_id":aid,"antibody_name":aid,"pdb_name":r.get("pdb_path",aid),"sequence_VH":vhh,"sequence_VL":vll,"len_VH":len(vhh),"len_VL":len(vll),"strict_unseen":False,
       "cl_ml_day_kg":r.get("cl_ml_day_kg",np.nan),"t12_h":r.get("t12_h",np.nan),"fcrn_ng_ml":r.get("fcrn_ng_ml",np.nan),"rapid_cl_gt_5.4":r.get("rapid_cl_gt_5.4",np.nan),
       "echo_whole_R_LSE_A":r.get("primary_plasma_310.15K_HH__whole__R_LSE_A_scaf",np.nan),"echo_cdr_R_LSE_A":r.get("primary_plasma_310.15K_HH__cdr__R_LSE_A_scaf",np.nan),
       "echo_whole_R_hyd_em":r.get("primary_plasma_310.15K_HH__whole__R_hyd_em_scaf",np.nan),"echo_cdr_R_hyd_em":r.get("primary_plasma_310.15K_HH__cdr__R_hyd_em_scaf",np.nan),
       "echo_whole_R_anion":r.get("primary_plasma_310.15K_HH__whole__R_anion_scaf",np.nan),"echo_cdr_R_anion":r.get("primary_plasma_310.15K_HH__cdr__R_anion_scaf",np.nan),
       "TAP_PSH":r.get("TAP_PSH",np.nan),"TAP_n_flags":r.get("TAP_n_flags",np.nan),"MPNN_LL_mean":r.get("MPNN_LL_mean",np.nan),"SolMPNN_LL_mean":r.get("SolMPNN_LL_mean",np.nan)}
  rows.append(row); seqs[sid]=("Tg32",vhh,vll,None)
 # VHH Harvey: index48 + library160
 for i,r in vh.iterrows():
  coh="VHH_index48" if r.cohort=="index48" else "VHH_library160"; aid=str(r.vhh_id); sid=f"{coh}::{aid}"; vhh=str(r.sequence_vh)
  row={"cohort":coh,"row_id":sid,"antibody_id":aid,"antibody_name":aid,"pdb_name":aid,"sequence_VH":vhh,"sequence_VL":"","len_VH":len(vhh),"len_VL":0,"strict_unseen":False,
       "label_binary":r.get("label_binary",np.nan),"biorep_average":r.get("biorep_average",np.nan),
       "echo_PBS74_whole_R_LSE_A":r.get("PBS74_whole_R_LSE_A_nat",np.nan),"echo_PBS74_cdr_R_LSE_A":r.get("PBS74_cdr_R_LSE_A_nat",np.nan),
       "echo_ACSINS_whole_R_LSE_A":r.get("ACSINS_LOW_whole_R_LSE_A_nat",np.nan),"echo_ACSINS_cdr_R_LSE_A":r.get("ACSINS_LOW_cdr_R_LSE_A_nat",np.nan),
       "echo_HIC_whole_R_LSE_A":r.get("HIC_AS15_whole_R_LSE_A_nat",np.nan),"echo_HIC_cdr_R_LSE_A":r.get("HIC_AS15_cdr_R_LSE_A_nat",np.nan),
       "TAP_PSH":r.get("TAP_PSH",np.nan),"TAP_PPC":r.get("TAP_PPC",np.nan),"TAP_CDR_len":r.get("TAP_CDR_len",np.nan)}
  rows.append(row); seqs[sid]=(coh,vhh,"",None)
 df=pd.DataFrame(rows); log(f"loaded rows={len(df)} cohorts={df.cohort.value_counts().to_dict()}")
 assert len(df)==708, len(df)
 # ---------------- ESM-2 model ----------------
 import torch, esm
 model, alphabet = esm.pretrained.esm2_t12_35M_UR50D(); model.eval(); model=model.float()
 torch.set_num_threads(4)
 ckpt=Path.home()/".cache"/"torch"/"hub"/"checkpoints"/"esm2_t12_35M_UR50D.pt"
 model_name="esm2_t12_35M_UR50D"; model_sha=sha(ckpt) if ckpt.exists() else None; log(f"model {model_name} ckpt_sha={str(model_sha)[:16]} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")
 bc=alphabet.get_batch_converter()
 # unique chains
 chains={}
 for sid,(coh,vhh,vll,_) in seqs.items():
  if vhh: chains[("H",vhh)]=1
  if vll: chains[("L",vll)]=1
 keys=list(chains.keys()); keys.sort(key=lambda x:len(x[1])); log(f"unique chains={len(keys)} total residues={sum(len(k[1]) for k in keys)}")
 LL={}; EMB={}; t1s=time.time()
 for bi in range(0,len(keys),16):
  batch=keys[bi:bi+16]; labels=[f"{k[0]}_{bi+j}" for j,k in enumerate(batch)]; data=[(f"{k[0]}_{bi+j}",k[1]) for j,k in enumerate(batch)]
  _,_,toks=bc(data); toks=torch.tensor(toks)
  with torch.no_grad(): out=model(toks, repr_layers=[12], return_contacts=False)
  logp=out["logits"].log_softmax(-1); rep=out["representations"][12]
  for j,k in enumerate(batch):
   s=k[1]; L=len(s); obs=toks[j,1:L+1]; lp=logp[j,torch.arange(1,L+1),obs].cpu().numpy().astype(np.float32)
   e=rep[j,1:L+1].mean(0).cpu().numpy().astype(np.float32)
   LL[k]=(float(lp.mean()),float(lp.sum())); EMB[k]=e
  if bi==0 or (bi//16)%10==0: log(f"ESM batch {bi+len(batch)}/{len(keys)} elapsed={time.time()-t1s:.1f}s")
 log(f"ESM forward done {len(keys)} chains in {time.time()-t1s:.1f}s; core check {assert_core('after forward')[:12]}")
 # ---------------- assemble per-row features ----------------
 dmodel=480; N=len(df); VH=np.zeros((N,dmodel),np.float32); VL=np.zeros((N,dmodel),np.float32); VL_mask=np.zeros(N,bool)
 llh=np.full(N,np.nan); lll=np.full(N,np.nan); normh=np.full(N,np.nan); norml=np.full(N,np.nan); llsw=np.full(N,np.nan)
 for i,r in df.iterrows():
  coh=r.cohort; sid=r.row_id; vhh=r.sequence_VH; vll=r.sequence_VL
  if vhh:
   LL[k]=LL.get(("H",vhh),LL.get(("H",vhh))); LH,SH=LL[("H",vhh)]; VH[i]=EMB[("H",vhh)]; llh[i]=LH; normh[i]=float(np.linalg.norm(VH[i]))
  if vll:
   LL[k]=LL.get(("L",vll),LL.get(("L",vll))); LLv,SL=LL[("L",vll)]; VL[i]=EMB[("L",vll)]; VL_mask[i]=True; lll[i]=LLv; norml[i]=float(np.linalg.norm(VL[i])); llsw[i]=(LH*len(vhh)+LLv*len(vll))/(len(vhh)+len(vll))
  else: llsw[i]=llh[i]
 df["ESM2_model"]=model_name; df["ESM2_LL_H"]=llh; df["ESM2_LL_L"]=lll; df["ESM2_LL_mean"]=np.where(VL_mask,(llh+lll)/2,llh); df["ESM2_LL_residue_weighted"]=llsw; df["ESM2_emb_norm_H"]=normh; df["ESM2_emb_norm_L"]=norml
 # embedding matrices & Fv mean/concat
 Fvmean=np.where(VL_mask[:,None],0.5*(VH+VL),VH).astype(np.float32)
 Fvconcat=np.zeros((N,2*dmodel),np.float32); Fvconcat[:,:dmodel]=VH; Fvconcat[:,dmodel:]=VL
 np.savez_compressed(OUT/"esm2_embeddings.npz", row_id=df.row_id.values.astype(str), cohort=df.cohort.values.astype(str), VH=VH, VL=VL, VL_mask=VL_mask, Fv_mean=Fvmean, Fv_concat=Fvconcat, EMB_DIM=np.array([dmodel]), model=np.array([model_name]))
 df.to_csv(OUT/"task1_esm2_zeroshot_scores.csv",index=False)
 info={"schema":"echo_v63_plm.task1_esm2_extract.v1","generated_utc":datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),"core_sha256":h0,"core_sha_end":assert_core("end"),"model":model_name,"model_ckpt":str(ckpt),"model_ckpt_sha256":model_sha,"params_M":round(sum(p.numel() for p in model.parameters())/1e6,1),"embedding_dim":dmodel,"n_rows":int(N),"cohorts":df.cohort.value_counts().to_dict(),"n_unique_chains":len(keys),"total_residues_scored":int(sum(len(k[1]) for k in keys)),"zero_shot_definition":"ESM2_WT_LL_mean = mean over residues of log P(observed aa | full wt sequence) for each chain; ESM2_LL_mean = mean of VH/VL chain means; higher = more natural; risk orientation -LL for Tier-2, +LL for Tier-1. PLL is WT marginal LL, not masked pseudo-LL.","embedding_definition":"mean pool over residue tokens (exclude BOS/EOS), layer 12, 480-d; Fv_mean=0.5(VH+VL) for IgG and VH for VHH; Fv_concat=[VH;VL] for IgG only (VHH VL zeros, mask false).","sequences":{"Jain137":"extracted from CA residues in cached Jain137 Fv PDBs (chain H/L; PDB numbering gaps ignored); GDPa1/GDPa3 vh_protein_sequence/vl_protein_sequence from phase1 score tables; Tg32 heavy/light from task3 scores; VHH sequence_vh from task4 scores","alignment":"row_id = cohort::antibody_id; all rows keyed to task1/task3/task4 score tables; n=137+244+80+43+48+156=708","duplicate_sequences":int(len(df)-df[['cohort','sequence_VH','sequence_VL']].drop_duplicates().shape[0])},"seconds":round(time.time()-t0,1),"files":{"embeddings":"esm2_embeddings.npz","zero_shot":"task1_esm2_zeroshot_scores.csv"}}
 (OUT/"task1_summary.json").write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding="utf-8")
 log(f"DONE Task1 rows={N} seqs_dup={info['sequences']['duplicate_sequences']} emb={os.path.getsize(OUT/'esm2_embeddings.npz')/1e6:.2f}MB csv={os.path.getsize(OUT/'task1_esm2_zeroshot_scores.csv')/1e6:.2f}MB seconds={time.time()-t0:.1f}")
if __name__=="__main__": main()
