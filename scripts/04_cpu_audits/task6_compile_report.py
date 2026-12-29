"""ECHO v6.3 NC-boost Task 6: validate deliverables, build <5 MB upload pack + external SHA manifest."""
from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"]="4"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="4"
import hashlib,json,sys,zipfile
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]; R=ROOT; OUT=R/"results"/"echo_v63_nc_boost"; CORE=R/"scripts"/"echo_v63"/"echo63_core.py"; EXPECT="fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6"
def sha(p):
 h=hashlib.sha256(); f=open(p,"rb")
 for c in iter(lambda:f.read(1<<20),b""): h.update(c)
 f.close(); return h.hexdigest()
def main():
 assert sha(CORE)==EXPECT
 req=["NC_BOOST_REPORT.md","PROGRESS_LOG.md","task1_fig6_independent_scores.csv","task1_cocrystal_interface_audit.csv","task1_cocrystal_per_mab.csv","task1_summary.json","task2_ablation_and_composite.csv","task2_summary.json","task3_kappa_lambda_stratification.csv","task3_cross_platform_overlap.csv","task3_summary.json","task4_fixed_budget_metrics.csv","task4_joint_tier1_tier2_pareto.csv","task4_summary.json","task5_cross_predictor_consistency.csv","task5_cpu_throughput_benchmark.csv","task5_abb2_gdpa3_validation.csv","task5_abb2_gdpa3_summary.json","task5_summary.json"]
 missing=[r for r in req if not (OUT/r).exists()]
 if missing: raise SystemExit("missing: "+str(missing))
 # core statuses in summaries
 stat={}
 for nm in ["task1_summary.json","task2_summary.json","task3_summary.json","task4_summary.json","task5_summary.json"]:
  s=json.load(open(OUT/nm,encoding="utf-8")); txt=json.dumps(s); stat[nm]={"core_sha_present": EXPECT in txt,"bytes":(OUT/nm).stat().st_size}
 # pack all task CSVs/JSONs (not huge internals), report, log, scripts, optional 1b
 files=[]
 for p in sorted(OUT.glob("task*")):
  if p.is_file() and p.suffix.lower() in (".csv",".json",".md") and p.stat().st_size < 800_000: files.append(p)
 files += [OUT/"NC_BOOST_REPORT.md",OUT/"PROGRESS_LOG.md"]
 files += sorted((R/"scripts"/"echo_v63_nc_boost").glob("*.py"))
 # include the small provenance metadata (drop raw PDB dirs and large private intermediates)
 for nm in ["_rcsb_fulltext_hits.json","_rcsb_seq_hits.json","_rcsb_hits_meta.txt"]:
  p=OUT/nm
  if p.exists() and p.stat().st_size<40000: files.append(p)
 seen=set(); files=[p for p in files if not (str(p) in seen or seen.add(str(p)))]
 zpath=R/"results"/"ECHO_V63_NC_BOOST_PACK.zip"
 if zpath.exists(): zpath.unlink()
 with zipfile.ZipFile(zpath,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in files:
   arc=("ECHO_V63_NC_BOOST_PACK/"+("scripts/" if p.parent==R/"scripts"/"echo_v63_nc_boost" else "")+p.name)
   z.write(p,arcname=arc)
 sz=zpath.stat().st_size
 if sz>=5_000_000: raise SystemExit(f"ZIP too large: {sz}")
 h=sha(zpath); zs={"schema":"echo_v63_nc_boost.pack.v1","generated_utc":datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),"zip":zpath.name,"bytes":sz,"MB":round(sz/1e6,3),"sha256":h,"n_files":len(files),"core_sha256":sha(CORE),"core_unchanged":sha(CORE)==EXPECT,"required_files_present":len(req),"n_missing":0,"included":[p.name for p in files],"excluded":["cocrystal_pdbs/ (21 experimental PDB downloads)","abb2_gdpa3_pdbs/ (30 new ABodyBuilder2 PDBs)","_rcsb_entry_meta.json / _task5_bench_worker_*.json (large intermediate caches)","esm2_embeddings.npz is in results/echo_v63_plm (5.58 MB) — not part of NC boost pack"],"pack_sha_note":"This JSON is external to the ZIP (a file inside cannot contain its own archive SHA).","task_summary_checks":stat}
 (R/"results"/"ECHO_V63_NC_BOOST_PACK_SHA256.json").write_text(json.dumps(zs,indent=2),encoding="utf-8")
 print("ZIP",sz,"bytes",round(sz/1e6,3),"MB","files",len(files),"sha",h); print("core",sha(CORE)); print("required",len(req),"all present")
if __name__=="__main__": main()
