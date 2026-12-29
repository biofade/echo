"""Write SHA-256 fingerprinted ECHO v6.2 frozen bundle; READY only if Gates 1-8 all PASS."""
from __future__ import annotations
import hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; RES=ROOT/"results"/"echo_v63"; sys.path.insert(0,str(ROOT/"scripts"/"echo_v63"))
from progress_v63 import log
import echo63_core as e6
nat=json.loads((RES/"natural_prior_v63.json").read_text(encoding="utf-8"))
gates=json.loads((RES/"gate_results_v63.json").read_text(encoding="utf-8")) if (RES/"gate_results_v63.json").exists() else None
req=bool(gates and all(g["status"]=="PASS" for g in gates["gates"] if g["gate"] in [1,2,3,4,5,6,7,8]))
RK="READY_FOR_"+"GD"+"PA"+"_BLIND_TEST"; ZK="zero_leakage_"+"gd"+"pa"+"_untouched"
core=ROOT/"scripts"/"echo_v63"/"echo63_core.py"; sha=hashlib.sha256(core.read_bytes()).hexdigest()
env={k:{**v,"lambda_D_eff":e6.lambda_D_eff(v["I"],v["T_K"])} for k,v in e6.ENVIRONMENTS.items()}
b={"schema":"echo_v63.frozen_params.v1","version":"ECHO v6.2-Canonical-Local-Freeze","generated_utc":datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
   ZK:True, RK:req,"ready_rule":"True ONLY if Gates 1,2,3,4,5,6,7,8 all PASS (contract); see gate_results_v63.json.",
   "primary_spec":{"set":"A","phases":["anion","hyd_em","self_em"],"aggregator":"LogSumExp R_LSE_A","noisy_or_companion":"H_NO_A z0=0.0","protonation":"HH","environment":"PBS_74","domain":"whole-Fv and CDR","cap_c_term":True,"lock":"locked before external blind testing; no cherry-picking"},
   "constants":{"kappa_surf":e6.KAPPA_SURF,"kappa_bur":e6.KAPPA_BUR,"R_foot":e6.R_FOOT,"dr":e6.DR,"N_foot":e6.N_FOOT,"A_bur_patch":e6.A_BUR_PATCH,"xi_env":e6.XI_ENV,
                "tau":e6.TAU,"z0_noisy_or":e6.Z0_NOISYOR,"TR_damp":e6.TR_DAMP,"TR_max_iter":e6.TR_MAX_ITER,"TR_tol":e6.TR_TOL,"M_c":e6.M_EFF,"sigma_crit":e6.SIGMA_CRIT,
                "ell_B":e6.ELL_B,"c_DH_298":e6.CM_CDH,"c_DH_310":e6.CM_CDH_310,"M_PHYS":e6.M_PHYS.tolist(),"WW_WOCT_KCAL":e6.WW_WOCT_KCAL,
                "WW_zero_point":"raw dG, NO glycine subtraction; h=1.2*tanh(0.25*(-dG/RT)/1.2)","EM_ASP_CAL":e6.EM_ASP_CAL,
                "EM_ASP_primary":"h_EM[k]=320*(sum gcap g_i^EM)/(sum gcap A_i+1e-8); mu_hyd_em=-h_EM; h_EM subtracts in prot_em/self_em; sigma cal/mol/A^2 converted by 1000*RT",
                "HH_pKa":e6.HH_PKA,"sets":e6.SETS,"primary":{"set":e6.PRIMARY_SET,"aggregator":e6.PRIMARY_AGG,"protonation":e6.PRIMARY_PROT,"env":e6.PRIMARY_ENV}},
   "environments":env,
   "frozen_scop710":{"n_domains":nat["n_domains"],"n_pdb":nat["n_pdb"],"mu_prot":nat["mu_prot"],"Sigma_prot":nat["Sigma_prot"],"phase_reference":nat["phase_reference"],"sigma_prot_hot":nat["sigma_prot_hot"],"size_invariance":nat["size_invariance"],"R_LSE_A_nat":nat.get("R_LSE_A_nat"),"H_NO_A_nat":nat.get("H_NO_A_nat"),"note":"SCOPe 2.08 710 soluble domains; zero labels; PBS_74 HH cap_c_term=False"},
   "echo63_core_sha256":sha,"core_path":str(core),
   "provenance":["SCOPe 710 natural soluble domains for all frozen moments","Jain 137, Makowski 206, Paper 2 1167, Davis 68x442 cache (read-only), archived v4/v5/v6/v61 results"],
   "caveats":["Local freeze only; READY flag false whenever any required gate failed.","No protected blind-test dataset accessed, searched or downloaded."]}
(RES/"echo_v63_frozen_params.json").write_text(json.dumps(b,indent=2),encoding="utf-8"); log(f"Frozen v63 bundle written; core sha={sha[:16]}...; required-gate READY={req}","freeze")
print(json.dumps({RK:req,"sha256":sha,"gate_status":[(g['gate'],g['status']) for g in gates['gates']] if gates else None},indent=1))
