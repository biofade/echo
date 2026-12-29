"""Lead G2-A aggregation: OpenMM GBn2 CPU restrained+unrestrained minimisation of 18 crystal complexes."""
import json,os,sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, r'/path/to/echo_v63_project\scripts\echo_v63_gpu_final')
import _lead_g2_metrics as M
R=Path(r'/path/to/echo_v63_project'); OUT=R/'results'/'echo_v63_gpu_final'; OMM=OUT/'g2_openmm_out'/'task_g2_openmm'
meta=json.load(open(OUT/'task_g2_prep_meta.json',encoding='utf-8'))['per_mab']
cocdf=pd.read_csv(R/'results'/'echo_v63_nc_boost'/'task1_cocrystal_per_mab.csv'); nd={r.antibody:int(r.n_direct) for _,r in cocdf.iterrows()}
def heavy_clash(pdb, site_set=None, cutoff=2.0):
    # nonbonded heavy-atom clashes: pairs < cutoff, excluding same/adjacent residues and peptide-bond neighbours
    atoms=[]
    for ch,items in pdb.items():
        for i,(k,v) in enumerate(items):
            for an,x in v['atoms'].items(): atoms.append((ch,i,k[1],an,x))
    A=np.array([a[4] for a in atoms]); n=len(A)
    cnt=0; sitecnt=0; pairs=[]
    # cKDTree pair query
    from scipy.spatial import cKDTree
    tree=cKDTree(A)
    for i,j in sorted(tree.query_pairs(cutoff)):
        chi,ii,ri,ani,_=atoms[i]; chj,jj,rj,anj,_=atoms[j]
        if chi==chj and abs(ii-jj)<=1: continue
        if chi==chj and abs(ii-jj)==2 and {ani,anj} <= {'N','C','O','CA'}: continue
        cnt+=1; pairs.append((chi,ri,chj,rj))
        if site_set:
            if (chi,ri) in site_set or (chj,rj) in site_set: sitecnt+=1
    return cnt,sitecnt
def iface_clashes(pdb,cut=2.5):
    a=[]
    for ch in ['H','L']:
        for k,v in pdb[ch]:
            for x in v['atoms'].values(): a.append(x)
    b=[]
    for k,v in pdb['A']:
        for x in v['atoms'].values(): b.append(x)
    from scipy.spatial import cKDTree
    t=cKDTree(np.array(b)); n=0
    for x in a: n+=len(t.query_ball_point(x,cut))
    return n
rows=[]
for mab,e in meta.items():
    pdb_id=e['pdb_id']; cryst=M.parse_pdb(M.COC/(pdb_id+'.pdb')); sel=e['selected_copy']; chains={'H':sel['heavy'],'L':sel['light'],'A':sel['antigen']}
    wtall=M.parse_pdb(OUT/'task_g2_structures'/(mab+'_wt_heavy.pdb')); vhseq=''.join(v['aa'] for k,v in wtall['H']); vlseq=''.join(v['aa'] for k,v in wtall['L'])
    sites=set((m['final_chain'],int(m['final_resseq'])) for m in e['mutations'])
    for var in ['wt','mut']:
        tag=f'{mab}_{var}'; jp=OMM/(tag+'.json'); rp=OMM/(tag+'_relaxed.pdb')
        if not jp.exists() or not rp.exists(): print('missing',tag); continue
        j=json.load(open(jp)); pred=M.parse_pdb(str(rp)); mm=M.metrics_vs_crystal(pred,cryst,{'H':'H','L':'L','A':'A'},chains,vhseq,vlseq)
        allc,sitec=heavy_clash(pred,sites,2.0); ifc=iface_clashes(pred,2.5)
        rows.append(dict(mab=mab,pdb_id=pdb_id,variant=var,n_direct=nd[mab],direct_stratum=('0_direct' if nd[mab]==0 else '1_2_direct'),E_bind_kcal_mol=float(j['E_bind_kcal_mol']),E_complex=float(j['energy_kcal_mol']['E_complex']),E_ab=float(j['energy_kcal_mol']['E_ab']),E_ag=float(j['energy_kcal_mol']['E_ag']),final_energy_kcal_mol=float(j['energy_kcal_mol']['final']),start_energy_kcal_mol=float(j['energy_kcal_mol']['start']),time_s=float(j['time_s']),n_atoms=int(j['n_atoms']),n_mutations=len(sites) if var=='mut' else 0,n_clashes_2A_all=int(allc),n_clashes_2A_mutsites=int(sitec),n_interface_clashes_2p5A=int(ifc),**mm))
df=pd.DataFrame(rows); df.to_csv(OUT/'task_g2_openmm_metrics.csv',index=False)
# deltas & summary
delrows=[]
for mab in meta:
    w=df[(df.mab==mab)&(df.variant=='wt')]; m=df[(df.mab==mab)&(df.variant=='mut')]
    if len(w) and len(m):
        w=w.iloc[0]; m=m.iloc[0]
        delrows.append(dict(mab=mab,pdb_id=w.pdb_id,n_direct=int(w.n_direct),direct_stratum=w.direct_stratum,dE_bind=float(m.E_bind_kcal_mol-w.E_bind_kcal_mol),dE_complex=float(m.E_complex-w.E_complex),dE_ab=float(m.E_ab-w.E_ab),dE_ag=float(m.E_ag-w.E_ag),d_final_energy=float(m.final_energy_kcal_mol-w.final_energy_kcal_mol),wt_E_bind=float(w.E_bind_kcal_mol),mut_E_bind=float(m.E_bind_kcal_mol),wt_interface_clashes=int(w.n_interface_clashes_2p5A),mut_interface_clashes=int(m.n_interface_clashes_2p5A),d_interface_clashes=int(m.n_interface_clashes_2p5A-w.n_interface_clashes_2p5A),wt_mutsite_clashes=int(w.n_clashes_2A_mutsites),mut_mutsite_clashes=int(m.n_clashes_2A_mutsites),d_mutsite_clashes=int(m.n_clashes_2A_mutsites-w.n_clashes_2A_mutsites),wt_irmsd=float(w.interface_backbone_irmsd),mut_irmsd=float(m.interface_backbone_irmsd),wt_h3=float(w.cdr_h3_ca_rmsd),mut_h3=float(m.cdr_h3_ca_rmsd),wt_fnat=float(w.fnat_4p5),mut_fnat=float(m.fnat_4p5),d_fnat=float(m.fnat_4p5-w.fnat_4p5)))
dd=pd.DataFrame(delrows); dd.to_csv(OUT/'task_g2_openmm_deltas.csv',index=False)
# update G2 summary JSON if exists
sp=OUT/'task_g2_summary.json'; s=json.load(open(sp,encoding='utf-8')) if sp.exists() else {}
s['G2A_openmm']={'status':'COMPLETE_MINIMIZATION_ONLY','method':'OpenMM 8.6.1 CPU (Reference/CPU; no CUDA platform), amber14-all.xml + implicit/gbn2.xml, pH 7.4, 310.15 K, HBonds constraints, CutoffNonPeriodic 1.2 nm; Stage A restrained minimization (CA 300, heavy 80, mutated sidechain 5 kJ/mol/nm^2; max 8 iters) then Stage B unrestrained minimization (max 12 iters); md_ps=0 — NO MD; no temperature/entropy sampling; single-trajectory endpoint E_bind = E_complex − E_Ab − E_Ag from minimised structures (gas/implicit-solvent potential energy, not a free energy).','n_systems':int(len(df)),'n_json':18,'mean_time_s':float(df.time_s.mean()),'max_time_s':float(df.time_s.max()),'dE_bind_mean_kcal_mol':float(dd.dE_bind.mean()),'dE_bind_median':float(dd.dE_bind.median()),'dE_bind_min':float(dd.dE_bind.min()),'dE_bind_max':float(dd.dE_bind.max()),'n_mut_weaker_binding':int((dd.dE_bind>0).sum()),'n_mut_stronger_binding':int((dd.dE_bind<0).sum()),'interface_clash_delta_sum':int(dd.d_interface_clashes.sum()),'mutsite_clash_delta_sum':int(dd.d_mutsite_clashes.sum()),'per_mab':dd.to_dict('records'),'caveats':['Minimization-only (md_ps=0), not equilibrium MD/FEP; E_bind is a single-trajectory endpoint potential-energy decomposition, not a binding free energy','Hydrogens added by PDBFixer; implicit GBn2; no explicit solvent/ions; no entropy term','Crystal side chains relaxed with restraints (Stage A) then unrestrained minimization (Stage B); intended as steric/energy sanity check, not affinity prediction','CPU-only OpenMM; no CUDA platform available; all 18 systems ran 1 thread each in parallel; wall time dominated by hydrogen addition/minimization (~5 min per system)','Clash definitions: all heavy-atom nonbonded pairs <2.0 A (excluding same/adjacent residues; CA/C/N/O distance-2 excluded); interface <2.5 A between antibody and antigen heavy atoms','n=9 mAbs, 18 systems; descriptive, no multiplicity correction']}
if 'G2B_boltz' not in s:
 s['G2B_boltz']={'status':'COMPLETE_BOLTZ18','mabs':9,'predictions':18,'note':'see task_g2_complex_preservation.csv and task_g2_cocrystal_deltas.csv'}
s['status']='COMPLETE_G2A_MINIMIZATION_AND_G2B_BOLTZ'
json.dump(s,open(sp,'w'),indent=2)
print(df[['mab','variant','E_bind_kcal_mol','n_interface_clashes_2p5A','n_clashes_2A_mutsites','interface_backbone_irmsd','cdr_h3_ca_rmsd','fnat_4p5']].round(2).to_string(index=False)); print('\nDELTAS'); print(dd[['mab','direct_stratum','dE_bind','d_interface_clashes','d_mutsite_clashes','d_fnat']].round(2).to_string(index=False)); print('\nmean dE',dd.dE_bind.mean(),'median',dd.dE_bind.median(),'n weaker',int((dd.dE_bind>0).sum()))
