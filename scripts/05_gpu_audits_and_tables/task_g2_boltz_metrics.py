"""Lead fallback G2-B metrics: Boltz-1 WT/mut predicted complexes vs 9 experimental co-crystals."""
import glob,json,os,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, r'/path/to/echo_v63_project\scripts\echo_v5'); import echo5_cdr
R=Path(r'/path/to/echo_v63_project'); OUT=R/'results'/'echo_v63_gpu_final'; PRED=OUT/'g2_boltz_preds'; COC=R/'results'/'echo_v63_nc_boost'/'cocrystal_pdbs'
meta=json.load(open(OUT/'task_g2_prep_meta.json',encoding='utf-8'))['per_mab']
per=pd.read_csv(R/'results'/'echo_v63_nc_boost'/'task_g1_cocrystal_per_mab.csv') if False else None
import pandas as pd
# note csv actually in nc_boost
cocdf=pd.read_csv(R/'results'/'echo_v63_nc_boost'/'task_g1_cocrystal_per_mab.csv') if (R/'results'/'echo_v63_nc_boost'/'task_g1_cocrystal_per_mab.csv').exists() else pd.read_csv(R/'results'/'echo_v63_nc_boost'/'task1_cocrystal_per_mab.csv')
ndirect={r.antibody:int(r.n_direct) for _,r in cocdf.iterrows()}
AA3={'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V','MSE':'M'}
def parse_pdb(path):
    ch={}
    for l in open(path,errors='ignore'):
        if not (l.startswith('ATOM') or l.startswith('HETATM')): continue
        an=l[12:16].strip(); el=l[76:78].strip() if len(l)>=78 else ''
        if el=='H' or (not el and an.startswith('H')): continue
        c=l[21]; rn=l[17:20].strip(); rs=int(l[22:26]); ic=l[26].strip(); alt=l[16]
        if alt not in (' ','A'): continue
        aa=AA3.get(rn,'X'); key=(c,rs,ic,rn)
        d=ch.setdefault(c,{}).setdefault(key,{'aa':aa,'atoms':{},'xyz':{},'bb':{}})
        xyz=np.array([float(l[30:38]),float(l[38:46]),float(l[46:54])])
        d['atoms'][an]=xyz; d['xyz'][an]=xyz
        if an in ('N','CA','C','O'): d['bb'][an]=xyz
    out={}
    for c,resd in ch.items():
        items=[(k,v) for k,v in resd.items() if 'CA' in v['atoms']]
        items.sort(key=lambda kv:(kv[0][1],kv[0][2],kv[0][3]))
        out[c]=items
    return out
def seq_of(items): return ''.join(v['aa'] for k,v in items)
def align_map(qseq,tseq):
    from Bio import Align
    al=Align.PairwiseAligner(); al.match_score=2; al.mismatch_score=-1; al.open_gap_score=-10; al.extend_gap_score=-0.5; al.mode='global'
    a=al.align(qseq,tseq)[0]; qm={}; tm={}
    for (qa,qb),(ta,tb) in zip(a.aligned[0],a.aligned[1]):
        for i,j in zip(range(qa,qb),range(ta,tb)):
            if qseq[i]==tseq[j]: qm[i]=j; tm[j]=i
    return qm,tm
def kabsch(P,Q):
    pc=P.mean(0); qc=Q.mean(0); H=(P-pc).T@(Q-qc); U,S,Vt=np.linalg.svd(H); d=np.sign(np.linalg.det(Vt.T@U.T)); D=np.diag([1,1,d]); Rm=Vt.T@D@U.T; t=qc-Rm@pc
    return Rm,t
def apply(X,Rm,t): return X@Rm.T+t
def contacts(ab,ag,cut=4.5):
    # ab dict chain-> items for H,L ; ag dict chain->items A
    pts=[]; owner=[]
    for ch,items in ag.items():
        for ri,(k,v) in enumerate(items):
            for an,x in v['atoms'].items(): pts.append(x); owner.append((ch,k))
    pts=np.array(pts); tree=cKDTree(pts); pairs=set()
    for ch,items in ab.items():
        for k,v in items:
            for an,x in v['atoms'].items():
                for j in tree.query_ball_point(x,cut): pairs.add((ch,k,owner[j][0],owner[j][1]))
    return pairs
def res_min_dist(ab_items,ag_items,ab_key,ag_key,cut=4.5):
    ab=dict(ab_items); ag=dict(ag_items); a=np.array(list(ab[ab_key]['atoms'].values())); b=np.array(list(ag[ag_key]['atoms'].values()))
    return float(np.sqrt(((a[:,None,:]-b[None,:,:])**2).sum(-1)).min()) if len(a) and len(b) else 99.0
def metrics_vs_crystal(pred, cryst, pchains, cchains, vhseq, vlseq):
    chains=cchains
    # chains: dict H,L,A keys for both
    maps={}; qm_all={}
    for role in ['H','L','A']:
        q=pred[pchains[role]]; t=cryst[cchains[role]]
        qs=seq_of(q); ts=seq_of(t); qm,tm=align_map(qs,ts); maps[role]=(qm,tm); qm_all[role]=qm
    # antibody Kabsch on matched CA
    P=[]; Q=[]
    for role in ['H','L']:
        q=pred[pchains[role]]; t=cryst[cchains[role]]; qm,_=maps[role]
        for qi,ti in qm.items():
            P.append(q[qi][1]['atoms']['CA']); Q.append(t[ti][1]['atoms']['CA'])
    P=np.array(P); Q=np.array(Q); Rm,t=kabsch(P,Q); fw_rmsd=float(np.sqrt(((apply(P,Rm,t)-Q)**2).sum(1).mean()))
    # mapped antibody coordinate transforms for all heavy/bb atoms
    def mapped(role):
        q=pred[pchains[role]]; t=cryst[cchains[role]]; qm,_=maps[role]; return qm
    # native contacts/crystal interface
    abcr={r:cryst[cchains[r]] for r in ['H','L']}; agcr={'A':cryst[cchains['A']]}
    nat=contacts(abcr,agcr,4.5)
    k2i={r:{k[1]:i for i,(k,v) in enumerate(cryst[cchains[r]])} for r in ['H','L','A']}
    inv={ch:{ti:qi for qi,ti in maps[ch][0].items()} for ch in ['H','L','A']}
    pres=0; mapped_nat=0
    for (ach,ak,agh,agk) in nat:
        ti_ab=k2i[ach].get(ak[1]); ti_ag=k2i['A'].get(agk[1])
        if ti_ab in inv[ach] and ti_ag in inv['A']:
            mapped_nat+=1; pi=inv[ach][ti_ab]; pj=inv['A'][ti_ag]
            d=res_min_dist(pred[pchains[ach]],pred[pchains['A']],pred[pchains[ach]][pi][0],pred[pchains['A']][pj][0])
            if d<4.5: pres+=1
    fnat=pres/mapped_nat if mapped_nat else np.nan
    # interface residues (<10 A) in crystal
    nat10=contacts(abcr,agcr,10.0); iab=set((a,k) for a,k,_,_ in nat10); iag=set((a,k) for _,_,a,k in nat10)
    # map to pred
    def map_int(res_set,role,other):
        out=[]
        for (ch,k) in res_set:
            tm=maps[role][1] if role==ch else maps[other][1]
            if k[1] in tm: out.append((role,tm[k[1]]))
        return out
    # simpler build crystal->pred maps per chain
    cmap={ch:{k:qi for qi,k in maps[ch][0].items()} for ch in ['H','L','A']}
    # wait maps[ch][0] qidx->tidx, need inv
    inv={ch:{ti:qi for qi,ti in maps[ch][0].items()} for ch in ['H','L','A']}
    # crystal index here is position index in sorted list (ti), not resseq; our contacts keys include resseq; need index by resseq
    def key2idx(cryst_role):
        return {k[1]:i for i,(k,v) in enumerate(cryst[cchains[cryst_role]])}
    k2i={r:key2idx(r) for r in ['H','L','A']}
    Pif=[]; Qif=[]
    for (ch,k) in iab:
        if k[1] in k2i[ch] and k2i[ch][k[1]] in inv[ch]:
            pi=inv[ch][k2i[ch][k[1]]]; qi=pred[pchains[ch]][pi][1]
            ti=k2i[ch][k[1]]; ct=cryst[cchains[ch]][ti][1]
            for an in ('N','CA','C','O'):
                if an in qi['bb'] and an in ct['bb']: Pif.append(qi['bb'][an]); Qif.append(ct['bb'][an])
    for (ch,k) in iag:
        if k[1] in k2i[ch] and k2i[ch][k[1]] in inv[ch]:
            pi=inv[ch][k2i[ch][k[1]]]; qi=pred[pchains[ch]][pi][1]; ti=k2i[ch][k[1]]; ct=cryst[cchains[ch]][ti][1]
            for an in ('N','CA','C','O'):
                if an in qi['bb'] and an in ct['bb']: Pif.append(qi['bb'][an]); Qif.append(ct['bb'][an])
    Pif=np.array(Pif); Qif=np.array(Qif); R2,t2=kabsch(Pif,Qif); irmsd=float(np.sqrt(((apply(Pif,R2,t2)-Qif)**2).sum(1).mean()))
    # CDR-H3 CA rmsd under antibody Kabsch
    cdr=echo5_cdr.locate(vhseq,vlseq); h3=cdr.get('CDR-H3'); HP=[]
    if h3 is not None:
        st,en=h3
        # predicted H items positions 0-based; map to crystal via qm
        q=pred[pchains['H']]; tc=cryst[cchains['H']]; qm,_=maps['H']
        for i in range(st,en+1):
            if i in qm:
                HP.append((apply(q[i][1]['atoms']['CA'][None,:],Rm,t)[0], tc[qm[i]][1]['atoms']['CA']))
    if HP:
        hp=np.array([x[0] for x in HP]); hq=np.array([x[1] for x in HP]); h3rmsd=float(np.sqrt(((hp-hq)**2).sum(1).mean()))
    else: h3rmsd=np.nan
    return dict(fw_ca_rmsd_to_crystal=fw_rmsd,interface_backbone_irmsd=irmsd,cdr_h3_ca_rmsd=h3rmsd,fnat_4p5=fnat,n_native_contacts=len(nat),n_preserved=pres,n_native_contacts_mapped=mapped_nat)
def main():
    rows=[]; conf_rows=[]
    for mab,e in meta.items():
        pdb=e['pdb_id']; cryst=parse_pdb(COC/(pdb+'.pdb')); sel=e['selected_copy']; chains={'H':sel['heavy'],'L':sel['light'],'A':sel['antigen']}
        # sequences from wt heavy/light PDB for cdr locate
        wtall=parse_pdb(OUT/'task_g2_structures'/(mab+'_wt_heavy.pdb'))
        vhseq=''.join(v['aa'] for k,v in wtall['H']); vlseq=''.join(v['aa'] for k,v in wtall['L'])
        for var in ['wt','mut']:
            tag=f'{mab}_{var}'; pfiles=list(PRED.glob(f'**/predictions/{tag}/{tag}_model_0.pdb')); cfs=list(PRED.glob(f'**/predictions/{tag}/confidence_{tag}_model_0.json'))
            if not pfiles: print('MISSING pred',tag); continue
            pred=parse_pdb(str(pfiles[0])); 
            # predicted chains are H,L,A - confirm keys else take 3
            if not all(k in pred for k in ['H','L','A']): print('chain keys',tag,list(pred.keys())); 
            m=metrics_vs_crystal(pred,cryst,{'H':'H','L':'L','A':'A'},chains,vhseq,vlseq)
            cj=json.load(open(cfs[0]))
            pci=cj.get('pair_chains_iptm',{}); iface=[]
            for a,b in [('0','2'),('1','2')]:
                try: iface.append(float(pci[a][b]))
                except: pass
            row=dict(mab=mab,pdb_id=pdb,variant=var,n_direct=ndirect.get(mab,np.nan),direct_stratum=('0_direct' if ndirect.get(mab,0)==0 else '1_2_direct'),iptm=cj.get('iptm'),ptm=cj.get('ptm'),complex_plddt=cj.get('complex_plddt'),complex_iplddt=cj.get('complex_iplddt'),pair_iface_iptm_mean=float(np.mean(iface)) if iface else np.nan,confidence_score=cj.get('confidence_score'),**m)
            rows.append(row)
    df=pd.DataFrame(rows); df.to_csv(OUT/'task_g2_complex_preservation.csv',index=False)
    # WT-vs-mut comparison rows
    comp=[]
    for mab in meta:
        w=df[(df.mab==mab)&(df.variant=='wt')]; m=df[(df.mab==mab)&(df.variant=='mut')]
        if len(w)==1 and len(m)==1:
            comp.append(dict(mab=mab,pdb_id=w.iloc[0].pdb_id,n_direct=int(w.iloc[0].n_direct),direct_stratum=w.iloc[0].direct_stratum,d_ipTM=float(m.iloc[0].iptm-w.iloc[0].iptm),d_pair_iface_iptm=float(m.iloc[0].pair_iface_iptm_mean-w.iloc[0].pair_iface_iptm_mean),d_ptm=float(m.iloc[0].ptm-w.iloc[0].ptm),d_complex_plddt=float(m.iloc[0].complex_plddt-w.iloc[0].complex_plddt),d_irmsd=float(m.iloc[0].interface_backbone_irmsd-w.iloc[0].interface_backbone_irmsd),d_h3_rmsd=float(m.iloc[0].cdr_h3_ca_rmsd-w.iloc[0].cdr_h3_ca_rmsd),d_fnat=float(m.iloc[0].fnat_4p5-w.iloc[0].fnat_4p5),wt_iptm=float(w.iloc[0].iptm),mut_iptm=float(m.iloc[0].iptm),wt_irmsd=float(w.iloc[0].interface_backbone_irmsd),mut_irmsd=float(m.iloc[0].interface_backbone_irmsd),wt_h3=float(w.iloc[0].cdr_h3_ca_rmsd),mut_h3=float(m.iloc[0].cdr_h3_ca_rmsd),wt_fnat=float(w.iloc[0].fnat_4p5),mut_fnat=float(m.iloc[0].fnat_4p5)))
    dd=pd.DataFrame(comp); dd.to_csv(OUT/'task_g2_cocrystal_deltas.csv',index=False)
    # summary
    def agg(sub):
        return {k:{'mean':float(sub[k].mean()),'median':float(sub[k].median()),'min':float(sub[k].min()),'max':float(sub[k].max())} for k in ['iptm','ptm','complex_plddt','pair_iface_iptm_mean','interface_backbone_irmsd','cdr_h3_ca_rmsd','fnat_4p5']}
    summ={'task':'ECHO v6.3 GPU Task G2-B: Boltz-1 WT vs 5-mutant predicted complex preservation audit (9 co-crystal mAbs)','status':'COMPLETE_G2B_BOLTZ; G2A_OPENMM_MINIMIZATION_PENDING','core_sha256':'fd535e9b2fc3242667977010da0d9f5d15940c3eca87b558843ed1e8e23ea9a6','n_mabs':len(meta),'n_predictions':18,'boltz_model':'boltz1, single-sequence msa:empty, 50 sampling steps, 3 recycling, 1 diffusion sample, --no_kernels','inputs':{'co_crystals':str(COC),'prep_meta':'task_g2_prep_meta.json','predictions':'task_g2_boltz_raw/.../predictions (18)'},'metrics_definition':{'iptm':'Boltz confidence JSON iptm (complex-wide protein-protein ipTM)','pair_iface_iptm_mean':'mean of pair_chains_iptm[H][Ag] and [L][Ag]','fw_ca_rmsd_to_crystal':'C-alpha RMSD after Kabsch alignment of predicted Fv (H+L matched residues) onto crystal Fv; all matched framework+CDR CA','interface_backbone_irmsd':'CAPRI-style interface RMSD: interface residues defined in crystal by any antibody-antigen heavy-atom distance <10 A; N,CA,C,O atoms of mapped interface residues (both partners) after optimal Kabsch','cdr_h3_ca_rmsd':'H3 CA RMSD after Fv Kabsch alignment to crystal (echo5_cdr H3 range; mapped residues)','fnat_4p5':'fraction of crystal antibody-antigen residue-residue heavy-atom contacts (<4.5 A) preserved in the predicted complex after Fv alignment (mapped residues; predicted min heavy distance <4.5 A)'},'all_wt':agg(df[df.variant=='wt']),'all_mut':agg(df[df.variant=='mut']),'strata':{st:{'n':int(len(dd[dd.direct_stratum==st])),'d_iptm_mean':float(dd[dd.direct_stratum==st].d_ipTM.mean()),'d_pair_iface_iptm_mean':float(dd[dd.direct_stratum==st].d_pair_iface_iptm.mean()),'wt_iptm_mean':float(dd[dd.direct_stratum==st].wt_iptm.mean()),'mut_iptm_mean':float(dd[dd.direct_stratum==st].mut_iptm.mean()),'wt_irmsd_mean':float(dd[dd.direct_stratum==st].wt_irmsd.mean()),'mut_irmsd_mean':float(dd[dd.direct_stratum==st].mut_irmsd.mean()),'d_irmsd_mean':float(dd[dd.direct_stratum==st].d_irmsd.mean()),'wt_h3_mean':float(dd[dd.direct_stratum==st].wt_h3.mean()),'mut_h3_mean':float(dd[dd.direct_stratum==st].mut_h3.mean()),'wt_fnat_mean':float(dd[dd.direct_stratum==st].wt_fnat.mean()),'mut_fnat_mean':float(dd[dd.direct_stratum==st].mut_fnat.mean())} for st in ['0_direct','1_2_direct']},'per_mab':dd.to_dict('records'),'caveats':['Boltz-1 single-sequence/no MSA, 1 diffusion sample; predicted structures, not experimental','WT and mutant predictions use identical protocol; distances to crystal are to WT experimental co-crystal','Crystal contains WT side chains; mutant prediction includes modeled mutant side chains','Only 9 mAbs with public co-crystals; n=5 zero-direct vs 4 one-two-direct; descriptive, no multiplicity correction','G2-A OpenMM CPU minimisation (GBn2) was launched separately; see task_g2_openmm outputs / summary']}
    json.dump(summ,open(OUT/'task_g2_summary.json','w'),indent=2)
    print(df[['mab','variant','n_direct','iptm','pair_iface_iptm_mean','interface_backbone_irmsd','cdr_h3_ca_rmsd','fnat_4p5','fw_ca_rmsd_to_crystal']].round(3).to_string(index=False)); print('\nDELTAS'); print(dd[['mab','direct_stratum','d_ipTM','d_pair_iface_iptm','d_irmsd','d_h3_rmsd','d_fnat']].round(3).to_string(index=False))
if __name__=='__main__': main()
