"""G2-B input construction: 18 Boltz-1 YAMLs (9 WT + 9 mutant Fv+antigen crops).

Sequences:
  * VH / VL : full Jain ABodyBuilder2 Fv reference sequences (define seqpos numbering);
              mutant = WT with the 44 mapped co-crystal mutations applied
              (bimagrumab H:Q1E excluded -> 4 mutations; 8 other mAbs -> 5 each).
  * antigen : full construct SEQRES sequence of the chosen co-crystal antigen chain,
              cropped to [epitope - 20 aa, epitope + 20 aa] so total complex <= 400 aa.
  * msa: empty  -> single-sequence Boltz-1 prediction (no MSA).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_g2_common as C

OUT = C.OUT / "task_g2_boltz_inputs"


def parse_seqres(pdb_path):
    seq = {}
    with open(pdb_path) as fh:
        for line in fh:
            if line.startswith("SEQRES"):
                ch = line[11]
                seq.setdefault(ch, []).extend(line[19:].split())
    return {k: "".join(seq1(x) for x in v) for k, v in seq.items()}


def make_aligner(mode="global"):
    al = PairwiseAligner()
    al.mode = mode
    al.match_score = 2
    al.mismatch_score = -1
    al.open_gap_score = -10
    al.extend_gap_score = -0.5
    return al


def main():
    import pandas as pd

    h = C.assert_core("boltz_prep_start")
    OUT.mkdir(parents=True, exist_ok=True)
    NC = C.ROOT / "results" / "echo_v63_nc_boost"
    per = pd.read_csv(NC / "task1_cocrystal_per_mab.csv").set_index("antibody")
    audit = pd.read_csv(NC / "task1_cocrystal_interface_audit.csv")
    parser = PDBParser(QUIET=True)
    al_glob = make_aligner("global")

    rows = []
    seq_records = {}
    for ab in C.MABS:
        pid = per.loc[ab, "pdb_id"]
        hc, lc, ac = C.SEL[ab]
        ref = parser.get_structure(ab + "_ref", str(C.ROOT / "data_cache" / "echo_ncs" / "jain" / "fv_structures" / f"{ab}.pdb"))
        crystal = parser.get_structure(ab, str(NC / "cocrystal_pdbs" / f"{pid}.pdb"))
        vh = "".join(seq1(r.resname) for r in ref[0]["H"] if r.id[0] == " ")
        vl = "".join(seq1(r.resname) for r in ref[0]["L"] if r.id[0] == " ")
        muts = audit[(audit.antibody == ab) & (audit.status == "MAPPED")].copy()
        applied = []
        for _, m in muts.iterrows():
            ch = "H" if str(m.listed_label).startswith("H:") else "L"
            p = int(str(m.seqpos_label).split(">")[0][1:-1]) - 1
            src = vh if ch == "H" else vl
            assert src[p] == m.wt_aa, (ab, m.listed_label, p, src[p], m.wt_aa)
            applied.append(dict(chain=ch, pos0=p, wt=str(m.wt_aa), mut=str(m.mut_aa), label=str(m.listed_label)))

        def mutate(seq):
            s = list(seq)
            for a in applied:
                s[a["pos0"]] = a["mut"]
            return "".join(s)

        vh_mut, vl_mut = mutate(vh), mutate(vl)

        # antigen: SEQRES full construct + crystal epitope mapping
        seqres = parse_seqres(NC / "cocrystal_pdbs" / f"{pid}.pdb").get(ac, "")
        ag_res = [r for r in crystal[0][ac] if r.id[0] == " "]
        ag_seq = "".join(seq1(r.resname) for r in ag_res)
        a = al_glob.align(seqres, ag_seq)[0]
        s2c = {}
        for (r0, r1), (c0, c1) in zip(a.aligned[0], a.aligned[1]):
            for k in range(r1 - r0):
                s2c[r0 + k] = c0 + k
        # contact residues from crystal (chosen Fv vs chosen antigen), heavy atoms < 4.5 A
        fv_atoms = []
        for cid in (hc, lc):
            for r in crystal[0][cid]:
                if r.id[0] != " ":
                    continue
                for at in r:
                    if at.element != "H":
                        fv_atoms.append(at.coord)
        import numpy as np
        F = np.array(fv_atoms)
        epi_resseq, mind = [], {}
        for r in ag_res:
            coords = np.array([at.coord for at in r if at.element != "H"])
            d = float(np.linalg.norm(coords[:, None, :] - F[None, :, :], axis=2).min())
            if d < 4.5:
                epi_resseq.append(int(r.id[1]))
                mind[int(r.id[1])] = round(d, 3)
        # crystal resseq -> seqres index
        cidx_to_resseq = {i: int(r.id[1]) for i, r in enumerate(ag_res)}
        resseq_to_s = {}
        for s_idx, c_idx in s2c.items():
            resseq_to_s[cidx_to_resseq[c_idx]] = s_idx
        epi_s = sorted(resseq_to_s[q] for q in epi_resseq if q in resseq_to_s)
        # crop: epitope + 20 aa buffer, shrink buffer if total > 400
        buf = 20
        while True:
            start = max(0, min(epi_s) - buf)
            end = min(len(seqres), max(epi_s) + buf + 1)
            crop = seqres[start:end]
            total = len(vh) + len(vl) + len(crop)
            if total <= 400 or buf == 0:
                break
            buf -= 2
        assert total <= 400, (ab, total)
        rows.append(dict(antibody=ab, pdb_id=pid, variant="wt", n_mutations=0,
                         vh_len=len(vh), vl_len=len(vl), antigen_crop_len=len(crop),
                         antigen_epitope_n=len(epi_resseq), antigen_seqres_len=len(seqres),
                         antigen_crop_seqres_start_1based=start + 1, antigen_crop_seqres_end_1based=end,
                         epitope_buffer_aa=buf, total_len=total, n_atoms_proxy=total))
        rows.append(dict(antibody=ab, pdb_id=pid, variant="mut", n_mutations=len(applied),
                         vh_len=len(vh), vl_len=len(vl), antigen_crop_len=len(crop),
                         antigen_epitope_n=len(epi_resseq), antigen_seqres_len=len(seqres),
                         antigen_crop_seqres_start_1based=start + 1, antigen_crop_seqres_end_1based=end,
                         epitope_buffer_aa=buf, total_len=total))
        # write YAMLs
        for variant, sH, sL in [("wt", vh, vl), ("mut", vh_mut, vl_mut)]:
            p = OUT / f"{ab}_{variant}.yaml"
            with open(p, "w", encoding="utf-8") as fh:
                fh.write("version: 1\nsequences:\n")
                for cid, s in [("H", sH), ("L", sL), ("A", crop)]:
                    fh.write(f"  - protein:\n      id: {cid}\n      sequence: \"{s}\"\n      msa: empty\n")
        seq_records[ab] = dict(
            pdb_id=pid, antigen_chain=ac, vh_wt=vh, vl_wt=vl, vh_mut=vh_mut, vl_mut=vl_mut,
            antigen_seqres_full=seqres, antigen_crop=crop,
            antigen_crop_seqres_start_1based=start + 1, antigen_crop_seqres_end_1based=end,
            epitope_crystal_resseq=epi_resseq, epitope_seqres_1based=[x + 1 for x in epi_s],
            epitope_min_dist_A=mind, mutations_applied=applied,
            mutations_note="bimagrumab H:Q1E not applied (audit UNMAPPED, Q1 absent in 5NGV crystal)" if ab == "bimagrumab" else "all 5 mapped mutations applied",
        )

    with open(C.OUT / "task_g2_boltz_inputs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    C.write_json(C.OUT / "task_g2_boltz_sequences.json", seq_records)
    print("wrote", len(rows), "YAMLs to", OUT)
    for r in rows:
        print(r["antibody"], r["variant"], "VH", r["vh_len"], "VL", r["vl_len"], "Ag", r["antigen_crop_len"],
              "epi", r["antigen_epitope_n"], "total", r["total_len"], "buf", r["epitope_buffer_aa"])
    C.log(f"G2-B Boltz inputs ready: 18 YAMLs (9 WT + 9 mutant), single-sequence (msa: empty), total lengths "
          f"{min(r['total_len'] for r in rows)}-{max(r['total_len'] for r in rows)} aa; core_sha={h[:16]}...")


if __name__ == "__main__":
    main()
