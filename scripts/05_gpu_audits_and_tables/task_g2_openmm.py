"""ECHO v6.3 FINAL GPU Task G2-A: OpenMM CPU implicit-solvent (GBn2) relaxation of 18 systems.

Per system (9 mAbs x WT/mutant), starting from the co-crystal-derived heavy-atom models
(task_g2_prep.py: crystal Fv+antigen, mutations threaded by PDBFixer):
  1. protonate with amber14-all (OpenMM Modeller.addHydrogens, pH 7.4);
  2. system: amber14-all.xml + implicit/gbn2.xml, NoCutoff, HBonds constraints, 310.15 K;
  3. restrained minimization (CA 300, non-mutated heavy 80, mutation-site side chains 5 kJ/mol/nm^2)
     -> unrestrained minimization -> 5 ps Langevin MD (310.15 K, 2 fs, CA tether 50)
     -> final unrestrained minimization;
  4. write relaxed complex PDB and single-trajectory endpoint decomposition
     E_bind = E_complex - E_Ab - E_Ag (all evaluated in the final complex geometry, GBn2);
     ddE_bind = dE_bind(mut) - dE_bind(WT).

Outputs (results/echo_v63_gpu_final/task_g2_openmm/):
  {ab}_{variant}_relaxed.pdb     final relaxed complex (with hydrogens)
  {ab}_{variant}.json            energies, timings, settings
Usage:
  python task_g2_openmm.py --mabs bimagrumab --variants wt --threads 8 --bench
  python task_g2_openmm.py --mabs bimagrumab,gantenerumab --variants wt,mut --threads 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_g2_common as C

from openmm import unit, Platform, LangevinMiddleIntegrator, VerletIntegrator, Context
from openmm.app import PDBFile, ForceField, Modeller, Simulation, NoCutoff, CutoffNonPeriodic, HBonds

OUT = C.OUT / "task_g2_openmm"
WORK = C.OUT / "task_g2_structures"

# global settings
SETTINGS = dict(
    forcefield=["amber14-all.xml", "implicit/gbn2.xml"],
    nonbonded_method="CutoffNonPeriodic",
    nonbonded_cutoff_nm=1.2,
    constraints="HBonds",
    temperature_K=310.15,
    pH=7.4,
    dt_ps=0.002,
    stage_a_k_ca=300.0, stage_a_k_heavy=80.0, stage_a_k_mut=5.0,
    stage_a_max_iter=700, stage_a_tol=10.0,
    stage_b_max_iter=700, stage_b_tol=10.0,
    md_ps=5.0, md_ca_k=50.0,
    stage_d_max_iter=700, stage_d_tol=10.0,
)


def load_mutations(ab, mut_map):
    rows = [r for r in mut_map if r["antibody"] == ab]
    return rows


def build_restraint(system, topology, positions, mut_res, settings):
    """Tensor-free CustomExternalForce with per-particle (x0,y0,z0,k); only heavy atoms."""
    from openmm import CustomExternalForce
    force = CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    force.addPerParticleParameter("x0")
    force.addPerParticleParameter("y0")
    force.addPerParticleParameter("z0")
    force.addPerParticleParameter("k")
    meta = []
    for atom in topology.atoms():
        if atom.element is not None and atom.element.symbol in ("H", "D"):
            continue
        res = atom.residue
        chain = res.chain.id
        # only Fv and antigen chains (H, L, A)
        x, y, z = positions[atom.index].value_in_unit(unit.nanometer)
        is_ca = atom.name == "CA"
        is_backbone = atom.name in ("N", "CA", "C", "O")
        key = (chain, int(res.id), atom.name)
        if is_ca:
            k = settings["stage_a_k_ca"]
        elif (chain, int(res.id)) in mut_res and not is_backbone:
            k = settings["stage_a_k_mut"]
        elif is_backbone:
            k = settings["stage_a_k_ca"]
        else:
            k = settings["stage_a_k_heavy"]
        force.addParticle(atom.index, [x, y, z, k])
        meta.append(dict(atom_index=atom.index, force_index=len(meta), chain=chain,
                         resseq=int(res.id), atom_name=atom.name, is_ca=is_ca, x0=x, y0=y, z0=z))
    system.addForce(force)
    return force, meta


def set_restraint(force, meta, context, mode, settings):
    """mode: 'off' | 'ca' (only CA, md_ca_k)"""
    for m in meta:
        if mode == "off":
            k = 0.0
        elif mode == "ca":
            k = settings["md_ca_k"] if m["is_ca"] else 0.0
        else:
            raise ValueError(mode)
        force.setParticleParameters(m["force_index"], m["atom_index"], [m["x0"], m["y0"], m["z0"], k])
    force.updateParametersInContext(context)


def split_and_energy(final_pdb: Path, ff: ForceField, tmp_prefix: Path, settings):
    """Single-trajectory endpoint decomposition: E_complex, E_Ab (H+L), E_Ag (A)."""
    lines = open(final_pdb).read().splitlines()
    out = {"H": [], "L": [], "A": []}
    for ln in lines:
        if ln.startswith("ATOM") or ln.startswith("HETATM"):
            ch = ln[21]
            if ch in out:
                out[ch].append(ln)
    res = {}
    energies = {}
    for key, chains in [("complex", ["H", "L", "A"]), ("ab", ["H", "L"]), ("ag", ["A"])]:
        p = tmp_prefix.with_name(tmp_prefix.name + f"_{key}.pdb")
        with open(p, "w") as fh:
            for ch in chains:
                fh.writelines(x + "\n" for x in out[ch])
                fh.write("TER\n")
            fh.write("END\n")
        pdb = PDBFile(str(p))
        system = ff.createSystem(pdb.topology, constraints=HBonds,
                                 nonbondedMethod=CutoffNonPeriodic,
                                 nonbondedCutoff=settings["nonbonded_cutoff_nm"] * unit.nanometer)
        ctx = Context(system, VerletIntegrator(0.001))
        ctx.setPositions(pdb.positions)
        e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        energies[key] = float(e)
        res[key] = str(p)
    eb = energies["complex"] - energies["ab"] - energies["ag"]
    return energies, eb, res


def run_system(ab, variant, threads, mut_map, settings, bench=False):
    t0 = time.time()
    tag = f"{ab}_{variant}"
    heavy = WORK / f"{ab}_{variant}_heavy.pdb"
    muts = load_mutations(ab, mut_map)
    mut_res = set()
    for r in muts:
        if variant == "mut":
            mut_res.add((r["final_chain"], int(r["final_resseq"])))
    # For WT we still give the same residues local flexibility (fair comparison)
    mut_sites = set((r["final_chain"], int(r["final_resseq"])) for r in muts)

    ff = ForceField(*settings["forcefield"])
    pdb = PDBFile(str(heavy))
    modeller = Modeller(pdb.topology, pdb.positions)
    t_addh = time.time()
    modeller.addHydrogens(ff, pH=settings["pH"])
    n_atoms = modeller.topology.getNumAtoms()
    t_addh = time.time() - t_addh

    system = ff.createSystem(modeller.topology, constraints=HBonds,
                             nonbondedMethod=CutoffNonPeriodic,
                             nonbondedCutoff=settings["nonbonded_cutoff_nm"] * unit.nanometer)
    force, rmeta = build_restraint(system, modeller.topology, modeller.positions, mut_sites, settings)

    integrator = LangevinMiddleIntegrator(settings["temperature_K"] * unit.kelvin,
                                          1.0 / unit.picosecond, settings["dt_ps"] * unit.picoseconds)
    platform = Platform.getPlatformByName("CPU")
    sim = Simulation(modeller.topology, system, integrator, platform,
                     {"Threads": str(threads)})
    sim.context.setPositions(modeller.positions)

    timings = {"add_hydrogens_s": round(t_addh, 2)}
    e0 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)

    # ---- Stage A: restrained minimization (repack/relax mutated side chains + local clashes) ----
    ts = time.time()
    sim.minimizeEnergy(tolerance=settings["stage_a_tol"] * unit.kilojoule_per_mole / unit.nanometer,
                       maxIterations=settings["stage_a_max_iter"])
    timings["stage_a_min_s"] = round(time.time() - ts, 2)
    eA = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)

    # ---- Stage B: unrestrained minimization ----
    set_restraint(force, rmeta, sim.context, "off", settings)
    ts = time.time()
    sim.minimizeEnergy(tolerance=settings["stage_b_tol"] * unit.kilojoule_per_mole / unit.nanometer,
                       maxIterations=settings["stage_b_max_iter"])
    timings["stage_b_min_s"] = round(time.time() - ts, 2)
    eB = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)

    # ---- Stage C: short Langevin MD at 310.15 K with CA tether (optional; md_ps=0 skips) ----
    if settings["md_ps"] > 0:
        set_restraint(force, rmeta, sim.context, "ca", settings)
        sim.context.setVelocitiesToTemperature(settings["temperature_K"] * unit.kelvin, 20261229)
        nsteps = int(round(settings["md_ps"] / settings["dt_ps"]))
        ts = time.time()
        sim.step(nsteps)
        timings["md_s"] = round(time.time() - ts, 2)
        timings["md_nsteps"] = nsteps
        eC = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
    else:
        timings["md_s"] = 0.0
        timings["md_nsteps"] = 0
        eC = eB

    # ---- Stage D: final unrestrained minimization (optional) ----
    if settings["stage_d_max_iter"] > 0:
        set_restraint(force, rmeta, sim.context, "off", settings)
        ts = time.time()
        sim.minimizeEnergy(tolerance=settings["stage_d_tol"] * unit.kilojoule_per_mole / unit.nanometer,
                           maxIterations=settings["stage_d_max_iter"])
        timings["stage_d_min_s"] = round(time.time() - ts, 2)
    else:
        timings["stage_d_min_s"] = 0.0
    state = sim.context.getState(getPositions=True, getEnergy=True)
    eD = state.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)

    # ---- write relaxed complex ----
    OUT.mkdir(parents=True, exist_ok=True)
    final_pdb = OUT / f"{tag}_relaxed.pdb"
    with open(final_pdb, "w") as fh:
        PDBFile.writeFile(sim.topology, state.getPositions(), fh, keepIds=True)

    # ---- single-trajectory endpoint decomposition ----
    ts = time.time()
    energies, ebind, tmpfiles = split_and_energy(final_pdb, ff, OUT / f"_{tag}", settings)
    timings["energy_decomp_s"] = round(time.time() - ts, 2)
    for p in tmpfiles.values():
        try:
            Path(p).unlink()
        except OSError:
            pass

    out = dict(
        antibody=ab, variant=variant, tag=tag, n_atoms=n_atoms,
        n_residues=sum(1 for _ in sim.topology.residues()),
        platform="CPU", threads=int(threads),
        settings={k: v for k, v in settings.items()},
        time_s=round(time.time() - t0, 1), timings=timings,
        energy_kcal_mol=dict(start=float(e0), after_stage_a=float(eA), after_stage_b=float(eB),
                             after_md=float(eC), final=float(eD), **{f"E_{k}": v for k, v in energies.items()}),
        E_bind_kcal_mol=float(ebind),
        final_pdb=str(final_pdb.name),
    )
    with open(OUT / f"{tag}.json", "w") as fh:
        json.dump(C.clean(out), fh, indent=2)
    print(f"[openmm] {tag}: atoms={n_atoms} startE={e0:.0f} finalE={eD:.0f} Ebind={ebind:.2f} "
          f"time={out['time_s']}s timings={timings}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mabs", default=",".join(C.MABS))
    ap.add_argument("--variants", default="wt,mut")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--md-ps", type=float, default=SETTINGS["md_ps"])
    ap.add_argument("--max-iter-a", type=int, default=SETTINGS["stage_a_max_iter"])
    ap.add_argument("--max-iter-b", type=int, default=SETTINGS["stage_b_max_iter"])
    ap.add_argument("--max-iter-d", type=int, default=SETTINGS["stage_d_max_iter"])
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    h = C.assert_core("openmm_start")
    import csv
    mut_map = list(csv.DictReader(open(C.OUT / "task_g2_mutation_map.csv")))
    settings = dict(SETTINGS)
    settings["md_ps"] = args.md_ps
    settings["stage_a_max_iter"] = args.max_iter_a
    settings["stage_b_max_iter"] = args.max_iter_b
    settings["stage_d_max_iter"] = args.max_iter_d
    C.log(f"START OpenMM CPU GBN2 relaxation: mAbs={args.mabs} variants={args.variants} threads={args.threads} md_ps={args.md_ps}; core_sha={h[:16]}...")
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for ab in args.mabs.split(","):
        for variant in args.variants.split(","):
            out = run_system(ab, variant, args.threads, mut_map, settings, bench=args.bench)
            results.append(out)
    C.log(f"DONE OpenMM batch {args.mabs}/{args.variants}: {len(results)} systems; core_sha_end={C.assert_core('openmm_end')[:16]}...")


if __name__ == "__main__":
    main()
