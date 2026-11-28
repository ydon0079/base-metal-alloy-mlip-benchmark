"""Re-run one archived relaxation stage in its recorded model environment."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from study_data import jsonl, read_json, read_predictions

MAX_STEPS = 500
OAM_SHA256 = "429ccded98163122e7ba588d78e2441653f37f3e091e106c432807fe373c8f98"
ORB_MPA = "orb_v3_conservative_inf_mpa"
ORB_OMAT = "orb_v3_conservative_inf_omat"
STAGES = {
    "eqv3_oam_f005": ("equiformer", "OAM", 0.05, False),
    "eqv3_oam_f001": ("equiformer", "OAM", 0.01, False),
    "orb_mpa_f005": ("orb", ORB_MPA, 0.05, False),
    "orb_mpa_f001": ("orb", ORB_MPA, 0.01, False),
    "orb_hydro_f005": ("orb", ORB_MPA, 0.05, True),
    "orb_hydro_f001": ("orb", ORB_MPA, 0.01, True),
    "orb_omat_f005": ("orb", ORB_OMAT, 0.05, False),
    "orb_omat_f001": ("orb", ORB_OMAT, 0.01, False),
    "orb_mpa_torchsim_control_f005": ("orb", ORB_MPA, 0.05, False),
    "orb_mpa_ase_control_f005": ("orb-ase", ORB_MPA, 0.05, False),
    "mace_mpa_f005": ("mace", "medium-mpa-0", 0.05, False),
    "mace_mpa_f001": ("mace", "medium-mpa-0", 0.01, False),
    "chgnet_f005": ("chgnet", "0.3.0", 0.05, False),
    "chgnet_f001": ("chgnet", "0.3.0", 0.01, False),
}
BATCH_SIZES = {"unary": 8, "ord": 150, "27": 40, "64": 20, "125": 8}


def starting_structures(data_dir, ids):
    unary = read_json(data_dir / "structures/unary.json")
    for element, reference in sorted(unary.items()):
        ident = f"unary:{element}"
        if ident in ids:
            yield {"id": ident, "cls": "unary", "ini": reference["structure"]}
    yield from (row for row in jsonl(data_dir / "structures/pool.jsonl") if row["id"] in ids)


def atoms_from(row):
    from ase import Atoms

    structure = row["ini"]
    return Atoms(
        symbols=structure["species"],
        scaled_positions=structure["abc"],
        cell=structure["matrix"],
        pbc=True,
    )


def record(ident, n, energy, volume, cell, positions, converged, steps=None):
    if not math.isfinite(energy):
        raise ValueError(f"{ident}: non-finite energy")
    return {
        "id": ident,
        "ok": True,
        "e_pa": float(energy) / n,
        "vpa": float(volume) / n,
        "converged": bool(converged),
        "steps": steps,
        "rel": {
            "matrix": [[round(float(value), 6) for value in row] for row in cell],
            "abc": [[round(float(value) % 1.0, 6) for value in row] for row in positions],
        },
    }


def ase_relaxation(calculator, tasks, fmax):
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE

    for task in tasks:
        atoms = atoms_from(task)
        atoms.calc = calculator
        optimizer = FIRE(FrechetCellFilter(atoms), logfile=None)
        converged = optimizer.run(fmax=fmax, steps=MAX_STEPS)
        yield record(
            task["id"],
            len(atoms),
            atoms.get_potential_energy(),
            atoms.get_volume(),
            atoms.cell,
            atoms.get_scaled_positions(wrap=True),
            converged,
            optimizer.nsteps,
        )


def torchsim_model(backend, checkpoint):
    import torch

    if backend == "mace":
        from mace.calculators.foundations_models import mace_mp
        from torch_sim.models.mace import MaceModel

        raw = mace_mp(
            model=checkpoint, return_raw_model=True, default_dtype="float32", device="cuda"
        )
        return MaceModel(
            model=raw,
            device=torch.device("cuda"),
            dtype=torch.float32,
            compute_forces=True,
            compute_stress=True,
        )

    from orb_models.forcefield import pretrained

    model, adapter = getattr(pretrained, checkpoint)(
        device="cuda", precision="float32-high", compile=False
    )
    if backend == "orb-ase":
        from orb_models.forcefield.inference.calculator import ORBCalculator

        return ORBCalculator(model, adapter, device="cuda")

    from torch_sim.models.orb import OrbModel

    return OrbModel(model, adapter, device=torch.device("cuda"), dtype=torch.float32)


def torchsim_relaxation(model, tasks, fmax, fixed_shape, max_atoms):
    import torch_sim as ts

    converged = ts.generate_force_convergence_fn(force_tol=fmax, include_cell_forces=True)
    batcher = ts.InFlightAutoBatcher(
        model=model, memory_scales_with="n_atoms", max_memory_scaler=max_atoms
    )
    cell_options = {"cell_filter": ts.CellFilter.frechet}
    if fixed_shape:
        cell_options["hydrostatic_strain"] = True
    state = ts.optimize(
        system=[atoms_from(task) for task in tasks],
        model=model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=converged,
        max_steps=MAX_STEPS,
        autobatcher=batcher,
        init_kwargs=cell_options,
    )
    for task, energy, atoms, done in zip(
        tasks,
        state.energy.detach().cpu(),
        state.to_atoms(),
        converged(state).detach().cpu(),
        strict=True,
    ):
        yield record(
            task["id"],
            len(atoms),
            energy,
            atoms.get_volume(),
            atoms.cell,
            atoms.get_scaled_positions(wrap=True),
            done,
        )


def chgnet_relaxation(model, tasks, fmax):
    from pymatgen.core import Structure

    for task in tasks:
        start = task["ini"]
        structure = Structure(start["matrix"], start["species"], start["abc"])
        result = model.relax(structure, fmax=fmax, steps=MAX_STEPS, verbose=False)
        final, trajectory = result["final_structure"], result["trajectory"]
        yield record(
            task["id"],
            len(final),
            trajectory.energies[-1],
            final.volume,
            final.lattice.matrix,
            final.frac_coords,
            len(trajectory) < MAX_STEPS,
            len(trajectory),
        )


def batches(tasks):
    by_size = defaultdict(list)
    for task in tasks:
        by_size[task["cls"]].append(task)
    for size, rows in by_size.items():
        step = BATCH_SIZES[size]
        for index in range(0, len(rows), step):
            yield rows[index : index + step]


def equiformer_calculator(checkpoint, checkpoint_activations):
    from fairchem.core import OCPCalculator

    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != OAM_SHA256:
            raise ValueError("EquiformerV3 checkpoint SHA-256 does not match the benchmark")
    calculator = OCPCalculator(checkpoint_path=str(checkpoint), cpu=False, seed=0)
    if checkpoint_activations:
        models = [
            model
            for model in calculator.trainer.model.modules()
            if "gradient_checkpointing_block_list" in vars(model)
        ]
        if len(models) != 1:
            raise RuntimeError(
                "Expected one EquiformerV3 module with activation checkpointing support"
            )
        model = models[0]
        if any(
            "_mem" in getattr(model, name, "") for name in ("attn_activation", "ffn_activation")
        ):
            raise RuntimeError(
                "The loaded model uses a separate activation checkpointing configuration"
            )
        model.gradient_checkpointing_block_list = [1] * len(model.gradient_checkpointing_block_list)
    return calculator


def relax(args, tasks):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for this stage")
    backend, checkpoint, fmax, fixed_shape = STAGES[args.stage]
    if backend == "equiformer":
        torch.set_num_threads(2)
        calculator = equiformer_calculator(args.checkpoint, args.checkpoint_activations)
        yield from ase_relaxation(calculator, tasks, fmax)
    elif backend == "chgnet":
        from chgnet.model import CHGNet, StructOptimizer

        model = StructOptimizer(
            model=CHGNet.load(model_name=checkpoint, verbose=False), use_device="cuda"
        )
        yield from chgnet_relaxation(model, tasks, fmax)
    else:
        torch.cuda.set_per_process_memory_fraction(0.92)
        model = torchsim_model(backend, checkpoint)
        if backend == "orb-ase":
            yield from ase_relaxation(model, tasks, fmax)
        else:
            for batch in batches(tasks):
                yield from torchsim_relaxation(model, batch, fmax, fixed_shape, args.max_atoms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument(
        "--out", required=True, type=Path, help="new JSONL file for the GPU results"
    )
    parser.add_argument("--max-atoms", type=int, default=1500, help="TorchSim batching limit")
    parser.add_argument("--checkpoint", type=Path, help="EquiformerV3 OAM weights")
    parser.add_argument(
        "--checkpoint-activations",
        action="store_true",
        help="use EquiformerV3 activation checkpointing",
    )
    args = parser.parse_args()
    if args.stage.startswith("eqv3_") and (
        args.checkpoint is None or not args.checkpoint.is_file()
    ):
        parser.error("EquiformerV3 requires the OAM checkpoint file")
    if args.max_atoms <= 0:
        parser.error("--max-atoms must be positive")
    ids = read_predictions(args.data, args.stage).keys()
    tasks = list(starting_structures(args.data, ids))
    if {task["id"] for task in tasks} != set(ids):
        raise ValueError("The data archive is missing initial structures for this stage")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        for result in relax(args, tasks):
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()


if __name__ == "__main__":
    main()
