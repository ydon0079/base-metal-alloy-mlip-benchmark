"""Compute the ORB-MPA or MACE-MPA-0 descriptors of the initial structures."""

import argparse
from pathlib import Path

import numpy as np

from relax_structures import atoms_from, starting_structures
from study_data import jsonl, read_json


def pool_features(features):
    features = np.asarray(features, dtype=np.float64)
    return np.concatenate([features.mean(axis=0), features.std(axis=0)]).astype(np.float32)


def mace_predictor(device):
    from mace.calculators import mace_mp

    calculator = mace_mp(model="medium-mpa-0", default_dtype="float32", device=device)

    def predict(atoms):
        atoms.calc = calculator
        energy = float(atoms.get_potential_energy()) / len(atoms)
        features = calculator.get_descriptors(atoms, invariants_only=True, num_layers=-1)
        return energy, pool_features(features)

    return predict


def orb_predictor(device):
    from orb_models.forcefield import pretrained

    model, adapter = pretrained.orb_v3_conservative_inf_mpa(
        device=device,
        precision="float32-high",
        compile=False,
    )
    activations = {}

    def save_node_features(_module, _inputs, output):
        activations.update(output)

    model.model.register_forward_hook(save_node_features)

    def predict(atoms):
        activations.clear()
        graph = adapter.from_ase_atoms(atoms, device=device)
        outputs = model.predict(graph)
        energy = float(outputs["energy"].reshape(-1)[0]) / len(atoms)
        features = activations["node_features"].detach().float().cpu().numpy()
        return energy, pool_features(features)

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("mace", "orb"))
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    make_predictor = mace_predictor if args.model == "mace" else orb_predictor
    predict = make_predictor(device)
    ids = {row["id"] for row in jsonl(args.data / "structures/pool.jsonl") if row["tier"] in (1, 2)}
    ids.update(f"unary:{element}" for element in read_json(args.data / "structures/unary.json"))
    structure_ids, energies, features = [], [], []
    for row in starting_structures(args.data, ids):
        energy, pooled = predict(atoms_from(row))
        if not np.isfinite(energy) or not np.isfinite(pooled).all():
            raise ValueError(f"Non-finite embedding or energy for {row['id']}")
        structure_ids.append(row["id"])
        energies.append(energy)
        features.append(pooled)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        np.savez_compressed(
            stream,
            ids=np.array(structure_ids),
            e_pa=np.array(energies),
            feats=np.stack(features),
        )


if __name__ == "__main__":
    main()
