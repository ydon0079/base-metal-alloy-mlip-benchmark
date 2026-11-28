"""Read the archived study inputs."""

import json

import numpy as np

STANDARD_STAGES = {
    "EquiformerV3": ("eqv3_oam_f005", "eqv3_oam_f001"),
    "ORB": ("orb_mpa_f005", "orb_mpa_f001"),
    "MACE": ("mace_mpa_f005", "mace_mpa_f001"),
    "CHGNet": ("chgnet_f005",),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def prediction_file(data_dir, stage):
    return data_dir / "predictions" / f"{stage}.jsonl"


def read_predictions(data_dir, stage):
    return {row["id"]: row for row in jsonl(prediction_file(data_dir, stage)) if row["ok"]}


def read_dft_cells(data_dir, ids):
    cells = read_json(data_dir / "structures/dft_cells.json")
    return {ident: np.asarray(cells[ident]) for ident in ids}


def structure_matches(data_dir):
    results = {}
    for cohort in ("ordered", "sqs"):
        results.update(read_json(data_dir / f"matching/{cohort}.json")["per_id"])
    return results


def read_embeddings(data_dir, model):
    with np.load(data_dir / f"features/{model}_initial.npz", allow_pickle=False) as data:
        positions = {ident: index for index, ident in enumerate(data["ids"])}
        return positions, data["e_pa"], data["feats"]
