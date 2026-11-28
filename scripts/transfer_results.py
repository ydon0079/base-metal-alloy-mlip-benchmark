"""Summarize fixed-split and grouped transfer from per-structure predictions."""

import numpy as np

from grouped_validation import scores
from study_data import read_json

GROUPED_MODES = ("random", "composition", "chemistry")
GROUPED_METHODS = ("zero_orb", "zero_orb_rel", "cal_unrelaxed", "cal_relaxed", "composition_ridge")
FIXED_METHODS = {
    300: ("ALIGNN", "ALIGNN_RELAX", "zero_rel"),
    1000: ("zero_ini", "zero_rel", "ALIGNN", "XGB", "RF", "HackNIP", "U_sel", "R_sel"),
}


def fixed_split_metrics(data_dir):
    splits = read_json(data_dir / "cohorts/fixed_splits.json")["splits"]
    results = {}
    for name, split in splits.items():
        results[name] = {}
        for labels, methods in FIXED_METHODS.items():
            per_draw = []
            for seed in range(5):
                path = data_dir / f"transfer/fixed/{name}_{labels}_s{seed}.npz"
                with np.load(path, allow_pickle=False) as data:
                    if data["test"].tolist() != split["test"]:
                        raise ValueError(f"Unexpected test IDs in {path}")
                    per_draw.append(
                        [np.mean(np.abs((data[method] - data["y"]) * 1000)) for method in methods]
                    )
            results[name][labels] = {
                method: round(float(value), 2)
                for method, value in zip(methods, np.mean(per_draw, axis=0))
            }
    return results


def grouped_split_metrics(path):
    rows = {}
    for mode in GROUPED_MODES:
        rows[mode] = []
        for seed in range(5):
            with np.load(path / f"{mode}_{seed}.npz", allow_pickle=False) as data:
                rows[mode].append(
                    {
                        "seed": seed,
                        "n_train": len(data["train_ids"]),
                        "n_test": len(data["test_ids"]),
                        "metrics": {
                            method: scores(data["y"], data[method]) for method in GROUPED_METHODS
                        },
                    }
                )
    return rows


def grouped_summary(rows):
    output = {}
    for mode, runs in rows.items():
        output[mode] = {}
        for method in GROUPED_METHODS:
            mae = [run["metrics"][method]["mae_mev"] for run in runs]
            recall = [100 * run["metrics"][method]["recall"]["200"] for run in runs]
            output[mode][method] = {
                "mae_mev": [float(np.mean(mae)), float(np.std(mae, ddof=1))],
                "recall_at_200_percent": [float(np.mean(recall)), float(np.std(recall, ddof=1))],
            }
    return output
