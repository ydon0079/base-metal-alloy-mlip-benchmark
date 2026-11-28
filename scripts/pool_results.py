"""Full-pool formation energies and the ORB-MPA cell-shape diagnostic."""

import numpy as np

from metrics import element_energies, fractions, shape_distance
from study_data import jsonl, read_dft_cells, read_json, read_predictions

MODELS = {"CHGNet": "chgnet", "MACE": "mace_mpa", "ORB": "orb_mpa"}


def interval(values, state):
    # Resume the original random stream at the start of this bootstrap.
    generator = np.random.PCG64()
    generator.state = state
    rng = np.random.Generator(generator)
    indices = rng.integers(0, len(values), (2000, len(values)))
    return [round(float(value), 2) for value in np.percentile(values[indices].mean(1), (2.5, 97.5))]


def residuals(rows, predictions, ids):
    composition = np.array([fractions(rows[ident]["ini"]["species"]) for ident in ids])
    energy = np.array([predictions[ident]["e_pa"] for ident in ids])
    dft = np.array([rows[ident]["ef_dft"] for ident in ids])
    return (energy - composition @ element_energies(predictions) - dft) * 1000


def analyse(data_dir):
    pool = {
        row["id"]: row for row in jsonl(data_dir / "structures/pool.jsonl") if row["tier"] in (1, 2)
    }
    pool_ids = sorted(pool)
    states = read_json(data_dir / "provenance/pool_bootstrap_states.json")
    full_pool, thresholds = {}, {}
    predictions = {}
    for model, name in MODELS.items():
        loose = read_predictions(data_dir, f"{name}_f005")
        tight = read_predictions(data_dir, f"{name}_f001")
        predictions[model] = loose, tight
        loose_error = residuals(pool, loose, pool_ids)
        absolute = np.abs(loose_error)
        full_pool[model] = {
            "n": len(pool_ids),
            "mae_mev": round(float(absolute.mean()), 2),
            "mae_ci_mev": interval(absolute, states[f"{name}_f005"]),
            "median_ae_mev": round(float(np.median(absolute)), 2),
            "bias_mev": round(float(loose_error.mean()), 2),
            "rmse_mev": round(float(np.sqrt(np.mean(loose_error**2))), 2),
        }
        matched = [ident for ident in pool_ids if ident in tight]
        tight_error = residuals(pool, tight, matched)
        matched_loose_error = loose_error[np.isin(pool_ids, matched)]
        difference = np.abs(tight_error) - np.abs(matched_loose_error)
        thresholds[model] = {
            "n": len(matched),
            "mae_loose_mev": round(float(np.abs(matched_loose_error).mean()), 2),
            "mae_tight_mev": round(float(np.abs(tight_error).mean()), 2),
            "delta_mae_ci_mev": [
                round(float(difference.mean()), 2),
                *interval(difference, states[model]),
            ],
        }

    loose, tight = predictions["ORB"]
    orb_error_change = np.abs(residuals(pool, tight, pool_ids)) - np.abs(
        residuals(pool, loose, pool_ids)
    )
    cells = read_dft_cells(data_dir, pool_ids)
    loose_cell = [loose[ident]["rel"]["matrix"] for ident in pool_ids]
    tight_cell = [tight[ident]["rel"]["matrix"] for ident in pool_ids]
    movement = np.array([shape_distance(a, b) for a, b in zip(loose_cell, tight_cell)])
    moved = movement > 0.02
    shape = {
        "mean_dft_shape_distance_loose": float(
            np.mean(
                [shape_distance(cells[ident], cell) for ident, cell in zip(pool_ids, loose_cell)]
            )
        ),
        "mean_dft_shape_distance_tight": float(
            np.mean(
                [shape_distance(cells[ident], cell) for ident, cell in zip(pool_ids, tight_cell)]
            )
        ),
        "shape_shift_cutoff": 0.02,
        "above_cutoff_n": int(moved.sum()),
        "at_or_below_cutoff_n": int((~moved).sum()),
        "above_cutoff_mean_growth_mev": float(orb_error_change[moved].mean()),
        "at_or_below_cutoff_mean_growth_mev": float(orb_error_change[~moved].mean()),
    }
    return {"full_pool": full_pool, "threshold_comparison": thresholds, "orb_cell_shape": shape}
