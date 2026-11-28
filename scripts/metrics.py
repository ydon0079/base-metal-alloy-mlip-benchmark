"""Energy references, screening, ordering and paired uncertainty."""

from collections import Counter

import numpy as np

from study_data import jsonl

ELEMENTS = ("Al", "Co", "Cr", "Cu", "Fe", "Mn", "Ni", "Si")
BUDGETS = (50, 100, 200, 400)
GAP_BINS = (0, 5, 15, 40, np.inf)
GAP_LABELS = ("<5", "5–<15", "15–<40", "≥40")


def fractions(species):
    counts = Counter(species)
    return np.array([counts[element] / len(species) for element in ELEMENTS])


def load_stage(path, ids):
    requested = set(ids) | {f"unary:{e}" for e in ELEMENTS}
    rows = {}
    for row in jsonl(path):
        ident = row["id"]
        if ident in requested and row["ok"]:
            if ident in rows or not np.isfinite(row["e_pa"]):
                raise ValueError(f"Duplicate or non-finite result in {path}: {ident}")
            rows[ident] = row
    if rows.keys() != requested:
        raise ValueError(f"Missing results in {path}: {sorted(requested - rows.keys())[:10]}")
    return rows


def element_energies(stage):
    return np.array([stage[f"unary:{el}"]["e_pa"] for el in ELEMENTS])


def composition_key(row):
    species = row["ini"]["species"]
    counts = np.array([species.count(el) for el in ELEMENTS])
    if counts.sum() != row["n"]:
        raise ValueError(f"Unrecognized species or inconsistent size for {row['id']}")
    return ",".join(map(str, counts // np.gcd.reduce(counts)))


def bootstrap_mean(values, groups):
    """Resample whole reduced compositions, preserving within-composition pairing."""
    names, index = np.unique(groups, return_inverse=True)
    sizes = np.bincount(index)
    totals = np.bincount(index, weights=values)
    draws = np.random.default_rng(20261127).integers(len(names), size=(2500, len(names)))
    means = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return [float(values.mean()), *np.percentile(means, [2.5, 97.5]).tolist()]


def screening(dft, pred, n_truth):
    truth_order = np.argsort(dft, kind="stable")
    truth = truth_order[:n_truth]
    order = np.argsort(pred, kind="stable")
    curve = np.cumsum(np.isin(order, truth)) / n_truth
    return {
        "n": len(dft),
        "truth_size": n_truth,
        "truth_cutoff_additional_ties": int(
            np.count_nonzero(dft[truth_order[n_truth:]] == dft[truth[-1]])
        ),
        "recall": {str(k): float(curve[k - 1]) for k in BUDGETS},
        "min_budget": {
            str(target): int(np.searchsorted(curve, target) + 1) for target in (0.9, 0.95, 1.0)
        },
        "curve_to_400": curve[:400].tolist(),
    }


def shape_distance(initial, final):
    """Norm of the deviatoric Hencky strain, consistent with dft_cell_check.py."""
    log_stretch = np.log(np.linalg.svd(np.linalg.solve(initial, final), compute_uv=False))
    return float(np.linalg.norm(log_stretch - log_stretch.mean()))


def pair_correct(gap, predicted):
    winner = np.sign(predicted)
    return np.where(winner == 0, 0.5, np.sign(gap) == winner)


def pair_scores(gap, predicted, groups, lattice_winner=False):
    correct = pair_correct(gap, predicted)
    regret = np.abs(gap) * (1 - correct)

    def summarize(mask):
        g, q = gap[mask], correct[mask]
        if not len(g):
            return {"n": 0}
        result = {
            "n": len(g),
            "accuracy": bootstrap_mean(q, groups[mask]),
            "gap_mae_mev": float(np.mean(np.abs(predicted[mask] - g))),
            "selection_regret_mean_mev": float(regret[mask].mean()),
            "selection_regret_p95_mev": float(np.percentile(regret[mask], 95)),
        }
        if lattice_winner:
            result.update(
                predicted_fcc_fraction=float(np.mean(predicted[mask] < 0)),
                dft_fcc_fraction=float(np.mean(g < 0)),
                majority_accuracy=float(max(np.mean(g < 0), np.mean(g > 0))),
            )
        return result

    signed = gap != 0
    return {
        "n_exact_dft_ties_excluded": int(np.sum(~signed)),
        "overall": summarize(signed),
        "bins": {
            label: summarize(signed & (np.abs(gap) >= lo) & (np.abs(gap) < hi))
            for label, lo, hi in zip(GAP_LABELS, GAP_BINS[:-1], GAP_BINS[1:])
        },
    }


def threshold_scores(ids, rows, loose, tight, dft_cells, common_converged):
    basis = np.array([fractions(rows[i]["ini"]["species"]) for i in ids])
    groups = np.array([composition_key(rows[i]) for i in ids])
    y = np.array([rows[i]["ef_dft"] for i in ids])
    raw = [np.array([stage[i]["e_pa"] for i in ids]) for stage in (loose, tight)]
    loose_ref, tight_ref = element_energies(loose), element_energies(tight)
    e5 = np.abs((raw[0] - basis @ loose_ref - y) * 1000)
    e1 = np.abs((raw[1] - basis @ loose_ref - y) * 1000)
    e1_native = np.abs((raw[1] - basis @ tight_ref - y) * 1000)
    change = e1 - e5
    both = np.array([bool(loose[i]["converged"] and tight[i]["converged"]) for i in ids])
    d5, d1, shift = [], [], []
    for ident in ids:
        cell5 = np.asarray(loose[ident]["rel"]["matrix"])
        cell1 = np.asarray(tight[ident]["rel"]["matrix"])
        d5.append(shape_distance(dft_cells[ident], cell5))
        d1.append(shape_distance(dft_cells[ident], cell1))
        shift.append(shape_distance(cell5, cell1))
    moved = np.array(shift) > 0.02
    steps = [
        [stage[i]["steps"] for i in ids if stage[i].get("steps") is not None]
        for stage in (loose, tight)
    ]
    omit_largest = np.arange(len(ids)) != np.argmax(change)
    return {
        "n": len(ids),
        "loose_mae_mev": float(e5.mean()),
        "tight_mae_mev": float(e1.mean()),
        "fixed_reference_delta_mae_mev": bootstrap_mean(change, groups),
        "native_reference_delta_mae_mev": bootstrap_mean(e1_native - e5, groups),
        "both_converged_n": int(both.sum()),
        "both_converged_delta_mae_mev": bootstrap_mean(change[both], groups[both]),
        "common_converged_n": int(common_converged.sum()),
        "common_converged_delta_mae_mev": bootstrap_mean(
            change[common_converged], groups[common_converged]
        ),
        "exclude_largest_increase_delta_mae_mev": bootstrap_mean(
            change[omit_largest], groups[omit_largest]
        ),
        "loose_converged_n": sum(bool(loose[i]["converged"]) for i in ids),
        "tight_converged_n": sum(bool(tight[i]["converged"]) for i in ids),
        "tight_own_energy_lower_n": int(np.sum(raw[1] < raw[0])),
        "median_steps_loose_tight": [
            float(np.median(values)) if values else None for values in steps
        ],
        "mean_dft_shape_distance_loose_tight": [float(np.mean(d5)), float(np.mean(d1))],
        "delta_dft_shape_distance": bootstrap_mean(np.array(d1) - d5, groups),
        "shape_change_gt_0p02_n": int(moved.sum()),
        "mean_error_change_by_shape_movement_mev": {
            label: float(change[mask].mean()) if mask.any() else None
            for label, mask in (("above_0p02", moved), ("at_most_0p02", ~moved))
        },
        "largest_error_increases": [
            {"id": ids[k], "delta_absolute_error_mev": float(change[k]), "shape_shift": shift[k]}
            for k in np.argsort(change)[-3:][::-1]
        ],
    }
