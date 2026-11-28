"""ORB checkpoint and optimizer controls, gap errors, and magnetic association."""

import numpy as np
from scipy.stats import spearmanr

from metrics import (
    ELEMENTS,
    bootstrap_mean,
    composition_key,
    element_energies,
    fractions,
    load_stage,
    pair_scores,
    screening,
    shape_distance,
)
from study_data import (
    STANDARD_STAGES,
    jsonl,
    prediction_file,
    read_dft_cells,
    read_json,
    structure_matches,
)


def energies(stage, ids, composition, reference=None):
    if reference is None:
        reference = element_energies(stage)
    return (np.array([stage[ident]["e_pa"] for ident in ids]) - composition @ reference) * 1000


def within_group(values, labels):
    _, groups = np.unique(labels, return_inverse=True)
    counts = np.bincount(groups)
    means = np.bincount(groups, weights=values) / counts
    return values - means[groups], groups, counts


def correlation(values, labels):
    centered = [within_group(series, labels) for series in values]
    _, groups, counts = centered[0]
    repeated = counts[groups] > 1
    return {
        "n": int(repeated.sum()),
        "pearson": np.corrcoef([v[repeated] for v, _, _ in centered]).tolist(),
    }


def magnetic_slope(errors, moment, groups):
    x, index, counts = within_group(moment, groups)
    den = np.bincount(index, weights=x * x)
    keep = den > 0
    den = den[keep]
    draws = np.random.default_rng(20261127).integers(len(den), size=(2500, len(den)))
    result = {}
    for model, values in errors.items():
        y, _, _ = within_group(values, groups)
        num = np.bincount(index, weights=x * y)[keep]
        samples = num[draws].sum(axis=1) / den[draws].sum(axis=1)
        result[model] = [
            float(num.sum() / den.sum()),
            *np.percentile(samples, (2.5, 97.5)).tolist(),
        ]
    return {"n": int(counts[keep].sum()), "groups": int(keep.sum()), "slope_ci_mev_per_muB": result}


def strata(errors, masks):
    return {
        name: {
            "n": int(mask.sum()),
            "errors": {
                model: {
                    "mae_mev": float(np.abs(err[mask]).mean()),
                    "bias_mev": float(err[mask].mean()),
                }
                for model, err in errors.items()
            },
        }
        for name, mask in masks.items()
        if mask.any()
    }


def run_controls(data_dir, manifest, panel_ids, composition, dft, group, omat, old_orb):
    positions = {ident: i for i, ident in enumerate(panel_ids)}
    tight_ids = manifest["threshold"]
    tight_lookup = np.array([positions[ident] for ident in tight_ids])
    tight = load_stage(prediction_file(data_dir, "orb_omat_f001"), tight_ids)
    refs = element_energies(omat)
    loose_error = energies(omat, tight_ids, composition[tight_lookup], refs) - dft[tight_lookup]
    tight_error = energies(tight, tight_ids, composition[tight_lookup], refs) - dft[tight_lookup]
    change = np.abs(tight_error) - np.abs(loose_error)
    converged = np.array(
        [omat[ident]["converged"] and tight[ident]["converged"] for ident in tight_ids]
    )
    threshold = {
        "n": len(tight_ids),
        "mae_loose": float(np.abs(loose_error).mean()),
        "mae_tight": float(np.abs(tight_error).mean()),
        "delta_mae_ci_mev": bootstrap_mean(change, group[tight_lookup]),
        "both_converged_n": int(converged.sum()),
    }
    if converged.any():
        threshold["both_converged_delta_mae_ci_mev"] = bootstrap_mean(
            change[converged], group[tight_lookup][converged]
        )

    ids = manifest["optimizer_control"]
    lookup = np.array([positions[ident] for ident in ids])
    sim = load_stage(prediction_file(data_dir, "orb_mpa_torchsim_control_f005"), ids)
    ase = load_stage(prediction_file(data_dir, "orb_mpa_ase_control_f005"), ids)
    sim_ref = element_energies(sim)
    sim_energy, ase_energy, old_energy = (
        energies(stage, ids, composition[lookup], sim_ref) for stage in (sim, ase, old_orb)
    )
    absolute_delta = np.abs(ase_energy - sim_energy)
    delta_mae = np.abs(ase_energy - dft[lookup]) - np.abs(sim_energy - dft[lookup])
    pair_details = []
    for bcc, fcc in manifest["optimizer_pairs"]:
        sim_gap, ase_gap = [
            (stage[fcc]["e_pa"] - stage[bcc]["e_pa"]) * 1000 for stage in (sim, ase)
        ]
        pair_details.append(
            {
                "bcc": bcc,
                "fcc": fcc,
                "dft_gap_mev": float(dft[positions[fcc]] - dft[positions[bcc]]),
                "torchsim_gap_mev": sim_gap,
                "ase_gap_mev": ase_gap,
                "different_order": bool(np.sign(sim_gap) != np.sign(ase_gap)),
            }
        )
    optimizer = {
        "n": len(ids),
        "mean_abs_endpoint_delta_mev": float(absolute_delta.mean()),
        "median_abs_endpoint_delta_mev": float(np.median(absolute_delta)),
        "p95_abs_endpoint_delta_mev": float(np.percentile(absolute_delta, 95)),
        "max_abs_endpoint_delta_mev": float(absolute_delta.max()),
        "ase_minus_torchsim_mae_ci_mev": bootstrap_mean(delta_mae, group[lookup]),
        "torchsim_repeat_mean_abs_delta_mev": float(np.abs(sim_energy - old_energy).mean()),
        "torchsim_converged_n": sum(bool(sim[ident]["converged"]) for ident in ids),
        "ase_converged_n": sum(bool(ase[ident]["converged"]) for ident in ids),
        "pairs": pair_details,
    }
    return threshold, optimizer


def analyse(data_dir):
    panel_manifest = read_json(data_dir / "cohorts/common_panel.json")
    ids = sorted(panel_manifest["panel"])
    wanted = set(ids)
    rows = {
        row["id"]: row for row in jsonl(data_dir / "structures/pool.jsonl") if row["id"] in wanted
    }
    composition = np.array([fractions(rows[ident]["ini"]["species"]) for ident in ids])
    group = np.array([composition_key(rows[ident]) for ident in ids])
    dft = np.array([rows[ident]["ef_dft"] for ident in ids]) * 1000
    stages = {
        model: load_stage(prediction_file(data_dir, stage_names[0]), wanted)
        for model, stage_names in STANDARD_STAGES.items()
    }
    omat = load_stage(prediction_file(data_dir, "orb_omat_f005"), wanted)
    optimizer_manifest = read_json(data_dir / "cohorts/optimizer_control.json")
    controls = {"threshold": panel_manifest["threshold"], **optimizer_manifest}
    threshold, optimizer = run_controls(
        data_dir, controls, ids, composition, dft, group, omat, stages["ORB"]
    )
    stages["ORB-OMAT"] = omat
    predicted = {model: energies(stage, ids, composition) for model, stage in stages.items()}
    errors = {model: energy - dft for model, energy in predicted.items()}
    positions = {ident: i for i, ident in enumerate(ids)}
    bcc, fcc = np.array(
        [(positions[a], positions[b]) for a, b in panel_manifest["bcc_fcc_pairs"]]
    ).T
    gap = dft[fcc] - dft[bcc]
    signed = gap != 0
    bcc, fcc, gap = bcc[signed], fcc[signed], gap[signed]
    predicted_gap = {model: e[fcc] - e[bcc] for model, e in predicted.items()}
    gap_errors = [e - gap for e in predicted_gap.values()]
    chemistry = np.array(["-".join(sorted(set(rows[ident]["ini"]["species"]))) for ident in ids])
    sizes = np.array([rows[ident]["cls"] for ident in ids])
    ordered = sizes == "ord"
    ord_group = np.array([f"{key}/{rows[ident]['lattice']}" for ident, key in zip(ids, group)])[
        ordered
    ]
    result = {
        "models": list(stages),
        "panel_n": len(ids),
        "bcc_fcc_pair_n": len(gap),
        "bcc_fcc_gap_error_pearson": np.corrcoef(gap_errors).tolist(),
        "bcc_fcc_gap_error_pearson_within_chemistry": correlation(gap_errors, chemistry[bcc]),
        "formation_error_by_dft_sign": strata(
            errors, {"positive": dft > 0, "negative": dft < 0, "zero": dft == 0}
        ),
        "formation_error_by_element_presence": strata(
            errors, {el: composition[:, n] > 0 for n, el in enumerate(ELEMENTS)}
        ),
        "ordered_magnetic_fixed_effects": magnetic_slope(
            {name: err[ordered] for name, err in errors.items()},
            np.array([rows[ident]["mean_abs_m"] for ident in ids])[ordered],
            ord_group,
        ),
    }
    sqs = np.array([rows[ident]["cls"] != "ord" and rows[ident]["ne"] >= 5 for ident in ids])
    omat_name = "ORB-OMAT"
    result["orb_omat"] = {
        "mae_ci_mev": bootstrap_mean(np.abs(errors[omat_name]), group),
        "mae_minus_orb_mpa_ci_mev": bootstrap_mean(
            np.abs(errors[omat_name]) - np.abs(errors["ORB"]), group
        ),
        "screening_all": screening(dft, predicted[omat_name], 100),
        "screening_sqs_5plus": screening(dft[sqs], predicted[omat_name][sqs], 50),
        "bcc_fcc": pair_scores(gap, predicted_gap[omat_name], group[bcc], lattice_winner=True),
        "threshold_48": threshold,
        "optimizer_control": optimizer,
    }
    matched = structure_matches(data_dir)
    unmatched = np.array(
        [
            ident in matched and not matched[ident]["errors"] and not matched[ident]["match"]
            for ident in ids
        ]
    )
    cells = read_dft_cells(data_dir, wanted)
    volume = np.array([rows[ident]["vpa_rel"] for ident in ids])
    model_volume = np.array([omat[ident]["vpa"] for ident in ids])
    error = errors[omat_name]
    result["orb_omat"]["geometry_and_errors"] = {
        "median_ae_mev": float(np.median(np.abs(error))),
        "bias_mev": float(error.mean()),
        "rmse_mev": float(np.sqrt(np.mean(error**2))),
        "spearman": float(spearmanr(dft, predicted[omat_name]).statistic),
        "dft_volume_mape_pct": float(np.mean(np.abs(model_volume / volume - 1)) * 100),
        "mean_dft_shape_distance": float(
            np.mean(
                [
                    shape_distance(cells[ident], np.asarray(omat[ident]["rel"]["matrix"]))
                    for ident in ids
                ]
            )
        ),
        "proxy_unmatched_checked_mae_mev": float(np.abs(error[unmatched]).mean()),
    }
    return result
