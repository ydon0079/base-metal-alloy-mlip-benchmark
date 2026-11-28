"""Common-panel performance for the four original checkpoints."""

from collections import Counter

import numpy as np
from scipy.stats import spearmanr

from metrics import (
    ELEMENTS,
    bootstrap_mean,
    composition_key,
    element_energies,
    fractions,
    load_stage,
    pair_correct,
    pair_scores,
    screening,
    shape_distance,
    threshold_scores,
)
from study_data import (
    STANDARD_STAGES,
    jsonl,
    prediction_file,
    read_dft_cells,
    read_json,
    structure_matches,
)

MODELS = ("EquiformerV3", "ORB", "MACE", "CHGNet")
SIZES = ("ord", "27", "64", "125")


def analyse(data_dir):
    paths = {
        model: [prediction_file(data_dir, stage) for stage in stages]
        for model, stages in STANDARD_STAGES.items()
    }
    manifest = read_json(data_dir / "cohorts/common_panel.json")
    ids, threshold_ids = sorted(manifest["panel"]), sorted(manifest["threshold"])
    panel_ids = set(ids)
    rows = {r["id"]: r for r in jsonl(data_dir / "structures/pool.jsonl") if r["id"] in panel_ids}
    if len(rows) != len(ids) or not set(threshold_ids) <= rows.keys():
        raise ValueError("Structures are missing from the stored DFT results")
    for bcc, fcc in manifest["bcc_fcc_pairs"]:
        a, b = rows[bcc], rows[fcc]
        if (a["lattice"], b["lattice"]) != ("bcc", "fcc") or Counter(
            a["ini"]["species"]
        ) != Counter(b["ini"]["species"]):
            raise ValueError(f"Invalid same-composition pair: {bcc}, {fcc}")

    dft = np.array([rows[i]["ef_dft"] for i in ids])
    comp = np.array([fractions(rows[i]["ini"]["species"]) for i in ids])
    group = np.array([composition_key(rows[i]) for i in ids])
    size = np.array([rows[i]["cls"] for i in ids])
    position = {i: k for k, i in enumerate(ids)}
    a, b = np.array([(position[bcc], position[fcc]) for bcc, fcc in manifest["bcc_fcc_pairs"]]).T
    gap = (dft[b] - dft[a]) * 1000
    stages = {model: [load_stage(paths[model][0], panel_ids)] for model in MODELS}
    for model in MODELS[:3]:
        stages[model].append(load_stage(paths[model][1], threshold_ids))
    converged = np.array(
        [
            all(stage[i]["converged"] for model in MODELS[:3] for stage in stages[model])
            for i in threshold_ids
        ]
    )
    dft_cells = read_dft_cells(data_dir, panel_ids)
    for ident, cell in dft_cells.items():
        if not np.isclose(
            abs(np.linalg.det(cell)) / rows[ident]["n"], rows[ident]["vpa_rel"], rtol=2e-5
        ):
            raise ValueError(f"Inconsistent DFT reference cell volume: {ident}")
    proxy = structure_matches(data_dir)
    matched = np.array([bool(proxy.get(i, {}).get("match")) for i in ids])
    checked = np.array([i in proxy and not proxy[i]["errors"] for i in ids])
    sqs = np.array([rows[i]["cls"] != "ord" and rows[i]["ne"] >= 5 for i in ids])
    cohorts = {
        "all": (np.ones(len(ids), dtype=bool), 100),
        "sqs_5plus": (sqs, 50),
        "proxy_checked_without_matches": (checked & ~matched, 100),
    }
    report = {
        "coverage": {
            "panel_n": len(ids),
            "threshold_n": len(threshold_ids),
            "pair_n": len(gap),
            "individual_sizes": dict(Counter(size.tolist())),
            "global_dft_top100_sizes": dict(
                Counter(size[np.argsort(dft, kind="stable")[:100]].tolist())
            ),
            "sqs_5plus_n": int(sqs.sum()),
            "proxy_checked_n": int(checked.sum()),
            "proxy_match_n": int(matched.sum()),
            "proxy_unmatched_checked_n": int((checked & ~matched).sum()),
        },
        "zero_label": {},
        "screening": {key: {} for key in cohorts},
        "bcc_fcc": {},
        "threshold_48": {},
    }
    volume_dft = np.array([rows[i]["vpa_rel"] for i in ids])
    errors, pair_gaps = {}, {}
    for model, (stage, *tight) in stages.items():
        energy = np.array([stage[i]["e_pa"] for i in ids]) - comp @ element_energies(stage)
        err = (energy - dft) * 1000
        errors[model] = np.abs(err)
        volume = np.array([stage[i]["vpa"] for i in ids])
        report["zero_label"][model] = {
            "mae_mev_ci": bootstrap_mean(errors[model], group),
            "median_ae_mev": float(np.median(errors[model])),
            "bias_mev": float(err.mean()),
            "rmse_mev": float(np.sqrt(np.mean(err**2))),
            "spearman": float(spearmanr(dft, energy).statistic),
            "converged_n": sum(bool(stage[i]["converged"]) for i in ids),
            "dft_volume_mape_pct": float(np.mean(np.abs(volume / volume_dft - 1)) * 100),
            "mean_dft_shape_distance": float(
                np.mean(
                    [
                        shape_distance(dft_cells[i], np.asarray(stage[i]["rel"]["matrix"]))
                        for i in ids
                    ]
                )
            ),
            "element_reference_ev_per_atom": dict(zip(ELEMENTS, element_energies(stage).tolist())),
            "by_size": {
                k: {"n": int(np.sum(size == k)), "mae_mev": float(errors[model][size == k].mean())}
                for k in SIZES
            },
            "sqs_5plus_mae_mev": float(errors[model][sqs].mean()),
            "proxy_unmatched_checked_mae_mev": float(errors[model][checked & ~matched].mean()),
        }
        for cohort, (mask, n_truth) in cohorts.items():
            report["screening"][cohort][model] = screening(dft[mask], energy[mask], n_truth)
        pair_gaps[model] = (energy[b] - energy[a]) * 1000
        report["bcc_fcc"][model] = pair_scores(gap, pair_gaps[model], group[a], lattice_winner=True)
        if tight:
            report["threshold_48"][model] = threshold_scores(
                threshold_ids, rows, stage, tight[0], dft_cells, converged
            )
    report["paired_mae_equiformer_minus_baseline_mev"] = {
        model: bootstrap_mean(errors[MODELS[0]] - errors[model], group) for model in MODELS[1:]
    }
    signed, small_gap = gap != 0, (gap != 0) & (np.abs(gap) < 5)
    eq_order = pair_correct(gap, pair_gaps[MODELS[0]])
    report["paired_bcc_fcc_accuracy_equiformer_minus_baseline"] = {}
    for model in MODELS[1:]:
        delta = eq_order - pair_correct(gap, pair_gaps[model])
        report["paired_bcc_fcc_accuracy_equiformer_minus_baseline"][model] = {
            label: bootstrap_mean(delta[mask], group[a][mask])
            for label, mask in (("overall", signed), ("gap_lt5_mev", small_gap))
        }

    return report
