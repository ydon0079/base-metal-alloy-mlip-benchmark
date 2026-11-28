"""Screening baselines, the cell-constraint interaction, and review replay."""

from collections import Counter, defaultdict
from itertools import combinations
from math import gcd

import numpy as np

from grouped_validation import PENALTIES, ridge_predict, split_inner
from metrics import ELEMENTS, bootstrap_mean, pair_correct, shape_distance
from study_data import STANDARD_STAGES, jsonl, read_embeddings, read_json, read_predictions


def element_counts(row):
    counts = Counter(row["ini"]["species"])
    return tuple(counts[e] for e in ELEMENTS)


def reduced_composition(row):
    counts = element_counts(row)
    g = gcd(*counts)
    return tuple(x // g for x in counts)


def chemical_system(row):
    return "-".join(e for e, n in zip(ELEMENTS, element_counts(row)) if n)


def paired_interval(values, groups):
    return bootstrap_mean(values, [",".join(map(str, group)) for group in groups])


def formation_energies(ids, stage, pool, fixed_ref=None):
    ref = stage if fixed_ref is None else fixed_ref
    unary = np.array([ref["unary:" + el]["e_pa"] for el in ELEMENTS])
    assert np.isfinite(unary).all()
    f = np.array([element_counts(pool[i]) for i in ids], dtype=float)
    f /= f.sum(axis=1, keepdims=True)
    return np.array([stage[i]["e_pa"] for i in ids]) - f @ unary


def summarize_recall(ids, pred, pool):
    assert ids == sorted(ids) and len(ids) >= 100
    y = np.array([pool[i]["ef_dft"] for i in ids])
    truth = np.argsort(y, kind="stable")[:50]
    order = np.argsort(pred, kind="stable")
    hits = np.cumsum(np.isin(order, truth))
    return {
        "hits": [int(hits[k - 1]) for k in (50, 75, 100)],
        "full_budget": int(np.searchsorted(hits, 50) + 1),
        "curve_to_400": (hits[:400] / 50).tolist(),
    }


def roc_auc(scores, events):
    order = np.argsort(scores, kind="stable")
    ranked = np.empty_like(scores)
    scores_sorted = scores[order]
    _, starts, counts = np.unique(scores_sorted, return_index=True, return_counts=True)
    ranked[order] = np.repeat(starts + (counts + 1) / 2, counts)
    p = int(np.count_nonzero(events))
    return float((ranked[events].sum() - p * (p + 1) / 2) / (p * (len(events) - p)))


def analyse_screening(data_dir, pool, core, common, hydro_ids, stages):
    def high_component_sqs(ident):
        row = pool[ident]
        return row["cls"] != "ord" and row["ne"] >= 5

    def size(ids):
        return dict(Counter(pool[i]["cls"] for i in ids))

    def size_groups(ids):
        return dict(Counter(str(pool[i]["ne"]) for i in ids))

    def truth(ids):
        return sorted(ids, key=lambda i: (pool[i]["ef_dft"], i))[:50]

    def chem_counts(ids):
        return dict(Counter(chemical_system(pool[i]) for i in ids).most_common())

    sqs827 = sorted(i for i in common if high_component_sqs(i))
    parent = sorted(i for i in hydro_ids if high_component_sqs(i))
    outliers = sorted(i for i, r in pool.items() if r["tier"] == 9)
    outlier_sqs = sorted(i for i in outliers if high_component_sqs(i))
    comp_sets = {reduced_composition(pool[i]) for i in sqs827}
    chem_sets = {chemical_system(pool[i]) for i in sqs827}
    hierarchy = {
        "main": len(common),
        "n_827": len(sqs827),
        "main_sizes": size(sqs827),
        "main_components": size_groups(sqs827),
        "main_top_sizes": size(truth(sqs827)),
        "main_top_components": size_groups(truth(sqs827)),
        "main_top_chem": chem_counts(truth(sqs827)),
        "main_systems": len(chem_sets),
        "main_comp": len(comp_sets),
        "parent_n": len(parent),
        "parent_sizes": size(parent),
        "parent_components": size_groups(parent),
        "parent_top_sizes": size(truth(parent)),
        "top50_overlap": len(set(truth(parent)) & set(truth(sqs827))),
        "outlier_n": read_json(data_dir / "structures/pool_report.json")["outliers_kept_aside"],
        "outlier_sqs": len(outlier_sqs),
        "outlier_sqs_sizes": size(outlier_sqs),
        "outlier_top_added": len(set(truth(sqs827 + outlier_sqs)) & set(outlier_sqs)),
        "outlier_coverage": {k: sum(i in st for i in outlier_sqs) for k, st in stages.items()},
        "same_domain_training_pool_reduced": sum(
            reduced_composition(pool[i]) not in comp_sets and high_component_sqs(i) for i in core
        ),
    }
    for model in ("ORB-MPA", "MACE-MPA-0"):
        assert all(i in stages[model] for i in outlier_sqs)
    screening_rows = {
        "high_component": {
            k: summarize_recall(sqs827, formation_energies(sqs827, st, pool), pool)
            for k, st in stages.items()
        },
        "parent_high_component": {
            k: summarize_recall(parent, formation_energies(parent, st, pool), pool)
            for k, st in stages.items()
        },
        "add_archived_outliers": {
            k: summarize_recall(
                sorted(sqs827 + outlier_sqs),
                formation_energies(sorted(sqs827 + outlier_sqs), stages[k], pool),
                pool,
            )
            for k in ("ORB-MPA", "MACE-MPA-0")
        },
    }
    positions, energies, _ = read_embeddings(data_dir, "orb")
    init = {ident: {"e_pa": float(energies[index])} for ident, index in positions.items()}
    assert all(i in init for i in sqs827 + parent)
    screening_rows["high_component"]["ORB-MPA initial"] = summarize_recall(
        sqs827, formation_energies(sqs827, init, pool), pool
    )
    screening_rows["high_component"]["ORB-MPA initial, relaxed unary reference"] = summarize_recall(
        sqs827, formation_energies(sqs827, init, pool, stages["ORB-MPA"]), pool
    )
    screening_rows["parent_high_component"]["ORB-MPA initial"] = summarize_recall(
        parent, formation_energies(parent, init, pool), pool
    )

    ids = sorted(
        set(sqs827)
        | {
            i
            for i in core
            if high_component_sqs(i) and reduced_composition(pool[i]) not in comp_sets
        }
    )
    test = np.array([j for j, i in enumerate(ids) if i in sqs827])
    eligible = np.array(
        [j for j, i in enumerate(ids) if reduced_composition(pool[i]) not in comp_sets]
    )
    groups = [reduced_composition(pool[i]) for i in ids]
    y = np.array([pool[i]["ef_dft"] for i in ids])
    fractions = np.array([element_counts(pool[i]) for i in ids], dtype=float)
    fractions /= fractions.sum(axis=1, keepdims=True)
    u, v = np.triu_indices(len(ELEMENTS))
    design = np.column_stack((fractions, fractions[:, u] * fractions[:, v]))
    ridge_study = []
    for seed in range(5):
        training = np.random.default_rng(seed + 100).choice(eligible, 300, replace=False)
        folds = list(split_inner(training, groups, seed + 200))
        mae = {
            a: np.concatenate(
                [
                    np.abs(ridge_predict(design[tr], y[tr], design[va], a) - y[va])
                    for tr, va in folds
                ]
            ).mean()
            for a in PENALTIES
        }
        penalty = min(mae, key=mae.get)
        pred = ridge_predict(design[training], y[training], design[test], penalty)
        ridge_study.append(
            {"seed": seed, "penalty": penalty, **summarize_recall(sqs827, pred, pool)}
        )
    screening_rows["ridge_reduced_composition_300"] = ridge_study

    return hierarchy, screening_rows


def convergence_results(pool, hydro_ids, source_stage):
    converged = np.array(
        [[bool(stage[i]["converged"]) for i in hydro_ids] for stage in source_stage]
    )
    complete = converged.all(axis=0)
    dft = np.array([pool[i]["ef_dft"] for i in hydro_ids])
    errors = np.array(
        [
            np.abs(formation_energies(hydro_ids, st, pool, source_stage[0]) - dft) * 1000
            for st in source_stage
        ]
    )
    group_ids = [reduced_composition(pool[i]) for i in hydro_ids]
    full = errors[1] - errors[0]
    fixed = errors[3] - errors[2]
    interaction = full - fixed
    convergence = {
        "n": len(hydro_ids),
        "converged": converged.sum(axis=1).tolist(),
        "steps_present": [
            sum(st[i].get("steps") is not None for i in hydro_ids) for st in source_stage
        ],
        "all_mae": errors.mean(axis=1).tolist(),
        "full": paired_interval(full, group_ids),
        "fixed": paired_interval(fixed, group_ids),
        "interaction": paired_interval(interaction, group_ids),
        "joint_n": int(complete.sum()),
        "joint_mae": errors[:, complete].mean(axis=1).tolist(),
        "joint_full": paired_interval(
            full[complete], [g for g, k in zip(group_ids, complete) if k]
        ),
        "joint_fixed": paired_interval(
            fixed[complete], [g for g, k in zip(group_ids, complete) if k]
        ),
        "joint_interaction": paired_interval(
            interaction[complete], [g for g, k in zip(group_ids, complete) if k]
        ),
    }

    return convergence


def strain_results(pool, core, orb05, orb01):
    # Compare a signal available after loose relaxation with an endpoint diagnostic.
    ids10 = core
    y10 = np.array([pool[i]["ef_dft"] for i in ids10])
    e05 = np.abs(formation_energies(ids10, orb05, pool) - y10) * 1000
    e01 = np.abs(formation_energies(ids10, orb01, pool, orb05) - y10) * 1000
    growth = e01 - e05
    pre = np.array(
        [shape_distance(pool[i]["ini"]["matrix"], orb05[i]["rel"]["matrix"]) for i in ids10]
    )
    post = np.array(
        [shape_distance(orb05[i]["rel"]["matrix"], orb01[i]["rel"]["matrix"]) for i in ids10]
    )
    events = growth > 20
    flag_rows = []
    for cut in (0.02, 0.05):
        flagged = pre > cut
        flag_rows.append(
            {
                "cut": cut,
                "n_flagged": int(flagged.sum()),
                "events_captured": int((events & flagged).sum()),
                "mean_growth_unflagged": float(growth[~flagged].mean()),
                "tight_mae_unflagged": float(e01[~flagged].mean()),
            }
        )
    strain = {
        "event_n": int(events.sum()),
        "pre_auc": roc_auc(pre, events),
        "post_auc": roc_auc(post, events),
        "flags": flag_rows,
    }

    return strain


def pair_results(pool, core, manifest, omat):
    manifest_pairs = list(map(tuple, manifest["bcc_fcc_pairs"]))
    counts_all = defaultdict(lambda: defaultdict(list))
    core_set = set(core)
    for i, r in pool.items():
        if i in core_set and r["cls"] != "ord" and r["ne"] >= 5:
            counts_all[element_counts(r)][r["lattice"]].append(i)
    actual_pairs = {
        (by_lattice["bcc"][-1], by_lattice["fcc"][-1])
        for by_lattice in counts_all.values()
        if {"bcc", "fcc"} <= by_lattice.keys()
    }
    assert actual_pairs == set(manifest_pairs)
    duplicates = [
        dic
        for dic in counts_all.values()
        if {"bcc", "fcc"} <= dic.keys() and any(len(v) > 1 for v in dic.values())
    ]
    a = [bcc for bcc, _ in manifest_pairs]
    gd = np.array([pool[j]["ef_dft"] - pool[i]["ef_dft"] for i, j in manifest_pairs]) * 1000
    gap_groups = [reduced_composition(pool[i]) for i in a]
    predicted_gap = np.array([omat[j]["e_pa"] - omat[i]["e_pa"] for i, j in manifest_pairs]) * 1000
    hit = pair_correct(gd, predicted_gap)
    regret = np.abs(gd) * (1 - hit)
    order = np.argsort(np.abs(predicted_gap), kind="stable")
    risk = []
    for deferred in (0, 33, 82, 164):
        keep = order[deferred:]
        risk.append(
            {
                "n_both": deferred,
                "one_side_wrong_percent": float((1 - hit[keep].mean()) * 100),
                "regret_per_original_pair": float(regret[keep].sum() / len(gd)),
            }
        )
    # The first d pairs receive both reviews. The model selects among the rest.
    remaining = np.arange(len(order), 0, -1)
    risk_curve = {
        "wrong_rate": (np.cumsum((1 - hit[order])[::-1])[::-1] / remaining).tolist(),
        "regret": (np.cumsum(regret[order][::-1])[::-1] / len(order)).tolist(),
    }
    small = np.abs(gd) < 5
    small_fcc = gd[small] < 0
    small_diff = paired_interval(
        hit[small] - small_fcc, [g for g, k in zip(gap_groups, small) if k]
    )
    pairs = {
        "n": len(a),
        "multi_representative_exact_counts_groups": len(duplicates),
        "largest_multiplicity": max(len(v) for dic in counts_all.values() for v in dic.values()),
        "n_small": int(small.sum()),
        "small_fcc": int(small_fcc.sum()),
        "small_omat_correct": float(hit[small].sum()),
        "omat_minus_always_fcc_small": small_diff,
        "risk": {"ORB-OMAT": risk},
        "risk_curve": {"ORB-OMAT": risk_curve},
    }

    return pairs


def group_repeat_results(data_dir, pool, group_metrics, grouped_predictions):
    chem = group_metrics["chemistry"]
    if grouped_predictions is None:
        grouped_predictions = data_dir / "transfer/grouped"
    chemrows = []
    test_sets = []
    test_systems = []
    for row in chem:
        sid = row["seed"]
        with np.load(grouped_predictions / f"chemistry_{sid}.npz") as data:
            train = set(data["train_ids"])
            test = set(data["test_ids"])
        test_sets.append(test)
        sy = {chemical_system(pool[i]) for i in test}
        test_systems.append(sy)
        assert not {chemical_system(pool[i]) for i in train} & sy
        chemrows.append(
            {
                "seed": sid,
                "n_test": len(test),
                "test_systems": len(sy),
                **{
                    meth: {
                        "r200": row["metrics"][meth]["recall"]["200"],
                        "mae": row["metrics"][meth]["mae_mev"],
                    }
                    for meth in ("zero_orb", "zero_orb_rel", "cal_relaxed", "composition_ridge")
                },
            }
        )

    def overlaps(sets):
        sim = [len(s & t) / len(s | t) for s, t in combinations(sets, 2)]
        return {
            "jaccard_min": min(sim),
            "jaccard_max": max(sim),
            "jaccard_mean": sum(sim) / len(sim),
        }

    group_checks = {
        "per_split": chemrows,
        "repeat_test_structures": overlaps(test_sets),
        "repeat_test_chemistry": overlaps(test_systems),
    }

    return group_checks


def analyse(data_dir, group_metrics, grouped_predictions=None):
    pool = {row["id"]: row for row in jsonl(data_dir / "structures/pool.jsonl")}
    core = sorted(ident for ident, row in pool.items() if row["tier"] in (1, 2))
    manifest = read_json(data_dir / "cohorts/common_panel.json")
    hydro_ids = read_json(data_dir / "cohorts/fixed_shape.json")
    common = sorted(manifest["panel"])
    orb05, orb01 = [read_predictions(data_dir, stage) for stage in STANDARD_STAGES["ORB"]]
    hyd05, hyd01 = [read_predictions(data_dir, f"orb_hydro_{tag}") for tag in ("f005", "f001")]
    mace = read_predictions(data_dir, STANDARD_STAGES["MACE"][0])
    eq = read_predictions(data_dir, STANDARD_STAGES["EquiformerV3"][0])
    chg = read_predictions(data_dir, STANDARD_STAGES["CHGNet"][0])
    omat = read_predictions(data_dir, "orb_omat_f005")
    fives = {
        "EquiformerV3": eq,
        "ORB-MPA": orb05,
        "ORB-OMAT": omat,
        "MACE-MPA-0": mace,
        "CHGNet": chg,
    }

    hierarchy, screening = analyse_screening(data_dir, pool, core, common, hydro_ids, fives)
    return {
        "hierarchy": hierarchy,
        "screening": screening,
        "convergence": convergence_results(pool, hydro_ids, [orb05, orb01, hyd05, hyd01]),
        "strain": strain_results(pool, core, orb05, orb01),
        "pairs": pair_results(pool, core, manifest, omat),
        "group_checks": group_repeat_results(data_dir, pool, group_metrics, grouped_predictions),
        "unary": {
            model: {el: stage[f"unary:{el}"]["e_pa"] for el in ELEMENTS}
            for model, stage in fives.items()
        },
    }
