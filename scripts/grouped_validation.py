"""Group-disjoint holdouts and fold-local residual calibration."""

import math
from collections import defaultdict

import numpy as np

from metrics import ELEMENTS
from study_data import jsonl, prediction_file, read_embeddings

HEADS = {
    "U": [
        "shift:orb",
        "offsets:orb",
        "shift:mace",
        "offsets:mace",
        "feat:orb",
        "feat:mace",
        "feat:orb+mace",
    ],
    "R": [
        "shift:orb_rel",
        "offsets:orb_rel",
        "shift:mace_rel",
        "offsets:mace_rel",
        "feat:orb_rel",
        "feat:mace_rel",
    ],
}


def ols_offsets(A, r, lam):
    return np.linalg.solve(A.T @ A + lam * len(r) * np.eye(A.shape[1]), A.T @ r)


SIZES = (50, 100, 200, 400)
LABELS = 300
PENALTIES = (1.0, 10.0, 100.0, 1000.0)


def scores(y, prediction, truth_size=100):
    selected = np.argsort(prediction, kind="stable")
    truth = np.argsort(y, kind="stable")[:truth_size]
    return {
        "mae_mev": float(np.mean(np.abs(prediction - y)) * 1000),
        "recall": {str(k): len(np.intersect1d(truth, selected[:k])) / len(truth) for k in SIZES},
        "chance_recall": {str(k): min(k, len(y)) / len(y) for k in SIZES},
    }


def partitions(indices, groups, seed):
    batches = defaultdict(list)
    for j in indices:
        batches[groups[j]].append(j)
    rng = np.random.default_rng(seed)
    blocks = list(batches.values())
    rng.shuffle(blocks)
    return blocks


def split_outer(groups, seed):
    blocks = partitions(range(len(groups)), groups, seed)
    test, split = [], 0
    while len(test) < 2000:
        test.extend(blocks[split])
        split += 1
    available = [j for group in blocks[split:] for j in group]
    train = np.random.default_rng(seed + 100).choice(available, LABELS, replace=False)
    assert not {groups[j] for j in train} & {groups[j] for j in test}
    return train, np.array(sorted(test))


def split_inner(train, groups, seed):
    folds = [[] for _ in range(5)]
    blocks = partitions(train, groups, seed)
    for block in sorted(blocks, key=len, reverse=True):
        min(folds, key=len).extend(block)
    for fold in folds:
        valid = np.array(fold)
        fit = np.setdiff1d(train, valid)
        assert len(valid) and not {groups[j] for j in fit} & {groups[j] for j in valid}
        yield fit, valid


def load_data(data_dir):
    rows = sorted(
        (r for r in jsonl(data_dir / "structures/pool.jsonl") if r["tier"] in (1, 2)),
        key=lambda r: r["id"],
    )
    ids = [r["id"] for r in rows]
    y = np.array([r["ef_dft"] for r in rows])
    counts = [tuple(r["ini"]["species"].count(el) for el in ELEMENTS) for r in rows]
    comp = np.array(counts, dtype=float)
    comp /= comp.sum(1, keepdims=True)
    base, features = {}, []
    for model in ("mace", "orb"):
        idx, energy, feature = read_embeddings(data_dir, model)
        order = [idx[ident] for ident in ids]
        features.append(feature[order])
        unary = [energy[idx[f"unary:{el}"]] for el in ELEMENTS]
        base[model] = energy[order] - comp @ unary
        rows_rel = jsonl(prediction_file(data_dir, f"{model}_mpa_f005"))
        relaxed = {r["id"]: r["e_pa"] for r in rows_rel if r.get("ok")}
        unary_rel = [relaxed[f"unary:{el}"] for el in ELEMENTS]
        base[f"{model}_rel"] = np.array([relaxed[ident] for ident in ids]) - comp @ unary_rel
    return ids, y, comp, counts, base, np.column_stack(features)


def fold_features(features, train, test, comp):
    mean, scale = features[train].mean(0), features[train].std(0) + 1e-6
    X = (features[train] - mean) / scale
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    rank = min(48, np.count_nonzero(s > 1e-6))
    transform = vt[:rank].T * (np.sqrt(len(train)) / s[:rank])
    scaled = ((features[np.r_[train, test]] - mean) / scale) @ transform
    design = np.column_stack([scaled, comp[np.r_[train, test]]])
    return design[: len(train)], design[len(train) :]


def ridge_predict(X, y, target, penalty):
    mean, sd = X.mean(0), X.std(0)
    keep = sd > 1e-8
    z = (X[:, keep] - mean[keep]) / sd[keep]
    w = np.linalg.solve(z.T @ z + penalty * np.eye(keep.sum()), z.T @ (y - y.mean()))
    t = np.clip((target[:, keep] - mean[keep]) / sd[keep], -6, 6)
    return y.mean() + t @ w


def predictions(train, test, y, comp, base, features, use=None):
    design = fold_features(features, train, test, comp)
    pairs = np.triu_indices(comp.shape[1])
    comp_poly = np.column_stack((comp, comp[:, pairs[0]] * comp[:, pairs[1]]))
    candidates = set(HEADS["U"] + HEADS["R"]) | {"comp:direct"}
    picked = {}
    for head in sorted(candidates):
        kind, model = head.split(":")
        key = model.split("+")[0]
        fitter = base.get(key)
        residual = y[train] - (0.0 if fitter is None else fitter[train])
        for p in PENALTIES if kind in ("feat", "comp") else (0.0,):
            name = head, p
            if use is not None and name not in use:
                continue
            if kind == "shift":
                fitted = residual.mean()
            elif kind == "offsets":
                fitted = comp[test] @ ols_offsets(comp[train], residual, 1e-3)
            elif kind == "feat":
                fitted = ridge_predict(design[0], residual, design[1], p)
            else:
                fitted = ridge_predict(comp_poly[train], residual, comp_poly[test], p)
            picked[name] = fitted + (0.0 if fitter is None else fitter[test])
    return picked


def fit_grouped(data_dir, mode, output_dir):
    ids, y, comp, counts, base, features = load_data(data_dir)
    if mode == "composition":
        groups = [tuple(c // math.gcd(*row) for c in row) for row in counts]
    elif mode == "chemistry":
        groups = [tuple(i for i, c in enumerate(row) if c) for row in counts]
    else:
        groups = ids
    result = []
    for seed in range(5):
        train, test = split_outer(groups, seed)
        validation = defaultdict(list)
        for fit, valid in split_inner(train, groups, seed + 200):
            for name, values in predictions(fit, valid, y, comp, base, features).items():
                validation[name].extend(np.abs(values - y[valid]))
        families = {
            "cal_unrelaxed": HEADS["U"],
            "cal_relaxed": HEADS["R"],
            "composition_ridge": ["comp:direct"],
        }
        selected = {
            label: min(
                (name for name in validation if name[0] in names),
                key=lambda name: np.mean(validation[name]),
            )
            for label, names in families.items()
        }
        final = predictions(train, test, y, comp, base, features, set(selected.values()))
        pred = {f"zero_{name}": values[test] for name, values in base.items()}
        pred.update({label: final[name] for label, name in selected.items()})
        res = {
            "seed": seed,
            "n_train": len(train),
            "n_test": len(test),
            "heads": selected,
            "n_train_groups": len({groups[j] for j in train}),
            "n_test_groups": len({groups[j] for j in test}),
            "metrics": {name: scores(y[test], values) for name, values in pred.items()},
        }
        result.append(res)
        np.savez_compressed(
            output_dir / f"{mode}_{seed}.npz",
            train_ids=np.array(ids)[train],
            test_ids=np.array(ids)[test],
            y=y[test],
            **pred,
        )
        print(f"{mode}: partition {seed + 1}/5", flush=True)
    return result
