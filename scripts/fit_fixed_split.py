"""Refit the non-ALIGNN comparators for one 1,000-label fixed split."""

import argparse
from pathlib import Path

import numpy as np

from grouped_validation import HEADS, ols_offsets
from metrics import ELEMENTS, fractions
from study_data import jsonl, read_embeddings, read_json, read_predictions


class FixedSplitFeatures:
    """Energy baselines and the pool-wide unsupervised embedding projection."""

    def __init__(self, data_dir, pool):
        ids = [row["id"] for row in pool]
        self.comp = np.array([fractions(row["ini"]["species"]) for row in pool])
        self.embeddings, self.base_ini, self.base_rel = {}, {}, {}
        for model in ("mace", "orb"):
            positions, energy, features = read_embeddings(data_dir, model)
            order = [positions[ident] for ident in ids]
            self.embeddings[model] = features[order]
            unary = np.array([energy[positions[f"unary:{e}"]] for e in ELEMENTS])
            self.base_ini[model] = energy[order] - self.comp @ unary
            relaxed = read_predictions(data_dir, f"{model}_mpa_f005")
            unary = np.array([relaxed[f"unary:{e}"]["e_pa"] for e in ELEMENTS])
            self.base_rel[model] = (
                np.array([relaxed[ident]["e_pa"] for ident in ids]) - self.comp @ unary
            )
        embeddings = np.column_stack([self.embeddings["mace"], self.embeddings["orb"]])
        scaled = (embeddings - embeddings.mean(0)) / (embeddings.std(0) + 1e-6)
        left, _, _ = np.linalg.svd(scaled - scaled.mean(0), full_matrices=False)
        self.design = np.column_stack([left[:, :48] * np.sqrt(len(scaled)), self.comp])


def ridge_cv(X, y):
    """Select the ridge penalty by leave-one-out error after excluding near-constant columns."""
    alphas = np.logspace(-3, 6, 28)
    mu, sd, ym = X.mean(0), X.std(0), y.mean()
    ok = sd > 1e-3 * np.median(sd[sd > 0])
    Z = (X[:, ok] - mu[ok]) / sd[ok]
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    Uy = U.T @ (y - ym)
    best = (np.inf, None)
    for a in alphas:
        f = s**2 / (s**2 + a)
        h = (U**2 * f).sum(1)
        res = (y - ym) - U @ (f * Uy)
        loo = np.mean((res / (1 - h - 1e-12)) ** 2)
        if loo < best[0]:
            best = (loo, a)
    a = best[1]
    w = Vt.T @ ((s / (s**2 + a)) * Uy)
    return lambda X2: ym + np.clip((X2[:, ok] - mu[ok]) / sd[ok], -6, 6) @ w


def get_base(d, name):
    return d.base_rel[name[:-4]] if name.endswith("_rel") else d.base_ini[name]


def predict(d, head, tr, te, y):
    kind, m = head.split(":")
    if kind == "feat":
        # ridge on the residual of the base energy, [compressed features, composition]; base = first model named
        b = get_base(d, m.split("+")[0])
        X = d.design
        f = ridge_cv(X[tr], y[tr] - b[tr])
        return f(X[te]) + b[te]
    b = get_base(d, m)
    if kind == "shift":
        return b[te] + (y[tr] - b[tr]).mean()
    r = y[tr] - b[tr]
    return b[te] + d.comp[te] @ ols_offsets(d.comp[tr], r, 1e-3)


def choose(d, heads, tr, y, folds=5):
    rng = np.random.default_rng(0)
    perm = rng.permutation(tr)
    best = (np.inf, None)
    for h in heads:
        err = []
        for f in range(folds):
            va = perm[f::folds]
            fit = np.setdiff1d(perm, va, assume_unique=True)
            try:
                err.append(np.abs(predict(d, h, fit, va, y) - y[va]).mean())
            except np.linalg.LinAlgError:
                err.append(np.inf)
        best = min(best, (float(np.mean(err)), h))
    return best[1], best[0]


def element_table():
    from pymatgen.core import Element

    rows = []
    for e in ELEMENTS:
        el = Element(e)
        try:
            val = float(el.atomic_radius)
        except (TypeError, ValueError):
            val = float(el.average_ionic_radius)
        rows.append(
            [
                float(el.X),
                float(el.atomic_mass),
                el.Z,
                el.group,
                el.row,
                float(el.mendeleev_no),
                val,
                float(el.melting_point),
                el.Z,
                float(el.group if el.group <= 2 else el.group - 10 if el.group > 12 else el.group),
            ]
        )
    return np.array(rows, dtype=float)


def descriptors(pool):
    """Composition statistics of elemental properties + lattice, density and first-shell pair fractions of the unrelaxed input."""
    from pymatgen.core import Lattice, Structure

    T = element_table()
    feats = []
    index = {e: k for k, e in enumerate(ELEMENTS)}
    for r in pool:
        sp = r["ini"]["species"]
        c = np.bincount([index[e] for e in sp], minlength=8) / len(sp)
        present = c > 0
        mean = c @ T
        dev = c @ np.abs(T - mean)
        lo, hi = T[present].min(0), T[present].max(0)
        feats_c = np.concatenate(
            [
                c,
                mean,
                dev,
                lo,
                hi,
                hi - lo,
                [present.sum(), -(c[present] * np.log(c[present])).sum()],
            ]
        )
        mat = np.array(r["ini"]["matrix"])
        vol = abs(np.linalg.det(mat)) / len(sp)
        s = Structure(Lattice(mat), sp, r["ini"]["abc"])
        ci, cj, _, d = s.get_neighbor_list(r=3.0)
        pair = np.zeros((8, 8))
        for a, b in zip(ci.astype(int), cj.astype(int)):
            p, q = sorted((index[sp[a]], index[sp[b]]))
            pair[p, q] += 1
        pair /= max(len(ci), 1)
        iu = np.triu_indices(8)
        feats_s = np.concatenate(
            [
                [
                    vol,
                    np.log(len(sp)),
                    r["lattice"] == "bcc",
                    r["lattice"] == "fcc",
                    c @ T[:, 1] / vol,
                    np.mean(d) if len(d) else 0,
                    np.min(d) if len(d) else 0,
                ],
                pair[iu],
            ]
        )
        feats.append(np.concatenate([feats_c, feats_s]))
    return np.array(feats)


def xgb(tr, y, X, te):
    import xgboost as xgb_

    m = xgb_.XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_jobs=6,
        verbosity=0,
    )
    m.fit(X[tr], y[tr])
    return m.predict(X[te])


def rf(tr, y, X, te):
    from sklearn.ensemble import RandomForestRegressor

    return (
        RandomForestRegressor(300, n_jobs=6, random_state=0, min_samples_leaf=2)
        .fit(X[tr], y[tr])
        .predict(X[te])
    )


def krr(tr, y, X, te, gamma, alpha=1e-3):
    from sklearn.kernel_ridge import KernelRidge

    Z = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)
    m = KernelRidge(kernel="rbf", alpha=alpha, gamma=gamma)
    m.fit(Z[tr], y[tr] - y[tr].mean())
    return m.predict(Z[te]) + y[tr].mean()


def ridge_embed(tr, y, X, te):
    mu, sd = X[tr].mean(0), X[tr].std(0)
    ok = sd > 1e-3 * np.median(sd[sd > 0])
    # the penalty is chosen by 5-fold cross-validation: the closed-form leave-one-out criterion picks far too little
    # regularisation when the number of features exceeds the number of labels
    from sklearn.linear_model import RidgeCV

    Z = np.clip((X[:, ok] - mu[ok]) / sd[ok], -6, 6)
    m = RidgeCV(alphas=np.logspace(-3, 6, 28), cv=5, scoring="neg_mean_absolute_error").fit(
        Z[tr], y[tr] - y[tr].mean()
    )
    return m.predict(Z[te]) + y[tr].mean()


def cv_choose(cands, tr, y, folds=5):
    """cands = list of (name, function(fit, te) -> predictions)."""
    rng = np.random.default_rng(0)
    perm = rng.permutation(tr)
    best = (np.inf, None)
    for name, fn in cands:
        errs = []
        for f in range(folds):
            va, fit = (
                perm[f::folds],
                np.concatenate([perm[g::folds] for g in range(folds) if g != f]),
            )
            try:
                errs.append(np.abs(fn(fit, va) - y[va]).mean())
            except (ValueError, np.linalg.LinAlgError):
                errs.append(np.inf)
        best = min(best, (float(np.mean(errs)), name, fn), key=lambda t: t[0])
    return best


def fit_one(data_dir, split, seed):
    pool = sorted(
        (row for row in jsonl(data_dir / "structures/pool.jsonl") if row["tier"] in (1, 2)),
        key=lambda row: row["id"],
    )
    position = {row["id"]: index for index, row in enumerate(pool)}
    y = np.array([row["ef_dft"] for row in pool])
    train = np.array([position[ident] for ident in split["label_order"][seed][:1000]])
    test = np.array([position[ident] for ident in split["test"]])
    data = FixedSplitFeatures(data_dir, pool)
    descriptors_all = descriptors(pool)
    predictions = {
        "zero_ini": data.base_ini["orb"][test],
        "zero_rel": data.base_rel["orb"][test],
    }
    for method, candidates in HEADS.items():
        head, _ = choose(data, candidates, train, y)
        predictions[f"{method}_sel"] = predict(data, head, train, test, y)
    predictions["XGB"] = xgb(train, y, descriptors_all, test)
    predictions["RF"] = rf(train, y, descriptors_all, test)

    design = data.design
    frozen_models = []
    for model, embedding in data.embeddings.items():
        full_features = np.column_stack([embedding, data.comp])
        frozen_models.extend(
            [
                (
                    f"{model}:ridge",
                    lambda fit, evaluate, x=full_features: ridge_embed(fit, y, x, evaluate),
                ),
                (
                    f"{model}:krr",
                    lambda fit, evaluate: krr(
                        fit, y, design, evaluate, gamma=1.0 / design.shape[1]
                    ),
                ),
                (f"{model}:xgb", lambda fit, evaluate, x=full_features: xgb(fit, y, x, evaluate)),
            ]
        )
    _, _, fit_frozen = cv_choose(frozen_models, train, y, folds=3)
    predictions["HackNIP"] = fit_frozen(train, test)
    return y[test], predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("random", "ord2sqs", "sqs2ord", "low2high", "eq2noneq"))
    parser.add_argument("seed", type=int, choices=range(5))
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    split = read_json(args.data / "cohorts/fixed_splits.json")["splits"][args.split]
    y, predictions = fit_one(args.data, split, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        np.savez_compressed(stream, test=np.array(split["test"]), y=y, **predictions)


if __name__ == "__main__":
    main()
