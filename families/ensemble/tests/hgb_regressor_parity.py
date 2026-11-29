"""Compare the public dense histogram regressor with the pinned sklearn build."""

from pathlib import Path
import subprocess

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from hgb_losses_parity import cases as loss_cases
from hgb_splitting_parity import bits64

BUILDS = Path(__file__).resolve().parents[1] / "builds"


def loss_scored_cases():
    for index, (loss, q, X, query, y, _, weights, stages) in enumerate(loss_cases()):
        yield loss, q, X, query, y, weights, stages, 0, 0, False, index, 0, 0
    for seed in (0, 41, 421):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(167, 4))
        X[::17, 1] = np.nan
        y = X[:, 0] + np.nan_to_num(X[:, 1]) - (X[:, 2] > 0) + rng.normal(size=len(X))
        query = rng.normal(size=(31, 4))
        query[::4, 1] = np.nan
        weights = rng.integers(1, 8, len(X)) / 4
        for mode in (0, 1, 2, 3, 5):
            for constraints, sampled in ((0, True), (1, False), (1, True)):
                yield "squared_error", 0.5, X, query, y, weights, 18, mode, constraints, sampled, seed, 0, 0
        for mode in (0, 1, 2, 3, 5):
            for loss in ("squared_error", "absolute_error", "quantile"):
                yield loss, 0.6, X, query, y, weights, 18, mode, 0, True, seed, 6, 0
        for constraints in (2, 3):
            yield "squared_error", 0.5, X, query, y, weights, 6, 2, constraints, False, seed, 0, 0
    # The original Poisson target is valid even when its sole positive row
    # lands in the internal validation set.
    X = np.arange(10, dtype=np.float64).reshape(-1, 1)
    y = np.zeros(len(X))
    split_seed = np.random.RandomState(2).randint(np.iinfo(np.uint32).max, dtype="uint64")
    y[np.random.RandomState(split_seed).permutation(len(y))[0]] = 1.0
    yield "poisson", 0.5, X, X, y, None, 4, 2, 0, False, 2, 0, 0
    rng = np.random.default_rng(123)
    X = rng.normal(size=(10_001, 2))
    y = np.ones(len(X))
    yield "squared_error", 0.5, X, X[:5], y, None, 10, 4, 0, False, 123, 0, 0

    for seed in (3, 57):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(481, 4))
        X[:, 2] = rng.choice([-400.25, -0.0, 12.5, 1000.0], size=len(X))
        X[::8, 2] = np.nan
        X[:, 3] = np.nan  # all-missing categorical column
        y = 2 * X[:, 0] + X[:, 1] + np.select(
            [X[:, 2] == -400.25, X[:, 2] == 12.5, np.isnan(X[:, 2])], [6, -5, 3]
        )
        weights = rng.integers(1, 8, len(X)) / 4
        weights[::29] = 0
        query = X[:31].copy()
        query[::3, 2] = 7000.25  # unknown category, interleaved with NaN and known values
        query[1::3, 3] = 4.0
        for mode, sampled, initial in ((0, False, 0), (2, True, 0), (3, True, 6), (0, True, 6)):
            yield "squared_error", 0.5, X, query, y, weights, 12, mode, 1, sampled, seed, initial, 12


def cases():
    for case in loss_scored_cases():
        yield (*case, "loss")

    rng = np.random.default_rng(17)
    X = rng.normal(size=(151, 2))
    y = np.exp(X[:, 0] / 2) + 1
    query = X[:19]
    weights = rng.uniform(0.1, 2, len(y))
    for scorer in (None, "r2", "neg_mean_absolute_error", "neg_mean_squared_error",
                   "neg_root_mean_squared_error", "explained_variance",
                   "neg_median_absolute_error", "d2_absolute_error_score"):
        for mode in (1, 2, 3):
            for weighted in (False, True):
                yield ("poisson", 0.5, X, query, y, weights if weighted else None,
                       15, mode, 0, False, 17, 0, 0, scorer)
        yield ("squared_error", 0.5, X, query, y, weights, 15, 2, 0, False, 17, 2, 0, scorer)
    for mode in (1, 2):
        yield ("poisson", 0.5, X, query, y, None, 15, mode, 0, False, 17, 0, 0,
               "neg_max_error")

    for scorer in (
        "neg_mean_absolute_percentage_error", "neg_mean_squared_log_error",
        "neg_root_mean_squared_log_error", "neg_mean_poisson_deviance",
        "neg_mean_gamma_deviance",
    ):
        modes = (1, 2) if scorer == "neg_mean_gamma_deviance" else (1, 2, 3)
        for mode in modes:
            for weighted in (False, True):
                yield ("poisson", 0.5, X, query, y, weights if weighted else None,
                       15, mode, 0, False, 17, 0, 0, scorer)
        yield ("squared_error", 0.5, X, query, y, weights, 15, 2, 0, False, 17, 2, 0, scorer)

    signed = np.clip(X[:, 0] / 3, -0.999, 0.9)
    signed[::11] = 0
    signed[1::11] = np.finfo(np.float64).eps / 2
    signed[2] = np.nextafter(-1.0, 0.0)
    for scorer in ("neg_mean_absolute_percentage_error", "neg_mean_squared_log_error",
                   "neg_root_mean_squared_log_error"):
        yield ("squared_error", 0.5, X, query, signed, weights, 12, 1, 0, False, 17, 0, 0, scorer)
    with_zeros = y.copy()
    with_zeros[::9] = 0
    yield ("poisson", 0.5, X, query, with_zeros, weights, 12, 2, 0, False, 17, 0, 0,
           "neg_mean_poisson_deviance")
    yield ("gamma", 0.5, X, query, y, weights, 12, 2, 0, False, 17, 0, 0,
           "neg_mean_gamma_deviance")

    d2 = "d2_absolute_error_score"
    plateau_weights = np.ones(len(y))
    plateau_weights[np.argsort(y)[70:81]] = 0.0
    yield "squared_error", 0.5, X, query, y, plateau_weights, 8, 1, 0, False, 17, 0, 0, d2
    yield "squared_error", 0.5, X, query, np.full_like(y, 2), None, 8, 1, 0, False, 17, 0, 0, d2
    yield "squared_error", 0.5, X, query, y, None, 8, 6, 0, False, 17, 0, 0, d2
    yield "squared_error", 0.5, X, query[:1], y, None, 8, 3, 0, False, 17, 0, 0, d2

    X = rng.normal(size=(10_043, 2))
    y = X[:, 0] + rng.normal(size=len(X))
    weights = rng.uniform(0.1, 2, len(y))
    for scorer in (None, "neg_mean_squared_error", "neg_median_absolute_error", d2):
        yield ("squared_error", 0.5, X, X[:11], y, weights, 8, 1, 0, False, 23, 0, 0, scorer)


def explicit_validation(query, mode):
    targets = np.full(len(query), 0.25) if mode == 6 else np.arange(len(query)) / 12
    return targets, np.linspace(0.5, 2, len(query))


def fixture(case):
    loss, q, X, query, y, weights, stages, mode, constraints, sampled, seed, initial, categories, scoring = case
    fields = [
        loss, *bits64([q]), *X.shape, len(query), stages, int(weights is not None),
        mode, constraints, int(sampled), seed, initial, categories, scoring or "none",
        *bits64(X.ravel()), *bits64(query.ravel()), *bits64(y),
    ]
    if weights is not None:
        fields.extend(bits64(weights))
    if mode in (3, 6):
        for values in explicit_validation(query, mode):
            fields.extend(bits64(values))
    return " ".join(map(str, fields))


def reference(case):
    loss, q, X, query, y, weights, stages, mode, constraints, sampled, seed, initial, categories, scoring = case
    validation_size = {1: None, 5: 9}.get(mode, 0.1)
    validation = {}
    if mode in (3, 6):
        y_val, w_val = explicit_validation(query, mode)
        validation = dict(X_val=query, y_val=y_val, sample_weight_val=w_val)
    model = HistGradientBoostingRegressor(
        loss=loss, quantile=q, max_iter=initial or stages,
        warm_start=bool(initial), early_stopping="auto" if mode == 4 else mode != 0,
        max_bins=16, max_leaf_nodes=5, max_depth=2 if initial else 3, learning_rate=0.125,
        min_samples_leaf=3, l2_regularization=0.25, max_features=0.6 if sampled else 1.0,
        validation_fraction=validation_size, n_iter_no_change=3, tol=0.125, random_state=seed,
        scoring=scoring,
        categorical_features=[i for i in range(X.shape[1]) if categories & (1 << i)],
        monotonic_cst=[1, 1, 0, 0] if constraints == 1 else None,
        interaction_cst={1: [[0, 1], [2, 3]], 2: "pairwise", 3: "no_interactions"}.get(constraints),
    ).fit(X, y, sample_weight=weights, **validation)
    if initial:
        model.set_params(max_iter=stages, max_depth=3, random_state=seed + 1)
        model.fit(X, y, sample_weight=weights, **validation)
    attrs = [model.n_iter_, model.n_features_in_, model.n_trees_per_iteration_,
             model.do_early_stopping_, model.is_categorical_ is not None,
             len(model.train_score_), len(model.validation_score_)]
    if model.is_categorical_ is not None:
        attrs.extend(model.is_categorical_)
    return attrs, model.score(X, y, sample_weight=weights), model.train_score_, model.validation_score_, list(model.staged_predict(query)), model.predict(query)


def main():
    assert Path(sklearn.__file__).resolve().is_relative_to(BUILDS / "oracle-env")
    all_cases = list(cases())
    fixtures = BUILDS / "hgb_regressor_fixtures.txt"
    fixtures.write_text("".join(f"{fixture(case)}\n" for case in all_cases))
    completed = subprocess.run(
        [BUILDS / "hgb_regressor_driver", fixtures], check=True, capture_output=True, text=True
    )
    assert "UndefinedMetricWarning: D^2 score is not well-defined" in completed.stderr
    records = iter(completed.stdout.splitlines())

    def read_values(n):
        return np.array([next(records) for _ in range(n)], dtype=np.int64).view(np.float64)

    scores = predictions = 0
    with threadpool_limits(limits=1):
        for index, case in enumerate(all_cases):
            attrs, r2, train, val, stages, prediction = reference(case)
            context = f"case {index} {case[0]}, mode={case[7]}, seed={case[10]}, scoring={case[-1]}"
            actual_attrs = list(map(int, next(records).split()))
            if actual_attrs[4]:
                actual_attrs.extend(int(next(records)) for _ in range(actual_attrs[1]))
            assert_array_equal(actual_attrs, attrs, err_msg=context)
            for expected in ([r2], train, val):
                assert_allclose(read_values(len(expected)), expected, atol=1e-12, rtol=1e-12,
                                equal_nan=True, err_msg=context)
                scores += len(expected)
            for expected in [*stages, prediction]:
                assert_allclose(read_values(len(expected)), expected, atol=1e-12, rtol=1e-12,
                                err_msg=context)
                predictions += len(expected)
    assert next(records, None) is None
    check_weighted_max_error(fixtures)
    check_invalid_error_domains(fixtures)
    print(f"PASS: {len(all_cases)} regression cases, {scores} scores, {predictions} predictions")


def check_weighted_max_error(fixtures):
    X = np.arange(16, dtype=np.float64).reshape(-1, 1)
    y = X[:, 0]
    for mode, weights in ((1, np.ones(len(y))), (3, None)):
        case = ("squared_error", 0.5, X, X[:4], y, weights, 4, mode, 0, False, 17, 0,
                0, "neg_max_error")
        try:
            reference(case)
        except TypeError as error:
            assert "sample_weight" in str(error), error
        else:
            raise AssertionError("scikit-learn accepted weighted max error")
        weighted_fixture = fixtures.with_name("hgb_regressor_weighted_max_error.txt")
        weighted_fixture.write_text(f"{fixture(case)}\n")
        rejected = subprocess.run(
            [BUILDS / "hgb_regressor_driver", weighted_fixture], capture_output=True, text=True,
        )
        diagnostic = rejected.stdout + rejected.stderr
        assert rejected.returncode != 0
        assert "TypeError: max_error does not accept sample_weight" in diagnostic, diagnostic
    print("PASS: max-error scorer rejects weighted training and validation splits")


def check_invalid_error_domains(fixtures):
    X = np.arange(16, dtype=np.float64).reshape(-1, 1)
    for scorer, y, mode, reference_message, native_message in (
        ("neg_mean_squared_log_error", X[:, 0] - 1, 1,
         "less than or equal to -1", "greater than -1"),
        ("neg_root_mean_squared_log_error", X[:, 0] - 1, 1,
         "less than or equal to -1", "greater than -1"),
        ("neg_mean_poisson_deviance", X[:, 0] - 1, 1,
         "non-negative y and strictly positive y_pred", "nonnegative targets and positive predictions"),
        ("neg_mean_poisson_deviance", np.zeros(len(X)), 1,
         "strictly positive y_pred", "positive predictions"),
        ("neg_mean_gamma_deviance", X[:, 0] + 1, 3,
         "strictly positive y and y_pred", "positive targets and predictions"),
    ):
        case = ("squared_error", 0.5, X, X[:4], y, None, 4, mode, 0, False, 17, 0, 0, scorer)
        try:
            reference(case)
        except ValueError as error:
            assert reference_message in str(error), error
        else:
            raise AssertionError(f"scikit-learn accepted inputs outside the domain of {scorer}")
        invalid_fixture = fixtures.with_name("hgb_regressor_invalid_scorer_domain.txt")
        invalid_fixture.write_text(f"{fixture(case)}\n")
        rejected = subprocess.run(
            [BUILDS / "hgb_regressor_driver", invalid_fixture], capture_output=True, text=True,
        )
        diagnostic = rejected.stdout + rejected.stderr
        assert rejected.returncode != 0
        assert "ValueError:" in diagnostic and native_message in diagnostic, diagnostic
    print("PASS: logarithmic and deviance scorers reject out-of-domain targets and predictions")


if __name__ == "__main__":
    main()
