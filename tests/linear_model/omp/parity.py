"""Dense OMP against the pinned sklearn functions and estimator."""
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from sklearn.model_selection import KFold, TimeSeriesSplit

FAMILY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(FAMILY / "tools"))
from parity_io import REVISION, case_line, close, load_pinned, parse_results, pinned_code, verify_reference

SOURCE = "sklearn/linear_model/_omp.py"
BASE_SOURCE = "sklearn/linear_model/_base.py"
OUTPUT = FAMILY / "builds/omp"


def direct_cases(fixtures, rejected, reference):
    """Collect per-target reference paths, including paths of unequal lengths."""
    direct = reference.orthogonal_mp
    gram = reference.orthogonal_mp_gram
    pinned_code(direct, SOURCE)
    rng = np.random.default_rng(818)
    expected = {}

    for dtype in (np.float32, np.float64):
        bits = np.dtype(dtype).itemsize * 8
        identity = np.eye(3, dtype=dtype)
        cases = [
            (identity, np.array([1, -1, 2], dtype=dtype), 3, None),
            (identity, np.array([[2, 3], [0, -2], [0, 1]], dtype=dtype), 3, None),
            (identity, np.zeros(3, dtype=dtype), 3, None),
            (identity, np.array([0, 3, 0], dtype=dtype), None, 0),
            (np.array([[1, 0], [1, 1]], dtype=dtype), np.array([1, 0], dtype=dtype), 2, None),
            (np.ones((1, 1), dtype=dtype), np.array([-5], dtype=dtype), None, None),
            (np.eye(16, dtype=dtype), np.arange(1, 17, dtype=dtype), 16, None),
            (np.ones((3, 1), dtype=dtype), np.array([1, 2, 1], dtype=dtype), None, 0),
        ]
        for rows, columns, targets in ((30, 13, 1), (8, 15, 3), (8, 8, 2)):
            design = rng.normal(size=(rows, columns)).astype(dtype)
            y = rng.normal(size=(rows, targets)).astype(dtype)
            cases.extend([
                (design, y[:, 0], None, None),
                (design, y, 3, None),
                (design, y, 1, 0.7 * float(np.sum(y[:, 0] ** 2))),
            ])

        for X, y, count, tol in cases:
            for mode in (False, True, "auto"):
                params = {"precompute": -1 if mode == "auto" else int(mode)}
                if count is not None:
                    params["count"] = count
                if tol is not None:
                    params["tol"] = tol
                via_gram = X.shape[0] > X.shape[1] if mode == "auto" else mode
                use_count = max(X.shape[1] // 10, 1) if count is None and tol is None else count
                targets = y[:, None] if y.ndim == 1 else y
                paths, steps, stops, coefficients = [], [], [], []
                for column in targets.T:
                    args = dict(n_nonzero_coefs=count, tol=tol, precompute=mode)
                    with warnings.catch_warnings(record=True) as diagnostics:
                        warnings.simplefilter("always")
                        if via_gram:
                            # sklearn's precompute branch drops return_n_iter.
                            coef = direct(X, column, **args)
                            _, n_iter = gram(
                                X.T @ X, X.T @ column, n_nonzero_coefs=use_count, tol=tol,
                                norms_squared=np.asarray(np.sum(column**2)), return_n_iter=True,
                            )
                        else:
                            coef, n_iter = direct(X, column, **args, return_n_iter=True)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        path = direct(X, column, **args, return_path=True)
                    paths.append(np.asarray(path).reshape(X.shape[1], n_iter))
                    steps.append(n_iter)
                    stops.append(any("ended prematurely" in str(w.message) for w in diagnostics))
                    coefficients.append(np.asarray(coef).reshape(X.shape[1]))
                coefs = coefficients[0] if len(coefficients) == 1 else np.column_stack(coefficients)
                for return_path in (False, True):
                    label = f"direct-{len(expected)}"
                    fixtures.append(case_line(
                        label, bits, dict(params, path=int(return_path)), dict(design=X, target=y)
                    ))
                    expected[label] = (bits, coefs, steps, stops, paths if return_path else [])

        for params, design, y in (
            ({"count": 4}, identity, identity[:, 0]),
            ({"count": 0}, identity, identity[:, 0]),
            ({"tol": -1}, identity, identity[:, 0]),
            ({}, identity, identity[:2, 0]),
            ({}, identity[:, 0], identity[:, 0]),
            ({}, identity * dtype(np.nan), identity[:, 0]),
            ({}, identity, np.full(3, np.inf, dtype=dtype)),
        ):
            for mode in (0, 1):
                label = f"reject-{len(rejected)}"
                rejected.append(label)
                fixtures.append(case_line(
                    label, bits, dict(params, precompute=mode, path=0), dict(design=design, target=y)
                ))

    return expected


def compare_direct(expected, got):
    worst = {32: 0.0, 64: 0.0}
    for label, (bits, coefs, steps, stops, paths) in expected.items():
        tolerance = 2e-5 if bits == 32 else 2e-12
        actual = got[label]
        assert "error" not in actual, (label, actual)
        worst[bits] = max(worst[bits], close(actual["coef"], coefs, tolerance, tolerance, label))
        for target, (step, stop) in enumerate(zip(steps, stops)):
            assert actual[f"steps{target}"] == step, (label, target, actual, step)
            assert actual[f"premature{target}"] == stop, (label, target, actual, stop)
            if paths:
                assert actual[f"path_steps{target}"] == step
                if step:
                    error = close(actual[f"path{target}"], paths[target], tolerance, tolerance, label)
                    worst[bits] = max(worst[bits], error)
            else:
                assert f"path_steps{target}" not in actual
    print(f"PASS: {len(expected)} design-matrix OMP cases against {REVISION}")
    print(f"Maximum absolute design-matrix OMP coefficient or path error by dtype: {worst}")


def estimator_cases(fixtures, rejected, reference):
    oracle = reference.OrthogonalMatchingPursuit
    pinned_code(oracle.fit, SOURCE)
    pinned_code(oracle.predict, BASE_SOURCE)
    rng = np.random.default_rng(819)
    expected = {}
    for dtype in (np.float32, np.float64):
        bits = np.dtype(dtype).itemsize * 8
        for rows, features in ((27, 20), (9, 13)):
            X = rng.normal(size=(rows, features)).astype(dtype)
            weights = np.linspace(0.25, 1.5, rows, dtype=dtype)
            y = 3 + X[:, 0] * 3 - X[:, 1] * 2 + X[:, 3] * 0.75
            other = 10 - X[:, -1] * 4 + X[:, -2]
            noisy = other + rng.normal(scale=0.05, size=rows).astype(dtype)
            cases = [
                (y, {}, False),
                (y[:, None], {"count": 3}, False),
                (np.column_stack((y, noisy)), {"count": 3}, False),
                (np.column_stack((y, noisy)), {"count": features + 1, "tol": 2.0}, False),
                (np.zeros(rows, dtype=dtype), {"count": 3}, False),
                (np.column_stack((y, other)), {"count": 3}, True),
            ]
            for target, params, exact_sparse in cases:
                for mode in (False, True, "auto"):
                    for fit_intercept in (False, True):
                        label = f"estimator-{len(expected)}"
                        fields = dict(
                            params, estimator=1, fit_intercept=int(fit_intercept),
                            precompute=-1 if mode == "auto" else int(mode),
                        )
                        arrays = dict(design=X, target=target, weights=weights)
                        fixtures.append(case_line(label, bits, fields, arrays))
                        model = oracle(
                            n_nonzero_coefs=params.get("count"), tol=params.get("tol"),
                            fit_intercept=fit_intercept, precompute=mode,
                        )
                        with warnings.catch_warnings(record=True) as diagnostics:
                            warnings.simplefilter("always")
                            model.fit(X, target)
                        predicted = model.predict(X)
                        coef = np.asarray(model.coef_)
                        uses_gram = mode is True or (mode == "auto" and rows > features)
                        expected_dtype = dtype if fit_intercept or uses_gram else np.float64
                        assert coef.dtype == expected_dtype, (label, coef.dtype)
                        steps = np.atleast_1d(model.n_iter_)
                        intercept = np.broadcast_to(model.intercept_, steps.shape)
                        expected[label] = (bits, dict(
                            coef=coef, intercept=intercept, prediction=predicted,
                            score=model.score(X, target),
                            weighted_score=model.score(X, target, sample_weight=weights),
                        ), dict(
                            features=model.n_features_in_,
                            count=-1 if model.n_nonzero_coefs_ is None else model.n_nonzero_coefs_,
                        ), steps, any(
                            "ended prematurely" in str(w.message) for w in diagnostics
                        ), exact_sparse)

        for count, tol, target in (
            (0, None, y), (features + 1, None, y), (2, -1.0, y),
            (2, None, y[:-1]), (2, None, np.full_like(y, np.nan)),
        ):
            label = f"reject-{len(rejected)}"
            fields = dict(estimator=1, precompute=-1, fit_intercept=1, count=count)
            if tol is not None:
                fields["tol"] = tol
            fixtures.append(case_line(
                label, bits, fields, dict(design=X, target=target, weights=weights)
            ))
            with np.testing.assert_raises(ValueError):
                oracle(n_nonzero_coefs=count, tol=tol).fit(X, target)
            rejected.append(label)
    return expected


def compare_estimator(expected, got):
    worst = {32: 0.0, 64: 0.0}
    for label, (bits, arrays, fields, steps, premature, exact_sparse) in expected.items():
        actual = got[label]
        assert "error" not in actual, (label, actual)
        tolerance = 2e-5 if bits == 32 else 2e-12
        for name, want in arrays.items():
            error = close(actual[name], want, tolerance, tolerance, f"{label}.{name}")
            worst[bits] = max(worst[bits], error)
        for name, want in fields.items():
            assert actual[name] == want, (label, name, actual[name], want)
        for target, step in enumerate(steps):
            count = actual[f"steps{target}"]
            if exact_sparse and target == 1:
                # The second target reaches an exact solution with two atoms.
                # Rounding can make the solver take a third nearly zero step.
                assert count in (2, 3), (label, count)
                assert actual["premature1"] == (count == 2), label
            else:
                assert count == step, (label, target, count, step)
        if not exact_sparse:
            assert any(actual[f"premature{i}"] for i in range(len(steps))) == premature, label
    print(f"PASS: {len(expected)} dense OMP estimator cases against {REVISION}")
    print(f"Maximum absolute estimator error by dtype: {worst}")


def cv_cases(fixtures, rejected, reference):
    oracle = reference.OrthogonalMatchingPursuitCV
    pinned_code(oracle.fit, SOURCE)
    pinned_code(reference._omp_path_residues, SOURCE)
    rng = np.random.default_rng(821)
    expected = {}

    def fixture(X, y, dtype, *, fold_config=None, max_iter=None, fit_intercept=True,
                n_jobs=1, copy=True, reject=False):
        bits = np.dtype(dtype).itemsize * 8
        label = f"cv-{len(expected)}" if not reject else f"reject-{len(rejected)}"
        fields = dict(cv_estimator=1, fit_intercept=int(fit_intercept), copy=int(copy),
                      n_jobs=n_jobs)
        cv = fold_config
        if isinstance(fold_config, int):
            fields["folds"] = fold_config
        elif fold_config == "shuffled":
            cv = KFold(4, shuffle=True, random_state=17)
            fields["shuffled"] = 1
        elif fold_config == "time_series":
            cv = list(TimeSeriesSplit(n_splits=4).split(X))
            fields["time_series"] = 1
        if max_iter is not None:
            fields["max_iter"] = max_iter
        weights = np.linspace(0.25, 1.5, len(X), dtype=dtype)
        arrays = dict(design=X, target=y, weights=weights)
        fixtures.append(case_line(label, bits, fields, arrays))
        model = oracle(cv=cv, max_iter=max_iter, fit_intercept=fit_intercept,
                       copy=copy, n_jobs=1 if n_jobs else 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if reject:
                with np.testing.assert_raises(ValueError):
                    model.fit(X, y)
                rejected.append(label)
                return
            model.fit(X, y)
        expected[label] = (bits, dict(
            coef=model.coef_, intercept=np.atleast_1d(model.intercept_),
            prediction=model.predict(X), score=model.score(X, y),
            weighted_score=model.score(X, y, sample_weight=weights),
        ), dict(features=model.n_features_in_, count=model.n_nonzero_coefs_,
                steps=model.n_iter_))

    for dtype in (np.float32, np.float64):
        for rows, columns in ((31, 8), (49, 63), (43, 2)):
            X = rng.normal(size=(rows, columns)).astype(dtype)
            for fit_intercept in (False, True):
                y = 3 * X[:, 0] - 2 * X[:, 1]
                y += rng.normal(scale=0.3, size=rows).astype(dtype)
                if fit_intercept:
                    y += 4
                for fold_config in (None, 3, "shuffled", "time_series"):
                    for limit in (None, 0, 1, min(columns, 4)):
                        fixture(X, y if limit != 0 else y[:, None], dtype,
                                fold_config=fold_config, max_iter=limit,
                                fit_intercept=fit_intercept,
                                n_jobs=2 if limit in (0, 1) else 1, copy=limit != 0)

        # The first time-series training block has rank one. The other blocks
        # have rank two and can supply longer paths, which must be truncated.
        X = np.zeros((25, 3), dtype=dtype)
        X[:, 0] = np.arange(-12, 13)
        X[5:, 1] = np.tile([-1, 1], 10)
        y = 4 * X[:, 0] + 0.1 * X[:, 1]
        fixture(X, y, dtype, fold_config="time_series", n_jobs=-1, max_iter=3)

        for bad_X, bad_y, params in (
            (X[:4], y[:4], {}),
            (X[:, :1], y, {}),
            (X, np.column_stack((y, y)), {}),
            (X, np.zeros_like(y), {}),
            (X, np.full_like(y, np.nan), {}),
            (X, y, {"max_iter": -1}),
            (X, y, {"max_iter": 4}),
            (X, y, {"fold_config": 1}),
            (X, y, {"n_jobs": 0}),
        ):
            fixture(bad_X, bad_y, dtype, reject=True, **params)
    return expected


def compare_cv(expected, got):
    worst = {32: 0.0, 64: 0.0}
    for label, (bits, arrays, fields) in expected.items():
        actual = got[label]
        assert "error" not in actual, (label, actual)
        tolerance = 2e-5 if bits == 32 else 2e-12
        for name, want in arrays.items():
            error = close(actual[name], want, tolerance, tolerance, f"{label}.{name}")
            worst[bits] = max(worst[bits], error)
        for name, want in fields.items():
            assert actual[name] == want, (label, name, actual[name], want)
    print(f"PASS: {len(expected)} dense OMP CV cases against {REVISION}")
    print(f"Maximum absolute OMP CV error by dtype: {worst}")


def compare():
    print("scikit-learn source SHA256", verify_reference([SOURCE, BASE_SOURCE]))
    load_pinned(BASE_SOURCE, register=True)
    reference = load_pinned(SOURCE)
    oracle = reference.orthogonal_mp_gram
    pinned_code(oracle, SOURCE)
    rng = np.random.default_rng(108)
    fixtures = []
    expected = {}
    rejected = []

    for dtype in (np.float32, np.float64):
        bits = np.dtype(dtype).itemsize * 8
        for rows, columns, targets in ((24, 13, 1), (8, 15, 3), (8, 8, 2)):
            X = rng.normal(size=(rows, columns)).astype(dtype)
            y = rng.normal(size=(rows, targets)).astype(dtype)
            gram = X.T @ X
            xy = X.T @ y
            norms = np.sum(y**2, axis=0)
            for n_targets in dict.fromkeys((1, targets)):
                cov = xy[:, 0] if n_targets == 1 else xy
                for count, tol in ((None, None), (3, None), (1, 0.85 * float(norms[0])),
                                   (None, 0.25 * float(norms[0]))):
                    if count is None and tol is None and columns < 10:
                        continue
                    params = {}
                    arrays = {"gram": gram, "cov": cov}
                    if count is not None:
                        params["count"] = count
                    if tol is not None:
                        params["tol"] = tol
                        arrays["norms"] = norms[:n_targets]
                    for path in (False, True):
                        label = str(len(fixtures))
                        fixtures.append(case_line(label, bits, dict(params, path=int(path)), arrays))
                        expected[label] = (bits, arrays, count, tol, path)

        identity = np.eye(3, dtype=dtype)
        for name, gram, cov in (
            ("tie-after-swap", identity, np.array([1, -1, 2], dtype=dtype)),
            ("zero", identity, np.zeros(3, dtype=dtype)),
            ("dependent", np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=dtype),
             np.array([2, 2, 1], dtype=dtype)),
            ("different-lengths", identity, np.array([[2, 3], [0, -2], [0, 1]], dtype=dtype)),
            ("singleton", np.ones((1, 1), dtype=dtype), np.array([-5], dtype=dtype)),
        ):
            label = f"{bits}-{name}"
            count = len(gram)
            arrays = dict(gram=gram, cov=cov)
            fixtures.append(case_line(label, bits, dict(count=count, path=1), arrays))
            expected[label] = (bits, arrays, count, None, True)

        for name, squared_norm in (("exact", 9), ("unreachable", 10)):
            label = f"{bits}-zero-tol-{name}"
            arrays = dict(gram=identity, cov=np.array([0, 3, 0], dtype=dtype),
                          norms=np.array([squared_norm], dtype=dtype))
            fixtures.append(case_line(label, bits, dict(tol=0, path=1), arrays))
            expected[label] = (bits, arrays, None, 0, True)

        cov = np.ones(3, dtype=dtype)
        for params, arrays in (
            ({}, dict(gram=identity, cov=cov)),
            ({"count": 4}, dict(gram=identity, cov=cov)),
            ({"count": 0}, dict(gram=identity, cov=cov)),
            ({"tol": -1}, dict(gram=identity, cov=cov, norms=[3])),
            ({"tol": 1}, dict(gram=identity, cov=cov)),
            ({"tol": 1}, dict(gram=identity, cov=cov, norms=[-1])),
            ({"tol": 1}, dict(gram=identity, cov=cov, norms=[1, 2])),
            ({"count": 1}, dict(gram=identity[:2], cov=cov)),
            ({"count": 1}, dict(gram=identity, cov=cov[:2])),
        ):
            label = f"reject-{len(rejected)}"
            rejected.append(label)
            fixtures.append(case_line(label, bits, dict(params, path=0), arrays))

    direct_expected = direct_cases(fixtures, rejected, reference)
    estimator_expected = estimator_cases(fixtures, rejected, reference)
    cv_expected = cv_cases(fixtures, rejected, reference)
    data = OUTPUT / "fixtures.txt"
    data.write_text("\n".join(fixtures) + "\n")
    got = parse_results(subprocess.check_output([OUTPUT / "parity_driver", data], text=True))
    assert set(got) == set(expected) | set(direct_expected) | set(estimator_expected) | set(cv_expected) | set(rejected)
    worst = {32: 0.0, 64: 0.0}
    for label, (bits, arrays, count, tol, path) in expected.items():
        gram, cov = arrays["gram"], arrays["cov"]
        n_features = len(gram)
        n_targets = 1 if cov.ndim == 1 else cov.shape[1]
        tolerance = 2e-5 if bits == 32 else 2e-12
        actual = got[label]
        assert "error" not in actual, (label, actual)
        norms = arrays.get("norms")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            coefficients, steps = oracle(
                gram, cov, n_nonzero_coefs=count, tol=tol,
                norms_squared=None if norms is None else (np.asarray(norms[0]) if cov.ndim == 1 else norms),
                return_n_iter=True,
            )
        assert coefficients.dtype == gram.dtype
        both = np.asarray(coefficients).reshape(
            (n_features,) if n_targets == 1 else (n_features, n_targets)
        )
        worst[bits] = max(worst[bits], close(actual["coef"], both, tolerance, tolerance, label))
        for target, step in enumerate(np.atleast_1d(steps)):
            assert actual[f"steps{target}"] == step, (label, target, actual, step)
            # Compare each target independently because sklearn's combined path
            # truncates the shared step axis when another target stops early.
            with warnings.catch_warnings(record=True) as diagnostics:
                warnings.simplefilter("always")
                reference = oracle(
                    gram, cov if cov.ndim == 1 else cov[:, target],
                    n_nonzero_coefs=count, tol=tol,
                    norms_squared=None if norms is None else np.asarray(norms[target]),
                    return_path=path,
                )
            premature = any("ended prematurely" in str(w.message) for w in diagnostics)
            assert actual[f"premature{target}"] == premature, (label, target, actual)
            if path:
                assert actual[f"path_steps{target}"] == step
                if step:
                    want = np.asarray(reference).reshape(n_features, step)
                    err = close(actual[f"path{target}"], want, tolerance, tolerance, label)
                    worst[bits] = max(worst[bits], err)
            else:
                assert f"path_steps{target}" not in actual
    compare_direct(direct_expected, got)
    compare_estimator(estimator_expected, got)
    compare_cv(cv_expected, got)
    for label in rejected:
        assert got[label].get("error", "").startswith("ValueError:"), (label, got[label])
    print(f"PASS: {len(expected)} Gram OMP cases against {REVISION} and {len(rejected)} total native input rejections")
    print(f"Maximum absolute coefficient or path error by dtype: {worst}")


if __name__ == "__main__":
    compare()
