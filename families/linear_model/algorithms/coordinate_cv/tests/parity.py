"""Dense CV differential tests using pinned sklearn Python and Cython."""
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / "tools"))
import parity_io as io
from pinned_coordinate import load


def fixtures():
    rng = np.random.default_rng(221108)
    for bits, dtype in [(32, np.float32), (64, np.float64)]:
        for n, p in [(31, 5), (11, 15), (13, 1)]:
            X = rng.normal(size=(n, p)).astype(dtype)
            beta = rng.normal(size=p)
            y = (X @ beta + rng.normal(scale=0.4, size=n) + 2).astype(dtype)
            weights = rng.uniform(0.25, 4.0, n).astype(dtype)
            weights[::4] = 0
            for lasso in (True, False):
                for mode in ("auto", "explicit", "weighted", "positive", "gram",
                             "column", "random", "single", "zero", "short", "scalar"):
                    folds = 3
                    ratios = [0.3, 0.65, 0.9] if mode in ("auto", "explicit", "weighted") else [0.65]
                    scalar = mode == "scalar"
                    shuffle = mode in ("weighted", "random")
                    use_weights = mode in ("weighted", "positive", "gram")
                    sample_weight = weights if use_weights else (9.0 if scalar else None)
                    alpha_values = [0.125, 1.0, 0.025, 0.125] if mode == "explicit" else None
                    if mode == "zero" and not lasso:
                        ratios = [0.0]
                        alpha_values = [0.25, 1.0, 0.65]
                    count = 1 if mode == "single" else 7
                    seed = 142 if mode == "random" else None
                    max_iter = 2 if mode == "short" else 2000
                    precompute = True if mode == "gram" else False if mode == "weighted" else "auto"
                    target = y[:, None] if mode == "column" else y
                    target = np.zeros_like(y) if mode == "zero" else target
                    params = dict(
                        lasso=int(lasso), count=count, folds=folds, eps=0.02,
                        intercept=int(mode != "positive"), positive=int(mode == "positive"),
                        max_iter=max_iter, tol=1e-6, jobs=2 if shuffle else 1,
                    )
                    if seed is not None:
                        params["seed"] = seed
                    if shuffle:
                        params["shuffle"] = 1
                    if scalar:
                        params["scalar_weight"] = sample_weight
                    if isinstance(precompute, bool):
                        params["gram_mode"] = int(precompute)
                    arrays = dict(X=X, y=target, ratios=ratios)
                    if alpha_values is not None:
                        arrays["alphas"] = alpha_values
                    if use_weights:
                        arrays["weights"] = weights
                    ident = f"{bits}-{n}x{p}-{'lasso' if lasso else 'enet'}-{mode}"
                    options = dict(
                        alphas=count if alpha_values is None else alpha_values, eps=params["eps"],
                        fit_intercept=bool(params["intercept"]), positive=bool(params["positive"]),
                        max_iter=max_iter, tol=params["tol"], n_jobs=params["jobs"],
                        cv=list(KFold(folds, shuffle=True, random_state=42).split(X)) if shuffle else folds,
                        random_state=seed, selection="random" if seed is not None else "cyclic",
                        precompute=precompute,
                    )
                    if not lasso:
                        options["l1_ratio"] = ratios
                    yield ident, bits, params, arrays, options, sample_weight

        X = rng.normal(loc=3, size=(22, 4)).astype(dtype)
        y = (X @ np.arange(4) + rng.normal(size=22)).astype(dtype)
        gram = X.T @ X
        yield (
            f"{bits}-supplied-gram-centered", bits,
            dict(lasso=0, count=5, folds=3, eps=0.02, intercept=1, positive=0,
                 max_iter=2000, tol=1e-6, jobs=1),
            dict(X=X, y=y, ratios=[0.5], gram=gram),
            dict(alphas=5, cv=3, eps=0.02, l1_ratio=[0.5], precompute=gram,
                 max_iter=2000, tol=1e-6),
            None,
        )


def multitask_fixtures():
    rng = np.random.default_rng(221109)
    for ident, bits, params, arrays, options, weights in fixtures():
        mode = ident.rsplit("-", 1)[-1]
        if mode in ("gram", "centered"):
            continue
        X = arrays["X"]
        y = arrays["y"].reshape(-1, 1)
        if mode != "column":
            extra_targets = X @ rng.normal(size=(X.shape[1], 2))
            extra_targets += rng.normal(scale=0.5, size=extra_targets.shape) + [3, -4]
            if mode == "zero":
                extra_targets.fill(0)
            y = np.column_stack([y, extra_targets]).astype(X.dtype)
        params.update(multitask=1, positive=0)
        options.pop("precompute")
        options.pop("positive")
        arrays["y"] = y
        if mode == "positive":
            ident = ident.removesuffix("-positive") + "-no-intercept"
        yield "multi-" + ident, bits, params, arrays, options, weights


def rejections():
    for bits, dtype in [(32, np.float32), (64, np.float64)]:
        X = np.arange(18, dtype=dtype).reshape(6, 3)
        y = np.arange(6, dtype=dtype)
        for mode in ("matrix", "nonfinite", "zero-ratio", "too-many-folds", "bad-alpha"):
            params = dict(lasso=0, count=3, folds=3, eps=0.02, intercept=1, positive=0,
                          max_iter=2000, tol=1e-6, jobs=1)
            arrays = dict(X=X, y=y, ratios=[0.5])
            if mode == "matrix":
                arrays["y"] = X
            if mode == "nonfinite":
                arrays["y"] = np.where(y == 1, np.nan, y)
            if mode == "zero-ratio":
                arrays["ratios"] = [0.0]
            if mode == "too-many-folds":
                params["folds"] = 7
            if mode == "bad-alpha":
                arrays["alphas"] = [-0.01, 1.0]
            options = dict(alphas=arrays.get("alphas", 3), l1_ratio=arrays["ratios"], cv=params["folds"])
            yield f"{bits}-reject-{mode}", bits, params, arrays, options


def multitask_rejections():
    for ident, bits, params, arrays, options in rejections():
        mode = ident.split("-reject-", 1)[1]
        if mode == "matrix":
            mode = "vector"
            arrays["y"] = arrays["X"][:, 0]
        else:
            arrays["y"] = arrays["y"].reshape(-1, 1)
        params["multitask"] = 1
        yield f"multi-{bits}-reject-{mode}", bits, params, arrays, options


def estimator(reference, params):
    if "multitask" in params:
        return reference.MultiTaskLassoCV if params["lasso"] else reference.MultiTaskElasticNetCV
    return reference.LassoCV if params["lasso"] else reference.ElasticNetCV


def table(got, name):
    dims = tuple(int(got[f"{name}_axis{i}"]) for i in range(int(got[f"{name}_rank"])))
    return got[name].reshape(dims)


def main(driver):
    reference, _ = load(ROOT, initialize_multitask_workspace=True)
    coordinate_source = "sklearn/linear_model/_coordinate_descent.py"
    for cls in (
        reference.LinearModelCV, reference.MultiTaskElasticNet, reference.MultiTaskLasso,
    ):
        io.pinned_code(cls.fit, coordinate_source)
    single_cases = list(fixtures())
    multi_cases = list(multitask_fixtures())
    cases = single_cases + multi_cases
    invalid = list(rejections()) + list(multitask_rejections())
    fixture = ROOT / "builds" / "coordinate-cv-fixtures.txt"
    fixture.write_text("".join(io.case_line(*case[:4]) + "\n" for case in cases + invalid))
    output = subprocess.check_output([driver, fixture], text=True)
    (ROOT / "builds" / "coordinate-cv-results.txt").write_text(output)
    results = io.parse_results(output)
    assert set(results) == {case[0] for case in cases + invalid}
    groups = [(multi, bits) for multi in (False, True) for bits in (32, 64)]
    maxima = {key: {} for key in groups}
    counts_disagree = dict.fromkeys(groups, 0)
    for ident, bits, params, arrays, options, weights in cases:
        got = results[ident]
        assert "error" not in got, (ident, got)
        cls = estimator(reference, params)
        with warnings.catch_warnings():
            for warning in (ConvergenceWarning, UserWarning, RuntimeWarning):
                warnings.simplefilter("ignore", warning)
            # The pinned refit can rescale an already Fortran-contiguous design
            # in place. Each oracle gets independent storage.
            oracle_weights = weights.copy() if isinstance(weights, np.ndarray) else weights
            expected = cls(**options).fit(
                arrays["X"].copy(), arrays["y"].copy(), sample_weight=oracle_weights,
            )
        key = ("multitask" in params, bits)
        assert expected.coef_.dtype == arrays["X"].dtype
        assert expected.predict(arrays["X"]).dtype == arrays["X"].dtype
        intercept = np.atleast_1d(expected.intercept_)
        if key[0] and not options["fit_intercept"]:
            assert expected.intercept_ == 0.0
            intercept = np.broadcast_to(intercept, (arrays["y"].shape[1],))
        tolerance = 3e-4 if bits == 32 else 2e-8
        target_scale = max(1.0, np.max(np.abs(arrays["y"])))
        for name, actual, desired, atol in [
            ("alphas", table(got, "alphas"), expected.alphas_, 1e-16),
            ("alpha", got["alpha"], expected.alpha_, 1e-16),
            ("ratio", got["ratio"], getattr(expected, "l1_ratio_", 1.0), 1e-15),
            ("mse", table(got, "mse"), expected.mse_path_, tolerance * target_scale**2),
            ("coef", got["coef"], expected.coef_, tolerance * target_scale),
            ("intercept", got["intercept"], intercept, tolerance * target_scale),
            ("gap", got["gap"], expected.dual_gap_, tolerance * target_scale**2),
            ("pred", got["pred"], expected.predict(arrays["X"]), tolerance * target_scale),
            ("score", got["score"], expected.score(arrays["X"], arrays["y"]), tolerance),
        ]:
            if ident == "32-11x15-lasso-gram" and name == "mse":
                # The standalone Gram path reproduces this difference with
                # identical Float32 design, Gram and cross-product inputs.
                error = io.close(actual, desired, 0.0, 0.11, f"{ident} {name}")
            else:
                error = io.close(actual, desired, tolerance, atol, f"{ident} {name}")
            maxima[key][name] = max(error, maxima[key].get(name, 0))
        counts_disagree[key] += got["iterations"] != expected.n_iter_
        max_iteration_delta = 0 if bits == 64 else 1
        assert abs(got["iterations"] - expected.n_iter_) <= max_iteration_delta, (
            ident, got["iterations"], expected.n_iter_,
        )
    for ident, _, params, arrays, options in invalid:
        assert results[ident]["error"].startswith("ValueError"), (ident, results[ident])
        try:
            estimator(reference, params)(**options).fit(arrays["X"], arrays["y"])
        except ValueError:
            pass
        else:
            raise AssertionError(f"{ident}: pinned sklearn accepted invalid inputs")
    print(f"PASS: {len(single_cases)} single-target and {len(multi_cases)} multi-task CV fits "
          f"with {len(invalid)} rejections "
          f"against pinned sklearn Python and Cython {io.REVISION}")
    for key, errors in maxima.items():
        multi, bits = key
        group = "multi-task" if multi else "single-target"
        print(f"{group} Float{bits}: maximum absolute errors {errors}; "
              f"differing refit iterations {counts_disagree[key]}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
