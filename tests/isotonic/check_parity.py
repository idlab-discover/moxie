#!/usr/bin/env python3
"""Compare native Mojo to the pinned local sklearn source and independent SciPy.

Validation only. Run with Moxie's Pixi environment through the root parity gate
or tools/isotonic_checks.py. Fixtures and environment metadata stay under
builds/isotonic/parity/. Python is never called by the Mojo library.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import warnings
import sys
import hashlib
from unittest.mock import patch

import numpy as np
import scipy
from scipy.optimize import isotonic_regression as scipy_isotonic
import sklearn
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"
SEED = 94217
REFERENCE_SOURCES = (
    "sklearn/isotonic.py",
    "sklearn/_isotonic.pyx",
    "sklearn/metrics/_regression.py",
    "sklearn/metrics/_scorer.py",
    "sklearn/model_selection/_search.py",
    "sklearn/model_selection/_validation.py",
    "sklearn/utils/_array_api.py",
    "sklearn/utils/_metadata_requests.py",
    "sklearn/utils/_set_output.py",
    "sklearn/utils/_tags.py",
)


def load_reference(checkout):
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        raise RuntimeError(f"Expected reference {REVISION}, found {revision}")
    dirty = subprocess.check_output(
        ["git", "-C", str(checkout), "status", "--porcelain", "--", *REFERENCE_SOURCES],
        text=True,
    )
    if dirty:
        raise RuntimeError("Modified reference source: " + dirty)
    subprocess.run([sys.executable, str(ROOT / 'tests/isotonic/build_reference.py'),
                    'build_ext', '--build-lib', str(ROOT / 'builds/isotonic/reference'),
                    '--build-temp', str(ROOT / 'builds/isotonic/reference/temp')], cwd=ROOT, check=True)
    sys.path.insert(0, str(ROOT / 'builds/isotonic/reference'))
    import _moxie_isotonic_reference as native
    assert Path(native.__file__).resolve().is_relative_to(ROOT / 'builds/isotonic/reference')
    spec = importlib.util.spec_from_file_location(
        "sklearn._moxie_reference_isotonic", checkout / "sklearn/isotonic.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._make_unique = native._make_unique
    module._inplace_contiguous_isotonic_regression = native._inplace_contiguous_isotonic_regression
    assert Path(module.IsotonicRegression.fit.__wrapped__.__code__.co_filename).resolve() == checkout / "sklearn/isotonic.py"
    return module


def encode(value):
    if value is None:
        return "-"
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value)).lower()
    if isinstance(value, str):
        return value
    if np.ndim(value) == 0:
        return repr(float(value))
    return ",".join(repr(float(x)) for x in value) or "-"


def load_source(checkout, package, name):
    # The scorer's callable check recognizes its own module-name prefix.
    spec = importlib.util.spec_from_file_location(
        f"sklearn.{package}.{name}_moxie_reference",
        checkout / f"sklearn/{package}/{name}.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_model_selection(checkout):
    # Initialize the support wheel before temporarily replacing its array helpers.
    importlib.import_module("sklearn.model_selection")
    # The validation source uses the checkout's array_device spelling.
    array_api = load_source(checkout, "utils", "_array_api")
    with patch.dict(sys.modules, {"sklearn.utils._array_api": array_api}):
        validation = load_source(checkout, "model_selection", "_validation")
    with patch.dict(sys.modules, {"sklearn.model_selection._validation": validation}):
        search = load_source(checkout, "model_selection", "_search")
    return validation, search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sklearn-checkout", type=Path, default=ROOT.parent / "scikit-learn")
    args = parser.parse_args()
    reference = load_reference(args.sklearn_checkout.resolve())
    validation, search_module = load_model_selection(args.sklearn_checkout.resolve())
    GridSearchCV = search_module.GridSearchCV
    cross_val_score = validation.cross_val_score
    regression = load_source(args.sklearn_checkout, "metrics", "_regression")
    with patch.multiple(sklearn.metrics, r2_score=regression.r2_score,
                        mean_absolute_error=regression.mean_absolute_error,
                        mean_squared_error=regression.mean_squared_error):
        scorer_registry = load_source(args.sklearn_checkout, "metrics", "_scorer")
    output_source = args.sklearn_checkout / "sklearn/utils/_set_output.py"
    spec = importlib.util.spec_from_file_location(
        "sklearn.utils._moxie_reference_output", output_source
    )
    reference_output = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference_output)
    rng = np.random.default_rng(SEED)
    records = []
    dtype = np.float64

    def add(*values):
        records.append("|".join(map(encode, values)))

    def estimator_tags():
        model = reference.IsotonicRegression()
        for fitted in (False, True):
            if fitted:
                x = np.asarray([0, 1], dtype=dtype)
                model.fit(x.reshape(-1, 1), x)
            tags = model.__sklearn_tags__()
            add("tags", fitted, tags.input_tags.one_d_array, tags.input_tags.two_d_array,
                tags._skip_test, tags.target_tags.required, tags.target_tags.single_output,
                tags.target_tags.multi_output)

    def model_selection_rejects_misaligned_weights():
        x = np.arange(10, dtype=dtype)
        with sklearn.config_context(enable_metadata_routing=True):
            for weight_count in (1, 11):
                metadata = {"sample_weight": np.ones(weight_count, dtype=dtype)}
                for fit_request in (True, False):
                    model = reference.IsotonicRegression(out_of_bounds="clip")
                    model.set_fit_request(sample_weight=fit_request)
                    model.set_score_request(sample_weight=not fit_request)
                    with np.testing.assert_raises_regex(ValueError, "inconsistent numbers of samples"):
                        cross_val_score(model, x, x, params=metadata, error_score="raise")
                    search = GridSearchCV(model, {"y_max": [4.0]}, error_score="raise")
                    with np.testing.assert_raises_regex(ValueError, "inconsistent numbers of samples"):
                        search.fit(x, x, **metadata)
        print(f"PASS: pinned isotonic rejects misaligned CV and search weights ({dtype.__name__})")

    def model_selection_routes_aliases():
        x = np.arange(10, dtype=dtype)
        y = np.asarray([0, 2, 1, 4, 3, 6, 5, 8, 7, 9], dtype=dtype)
        fit_weights = np.asarray([1, 2, 5, 3, 1, 4, 2, 4, 8, 6], dtype=dtype)
        score_weights = np.asarray([5, 1, 9, 3, 6, 13, 8, 2, 4, 19], dtype=dtype)
        for score_alias in ("scoring", "training"):
            model = reference.IsotonicRegression(out_of_bounds="clip")
            metadata = {"training": fit_weights}
            if score_alias != "training":
                metadata[score_alias] = score_weights
            with sklearn.config_context(enable_metadata_routing=True):
                model.set_fit_request(sample_weight="training")
                model.set_score_request(sample_weight=score_alias)
                scores = cross_val_score(model, x, y, params=metadata, error_score="raise")
                validation_scores = validation.cross_validate(
                    model, x, y, params=metadata, return_train_score=True, error_score="raise"
                )
                np.testing.assert_array_equal(validation_scores["test_score"], scores)
                search = GridSearchCV(model, {"y_max": [4.0, 8.0]}, error_score="raise")
                search.fit(x, y, **metadata)
                refit_score = search.score(x, y, **{score_alias: metadata[score_alias]})
            add("model_selection_aliases", x, y, fit_weights, metadata[score_alias],
                score_alias, scores, search.cv_results_["mean_test_score"],
                str(search.best_index_), search.predict(x), validation_scores["train_score"],
                refit_score)

    def model_selection_multimetric():
        x = np.arange(10, dtype=dtype)
        y = np.asarray([0, 2, 1, 4, 3, 6, 5, 8, 7, 9], dtype=dtype)
        fit = np.asarray([1, 2, 5, 3, 1, 4, 2, 4, 8, 6], dtype=dtype)
        score = np.asarray([5, 1, 9, 3, 6, 13, 8, 2, 4, 19], dtype=dtype)
        with sklearn.config_context(enable_metadata_routing=True), patch.multiple(
            validation, check_scoring=scorer_registry.check_scoring,
            _MultimetricScorer=scorer_registry._MultimetricScorer,
        ), patch.multiple(
            search_module, _check_multimetric_scoring=scorer_registry._check_multimetric_scoring,
            _MultimetricScorer=scorer_registry._MultimetricScorer,
        ):
            model = reference.IsotonicRegression(out_of_bounds="clip")
            model.set_fit_request(sample_weight="training").set_score_request(sample_weight="unused")
            mse = scorer_registry.make_scorer(regression.mean_squared_error, greater_is_better=False)
            r2 = scorer_registry.make_scorer(regression.r2_score)
            mse.set_score_request(sample_weight="scoring")
            r2.set_score_request(sample_weight="training")
            for scorers, metadata in (
                ({"mse": mse, "weighted_r2": r2, "mae": "neg_mean_absolute_error"},
                 {"training": fit, "scoring": score}),
                (["neg_mean_absolute_error", "r2"], {"training": fit}),
            ):
                results = validation.cross_validate(
                    model, x, y, scoring=scorers, params=metadata,
                    return_train_score=True, error_score="raise",
                )
                test = np.column_stack([results[f"test_{name}"] for name in scorers]).ravel()
                train = np.column_stack([results[f"train_{name}"] for name in scorers]).ravel()
                add("model_selection_multimetric", x, y, fit, metadata.get("scoring"), test, train)

                space = {"y_max": [4.0, 8.0]}
                refit = list(scorers)[1]
                grid = search_module.GridSearchCV(
                    model, space, scoring=scorers, refit=refit,
                    return_train_score=True, error_score="raise",
                )
                random = search_module.RandomizedSearchCV(
                    model, space, scoring=scorers, refit=refit, random_state=7, n_iter=2,
                    return_train_score=True, error_score="raise",
                )
                for search in (grid, random):
                    search.fit(x, y, **metadata)

                x_eval = x[1::2].copy()
                y_eval = y[1::2].copy()
                eval_weights = score[::2].copy() if isinstance(scorers, dict) else None

                def refit_score(search):
                    if eval_weights is None:
                        return search.score(x_eval, y_eval)
                    # The pinned multimetric wrapper forwards the alias as a
                    # metric kwarg. Resolve it before calling the selected scorer.
                    with np.testing.assert_raises_regex(TypeError, "unexpected keyword argument 'training'"):
                        search.score(x_eval, y_eval, training=eval_weights)
                    return search.scorer_[refit](
                        search.best_estimator_, x_eval, y_eval, sample_weight=eval_weights,
                    )

                def fold_scores(search, split):
                    return np.stack([
                        np.column_stack([
                            search.cv_results_[f"split{i}_{split}_{name}"]
                            for name in scorers
                        ])
                        for i in range(search.n_splits_)
                    ], axis=1).ravel()

                add("model_selection_multimetric_search", x, y, fit, metadata.get("scoring"),
                    fold_scores(grid, "test"), fold_scores(grid, "train"),
                    str(grid.best_index_), grid.predict(x),
                    fold_scores(random, "test"), fold_scores(random, "train"),
                    str(random.best_index_), random.predict(x), x_eval, y_eval, eval_weights,
                    [refit_score(grid), refit_score(random)])

    def model_selection_named_scorers():
        x = np.arange(10, dtype=dtype).reshape(-1, 1)
        y = np.asarray([0, 2, 1, 4, 3, 6, 5, 8, 7, 9], dtype=dtype)
        fit_weights = np.asarray([1, 2, 5, 3, 1, 4, 2, 4, 8, 6], dtype=dtype)
        score_weights = np.asarray([5, 1, 9, 3, 6, 13, 8, 2, 4, 19], dtype=dtype)
        for name in ("r2", "neg_mean_absolute_error", "neg_mean_squared_error"):
            metric, negative = {
                "r2": (regression.r2_score, False),
                "neg_mean_absolute_error": (regression.mean_absolute_error, True),
                "neg_mean_squared_error": (regression.mean_squared_error, True),
            }[name]
            with sklearn.config_context(enable_metadata_routing=True):
                scorer = sklearn.metrics.make_scorer(metric, greater_is_better=not negative)
                scorer.set_score_request(sample_weight="scoring")
                model = reference.IsotonicRegression(out_of_bounds="clip")
                model.set_fit_request(sample_weight="training")
                model.set_score_request(sample_weight="unused")
                metadata = {"training": fit_weights, "scoring": score_weights}
                scores = cross_val_score(
                    model, x, y, scoring=scorer, params=metadata, error_score="raise"
                )
                validation_scores = validation.cross_validate(
                    model, x, y, scoring=scorer, params=metadata,
                    return_train_score=True, error_score="raise",
                )
                np.testing.assert_array_equal(validation_scores["test_score"], scores)
                search = GridSearchCV(
                    model, {"y_max": [4.0, 8.0]}, scoring=scorer, error_score="raise"
                )
                search.fit(x, y, **metadata)
                refit_score = search.score(x, y, scoring=score_weights)
                grid_projection = search.transform(x)
                assert grid_projection.shape == (len(x),) and grid_projection.dtype == dtype
                np.testing.assert_array_equal(grid_projection, search.predict(x))
                with np.testing.assert_raises_regex(TypeError, "training"):
                    search.score(x, y, training=fit_weights)
            with sklearn.config_context(enable_metadata_routing=True), patch.multiple(
                validation, check_scoring=scorer_registry.check_scoring,
                _MultimetricScorer=scorer_registry._MultimetricScorer,
            ):
                named_scores = validation.cross_validate(
                    model, x, y, scoring=name, params={"training": fit_weights},
                    return_train_score=True, error_score="raise",
                )
                np.testing.assert_array_equal(
                    named_scores["test_score"],
                    cross_val_score(model, x, y, scoring=name,
                                    params={"training": fit_weights}, error_score="raise"),
                )
                with np.testing.assert_raises_regex(TypeError, "unused"):
                    cross_val_score(model, x, y, scoring=name,
                                    params={"unused": score_weights}, error_score="raise")
            with sklearn.config_context(enable_metadata_routing=True), patch.object(
                search_module, "check_scoring", scorer_registry.check_scoring,
            ):
                named_search = search_module.RandomizedSearchCV(
                    model, {"y_max": [4.0, 8.0]}, scoring=name, n_iter=2, random_state=7,
                    cv=5, return_train_score=True, error_score="raise",
                )
                named_search.fit(x, y, training=fit_weights)
                named_refit_score = named_search.score(x, y)
                random_projection = named_search.transform(x.ravel())
                assert random_projection.shape == (len(x),) and random_projection.dtype == dtype
                np.testing.assert_array_equal(random_projection, named_search.predict(x))
                with np.testing.assert_raises_regex(TypeError, "unused"):
                    named_search.score(x, y, unused=score_weights)
                fold_scores = named_search.cv_results_
                named_grid_test = np.stack(
                    [fold_scores[f"split{i}_test_score"] for i in range(5)], axis=1,
                )
                named_grid_train = np.stack(
                    [fold_scores[f"split{i}_train_score"] for i in range(5)], axis=1,
                )
            add("model_selection_named", x.ravel(), y, fit_weights, score_weights, name,
                scores, search.cv_results_["mean_test_score"],
                str(search.best_index_), search.predict(x), validation_scores["train_score"],
                named_scores["test_score"], named_scores["train_score"],
                named_grid_test.ravel(), named_grid_train.ravel(),
                str(named_search.best_index_), named_search.predict(x), refit_score,
                named_refit_score)

    def model_selection_selected_output():
        x = np.arange(10, dtype=dtype)
        y = np.asarray([0, 2, 1, 4, 3, 6, 5, 8, 7, 9], dtype=dtype)
        query = np.asarray([10, 2.5, -1, 1], dtype=dtype)
        transform = reference_output._wrap_method_output(
            reference.IsotonicRegression.transform.__wrapped__, "transform"
        )
        for output in ("default", "pandas"):
            model = reference.IsotonicRegression(out_of_bounds="clip")
            reference_output._SetOutputMixin.set_output(model, transform=output)
            space = {"y_max": [4.0]}
            searches = (
                GridSearchCV(model, space, error_score="raise"),
                search_module.RandomizedSearchCV(
                    model, space, n_iter=1, random_state=7, error_score="raise"
                ),
            )
            for name, search in zip(("grid", "random"), searches, strict=True):
                # A Python List can lose its dtype on conversion during fit.
                # Keep the reference fitter in the dtype of the Mojo specialization.
                search.fit(x[:, None], y)
                containers = (
                    ("dense", query),
                    ("list", list(query)),
                    ("column", [[value] for value in query]),
                )
                for form, test_x in containers:
                    with patch.object(reference.IsotonicRegression, "transform", transform):
                        result = search.transform(test_x)
                    column = "-"
                    if output == "pandas":
                        column, = result.columns
                        assert result.shape == (len(query), 1)
                        np.testing.assert_array_equal(result.index, np.arange(len(query)))
                        result = result[column].to_numpy()
                    assert result.shape == query.shape and result.dtype == dtype
                    np.testing.assert_array_equal(result, search.predict(test_x))
                    add("search_selected_output", x, y, query, name, column, result, form)

    def model_selection_predictions():
        x = np.asarray([9, 1, 2, 7, 4, 5, 6, 3, 8, 0], dtype=dtype)
        y = np.asarray([9, 2, 1, 8, 3, 6, 5, 4, 7, 0], dtype=dtype)
        # Visiting folds in reverse ensures concatenation cannot pass.
        folds = list(reversed(list(KFold().split(x))))
        weights = np.asarray([1, 2, 5, 3, 0, 4, 2, 4, 8, 6], dtype=dtype)
        for mode in ("clip", "nan"):
            model = reference.IsotonicRegression(out_of_bounds=mode)
            for fit_weights in (None, weights):
                params = None if fit_weights is None else {"sample_weight": fit_weights}
                predicted = validation.cross_val_predict(model, x, y, cv=folds, params=params)
                assert predicted.shape == x.shape and predicted.dtype == x.dtype
                add("model_selection_predict", x, y, fit_weights, mode, predicted)
            with sklearn.config_context(enable_metadata_routing=True):
                for name in ("sample_weight", "training"):
                    # Leave score unset for the standard fit key.
                    model.set_score_request(
                        sample_weight=None if name == "sample_weight" else "scoring"
                    )
                    model.set_fit_request(sample_weight=name)
                    predicted = validation.cross_val_predict(
                        model, x, y, cv=folds, params={name: weights},
                    )
                    add("model_selection_predict", x, y, weights, mode, predicted, name)

    def routing_requests():
        source = args.sklearn_checkout / "sklearn/utils/_metadata_requests.py"
        spec = importlib.util.spec_from_file_location("sklearn.utils._moxie_reference_metadata", source)
        routing = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(routing)
        model = reference.IsotonicRegression()
        for method in ("fit", "score"):
            request = routing.MethodMetadataRequest(owner=model, method=method)
            for setting in (None, False, True, "_weights2", "sample_weight", routing.UNCHANGED):
                if setting != routing.UNCHANGED:
                    request.add_request(param="sample_weight", alias=setting)
                for metadata in ({}, {"sample_weight": 1}, {"_weights2": 2}):
                    try:
                        resolved = request._route_params(metadata, parent=model, caller=method)
                    except UnsetMetadataPassedError:
                        expected = "reject"
                    else:
                        expected = str(resolved.get("sample_weight", "-"))
                    add("routing", method, setting, next(iter(metadata), "-"), expected)

    def serialized_requests():
        for fitted in (False, True):
            for fit, score in [(None, None), (False, True), (True, "_score2"), ("_fit2", False)]:
                with sklearn.config_context(enable_metadata_routing=True):
                    model = reference.IsotonicRegression().set_fit_request(sample_weight=fit)
                    model.set_score_request(sample_weight=score)
                    if fitted:
                        x = np.asarray([0, 1], dtype=dtype)
                        model.fit(x, x)
                    restored = reference.IsotonicRegression()
                    restored.__setstate__(model.__getstate__())
                    routing = restored.get_metadata_routing()
                    add("serialized_requests", fitted, fit, score,
                        routing.fit.requests["sample_weight"], routing.score.requests["sample_weight"])

    def warning_fields(caught):
        return [
            text for item in caught
            for text in (item.category.__name__, str(item.message))
        ]

    def direction_check(x, y):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                expected = reference.check_increasing(x, y)
            except ValueError:
                expected = "error"
        if x.ndim == y.ndim == 1:
            add("direction", x, y, expected, *warning_fields(caught))
        add("dense_direction", x.ravel(), y.ravel(), expected,
            x.ndim == 2, y.ndim == 2, *warning_fields(caught))

    def score_warnings():
        model = reference.IsotonicRegression().fit(
            np.asarray([0, 1], dtype=dtype), np.asarray([1, 2], dtype=dtype)
        )
        large_weight = 2.0 ** (np.finfo(dtype).nmant + 3)
        for kind, values, weights in [
            ("list", [0], None),
            ("column", [0], None),
            ("array", [0], None),
            ("array_weighted", [0], [2]),
            ("array_weighted", [0], [0]),
            ("array_weighted", [0, 1, 0], [large_weight, 1, -large_weight]),
            ("array", [0, 1], None),
        ]:
            x = np.asarray(values, dtype=dtype)
            y = x + 1
            weights = None if weights is None else np.asarray(weights, dtype=dtype)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    expected = regression.r2_score(y, model.predict(x), sample_weight=weights)
                except ValueError as error:
                    if "at least one non-zero number" not in str(error):
                        raise
                    expected = "error"
                except ZeroDivisionError as error:
                    if "Weights sum to zero" not in str(error):
                        raise
                    expected = "error"
            add("score_warnings", x, y, weights, kind, expected, *warning_fields(caught))

    def score_reductions():
        # Rounded means can turn a constant target into apparent variance.
        # Exercise sequential, eight-lane and recursively split reductions.
        for n in (7, 8, 10, 128, 129, 257):
            for weights in (None, [2.3] * n):
                estimator([0, 1], [0, 0], query=np.linspace(0, 1, n),
                          score_data=([0.1] * n, weights))
        with np.errstate(over="ignore", invalid="ignore"):
            # Every individual input is finite, but the same-dtype weighted
            # product or unweighted sum used for the mean can overflow.
            large = np.finfo(dtype).max / 2
            estimator([0, 1], [0, 0], query=[0, 0.5, 1],
                      score_data=([large] * 3, None))
            weight = np.finfo(dtype).max / 3
            estimator([0, 1], [3.75, 3.75], query=[0, 1],
                      score_data=([4, 4], [weight, weight]))

    def kernel(y, w=None, low=None, high=None, increasing=True):
        y = np.asarray(y, dtype=dtype)
        w = None if w is None else np.asarray(w, dtype=dtype)
        expected = reference.isotonic_regression(
            y, sample_weight=w, y_min=low, y_max=high, increasing=increasing
        )
        assert expected.shape == y.shape and expected.dtype == y.dtype
        independent = scipy_isotonic(y, weights=w, increasing=increasing).x
        independent = independent.astype(dtype)
        independent = np.clip(independent, -np.inf if low is None else low,
                              np.inf if high is None else high)
        np.testing.assert_allclose(expected, independent, rtol=2e-12, atol=2e-12)
        add("kernel", y, w, low, high, increasing, expected)

    def pooling_cancellation():
        # After the large pair cancels, the next two observations must enter
        # the same running sum before the preceding block is merged.
        y = np.array([1e16, 2**54, -(2**54), -1, -1, -1e16], dtype=dtype)
        x = np.arange(len(y), dtype=dtype)
        for increasing, targets in ((True, y), (False, y[::-1])):
            kernel(targets, increasing=increasing)
            estimator(x, targets, direction=increasing, query=[0, 2.5, 5])

    def nonfinite_pooling():
        with np.errstate(over="ignore", invalid="ignore"):
            for weight in (np.nan, np.inf):
                for direction in (True, False):
                    ordered = [1, 2] if direction else [2, 1]
                    kernel(ordered, [weight, 1], increasing=direction)
                    kernel(ordered[::-1], [weight, 1], increasing=direction)
                    kernel(ordered[::-1], [weight, 1], low=0., high=3.,
                           increasing=direction)

            # Both input weights are finite, but their sum for the tie overflows.
            largest = np.finfo(dtype).max
            if dtype == np.float64:
                kernel([2, -2], [largest, largest], low=-1., high=1.)
            estimator([0, 0, 1], [0, 0, 2], [largest, largest, 1],
                      query=[0, 0.5, 1])

    def rank_zero_kernel_weights():
        for values, weight, error in (
            ([4.0], 2.0, None),
            ([4.0], np.inf, None),
            ([4.0], np.nan, None),
            ([4.0], 0.0, "positive"),
            ([4.0, 1.0], 2.0, "length"),
        ):
            y = np.asarray(values, dtype=dtype)
            w = np.asarray(weight, dtype=dtype)
            if error is None:
                expected = reference.isotonic_regression(y, sample_weight=w)
                assert expected.shape == y.shape and expected.dtype == dtype
            else:
                with np.testing.assert_raises_regex(ValueError, error):
                    reference.isotonic_regression(y, sample_weight=w)
                expected = error
            add("scalar_kernel_weight", y, w, expected)

    def estimator(x, y, w=None, low=None, high=None, direction=True, mode="clip",
                  query=None, score=False, restored_mode=None, score_data=None):
        score = score or score_data is not None
        x, y = np.asarray(x, dtype=dtype), np.asarray(y, dtype=dtype)
        w = None if w is None else np.asarray(w, dtype=dtype)
        model = reference.IsotonicRegression(
            y_min=low, y_max=high, increasing=direction, out_of_bounds=mode
        ).fit(x, y, sample_weight=w)
        if query is None:
            query = np.linspace(model.X_min_, model.X_max_, 31)
        query = np.asarray(query, dtype=dtype)
        kind = "score" if score else "estimator"
        if restored_mode is not None:
            kind = "serialization"
            model.set_params(out_of_bounds=restored_mode)
            restored = reference.IsotonicRegression()
            restored.__setstate__(model.__getstate__())
            model = restored
        try:
            expected = model.predict(query)
        except ValueError as error:
            if restored_mode != "raise" or "interpolation range" not in str(error):
                raise
            expected = None
        else:
            if restored_mode is not None:
                assert expected.dtype == dtype
        fields = [kind, x, y, w, low, high, direction,
                  mode, model.X_thresholds_, model.y_thresholds_, query, expected,
                  model.increasing_, [model.X_min_, model.X_max_]]
        if score:
            if score_data is None:
                target = rng.normal(size=len(query)).astype(dtype)
                sw = rng.uniform(0.01, 2, size=len(query)).astype(dtype)
            else:
                values, weights = score_data
                target = np.asarray(values, dtype=dtype)
                sw = None if weights is None else np.asarray(weights, dtype=dtype)
            expected_score = regression.r2_score(target, model.predict(query), sample_weight=sw)
            fields += [target, sw, [expected_score]]
        if restored_mode is not None:
            fields.append(restored_mode)
        add(*fields)

    def serialization():
        for mode, restored_mode in [("raise", "nan"), ("nan", "raise"), ("raise", "clip")]:
            estimator([0, 1, 2], [3, 2, 1], direction="auto", mode=mode,
                      query=[-1, 0.5, 1.5, 3], restored_mode=restored_mode)

    def pipeline():
        x = np.asarray([7, -2, 3, 3, 10, 16], dtype=dtype)
        y = np.asarray([9, -1, 6, 2, 8, 13], dtype=dtype)
        query = np.asarray([18, 5, -4, 3, 12, 0], dtype=dtype)
        model = make_pipeline(
            StandardScaler(), reference.IsotonicRegression(out_of_bounds="clip")
        ).fit(x[:, None], y)
        expected = model.predict(query[:, None])
        assert expected.dtype == dtype
        target = np.asarray([12, 4, 0, 4, 8, 1], dtype=dtype)
        weights = np.asarray([1, 0, 2, 3, 1, 2], dtype=dtype)
        score = regression.r2_score(target, expected, sample_weight=weights)
        column = target[:, None]
        column_score = regression.r2_score(column, expected, sample_weight=weights)
        unweighted_column_score = regression.r2_score(column, expected)
        direct = reference.IsotonicRegression(out_of_bounds="clip").fit(x, y)
        direct_predicted = direct.predict(query)
        add("pipeline", x, y, query, expected, target, weights, score,
            column_score, unweighted_column_score,
            regression.r2_score(column, direct_predicted, sample_weight=weights),
            regression.r2_score(column, direct_predicted))
        for mode in ("clip", "nan"):
            labeled = make_pipeline(
                StandardScaler(), reference.IsotonicRegression(out_of_bounds=mode)
            ).set_output(transform="pandas")
            fitted = labeled.fit_transform(x[:, None], y)
            transformed = labeled.transform(query[:, None])
            name, = fitted.columns
            for table, inputs in ((fitted, x), (transformed, query)):
                assert table.columns.tolist() == [name]
                assert table.shape == (len(inputs), 1)
                assert table.dtypes.iloc[0] == dtype
                np.testing.assert_array_equal(table.index, np.arange(len(inputs)))
            add("labeled_pipeline", x, y, query, mode, name,
                fitted[name].to_numpy(), transformed[name].to_numpy())

    def default_output():
        x = np.asarray([0, 1, 2], dtype=dtype)
        y = np.asarray([1, 4, 2], dtype=dtype)
        model = reference.IsotonicRegression()
        set_output = reference_output._SetOutputMixin.set_output
        assert set_output(model, transform="default") is model
        fitted = model.fit_transform(x[:, None], y)
        assert set_output(model, transform=None) is model
        transformed = model.transform(x)
        predicted = model.predict(x)
        for result in (fitted, transformed, predicted):
            assert result.dtype == dtype and result.shape == x.shape
        add("default_output", x, y, fitted, transformed, predicted)
        for weights in (None, np.asarray([1, 1, 3], dtype=dtype)):
            fitted = model.fit_transform(x[:, None], y, sample_weight=weights)
            assert model.fit(x, y, sample_weight=weights) is model
            np.testing.assert_array_equal(fitted, model.predict(x))
            assert fitted.dtype == dtype and fitted.shape == x.shape
            add("optional_fit_weights", x, y, weights, fitted)

    def labeled_output():
        x = np.asarray([0, 1, 1, 2, 3], dtype=dtype)
        y = np.asarray([1, 4, 2, 2, 6], dtype=dtype)
        query = np.asarray([4, 1.5, -1, 1], dtype=dtype)
        for mode, weights in (
            ("clip", None),
            ("nan", np.asarray([0, 1, 3, 2, 0], dtype=dtype)),
        ):
            model = reference.IsotonicRegression(out_of_bounds=mode)
            reference_output._SetOutputMixin.set_output(model, transform="pandas")
            # Apply the pinned wrapper to the pinned methods. The class was
            # otherwise auto-wrapped by the installed supporting sklearn wheel.
            transform = reference_output._wrap_method_output(
                reference.IsotonicRegression.transform.__wrapped__, "transform"
            )
            fit_transform = reference_output._wrap_method_output(
                reference.IsotonicRegression.fit_transform.__wrapped__, "transform"
            )
            fitted = fit_transform(model, x[:, None], y, sample_weight=weights)
            transformed = transform(model, query)
            name, = fitted.columns
            assert transformed.columns.tolist() == [name]
            for table, inputs in ((fitted, x), (transformed, query)):
                assert table.shape == (len(inputs), 1)
                assert table.dtypes.iloc[0] == dtype
                np.testing.assert_array_equal(table.index, np.arange(len(inputs)))
            add("labeled_output", x, y, weights, query, mode, name,
                fitted[name].to_numpy(), transformed[name].to_numpy())

    def fit_warnings():
        for x, y, mode, weights in [
            ([0], [1], "auto", None),
            ([0, 0], [1, 2], "auto", None),
            ([0, 0, 0, 0], [1, 2, 3, 4], "auto", None),
            ([0, 1, 2, 3], [1, 1, 1, 1], "auto", None),
            ([0, 1, 2], [0, 2, 1], "auto", None),
            ([0, 1, 2, 3], [0, 2, 1, 3], "auto", None),
            ([0, 1, 2, 3], [3, 1, 2, 0], "auto", None),
            ([0, 1, 2, 3], [0, 1, 2, 3], "auto", None),
            ([0, 1, 2, 3], [3, 2, 1, 0], "auto", None),
            (list(range(8)), [0, 2, 1, 3, 4, 5, 6, 7], "auto", None),
            ([0, 1, 2, 3], [0, 2, 1, 3], "fixed", None),
            ([0, 1, 2, 3], [0, 2, 1, 3], "auto", [1, 1, 0, 1]),
        ]:
            x, y = np.asarray(x, dtype=dtype), np.asarray(y, dtype=dtype)
            weights = None if weights is None else np.asarray(weights, dtype=dtype)
            model = reference.IsotonicRegression(
                increasing="auto" if mode == "auto" else True,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(x, y, sample_weight=weights)
            add("fit_warnings", x, y, mode, weights, model.increasing_, *warning_fields(caught))

    def validation_edges():
        for x, y in [
            ([], []),
            ([np.nan], [1]),
            ([0, 1, 2, 3], [0, 1, 2, np.nan]),
            ([0, 0, 0, 0], [0, 1, 2, np.nan]),
            ([0, 0, 0, 0], [0, 1, 2, 3]),
            ([0, np.nan, 2], [0, 1, 2]),
            ([0, 1, 2], [1, 2, np.inf]),
            ([-np.inf, 0, np.inf, np.inf], [3, 2, 1, 1]),
            ([0, 1, 2], [np.inf, np.inf, np.inf]),
            ([0, 1, 2, 3], [0, 1, 2, 3]),
            ([0, 1, 2, 3], [0, 2, 1, 3]),
            ([], [1, 2]),
            ([0, 1], [1]),
        ]:
            direction_check(np.asarray(x, dtype=dtype), np.asarray(y, dtype=dtype))
        x = np.arange(4, dtype=dtype)
        direction_check(x[:, None], x)
        direction_check(x, x[:, None])
        direction_check(x[:, None], x[[0, 2, 1, 3], None])
        direction_check(x[:, None], np.ones_like(x)[:, None])
        direction_check(x[:, None], x[:2])
        direction_check(x[:0, None], x[:0, None])
        for mode in ("nan", "clip", "raise"):
            for n in (1, 2):
                x = np.arange(n, dtype=dtype)
                y = x + 3
                model = reference.IsotonicRegression(out_of_bounds=mode).fit(x, y)
                for values in ([], [np.nan, 0.5], [-np.inf, np.nan, 0, np.inf]):
                    query = np.asarray(values, dtype=dtype)
                    try:
                        with np.errstate(invalid="ignore"):
                            expected = model.f_(query)
                    except ValueError as error:
                        if mode != "raise" or "interpolation range" not in str(error):
                            raise
                        expected = "error"
                    else:
                        assert expected.shape == query.shape and expected.dtype == dtype
                    add("interpolator", x, y, mode, query, expected)
                for shape, values in (
                    ((), [0.5]),
                    ((3, 1), [0, 0.5, 1]),
                    ((2, 3), [0, 0.5, 1, np.nan, -1, 2]),
                    ((1, 2, 2), [1, 0.5, 0, np.nan]),
                    ((0, 2), []),
                ):
                    query = np.asarray(values, dtype=dtype).reshape(shape)
                    try:
                        result = model.f_(query)
                    except ValueError as error:
                        if n == 1 and "broadcast" in str(error):
                            expected = "rank error"
                        elif mode == "raise" and "interpolation range" in str(error):
                            expected = "bounds error"
                        else:
                            raise
                    else:
                        assert result.shape == shape and result.dtype == dtype
                        expected = result.ravel()
                    add("interpolator_shape", x, y, mode, query.ravel(),
                        ",".join(map(str, shape)) or "-", expected)

    pipeline()
    default_output()
    labeled_output()
    serialization()
    validation_edges()
    fit_warnings()
    score_warnings()
    score_reductions()
    pooling_cancellation()
    nonfinite_pooling()
    rank_zero_kernel_weights()
    routing_requests()
    serialized_requests()
    estimator_tags()
    model_selection_rejects_misaligned_weights()
    model_selection_routes_aliases()
    model_selection_named_scorers()
    model_selection_multimetric()
    model_selection_predictions()
    model_selection_selected_output()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(240):
            n = int(rng.integers(1, 180))
            y = rng.normal(size=n) * (10.0 ** int(rng.integers(-6, 7)))
            if i % 4 == 0:
                y = np.round(y)
            w = None if i % 3 == 0 else 10.0 ** rng.uniform(-5, 5, size=n)
            low, high = [(None, None), (-0.5, 0.5), (0.0, None), (None, 0.0), (2.0, 1.0)][i % 5]
            kernel(y, w, low, high, bool(i % 2))
        # Long chains exercise stack backtracking and descending / sorted inputs.
        for direction in (True, False):
            kernel(np.arange(10000, dtype=float), increasing=direction)
            kernel(np.arange(10000, dtype=float)[::-1], increasing=direction)
        for i in range(240):
            n = int(rng.integers(2, 150))
            x = rng.integers(-20, 20, size=n).astype(float) if i % 2 else rng.normal(size=n)
            y = rng.normal(size=n)
            w = rng.uniform(0.1, 10, size=n)
            w[rng.random(n) < 0.15] = 0
            w[rng.random(n) < 0.05] = -1
            w[0] = 1
            if i % 4 == 0:
                w = None
            direction = [True, False, "auto"][(i // 3) % 3]
            low, high = [(None, None), (-0.5, 0.5), (0.0, None), (None, 0.0)][i % 4]
            mode = ["nan", "clip", "raise"][i % 3]
            query = None if mode == "raise" else np.linspace(-25, 25, 51)
            estimator(x, y, w, low, high, direction, mode, query, score=mode == "clip")
        for mode in ("nan", "clip", "raise"):
            estimator([1.0], [3.0], mode=mode, query=[-10.0, 1.0, 10.0])
            estimator([1.0, 1.0, 1.0], [0.0, 3.0, 8.0], [1.0, 2.0, 1.0], mode=mode, query=[-10.0, 10.0])
        # The feature span overflows. Evaluate from the opposite endpoint
        # after a NaN, preserve NaNs for unequal targets if both attempts
        # fail, and return the common target for equal infinite bounds.
        wide_x = [-1.7e308, 1.7e308]
        wide_query = [-1.7e308, -1.5e308, 0, 1.5e308, 1.7e308]
        with np.errstate(over="ignore", invalid="ignore"):
            estimator(wide_x, [1, 2], query=wide_query)
            estimator(wide_x, [-1.7e308, 1.7e308], query=wide_query)
            estimator(wide_x, [1, 2], low=np.inf, query=wide_query)
        for x, y in [
            ([0.0, 1e-16, 1.0, 1.0 + 1e-14], [0.0, 2.0, 3.0, 4.0]),
            ([0.0, 4.1e-320, 4.4e-314, 1.0], [0.42, 0.42, 0.44, 0.44]),
            ([0.0, 1.0, 1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]),
            ([8, 8, 8, 10, 10, 10, 12, 12, 12, 14, 14], [21, 23.5, 23, 24, 21, 25, 21.5, 22, 19, 23.5, 25]),
        ]:
            for direction in (True, False, "auto"):
                estimator(x, y, direction=direction)
        # Direction uses all rows, including those filtered by weights.
        estimator([0, 1, 2, 3], [100, 3, 4, -100], [0, 1, 1, -1], direction="auto")
        for i in range(120):
            n = int(rng.integers(1, 100))
            x = rng.integers(0, max(1, n // 3), size=n).astype(float)
            y = rng.integers(0, max(1, n // 3), size=n).astype(float)
            direction_check(x, y)

    float64_records = records
    records = []
    dtype = np.float32
    pipeline()
    default_output()
    labeled_output()
    serialization()
    validation_edges()
    fit_warnings()
    score_warnings()
    score_reductions()
    pooling_cancellation()
    nonfinite_pooling()
    rank_zero_kernel_weights()
    routing_requests()
    serialized_requests()
    estimator_tags()
    model_selection_rejects_misaligned_weights()
    model_selection_routes_aliases()
    model_selection_named_scorers()
    model_selection_multimetric()
    model_selection_predictions()
    model_selection_selected_output()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(150):
            n = int(rng.integers(2, 150))
            x = rng.integers(-20, 20, size=n).astype(dtype) if i % 2 else rng.normal(size=n).astype(dtype)
            y = rng.normal(size=n).astype(dtype)
            w = rng.uniform(0.01, 10, size=n).astype(dtype)
            low, high = [(None, None), (-0.5, 0.5), (0.0, None), (None, 0.0), (2.0, 1.0)][i % 5]
            kernel(y, w, low, high, bool(i % 2))
            w[1::7] = 0
            estimator(x, y, w, low, high, [True, False, "auto"][i % 3], ["nan", "clip", "raise"][i % 3], score=i % 3 == 1)
            direction_check(x, y)
        with np.errstate(over="ignore", invalid="ignore"):
            # The slope overflows here, but the reference's prediction is finite.
            estimator([0, 1e-5], [0, 1e35], query=[-1, 0, 5e-6, 1e-5, 1])
            # Subtracting the first two X thresholds overflows. At the middle
            # knot the Float32 reference uses the interval to its left.
            estimator([-3e38, 1e38, 3e38], [1, 3, 5],
                      query=[-3e38, -2e38, 0, 1e38, 2e38, 3e38])
            # Squaring underflows in Float32 for the first score and
            # overflows for the second. Both differ from a widened reduction.
            estimator([0, 1], [0, 0], query=[0, 1],
                      score_data=([-2e-30, 2e-30], None))
            estimator([0, 1], [0, 0], query=[0, 1],
                      score_data=([-2e20, 2e20], [1, 2]))
            # Each square is finite here, but the reduction overflows.
            estimator([0, 1], [0, 0], query=[0, 0.25, 0.75, 1],
                      score_data=([-1e19, -1e19, 1e19, 1e19], None))
        for direction in (True, False, "auto"):
            estimator([0, 1e-7, 1e-6, 2e-6, 1], [0, 2, 3, 1, 4], direction=direction)
        for mode in ("nan", "clip", "raise"):
            estimator([1], [3], mode=mode, query=[-10, 1, 10])
    float32_records = records
    records = float64_records

    output = ROOT / "builds/isotonic/parity"
    output.mkdir(parents=True, exist_ok=True)
    fixture = output / "reference.txt"
    fixture.write_text("\n".join(records) + "\n")
    metadata = {"seed": SEED, "cases": len(records), "reference_revision": REVISION,
                "python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, "sklearn_support_wheel": sklearn.__version__,
                "platform": platform.platform(), "reference_hashes": {f: hashlib.sha256((args.sklearn_checkout / f).read_bytes()).hexdigest() for f in REFERENCE_SOURCES}, "rtol": 2e-12, "atol": 2e-12}
    metadata["float32"] = {"cases": len(float32_records), "rtol": 2e-6, "atol": 2e-6}
    metadata["mojo"] = subprocess.check_output(["mojo", "--version"], cwd=ROOT, text=True).strip()
    (output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    binary = output / "runner"
    subprocess.run(["mojo", "build", "-O3", "--fp-mode=contract=off", "-I", "builds/deps", "tests/isotonic/parity_runner.mojo", "-o", str(binary)], cwd=ROOT, check=True)
    fixture32 = output / "reference32.txt"
    fixture32.write_text("\n".join(float32_records) + "\n")

    def check_runner(fixture, result_path, cases, *args):
        result = subprocess.run(
            [str(binary), str(fixture), *args], cwd=ROOT, text=True, capture_output=True
        )
        result_path.write_text(result.stdout + result.stderr)
        if result.returncode:
            print(result.stdout + result.stderr, end="")
            result.check_returncode()
        expected = []
        for case in cases:
            kind, *fields = case.split("|")
            if kind in ("direction", "dense_direction", "score_warnings"):
                warning_fields = fields[3:] if kind == "direction" else fields[5:]
                expected.extend(
                    f"{category}: {message}"
                    for category, message in zip(
                        warning_fields[::2], warning_fields[1::2], strict=True
                    )
                )
        np.testing.assert_array_equal(result.stderr.splitlines(), expected)
        print(result.stdout, end="")
        print(f"PASS: {len(expected)} stderr warnings match in order")

    check_runner(fixture, output / "result.txt", records)
    check_runner(fixture32, output / "result32.txt", float32_records, "float32")


if __name__ == "__main__":
    main()
