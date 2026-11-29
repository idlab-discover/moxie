"""Compare unchanged fit metadata forwarding with the pinned IterativeImputer."""

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning, UnsetMetadataPassedError
from sklearn.utils import _metadata_requests

from parity import FAMILY, REVISION, SOURCE, oracle

sys.path.insert(0, str(FAMILY.parents[1] / "tools"))
from compose_parity_io import load_pinned, pinned_code, verify_reference


class RecordingRegressor(BaseEstimator):
    def fit(self, X, y, sample_weight=None):
        self.seen_rows_ = len(X)
        self.weight_rows_ = 0 if sample_weight is None else len(sample_weight)
        if sample_weight is not None and sample_weight.shape != (4,):
            raise ValueError("expected four original weights")
        self.prediction_ = -1 if sample_weight is None else sample_weight[0] + sample_weight[-1]
        return self

    def predict(self, X, return_std=False):
        prediction = np.full(len(X), self.prediction_, dtype=X.dtype)
        if return_std:
            return prediction, np.ones(len(X), dtype=X.dtype)
        return prediction


def expect_error(error_type, fit, data, **metadata):
    try:
        fit(data, **metadata)
    except error_type:
        return
    raise AssertionError(f"Expected {error_type.__name__} for {tuple(metadata)}")


def check_nested(iterative, lines):
    pipeline_path = "sklearn/pipeline.py"
    scalers_path = "sklearn/preprocessing/_data.py"
    verify_reference((pipeline_path, scalers_path))
    pipeline = load_pinned(pipeline_path)
    StandardScaler = load_pinned(scalers_path).StandardScaler
    pinned_code(pipeline.Pipeline.fit, pipeline_path)
    pinned_code(StandardScaler.fit, scalers_path)
    make_pipeline = pipeline.make_pipeline
    X = np.array([[1., 1.], [10., -99.], [3., 1.], [5., 1.]])
    prefix_weights = np.array([1., 1., 2.])
    training_weights = np.array([5., 1., 1., 8.])
    with config_context(enable_metadata_routing=True), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        scaler = StandardScaler().set_fit_request(sample_weight="scaling_weights")
        regressor = RecordingRegressor().set_fit_request(sample_weight="training_weights")
        model = iterative(
            estimator=make_pipeline(scaler, regressor), max_iter=2, tol=0,
            skip_complete=True, random_state=0, missing_values=-99,
        )
        fitted = model.fit_transform(X, scaling_weights=prefix_weights, training_weights=training_weights)
        replay = model.transform(X)
        assert fitted.dtype == replay.dtype == X.dtype
        assert tuple(map(int, next(lines).split())) == (model.n_iter_, len(model.imputation_sequence_))
        for step in model.imputation_sequence_:
            scaler, regressor = step.estimator[0], step.estimator[1]
            assert tuple(map(int, next(lines).split())) == (
                step.feat_idx, regressor.seen_rows_, regressor.weight_rows_,
            )
            assert float(next(lines)) == scaler.mean_[0]
        for expected in zip(fitted.flat, replay.flat, strict=True):
            assert tuple(map(float, next(lines).split())) == expected
        expect_error(TypeError, model.fit, X, scaling_weights=prefix_weights, extra=training_weights)
        expect_error(ValueError, model.fit, X, scaling_weights=training_weights)
        prefix_only = model.fit_transform(X, scaling_weights=prefix_weights)
        assert prefix_only[1, 1] == -1
        assert model.imputation_sequence_[0].estimator[0].mean_[0] == 3.5
        assert model.fit_transform(X)[1, 1] == -1
        assert model.imputation_sequence_[0].estimator[0].mean_[0] == 3
        unset = iterative(estimator=make_pipeline(StandardScaler(), regressor))
        expect_error(
            UnsetMetadataPassedError, unset.fit, X,
            sample_weight=training_weights, training_weights=training_weights,
        )


def check_parent(iterative, lines):
    pipeline_path = "sklearn/pipeline.py"
    scalers_path = "sklearn/preprocessing/_data.py"
    verify_reference((pipeline_path, scalers_path))
    pipeline = load_pinned(pipeline_path)
    StandardScaler = load_pinned(scalers_path).StandardScaler
    pinned_code(pipeline.Pipeline.fit, pipeline_path)
    pinned_code(StandardScaler.fit, scalers_path)

    X = np.array([[1., 1.], [10., -99.], [3., 1.], [5., 1.]])
    y = np.zeros(4)
    weights = np.array([5., 1., 1., 8.])
    outer_weights = np.array([10., 1., 1., 20.])
    with config_context(enable_metadata_routing=True), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for nested in (False, True):
            regressor = RecordingRegressor().set_fit_request(sample_weight="training_weights")
            metadata = {"training_weights": weights, "outer_weights": outer_weights}
            if nested:
                scaler = StandardScaler().set_fit_request(sample_weight="scaling_weights")
                regressor = pipeline.make_pipeline(scaler, regressor)
                metadata["scaling_weights"] = np.array([1., 1., 2.])
            options = dict(
                estimator=regressor, max_iter=2, tol=0, skip_complete=True,
                random_state=0, missing_values=-99,
            )
            terminal = RecordingRegressor().set_fit_request(sample_weight="outer_weights")
            model = pipeline.make_pipeline(iterative(**options), terminal)
            expect_error(TypeError, lambda data, **kw: model.fit(data, y, **kw), X, extra=weights, **metadata)
            model.fit(X, y, **metadata)
            replay = model[0].transform(X)
            predictions = model.predict(X)
            assert replay.dtype == predictions.dtype == X.dtype
            np.testing.assert_array_equal([float(next(lines)) for _ in replay.flat], replay.ravel())
            np.testing.assert_array_equal([float(next(lines)) for _ in predictions], predictions)
            if nested:
                assert float(next(lines)) == model[0].imputation_sequence_[0].estimator[0].mean_[0]

            model.fit(X, y, outer_weights=outer_weights)
            assert model[0].transform(X)[1, 1] == -1
            assert model.predict(X)[0] == 30


def check_terminal_fit(iterative, lines):
    pipeline_path = "sklearn/pipeline.py"
    scalers_path = "sklearn/preprocessing/_data.py"
    verify_reference((pipeline_path, scalers_path))
    Pipeline = load_pinned(pipeline_path).Pipeline
    StandardScaler = load_pinned(scalers_path).StandardScaler
    pinned_code(Pipeline.fit, pipeline_path)
    pinned_code(StandardScaler.fit, scalers_path)

    X = np.array([[1., 1.], [10., -99.], [3., 1.], [5., 1.]])
    weights = np.array([5., 1., 1., 8.])
    with config_context(enable_metadata_routing=True), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for nested in (False, True):
            regressor = RecordingRegressor().set_fit_request(sample_weight="training_weights")
            imputer = iterative(
                estimator=regressor, max_iter=1, skip_complete=True,
                random_state=0, missing_values=-99,
            )
            scaler = StandardScaler(with_mean=False, with_std=False)
            scaler.set_fit_request(sample_weight="scaling_weights")
            model = Pipeline([("scale", scaler), ("impute", imputer)])
            if nested:
                outer_scaler = StandardScaler(with_mean=False, with_std=False)
                model = Pipeline([("outer_scale", outer_scaler), ("inner", model)])
            metadata = {"scaling_weights": weights, "training_weights": weights}
            expect_error(TypeError, model.fit, X, extra=weights, **metadata)
            assert not hasattr(model[0], "n_features_in_")

            replay = model.fit(X, **metadata).transform(X)
            native = np.array([float(next(lines)) for _ in replay.flat]).reshape(replay.shape)
            assert native.dtype == replay.dtype == X.dtype
            np.testing.assert_array_equal(native, replay)
            assert model.fit(X, scaling_weights=weights).transform(X)[1, 1] == -1


def check_terminal_projections(iterative, lines):
    pipeline_path = "sklearn/pipeline.py"
    scalers_path = "sklearn/preprocessing/_data.py"
    verify_reference((pipeline_path, scalers_path))
    Pipeline = load_pinned(pipeline_path).Pipeline
    StandardScaler = load_pinned(scalers_path).StandardScaler
    pinned_code(Pipeline.fit_transform, pipeline_path)
    pinned_code(StandardScaler.fit, scalers_path)

    X = np.array([[1., 1.], [10., -99.], [3., 1.], [5., 1.]])
    weights = np.array([5., 1., 1., 8.])
    with config_context(enable_metadata_routing=True):
        for nested in (False, True):
            regressor = RecordingRegressor().set_fit_request(sample_weight="training_weights")
            imputer = iterative(
                estimator=regressor, max_iter=1, skip_complete=True, random_state=0,
                missing_values=-99, sample_posterior=True, add_indicator=True,
            ).set_output(transform="pandas")
            scaler = StandardScaler(with_mean=False, with_std=False)
            metadata = {"training_weights": weights}
            if nested:
                scaler.set_fit_request(sample_weight="scaling_weights")
                metadata["scaling_weights"] = weights
            model = Pipeline([("scale", scaler), ("impute", imputer)])
            if nested:
                outer_scaler = StandardScaler(with_mean=False, with_std=False)
                model = Pipeline([("outer_scale", outer_scaler), ("inner", model)])

            expect_error(TypeError, model.fit_transform, X, extra=weights, **metadata)
            assert not hasattr(model[0], "n_features_in_")
            fitted = model.fit_transform(X, **metadata)
            replay = model.transform(X)
            assert fitted.shape == replay.shape == (4, 3)
            assert all(dtype == X.dtype for dtype in fitted.dtypes)
            expected = np.column_stack([fitted.to_numpy().ravel(), replay.to_numpy().ravel()])
            native = [tuple(map(float, next(lines).split())) for _ in expected]
            # Allow for rounding in the native truncated normal inverse CDF.
            np.testing.assert_allclose(native, expected, rtol=0, atol=1e-12)
            assert [next(lines) for _ in fitted.columns] == fitted.columns.tolist()
            assert fitted.iloc[1, 1] != replay.iloc[1, 1]


def main(binary):
    iterative, _ = oracle()
    routing_source = subprocess.check_output(
        ["git", "-C", SOURCE, "show", f"{REVISION}:sklearn/utils/_metadata_requests.py"]
    )
    assert Path(_metadata_requests.__file__).read_bytes() == routing_source
    lines = iter(subprocess.check_output([binary], text=True).splitlines())
    for dtype in (np.float32, np.float64):
        X = np.ones((4, 2), dtype=dtype)
        X[1, 1] = -99
        weights = np.array([5, 1, 1, 8], dtype=dtype)
        with config_context(enable_metadata_routing=True), warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            estimator = RecordingRegressor().set_fit_request(sample_weight="training_weights")
            model = iterative(
                estimator=estimator, max_iter=2, tol=0, random_state=0,
                missing_values=-99, add_indicator=True,
            )
            fitted = model.fit_transform(X, training_weights=weights)
            replay = model.transform(X)
            assert tuple(map(int, next(lines).split())) == (
                model.n_iter_, len(model.imputation_sequence_),
            )
            for step in model.imputation_sequence_:
                assert tuple(map(int, next(lines).split())) == (
                    step.feat_idx, step.estimator.seen_rows_, step.estimator.weight_rows_,
                )
            for expected in zip(fitted.flat, replay.flat, strict=True):
                assert tuple(map(float, next(lines).split())) == expected
            assert fitted.dtype == replay.dtype == X.dtype
            table = pd.DataFrame(X, columns=["age", "size"])
            named_fit = model.fit_transform(table, training_weights=weights)
            named_replay = model.fit(table, training_weights=weights).transform(table)
            assert named_fit.dtype == named_replay.dtype == X.dtype
            for expected in zip(named_fit.flat, named_replay.flat, strict=True):
                assert tuple(map(float, next(lines).split())) == expected
            expect_error(TypeError, model.fit, X, sample_weight=weights)
            expect_error(TypeError, model.fit, X, training_weights=weights, extra=weights)
            expect_error(ValueError, model.fit, X, training_weights=weights[:3])
            for request, error_type in ((None, UnsetMetadataPassedError), (False, TypeError)):
                direct = iterative(estimator=RecordingRegressor().set_fit_request(sample_weight=request))
                expect_error(error_type, direct.fit, X, sample_weight=weights)
            direct = iterative(
                estimator=RecordingRegressor().set_fit_request(sample_weight=True),
                max_iter=1, missing_values=-99,
            )
            assert direct.fit_transform(X, sample_weight=weights)[1, 1] == 13
            if dtype == np.float64:
                labeled = model.set_output(transform="pandas").fit_transform(
                    X.astype(np.int32), training_weights=weights,
                )
                rows, columns, storage = next(lines).split()
                assert (int(rows), int(columns)) == labeled.shape
                assert storage == "float64"
                assert all(kind == np.float64 for kind in labeled.dtypes)
                assert [next(lines) for _ in labeled.columns] == labeled.columns.tolist()
                values = [float(next(lines)) for _ in labeled.to_numpy().flat]
                np.testing.assert_array_equal(values, labeled.to_numpy().ravel())
    check_nested(iterative, lines)
    check_parent(iterative, lines)
    check_terminal_fit(iterative, lines)
    check_terminal_projections(iterative, lines)
    assert next(lines, None) is None
    print("PASS: exact routed fit and replay for Float32/Float64 arrays and tables, plus labeled integer fit")
    print("PASS: exact nested Pipeline routing with two aliases, fitted scaler means, and replay")
    print("PASS: exact outer Pipeline replay and predictions with leaf and nested regressors")
    print("PASS: exact replay after weighted terminal IterativeImputer fit in direct and nested Pipelines")
    print("PASS: routed terminal posterior training and replay in direct and nested Pipeline projections")


if __name__ == "__main__":
    main(sys.argv[1])
