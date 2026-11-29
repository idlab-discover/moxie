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

from parity import REVISION, SOURCE, oracle


class RecordingRegressor(BaseEstimator):
    def fit(self, X, y, sample_weight=None):
        self.seen_rows_ = len(X)
        self.weight_rows_ = 0 if sample_weight is None else len(sample_weight)
        if sample_weight is not None and sample_weight.shape != (4,):
            raise ValueError("expected four original weights")
        self.prediction_ = -1 if sample_weight is None else sample_weight[0] + sample_weight[-1]
        return self

    def predict(self, X):
        return np.full(len(X), self.prediction_, dtype=X.dtype)


def expect_error(error_type, fit, data, **metadata):
    try:
        fit(data, **metadata)
    except error_type:
        return
    raise AssertionError(f"Expected {error_type.__name__} for {tuple(metadata)}")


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
    assert next(lines, None) is None
    print("PASS: exact routed fit and replay for Float32/Float64 arrays and tables, plus labeled integer fit")


if __name__ == "__main__":
    main(sys.argv[1])
