# SPDX-License-Identifier: BSD-3-Clause
"""Dense Float64 calibration support for model selection."""

from std.collections import Set
from ._calibration_algorithms import Array
from ._calibration_cv import CalibratedClassifierCV
from ._calibration_estimator import CalibrationEstimator
from .model_selection import (
    DefaultCVAdapter,
    IndexArray,
    IndexSplit,
    RoutedPredictionAdapter,
    SplitLabels,
    StratifiedKFold,
    TypedScorer,
    select_rows,
)


struct _CalibratedAccuracy[E: CalibrationEstimator](TypedScorer):
    comptime Estimator = CalibratedClassifierCV[Self.E]
    comptime Input = Array
    comptime Target = Array
    comptime Metadata = Dict[String, Array]

    def __init__(out self):
        pass

    def score(
        self, estimator: Self.Estimator, X: Array, y: Array, metadata: Self.Metadata,
    ) raises -> Float64:
        var requests = estimator.get_metadata_routing()
        var weight = requests.score.route(metadata)
        if len(metadata) != Int(Bool(weight)):
            raise Error("TypeError: unexpected cross-validation score metadata")
        return estimator.score(X, y, sample_weight=weight)


struct CalibratedCVAdapter[E: CalibrationEstimator](
    DefaultCVAdapter, RoutedPredictionAdapter,
):
    """Route named fit weights through cross_val_predict for Float64 calibration."""

    comptime Scorer = _CalibratedAccuracy[Self.E]
    comptime PredictionDType = DType.float64
    comptime FitMetadataValue = Array

    def __init__(out self):
        pass

    def __init__(out self, estimator: Self.Scorer.Estimator):
        """Infer the calibration adapter type from the estimator."""
        pass

    def n_samples(self, X: Array, y: Array) raises -> Int:
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.size:
            raise Error("ValueError: expected a feature matrix and one label per row")
        return y.size

    def input_rows(self, X: Array, rows: IndexArray, train: IndexArray) raises -> Array:
        return select_rows(X, rows)

    def target_rows(self, y: Array, rows: IndexArray) raises -> Array:
        return select_rows(y, rows)

    def metadata_rows(
        self, metadata: Self.Scorer.Metadata, rows: IndexArray,
    ) raises -> Self.Scorer.Metadata:
        var selected = Self.Scorer.Metadata()
        for key in metadata:
            selected[key] = select_rows(metadata[key], rows)
        return selected^

    def validate_metadata(self, metadata: Self.Scorer.Metadata, n_samples: Int) raises:
        for key in metadata:
            ref weight = metadata[key]
            if weight.ndim != 1 or weight.size != n_samples:
                raise Error("ValueError: inconsistent cross-validation sample weights for " + key)

    def route_fit_metadata(
        self, estimator: Self.Scorer.Estimator, metadata: Self.Scorer.Metadata,
    ) raises -> Self.Scorer.Metadata:
        self._check_fit_requests(estimator, metadata)
        return metadata.copy()

    def _check_fit_requests(
        self, estimator: Self.Scorer.Estimator, metadata: Self.Scorer.Metadata,
    ) raises:
        var accepted = Set[String]()
        var unset = False
        for request in estimator.get_fit_weight_requests():
            var name = request.requested_name()
            if name:
                accepted.add(name.take())
            elif "sample_weight" in metadata and request.value().isa[NoneType]():
                unset = True
        for key in metadata:
            if key not in accepted and not (unset and key == "sample_weight"):
                raise Error("TypeError: cross-validation fit got unexpected metadata: " + key)
        if unset:
            raise Error("UnsetMetadataPassedError: sample_weight was not requested")

    def fit(
        self, mut estimator: Self.Scorer.Estimator, X: Array, y: Array,
        metadata: Self.Scorer.Metadata,
    ) raises:
        self._check_fit_requests(estimator, metadata)
        estimator.fit_with_routed_weights(X, y, metadata)

    def predict(self, estimator: Self.Scorer.Estimator, X: Array) raises -> Array:
        return estimator.predict(X)

    def default_scorer(self) -> Self.Scorer:
        return Self.Scorer()

    def default_cv(self, X: Array, y: Array) raises -> List[IndexSplit]:
        var cv = StratifiedKFold()
        var cursor = cv.split(self.n_samples(X, y), SplitLabels(y))
        var folds = List[IndexSplit](capacity=cv.n_splits)
        for _ in range(cv.n_splits):
            var split = cursor.next()
            folds.append(split.take())
        return folds^
