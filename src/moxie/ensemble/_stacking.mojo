# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense stacking over statically typed native estimators."""

from std.utils import Variant

from numojo import NDArray, Shape

from moxie.base import (
    FitTransformer,
    RegressorMixin,
    TransformerMixin,
    WeightedSupervisedEstimator,
    clone,
)
from moxie.ensemble._plumbing import validate_names
from moxie.linear_model import RidgeCV
from moxie.metrics import r2_score
from moxie.model_selection import (
    IndexArray,
    IndexSplit,
    KFold,
    PredictionAdapter,
    SplitCursor,
    StratifiedKFold,
    TypedScorer,
    cross_val_predict,
    select_rows,
)
from moxie.utils.validation import FittedState

comptime _Values = NDArray[DType.float64]
comptime _Regressor = RegressorMixin & Copyable & Deinitable
struct StackingCV(Copyable, Movable):
    """Select unshuffled folds, a configured splitter, explicit folds, or prefit members."""

    comptime _Pairs = List[Tuple[IndexArray, IndexArray]]
    var _value: Variant[Int, KFold, StratifiedKFold, Self._Pairs, String]

    def __init__(out self, folds: Int):
        self._value = folds

    def __init__(out self, splitter: KFold):
        self._value = splitter.copy()

    def __init__(out self, splitter: StratifiedKFold):
        self._value = splitter.copy()

    def __init__(out self, splits: List[IndexSplit]):
        var pairs = Self._Pairs(capacity=len(splits))
        for i in range(len(splits)):
            pairs.append((splits[i].train.copy(), splits[i].test.copy()))
        self._value = pairs^

    def __init__(out self, *, copy: Self):
        if copy._value.isa[Int]():
            self._value = copy._value[Int]
        elif copy._value.isa[KFold]():
            self._value = copy._value[KFold].copy()
        elif copy._value.isa[StratifiedKFold]():
            self._value = copy._value[StratifiedKFold].copy()
        elif copy._value.isa[Self._Pairs]():
            self._value = copy._value[Self._Pairs].copy()
        else:
            self._value = copy._value[String].copy()

    def __init__(out self, var mode: String) raises:
        if mode != "prefit":
            raise Error("ValueError: the only string cv option is 'prefit'")
        self._value = mode^

    @staticmethod
    def from_cursor[C: SplitCursor & Deinitable](var cursor: C) raises -> Self:
        """Materialize a splitter with caller-supplied labels or groups."""
        return Self(Self._collect(cursor^))

    @staticmethod
    def _collect[C: SplitCursor & Deinitable](var cursor: C) raises -> List[IndexSplit]:
        var folds = List[IndexSplit]()
        while True:
            var split = cursor.next()
            if not split:
                return folds^
            folds.append(split.take())

    def _is_prefit(self) -> Bool:
        return self._value.isa[String]()

    def _splits(self, rows: Int, y: Optional[IndexArray] = None) raises -> List[IndexSplit]:
        if self._value.isa[Self._Pairs]():
            var folds = List[IndexSplit]()
            for pair in self._value[Self._Pairs]:
                folds.append(IndexSplit(pair[0].copy(), pair[1].copy()))
            return folds^
        if self._value.isa[KFold]():
            return Self._collect(self._value[KFold].split(rows))
        if self._value.isa[StratifiedKFold]():
            return Self._collect(self._value[StratifiedKFold].split(rows, y))
        if y:
            return Self._collect(StratifiedKFold(self._value[Int]).split(rows, y))
        return Self._collect(KFold(self._value[Int]).split(rows))



def _fit_regressor[E: _Regressor](
    mut estimator: E, X: E.Input, y: E.Target, weights: Optional[_Values],
) raises:
    if weights:
        ref sample_weight = weights.value()
        comptime if conforms_to(E, WeightedSupervisedEstimator) and E.SampleWeight == _Values:
            _ = estimator.fit(X, y, sample_weight=rebind[E.SampleWeight](sample_weight))
        else:
            raise Error("TypeError: stacking estimator does not support Float64 sample weights")
    else:
        _ = estimator.fit(X, y)


struct _StackingScore[E: _Regressor, dtype: DType](TypedScorer):
    comptime Estimator = Self.E
    comptime Input = NDArray[Self.dtype]
    comptime Target = _Values
    comptime Metadata = Optional[_Values]

    def score(self, estimator: Self.E, X: Self.Input, y: Self.Target, metadata: Self.Metadata) raises -> Float64:
        var prediction = rebind_var[_Values](estimator.predict(rebind[Self.E.Input](X)))
        return r2_score(y, prediction, sample_weight=metadata)


struct _StackingPrediction[E: _Regressor, dtype: DType](PredictionAdapter):
    comptime Scorer = _StackingScore[Self.E, Self.dtype]
    comptime PredictionDType = DType.float64
    comptime Input = NDArray[Self.dtype]
    comptime Metadata = Optional[_Values]

    def __init__(out self):
        pass

    def n_samples(self, X: Self.Input, y: _Values) raises -> Int:
        # The stack validates X and y before preparing member predictions.
        return y.size

    def input_rows(self, X: Self.Input, rows: IndexArray, train: IndexArray) raises -> Self.Input:
        return select_rows(X, rows)

    def target_rows(self, y: _Values, rows: IndexArray) raises -> _Values:
        return select_rows(y, rows)

    def metadata_rows(self, weights: Self.Metadata, rows: IndexArray) raises -> Self.Metadata:
        if weights:
            return select_rows(weights.value(), rows)
        return None

    def fit(self, mut estimator: Self.E, X: Self.Input, y: _Values, weights: Self.Metadata) raises:
        _fit_regressor(estimator, rebind[Self.E.Input](X), rebind[Self.E.Target](y), weights)

    def predict(self, estimator: Self.E, X: Self.Input) raises -> _Values:
        var predicted = rebind_var[_Values](estimator.predict(rebind[Self.E.Input](X)))
        if predicted.ndim != 1 or predicted.size != X.shape[0]:
            raise Error("ValueError: stacking member must predict one value per row")
        return predicted^


@fieldwise_init
struct StackingRegressorParams[Final: _Regressor, *Es: _Regressor](Copyable, Movable):
    var names: List[String]
    var estimators: Tuple[*Self.Es]
    var final_estimator: Optional[Self.Final]
    var cv: Optional[StackingCV]
    var n_jobs: Optional[Int]
    var passthrough: Bool
    var verbose: Int
    var dropped: List[String]


struct StackingRegressor[
    dtype: DType, *Es: _Regressor, Final: _Regressor = RidgeCV[DType.float64],
](RegressorMixin, TransformerMixin, FitTransformer, WeightedSupervisedEstimator, Copyable):
    """Train a final regressor on out-of-fold predictions from named estimators."""

    comptime Input = NDArray[Self.dtype]
    comptime Target = _Values
    comptime Prediction = _Values
    comptime Transformed = _Values
    comptime SampleWeight = _Values
    comptime Members = Tuple[*Self.Es]
    comptime Params = StackingRegressorParams[Self.Final, *Self.Es]

    var _params: Self.Params
    var _fitted: Optional[Self.Members]
    var _final: Optional[Self.Final]
    var _fitted_names: List[String]
    var _active: List[Bool]
    var _passthrough: Bool
    var _state: FittedState

    def __init__(
        out self, var names: List[String], var estimators: Self.Members,
        var final_estimator: Optional[Self.Final] = None,
        *, var cv: Optional[StackingCV] = None, n_jobs: Optional[Int] = None,
        passthrough: Bool = False, verbose: Int = 0, var dropped: List[String] = [],
    ) raises:
        comptime assert Self.dtype in (DType.float32, DType.float64)
        comptime assert Self.Final.Input == _Values, "The final estimator requires Float64 features"
        comptime assert Self.Final.Target == _Values, "The final estimator requires Float64 targets"
        comptime assert Self.Final.Prediction == _Values, "The final estimator must predict Float64 values"
        comptime for i in range(len(Self.Es)):
            comptime Member = Self.Es[i]
            comptime assert Member.Input == Self.Input, "Stacking members must share the input dtype"
            comptime assert Member.Target == Self.Target, "Stacking members require Float64 targets"
            comptime assert Member.Prediction == Self.Prediction, "Stacking members must predict Float64 values"
        self._params = Self.Params(
            names^, estimators^, final_estimator^, cv^, n_jobs, passthrough, verbose, dropped^,
        )
        self._prepare_configuration(self._params)
        self._fitted = None
        self._final = None
        self._fitted_names = []
        self._active = []
        self._passthrough = False
        self._state = FittedState()

    @staticmethod
    def _prepare_configuration(mut params: Self.Params) raises:
        if not params.cv or not params.cv.value()._is_prefit():
            comptime for i in range(len(Self.Es)):
                params.estimators[i] = clone(params.estimators[i])
        if params.final_estimator:
            ref final = params.final_estimator.value()
            params.final_estimator = clone(final)

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        # Nested configuration is accessible through the copied typed members.
        return self._params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        var config = params.copy()
        Self._prepare_configuration(config)
        self._params = config^
        return self

    def __sklearn_clone__(self) raises -> Self:
        var members = self._params.estimators.copy()
        # Even a prefit configuration clones into unfitted members.
        if self._params.cv and self._params.cv.value()._is_prefit():
            comptime for i in range(len(Self.Es)):
                members[i] = clone(members[i])
        return Self(
            self._params.names.copy(), members^, self._params.final_estimator.copy(),
            cv=self._params.cv.copy(), n_jobs=self._params.n_jobs,
            passthrough=self._params.passthrough, verbose=self._params.verbose,
            dropped=self._params.dropped.copy(),
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.is_fitted()

    def n_features_in_(self) raises -> Int:
        if not self._state.n_features_in_:
            raise Error("NotFittedError: call fit before inspection")
        ref width = self._state.n_features_in_.value()
        return width

    def estimators_[index: Int](self) raises -> Optional[Self.Es[index]]:
        """Return a fitted member snapshot, or None for a dropped slot."""
        if not self._fitted:
            raise Error("NotFittedError: call fit before inspection")
        ref members = self._fitted.value()
        if not self._active[index]:
            return None
        return members[index].copy()

    def named_estimators_[index: Int](self, name: String) raises -> Optional[Self.Es[index]]:
        _ = self.n_features_in_()
        if self._fitted_names[index] != name:
            raise Error("ValueError: name does not match the estimator slot")
        return self.estimators_[index]()

    def final_estimator_(self) raises -> Self.Final:
        if not self._final:
            raise Error("NotFittedError: call fit before inspection")
        ref final = self._final.value()
        return final.copy()

    def stack_method_(self) raises -> List[String]:
        _ = self.n_features_in_()
        var methods = List[String]()
        for active in self._active:
            if active:
                methods.append("predict")
        return methods^

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        var width = self.n_features_in_()
        if input_features:
            ref features = input_features.value()
            if len(features) != width:
                raise Error("ValueError: input_features length differs from fit")
        var names = List[String]()
        for i in range(len(self._active)):
            if self._active[i]:
                names.append(String(t"stackingregressor_{self._fitted_names[i]}"))
        if self._passthrough:
            if input_features:
                ref features = input_features.value()
                for name in features:
                    names.append(name.copy())
            else:
                for column in range(width):
                    names.append(String(t"x{column}"))
        return names^

    def _active_members(self) raises -> List[Bool]:
        if len(self._params.names) != len(Self.Es):
            raise Error("ValueError: one name is required per estimator")
        if self._params.n_jobs.or_else(1) == 0:
            raise Error("ValueError: n_jobs cannot be zero")
        if self._params.verbose < 0:
            raise Error("ValueError: verbose cannot be negative")
        var active = List[Bool](capacity=len(Self.Es))
        for name in self._params.names:
            active.append(name not in self._params.dropped)
        for name in self._params.dropped:
            if name not in self._params.names:
                raise Error(t"ValueError: unknown dropped estimator {name}")
        validate_names(
            self._params.names, active,
            ["estimators", "names", "final_estimator", "cv", "n_jobs", "passthrough", "verbose", "dropped"],
        )
        return active^

    def _make_final(self) raises -> Self.Final:
        if self._params.final_estimator:
            ref final = self._params.final_estimator.value()
            return clone(final)
        comptime if Self.Final == RidgeCV[DType.float64]:
            return rebind_var[Self.Final](RidgeCV[DType.float64]())
        else:
            raise Error("ValueError: provide a final_estimator for the selected type")

    @staticmethod
    def _meta_features(X: Self.Input, active: List[Bool], passthrough: Bool) raises -> Self.Transformed:
        var columns = X.shape[1] if passthrough else 0
        for enabled in active:
            columns += Int(enabled)
        var meta = Self.Transformed(Shape(X.shape[0], columns))
        if passthrough:
            var offset = columns - X.shape[1]
            for row in range(X.shape[0]):
                for column in range(X.shape[1]):
                    meta.unsafe_set(row * columns + offset + column, Float64(X.item(row, column)))
        return meta^

    @staticmethod
    def _write_prediction(mut meta: Self.Transformed, column: Int, response: Self.Prediction) raises:
        if response.ndim != 1 or response.size != meta.shape[0]:
            raise Error("ValueError: stacking member must predict one value per row")
        for row in range(response.size):
            meta.unsafe_set(row * meta.shape[1] + column, response.item(row))

    def _fit(mut self, X: Self.Input, y: Self.Target, weights: Optional[Self.SampleWeight]) raises:
        if y.ndim == 2 and y.shape[1] == 1:
            self._fit(X, y.reshape(Shape(y.shape[0])), weights)
            return
        if X.ndim != 2 or y.ndim != 1:
            raise Error("ValueError: expected rank-2 features and a rank-1 target")
        var state = FittedState()
        state.record_fit(X.shape[0], X.shape[1], n_targets=y.size)
        if weights:
            ref sample_weight = weights.value()
            if sample_weight.ndim != 1 or sample_weight.size != y.size:
                raise Error("ValueError: expected one sample weight per row")
        var active = self._active_members()
        var prefit = False
        var folds = List[IndexSplit]()
        if self._params.cv:
            ref cv = self._params.cv.value()
            prefit = cv._is_prefit()
            if not prefit:
                folds = cv._splits(y.size)
        else:
            folds = StackingCV(5)._splits(y.size)
        var members = self._params.estimators.copy()
        var final = self._make_final()
        var meta = Self._meta_features(X, active, self._params.passthrough)
        var column = 0
        comptime for i in range(len(Self.Es)):
            if active[i]:
                comptime Member = Self.Es[i]
                ref features = rebind[Member.Input](X)
                ref target = rebind[Member.Target](y)
                var response: Self.Prediction
                if self._params.verbose > 0:
                    print(t"[StackingRegressor] Processing {self._params.names[i]}")
                if prefit:
                    if not members[i].__sklearn_is_fitted__():
                        raise Error(t"NotFittedError: prefit member {self._params.names[i]} is unfitted")
                    response = rebind_var[Self.Prediction](members[i].predict(features))
                else:
                    comptime Adapter = _StackingPrediction[Member, Self.dtype]
                    response = cross_val_predict[Adapter](members[i], X, y, Adapter(), folds, weights)
                    _fit_regressor(members[i], features, target, weights)
                Self._write_prediction(meta, column, response)
                column += 1
        _fit_regressor(final, rebind[Self.Final.Input](meta), rebind[Self.Final.Target](y), weights)
        self._fitted = members^
        self._final = final^
        self._fitted_names = self._params.names.copy()
        self._active = active^
        self._passthrough = self._params.passthrough
        self._state = state^

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit(X, y, None)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit(X, y, sample_weight.copy())
        return self

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        if not self._fitted:
            raise Error("NotFittedError: call fit before inference")
        ref members = self._fitted.value()
        if X.ndim != 2:
            raise Error("ValueError: expected rank-2 features")
        self._state.check_features(X.shape[1])
        var meta = Self._meta_features(X, self._active, self._passthrough)
        var column = 0
        comptime for i in range(len(Self.Es)):
            if self._active[i]:
                comptime Member = Self.Es[i]
                var response = rebind_var[Self.Prediction](
                    members[i].predict(rebind[Member.Input](X))
                )
                Self._write_prediction(meta, column, response)
                column += 1
        return meta^

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        if not y:
            raise Error("ValueError: StackingRegressor requires a target")
        ref target = y.value()
        _ = self.fit(X, target)
        return self.transform(X)

    def fit_transform(
        mut self, X: Self.Input, y: Self.Target, *, sample_weight: Self.SampleWeight,
    ) raises -> Self.Transformed:
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform(X)

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        if not self._final:
            raise Error("NotFittedError: call fit before inference")
        ref final = self._final.value()
        var meta = self.transform(X)
        return rebind_var[Self.Prediction](final.predict(rebind[Self.Final.Input](meta)))

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight=sample_weight)
