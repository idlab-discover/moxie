# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense classification stacking with typed native members."""

from std.iter import downcast

from numojo import Item, NDArray, Shape

from moxie.utils.multiclass import NumericEncoding, StringEncoding, StringTarget, encode_column
from moxie.base import (
    ClassifierClasses,
    ClassifierMixin,
    DecisionFunction,
    FitTransformer,
    NumericClassifierClasses,
    ProbabilityAvailability,
    ProbabilityPredictor,
    TransformerMixin,
    WeightedSupervisedEstimator,
    clone,
)
from moxie.ensemble._plumbing import validate_names
from moxie.ensemble._stacking import StackingCV
from moxie.ensemble._voting import _member_probabilities
from moxie.linear_model import LogisticRegression
from moxie.metrics import accuracy_score
from moxie.model_selection import (
    ClassPredictionAdapter, ClassResponse, CVAdapter, FitAdapter, IndexArray, IndexSplit,
    PredictionAdapter, TypedScorer, cross_val_predict, select_rows,
)
from moxie.multiclass import pairwise_input
from moxie.utils.validation import FittedState

comptime _Values = NDArray[DType.float64]
comptime _Float32 = NDArray[DType.float32]
comptime _Classifier = ClassifierMixin & Copyable & Deinitable


comptime _code_target[T: Movable] = (
    T == IndexArray or T == _Values or T == _Float32
    or T == List[Int64] or T == List[Float64] or T == List[Float32]
)


def _list_codes[T: ImplicitlyCopyable & Deinitable](y: IndexArray) raises -> List[T]:
    var result = List[T](capacity=y.size)
    for row in range(y.size):
        var code = y[Item(row)]
        comptime if T == Int64:
            result.append(rebind[T](code))
        elif T == Float64:
            result.append(rebind[T](Float64(code)))
        else:
            result.append(rebind[T](Float32(code)))
    return result^


def _fit_classifier[E: _Classifier](
    mut model: E, X: E.Input, y: IndexArray, weights: Optional[_Values],
) raises:
    comptime EncodedTarget = downcast[E.Target, Movable & Deinitable]
    var target: EncodedTarget
    comptime if E.Target == IndexArray:
        target = rebind_var[EncodedTarget](y.copy())
    elif E.Target == _Values:
        target = rebind_var[EncodedTarget](y.astype[DType.float64]())
    elif E.Target == _Float32:
        target = rebind_var[EncodedTarget](y.astype[DType.float32]())
    elif E.Target == List[Int64]:
        target = rebind_var[EncodedTarget](_list_codes[Int64](y))
    elif E.Target == List[Float64]:
        target = rebind_var[EncodedTarget](_list_codes[Float64](y))
    else:
        comptime assert E.Target == List[Float32]
        target = rebind_var[EncodedTarget](_list_codes[Float32](y))
    if weights:
        comptime if conforms_to(E, WeightedSupervisedEstimator):
            ref weight = weights.value()
            comptime if E.SampleWeight == _Values:
                _ = model.fit(
                    X, rebind[E.Target](target),
                    sample_weight=rebind[E.SampleWeight](weight),
                )
                return
            elif E.SampleWeight == _Float32:
                var narrow = weight.astype[DType.float32]()
                _ = model.fit(
                    X, rebind[E.Target](target),
                    sample_weight=rebind[E.SampleWeight](narrow),
                )
                return
        raise Error("TypeError: stacking estimator does not support dense sample weights")
    _ = model.fit(X, rebind[E.Target](target))


def _list_values[T: Copyable & Deinitable](values: List[T]) raises -> _Values:
    var result = _Values(Shape(len(values)))
    for i in range(len(values)):
        comptime if T == Float64:
            result[Item(i)] = rebind[Float64](values[i])
        elif T == Float32:
            result[Item(i)] = Float64(rebind[Float32](values[i]))
        else:
            comptime assert T == Int64
            result[Item(i)] = Float64(rebind[Int64](values[i]))
    return result^


def _values[T: Movable](var value: T) raises -> _Values:
    comptime if T == _Values:
        return rebind_var[_Values](value^)
    elif T == _Float32:
        var values = rebind_var[_Float32](value^)
        return values.astype[DType.float64]()
    elif T == IndexArray:
        var values = rebind_var[IndexArray](value^)
        return values.astype[DType.float64]()
    elif T == List[Int64]:
        var values = rebind_var[List[Int64]](value^)
        return _list_values(values)
    elif T == List[Float64]:
        var values = rebind_var[List[Float64]](value^)
        return _list_values(values)
    else:
        comptime assert T == List[Float32]
        var values = rebind_var[List[Float32]](value^)
        return _list_values(values)


def _has_probability[E: _Classifier](model: E) raises -> Bool:
    comptime if conforms_to(E, ProbabilityAvailability):
        return model.has_predict_proba()
    else:
        return conforms_to(E, ProbabilityPredictor)


def _method[E: _Classifier](model: E, requested: String, name: String) raises -> String:
    if (requested == "auto" or requested == "predict_proba") and _has_probability(model):
        return "predict_proba"
    if (requested == "auto" or requested == "decision_function") and conforms_to(E, DecisionFunction):
        return "decision_function"
    if requested == "auto" or requested == "predict":
        return "predict"
    raise Error(t"ValueError: stacking member {name} does not support {requested}")


def _response[E: _Classifier](model: E, X: E.Input, method: String) raises -> _Values:
    if method == "predict_proba":
        return _member_probabilities(model, X)
    if method == "decision_function":
        comptime if conforms_to(E, DecisionFunction):
            comptime if E.Decision == _Values:
                return rebind_var[_Values](model.decision_function(X))
            elif E.Decision == _Float32:
                var values = rebind_var[_Float32](model.decision_function(X))
                return values.astype[DType.float64]()
        raise Error("TypeError: stacking requires a dense floating point decision response")
    return _values(model.predict(X))


def _class_codes(values: _Values, count: Int) raises -> IndexArray:
    if values.ndim != 1:
        raise Error("ValueError: expected one class code per row or class")
    var codes = IndexArray(Shape(values.size))
    for i in range(values.size):
        var value = values[Item(i)]
        if not (value >= 0 and value < Float64(count)):
            raise Error("ValueError: class code is outside the fitted domain")
        var code = Int64(value)
        if Float64(code) != value:
            raise Error("ValueError: expected an integral class code")
        codes[Item(i)] = code
    return codes^


struct _StackingClassScore[E: _Classifier, dtype: DType](TypedScorer):
    comptime Estimator = Self.E
    comptime Input = NDArray[Self.dtype]
    comptime Target = IndexArray
    comptime Metadata = Optional[_Values]

    def score(self, estimator: Self.E, X: Self.Input, y: Self.Target, metadata: Self.Metadata) raises -> Float64:
        var prediction = _response(estimator, rebind[Self.E.Input](X), "predict")
        return accuracy_score(y.astype[DType.float64](), prediction, sample_weight=metadata)


@fieldwise_init
struct _StackingClassPrediction[E: _Classifier, dtype: DType, class_response: Bool](
    FitAdapter, CVAdapter,
    ClassPredictionAdapter where class_response,
    PredictionAdapter where not class_response,
):
    comptime Scorer = _StackingClassScore[Self.E, Self.dtype]
    comptime Input = NDArray[Self.dtype]
    comptime Metadata = Optional[_Values]
    comptime PredictionDType = DType.float64
    comptime ResponseDType = DType.float64

    var class_count: Int
    var pairwise: Bool

    def n_samples(self, X: Self.Input, y: IndexArray) raises -> Int:
        return y.size

    def input_rows(self, X: Self.Input, rows: IndexArray, train: IndexArray) raises -> Self.Input:
        if self.pairwise:
            return select_rows(X, rows, columns=train)
        return select_rows(X, rows)

    def target_rows(self, y: IndexArray, rows: IndexArray) raises -> IndexArray:
        return select_rows(y, rows)

    def metadata_rows(self, weights: Self.Metadata, rows: IndexArray) raises -> Self.Metadata:
        if weights:
            ref weight = weights.value()
            return select_rows(weight, rows)
        return None

    def fit(self, mut estimator: Self.E, X: Self.Input, y: IndexArray, weights: Self.Metadata) raises:
        _fit_classifier(estimator, rebind[Self.E.Input](X), y, weights)

    def predict(self, estimator: Self.E, X: Self.Input) raises -> _Values:
        return _response(estimator, rebind[Self.E.Input](X), "predict")

    def encode_target(self, y: IndexArray) raises -> IndexArray:
        return y.copy()

    def fit_encoded(self, mut estimator: Self.E, X: Self.Input, y: IndexArray, metadata: Self.Metadata) raises:
        comptime if not conforms_to(Self.E, ClassifierClasses):
            var encoding = encode_column(y)
            if encoding.classes.size != self.class_count:
                raise Error("ValueError: a stacking fold with missing classes requires ClassifierClasses")
        self.fit(estimator, X, y, metadata)

    def response(self, estimator: Self.E, X: Self.Input, method: String) raises -> ClassResponse[Self.ResponseDType]:
        var values = _response(estimator, rebind[Self.E.Input](X), method)
        var classes: IndexArray
        comptime if conforms_to(Self.E, ClassifierClasses):
            classes = _class_codes(_values(estimator.get_classes()), self.class_count)
        else:
            classes = IndexArray(Shape(self.class_count))
            for i in range(self.class_count):
                classes[Item(i)] = Int64(i)
        return ClassResponse[Self.ResponseDType]([values^], [classes^], False)


@fieldwise_init
struct StackingClassifierParams[Final: _Classifier, *Es: _Classifier](Copyable, Movable):
    var names: List[String]
    var estimators: Tuple[*Self.Es]
    var final_estimator: Optional[Self.Final]
    var cv: Optional[StackingCV]
    var stack_method: String
    var n_jobs: Optional[Int]
    var passthrough: Bool
    var verbose: Int
    var dropped: List[String]


struct StackingClassifier[
    dtype: DType, *Es: _Classifier, Final: _Classifier = LogisticRegression[],
    label_dtype: DType = DType.int64, string_labels: Bool = False,
](
    ClassifierClasses, NumericClassifierClasses where not string_labels,
    TransformerMixin, FitTransformer, WeightedSupervisedEstimator, Copyable,
    ProbabilityAvailability where conforms_to(Final, ProbabilityPredictor),
    DecisionFunction where conforms_to(Final, DecisionFunction),
):
    """Train a final classifier on out-of-fold responses from named members."""

    comptime Input = NDArray[Self.dtype]
    comptime Target = StringTarget if Self.string_labels else NDArray[Self.label_dtype]
    comptime Prediction = Self.Target
    comptime ClassLabelDType = Self.label_dtype
    comptime Transformed = _Values
    comptime SampleWeight = _Values
    comptime Probabilities = _Values
    comptime Decision where conforms_to(Self.Final, DecisionFunction) = downcast[Self.Final, DecisionFunction].Decision
    comptime Members = Tuple[*Self.Es]
    comptime Params = StackingClassifierParams[Self.Final, *Self.Es]
    comptime _Encoding = StringEncoding if Self.string_labels else NumericEncoding[Self.label_dtype]

    var _params: Self.Params
    var _fitted: Optional[Self.Members]
    var _final: Optional[Self.Final]
    var _encoding: Optional[Self._Encoding]
    var _fitted_names: List[String]
    var _methods: List[String]
    var _widths: List[Int]
    var _passthrough: Bool
    var _state: FittedState

    def __init__(
        out self, var names: List[String], var estimators: Self.Members,
        var final_estimator: Optional[Self.Final] = None, *,
        var cv: Optional[StackingCV] = None, var stack_method: String = "auto",
        n_jobs: Optional[Int] = None, passthrough: Bool = False,
        verbose: Int = 0, var dropped: List[String] = [],
    ) raises:
        comptime assert Self.dtype in (DType.float32, DType.float64)
        comptime assert Self.Final.Input == _Values, "The final estimator requires Float64 features"
        comptime assert _code_target[Self.Final.Target] and Self.Final.Prediction == Self.Final.Target
        comptime for i in range(len(Self.Es)):
            comptime Member = Self.Es[i]
            comptime assert Member.Input == Self.Input, "Stacking members must share the input dtype"
            comptime assert _code_target[Member.Target] and Member.Prediction == Member.Target, (
                "Stacking members must accept and predict dense numeric class codes"
            )
        self._params = Self.Params(
            names^, estimators^, final_estimator^, cv^, stack_method^, n_jobs,
            passthrough, verbose, dropped^,
        )
        Self._prepare(self._params)
        self._fitted = None
        self._final = None
        self._encoding = None
        self._fitted_names = []
        self._methods = []
        self._widths = []
        self._passthrough = False
        self._state = FittedState()

    @staticmethod
    def _prepare(mut config: Self.Params) raises:
        if not config.cv or not config.cv.value()._is_prefit():
            comptime for i in range(len(Self.Es)):
                config.estimators[i] = clone(config.estimators[i])
        if config.final_estimator:
            ref final = config.final_estimator.value()
            config.final_estimator = clone(final)

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        var config = params.copy()
        Self._prepare(config)
        self._params = config^
        return self

    def __sklearn_clone__(self) raises -> Self:
        var members = self._params.estimators.copy()
        if self._params.cv and self._params.cv.value()._is_prefit():
            comptime for i in range(len(Self.Es)):
                members[i] = clone(members[i])
        return Self(
            self._params.names.copy(), members^, self._params.final_estimator.copy(),
            cv=self._params.cv.copy(), stack_method=self._params.stack_method.copy(),
            n_jobs=self._params.n_jobs, passthrough=self._params.passthrough,
            verbose=self._params.verbose, dropped=self._params.dropped.copy(),
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.is_fitted()

    def n_features_in_(self) raises -> Int:
        if self._state.n_features_in_:
            ref width = self._state.n_features_in_.value()
            return width
        raise Error("NotFittedError: call fit before inspection")

    def classes_(self) raises -> Self.Target:
        _ = self.n_features_in_()
        ref encoding = self._encoding.value()
        comptime if Self.string_labels:
            return rebind_var[Self.Target](StringTarget(rebind[StringEncoding](encoding).classes))
        else:
            return rebind_var[Self.Target](rebind[NumericEncoding[Self.label_dtype]](encoding).classes.copy())

    def get_classes(self) raises -> Self.Target:
        return self.classes_()

    def estimators_[index: Int](self) raises -> Optional[Self.Es[index]]:
        _ = self.n_features_in_()
        if self._widths[index] == 0:
            return None
        return self._fitted.value()[index].copy()

    def named_estimators_[index: Int](self, name: String) raises -> Optional[Self.Es[index]]:
        _ = self.n_features_in_()
        if self._fitted_names[index] != name:
            raise Error("ValueError: name does not match the estimator slot")
        return self.estimators_[index]()

    def final_estimator_(self) raises -> Self.Final:
        _ = self.n_features_in_()
        return self._final.value().copy()

    def stack_method_(self) raises -> List[String]:
        _ = self.n_features_in_()
        var methods = List[String]()
        for i in range(len(self._widths)):
            if self._widths[i]:
                methods.append(self._methods[i].copy())
        return methods^

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        var width = self.n_features_in_()
        if input_features and len(input_features.value()) != width:
            raise Error("ValueError: input_features length differs from fit")
        var names = List[String]()
        for i in range(len(self._widths)):
            var count = self._widths[i]
            if count == 1:
                names.append(String(t"stackingclassifier_{self._fitted_names[i]}"))
            else:
                for column in range(count):
                    names.append(String(t"stackingclassifier_{self._fitted_names[i]}{column}"))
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
        ref config = self._params
        if len(config.names) != len(Self.Es):
            raise Error("ValueError: one name is required per estimator")
        if config.n_jobs.or_else(1) == 0:
            raise Error("ValueError: n_jobs cannot be zero")
        if config.verbose < 0:
            raise Error("ValueError: verbose cannot be negative")
        if config.stack_method not in ["auto", "predict_proba", "decision_function", "predict"]:
            raise Error("ValueError: invalid stack_method")
        var active = List[Bool](capacity=len(Self.Es))
        for name in config.names:
            active.append(name not in config.dropped)
        for name in config.dropped:
            if name not in config.names:
                raise Error(t"ValueError: unknown dropped estimator {name}")
        validate_names(config.names, active, [
            "estimators", "names", "final_estimator", "cv", "stack_method",
            "n_jobs", "passthrough", "verbose", "dropped",
        ])
        return active^

    def _make_final(self) raises -> Self.Final:
        if self._params.final_estimator:
            ref final = self._params.final_estimator.value()
            return clone(final)
        comptime if Self.Final == LogisticRegression[]:
            return rebind_var[Self.Final](LogisticRegression[]())
        else:
            raise Error("ValueError: provide a final_estimator for the selected type")

    @staticmethod
    def _encode(y: Self.Target) raises -> Self._Encoding:
        comptime if Self.string_labels:
            ref labels = rebind[StringTarget](y)
            if labels.columns() != 1:
                raise Error("ValueError: stacking requires a single classification target")
            return rebind_var[Self._Encoding](encode_column(labels))
        else:
            ref labels = rebind[NDArray[Self.label_dtype]](y)
            if labels.ndim != 1 and (labels.ndim != 2 or labels.shape[1] != 1):
                raise Error("ValueError: stacking requires a single classification target")
            return rebind_var[Self._Encoding](encode_column(labels))

    @staticmethod
    def _width(response: _Values, rows: Int, method: String, count: Int) raises -> Int:
        if (response.ndim != 1 and response.ndim != 2) or response.shape[0] != rows:
            raise Error("ValueError: invalid stacking response shape")
        if method == "predict_proba":
            if response.ndim != 2 or response.shape[1] != count:
                raise Error("ValueError: expected one probability column per class")
            return count - Int(count == 2)
        if response.ndim == 1:
            return 1
        if response.shape[1] == 0 or (method == "predict" and response.shape[1] != 1):
            raise Error("ValueError: invalid stacking response width")
        return response.shape[1]

    @staticmethod
    def _meta(
        X: Self.Input, responses: List[_Values], widths: List[Int], passthrough: Bool,
    ) raises -> _Values:
        var columns = X.shape[1] if passthrough else 0
        for width in widths:
            columns += width
        var output = _Values(Shape(X.shape[0], columns))
        var offset = 0
        var index = 0
        for width in widths:
            if width == 0:
                continue
            ref response = responses[index]
            if response.ndim == 1:
                for row in range(X.shape[0]):
                    output[Item(row, offset)] = response[Item(row)]
            else:
                # Only binary predict_proba discards its first column.
                var start = response.shape[1] - width
                for row in range(X.shape[0]):
                    for column in range(width):
                        output[Item(row, offset + column)] = response[Item(row, start + column)]
            offset += width
            index += 1
        if passthrough:
            for row in range(X.shape[0]):
                for column in range(X.shape[1]):
                    output[Item(row, offset + column)] = Float64(X[Item(row, column)])
        return output^

    def _fit(mut self, X: Self.Input, y: Self.Target, weights: Optional[_Values]) raises:
        if X.ndim != 2:
            raise Error("ValueError: expected rank-2 features")
        var active = self._active_members()
        var encoding = Self._encode(y)
        # Both encodings share the same index contract. The class count comes
        # from the fit-time encoding, even when a CV fold is missing a class.
        var codes: IndexArray
        var count: Int
        comptime if Self.string_labels:
            ref encoded = rebind[StringEncoding](encoding)
            codes = encoded.index.inverse.view()
            count = len(encoded.classes)
        else:
            ref encoded = rebind[NumericEncoding[Self.label_dtype]](encoding)
            codes = encoded.index.inverse.view()
            count = encoded.classes.size
        var state = FittedState()
        state.record_fit(X.shape[0], X.shape[1], n_targets=codes.size)
        if weights:
            ref weight = weights.value()
            if weight.ndim != 1 or weight.size != codes.size:
                raise Error("ValueError: expected one sample weight per row")
        var prefit = False
        var folds = List[IndexSplit]()
        if self._params.cv:
            ref cv = self._params.cv.value()
            prefit = cv._is_prefit()
            if not prefit:
                folds = cv._splits(codes.size, codes.view())
        else:
            folds = StackingCV(5)._splits(codes.size, codes.view())
        var members = self._params.estimators.copy()
        var final = self._make_final()
        var responses = List[_Values]()
        var methods = List[String]()
        var widths = List[Int]()
        comptime for i in range(len(Self.Es)):
            if active[i]:
                comptime Member = Self.Es[i]
                ref features = rebind[Member.Input](X)
                ref name = self._params.names[i]
                var method = _method(members[i], self._params.stack_method, name)
                var response: _Values
                if self._params.verbose > 0:
                    print(t"[StackingClassifier] Processing {name}")
                if prefit:
                    if not members[i].__sklearn_is_fitted__():
                        raise Error(t"NotFittedError: prefit member {name} is unfitted")
                    response = _response(members[i], features, method)
                else:
                    var pairwise = pairwise_input(members[i])
                    if method == "predict":
                        comptime Adapter = _StackingClassPrediction[Member, Self.dtype, False]
                        response = cross_val_predict[Adapter](
                            members[i], X, codes, Adapter(count, pairwise), folds, weights,
                        )
                    else:
                        comptime Adapter = _StackingClassPrediction[Member, Self.dtype, True]
                        var aligned = cross_val_predict[Adapter](
                            members[i], X, codes, Adapter(count, pairwise), folds, weights, method=method,
                        )
                        response = aligned.values.pop()
                    _fit_classifier(members[i], features, codes, weights)
                widths.append(Self._width(response, X.shape[0], method, count))
                methods.append(method^)
                responses.append(response^)
            else:
                widths.append(0)
                methods.append("")
        var meta = Self._meta(X, responses, widths, self._params.passthrough)
        _fit_classifier(final, rebind[Self.Final.Input](meta), codes, weights)
        self._fitted = members^
        self._final = final^
        self._encoding = encoding^
        self._fitted_names = self._params.names.copy()
        self._methods = methods^
        self._widths = widths^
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

    def _class_count(self) raises -> Int:
        ref encoding = self._encoding.value()
        comptime if Self.string_labels:
            return len(rebind[StringEncoding](encoding).classes)
        else:
            return rebind[NumericEncoding[Self.label_dtype]](encoding).classes.size

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        _ = self.n_features_in_()
        if X.ndim != 2:
            raise Error("ValueError: expected rank-2 features")
        self._state.check_features(X.shape[1])
        ref members = self._fitted.value()
        var responses = List[_Values]()
        var count = self._class_count()
        comptime for i in range(len(Self.Es)):
            if self._widths[i]:
                comptime Member = Self.Es[i]
                ref method = self._methods[i]
                var response = _response(members[i], rebind[Member.Input](X), method)
                if Self._width(response, X.shape[0], method, count) != self._widths[i]:
                    raise Error("ValueError: stacking response width changed after fit")
                responses.append(response^)
        return Self._meta(X, responses, self._widths, self._passthrough)

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        if not y:
            raise Error("ValueError: StackingClassifier requires a target")
        _ = self.fit(X, y.value())
        return self.transform(X)

    def fit_transform(
        mut self, X: Self.Input, y: Self.Target, *, sample_weight: Self.SampleWeight,
    ) raises -> Self.Transformed:
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform(X)

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        var meta = self.transform(X)
        var predictions = _response(self._final.value(), rebind[Self.Final.Input](meta), "predict")
        if predictions.ndim != 1 or predictions.size != X.shape[0]:
            raise Error("ValueError: expected one final prediction per row")
        var codes = _class_codes(predictions, self._class_count())
        ref encoding = self._encoding.value()
        comptime if Self.string_labels:
            return rebind_var[Self.Prediction](rebind[StringEncoding](encoding).decode(codes))
        else:
            return rebind_var[Self.Prediction](rebind[NumericEncoding[Self.label_dtype]](encoding).decode(codes))

    def has_predict_proba(self) raises -> Bool where conforms_to(Self.Final, ProbabilityPredictor):
        if self._final:
            ref final = self._final.value()
            return _has_probability(final)
        if self._params.final_estimator:
            ref config = self._params.final_estimator.value()
            return _has_probability(config)
        return Self.Final == LogisticRegression[]

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(Self.Final, ProbabilityPredictor):
        var meta = self.transform(X)
        var result = _member_probabilities(self._final.value(), rebind[Self.Final.Input](meta))
        _ = Self._width(result, X.shape[0], "predict_proba", self._class_count())
        return result^

    def decision_function(self, X: Self.Input) raises -> Self.Decision where conforms_to(Self.Final, DecisionFunction):
        var meta = self.transform(X)
        return self._final.value().decision_function(rebind[Self.Final.Input](meta))

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        var prediction = self.predict(X)
        comptime if Self.string_labels:
            return accuracy_score(
                rebind[StringTarget](y), rebind[StringTarget](prediction), sample_weight=sample_weight,
            )
        else:
            return accuracy_score(
                rebind[NDArray[Self.label_dtype]](y), rebind[NDArray[Self.label_dtype]](prediction),
                sample_weight=sample_weight,
            )
