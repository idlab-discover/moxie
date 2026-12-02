"""Dense single-output adapter for the adopted native decision-tree classifier."""
import numojo as nm
from moxie.base import ClassifierMixin, LogProbabilityPredictor, WeightedSupervisedEstimator
from moxie.tree import DecisionTreeClassifier
from moxie.utils.multiclass import StringTarget
from ._model_importance import SelectionClassLabels
from moxie.utils.validation import not_fitted_error


struct DecisionTreeClassifierImportance[
    dt: DType = DType.float64,
    label_dtype: DType = DType.int64,
    string_labels: Bool = False,
    model_feature_dtype: DType = DType.float32,
](SelectionClassLabels, ClassifierMixin, LogProbabilityPredictor, WeightedSupervisedEstimator):
    comptime dtype = Self.dt
    comptime selection_importance_dtype = DType.float64
    comptime Model = DecisionTreeClassifier[Self.label_dtype, Self.string_labels, Self.model_feature_dtype]
    comptime Input = nm.NDArray[Self.dtype]
    comptime Target = Self.Model.Target
    comptime Prediction = Self.Target
    comptime SampleWeight = Self.Input
    comptime Probabilities = nm.NDArray[DType.float64]
    comptime Classes = Self.Model.ClassLabels
    comptime Params = Self.Model.Params
    var model: Self.Model

    def __init__(out self, var model: Self.Model):
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        comptime assert Self.model_feature_dtype == Self.dtype or Self.model_feature_dtype == DType.float32, (
            "use the selector feature dtype or the default Float32 tree"
        )
        self.model = model^

    def __init__(out self, *, copy: Self):
        self.model = copy.model.copy()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.model.get_params(deep)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        _ = self.model.set_params(params)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self.model.__sklearn_clone__())

    def __sklearn_is_fitted__(self) -> Bool:
        return self.model.__sklearn_is_fitted__()

    def _single_output(self) raises:
        if not self.__sklearn_is_fitted__():
            raise not_fitted_error[Self.Model]()
        if self.model.n_outputs_ != 1:
            raise Error("ValueError: selection adapter requires a single-output classifier")

    @staticmethod
    def _features(X: Self.Input) raises -> Self.Model.Input:
        comptime if Self.dtype == Self.model_feature_dtype:
            ref features = rebind[Self.Model.Input](X)
            return features.view_with_layout(features.shape, features.strides, features.offset)
        else:
            return rebind_var[Self.Model.Input](X.contiguous().astype[DType.float32]())

    def fit_selection(mut self, X: Self.Input, y: Optional[Self.Target], sample_weight: Optional[Self.Input]) raises:
        if not y:
            raise Error("ValueError: DecisionTreeClassifier requires y")
        comptime if Self.string_labels:
            if rebind[StringTarget](y.value()).rank() != 1:
                raise Error("ValueError: selection adapter requires rank-one y")
        else:
            if rebind[nm.NDArray[Self.label_dtype]](y.value()).ndim != 1:
                raise Error("ValueError: selection adapter requires rank-one y")
        var weights: Optional[nm.NDArray[DType.float64]] = None
        if sample_weight:
            weights = sample_weight.value().contiguous().astype[DType.float64]()
        _ = self.model.fit(Self._features(X), y.value(), weights)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target) raises -> ref[self] Self:
        self.fit_selection(X, y.copy(), None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *, ref[sample_weight_origin] sample_weight: Self.SampleWeight) raises -> ref[self] Self:
        self.fit_selection(X, y.copy(), sample_weight.copy())
        return self

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        self._single_output()
        return self.model.predict(Self._features(X))

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        self._single_output()
        return self.model.predict_proba(Self._features(X))[0].copy()

    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities:
        self._single_output()
        return self.model.predict_log_proba(Self._features(X))[0].copy()

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        self._single_output()
        var weights: Optional[nm.NDArray[DType.float64]] = None
        if sample_weight:
            weights = sample_weight.value().contiguous().astype[DType.float64]()
        return self.model.score(Self._features(X), y, weights)

    def classes_(self) raises -> Self.Classes:
        self._single_output()
        return self.model.classes_[0].copy()

    def n_features(self) raises -> Int:
        self._single_output()
        return self.model.n_features_in_

    def selection_importances(self, getter: String = "auto") raises -> nm.NDArray[DType.float64]:
        if getter != "auto" and getter != "feature_importances_":
            raise Error("ValueError: unsupported importance_getter; use a typed estimator adapter")
        self._single_output()
        return self.model.get_feature_importances()

    def feature_importances(self) raises -> Self.Input:
        var importances = self.selection_importances()
        comptime if Self.dtype == DType.float64:
            return rebind_var[Self.Input](importances^)
        else:
            return importances.astype[Self.dtype]()

    def uses_l1_threshold(self) -> Bool:
        return False

    def allows_nan(self) -> Bool:
        """Dense decision-tree classifiers support missing feature values."""
        return True
