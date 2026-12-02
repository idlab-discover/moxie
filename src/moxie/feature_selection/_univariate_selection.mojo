"""Typed dense univariate selectors; sklearn names and threshold semantics."""
import numojo as nm
from std.utils import Variant
from moxie.utils.validation import FeatureNamesOut
from moxie.utils.multiclass import StringTarget
from moxie.base import ConfigurableTransformOutput, FitTransformer, LabeledTransformer
from moxie.compose._table import ColumnTable
from moxie.warnings import FitWarning
from moxie.feature_selection._base import UnsupervisedSelector
from moxie.feature_selection._selection import SelectionState, SupportResult, optional_names
from moxie.feature_selection._selector_mixin import validate_selector_input
from moxie.feature_selection._contracts import ScoreResult, UnivariateScorer
from moxie.feature_selection._univariate_policy import UnivariatePolicy
from moxie.feature_selection._univariate_scores import chi2, f_classif, f_oneway, f_regression, r_regression

trait ConfiguredScorer(UnivariateScorer, Copyable, Movable):
    """Native callable configuration; clone_config must discard learned state."""
    def __init__(out self):
        ...
    def clone_config(self) -> Self:
        ...

def _int_list_target(values: List[Int]) raises -> nm.NDArray[DType.int64]:
    var target = nm.zeros[DType.int64](nm.Shape(len(values)))
    for i in range(len(values)):
        target.unsafe_set(i, Int64(values[i]))
    return target^

struct BuiltinScorer[dt: DType = DType.float64, target_dt: DType = dt, target_type: Copyable = nm.NDArray[target_dt]](ConfiguredScorer):
    comptime dtype = Self.dt
    comptime score_dtype = DType.float64
    comptime Target = Self.target_type
    var name: String
    var center: Bool
    var force_finite: Bool

    def __init__(out self):
        self.name = "f_classif"
        self.center = True
        self.force_finite = True

    def __init__(out self, name: String, *, center: Bool = True, force_finite: Bool = True):
        self.name = name
        self.center = center
        self.force_finite = force_finite

    def clone_config(self) -> Self:
        return Self(self.name, center=self.center, force_finite=self.force_finite)

    def score(self, x: nm.NDArray[Self.dtype], y: Optional[Self.Target]) raises -> ScoreResult[Self.score_dtype]:
        comptime assert (
            Self.Target == StringTarget
            or Self.Target == List[String]
            or Self.Target == List[Int]
            or Self.Target == nm.NDArray[Self.target_dt]
            or Self.Target == List[Scalar[Self.target_dt]]
        ), "Built-in scorer targets must be StringTarget, an NDArray, or a supported list"
        if not y:
            raise Error("ValueError: selected scorer requires y")
        ref target = y.value()
        comptime if Self.Target == StringTarget:
            return self._score_strings(x, rebind[StringTarget](target))
        elif Self.Target == List[String]:
            return self._score_strings(x, StringTarget(rebind[List[String]](target)))
        elif Self.Target == List[Int]:
            return self._score_numeric(x, _int_list_target(rebind[List[Int]](target)))
        elif Self.Target == List[Scalar[Self.target_dt]]:
            ref labels = rebind[List[Scalar[Self.target_dt]]](target)
            return self._score_numeric(x, nm.array[Self.target_dt](labels, [len(labels)]))
        else:
            return self._score_numeric(x, rebind[nm.NDArray[Self.target_dt]](target))

    def _score_strings(
        self, x: nm.NDArray[Self.dtype], y: StringTarget,
    ) raises -> ScoreResult[Self.score_dtype]:
        if self.name == "f_classif":
            return f_classif(x, y)
        if self.name == "chi2":
            return chi2(x, y)
        raise Error("ValueError: string targets require a classification scorer")

    def _score_numeric[target_dtype: DType](
        self, x: nm.NDArray[Self.dtype], y: nm.NDArray[target_dtype],
    ) raises -> ScoreResult[Self.score_dtype]:
        if self.name == "f_classif":
            return f_classif(x, y)
        if self.name == "chi2":
            return chi2(x, y)
        if self.name == "r_regression":
            var values = r_regression(x, y, center=self.center, force_finite=self.force_finite)
            return ScoreResult[Self.score_dtype](values^)
        if self.name == "f_regression":
            return f_regression(x, y, center=self.center, force_finite=self.force_finite)
        raise Error("ValueError: unknown built-in scorer")

comptime SelectionParameter = Variant[Int, Float64, String]

def _policy[dt: DType](mode: String, parameter: SelectionParameter) raises -> UnivariatePolicy[dt]:
    if parameter.isa[String]():
        if parameter[String] != "all":
            raise Error("ValueError: only the string all is supported")
        return UnivariatePolicy[dt](mode, 0, True)
    if parameter.isa[Int]():
        return UnivariatePolicy[dt](mode, Float64(parameter[Int]))
    return UnivariatePolicy[dt](mode, parameter[Float64])

def _k_best_warnings(mode: String, parameter: SelectionParameter, width: Int) -> List[FitWarning]:
    var warnings = List[FitWarning]()
    if mode == "k_best" and not parameter.isa[String]():
        var integer = parameter.isa[Int]()
        var exceeds_width = parameter[Int] > width if integer else parameter[Float64] > Float64(width)
        if exceeds_width:
            var requested = String(parameter[Int]) if integer else String(parameter[Float64])
            warnings.append(FitWarning(
                "UserWarning",
                String(t"k={requested} is greater than n_features={width}. All the features will be returned."),
            ))
    return warnings^


def _set_table_output(transform: Optional[String], mut table_output: Bool) raises:
    if transform:
        ref mode = transform.value()
        if mode != "default" and mode != "table":
            raise Error("ValueError: univariate selector output must be 'default' or 'table'")
        table_output = mode == "table"


@fieldwise_init
struct SelectorParams[S: ConfiguredScorer & Deinitable](Copyable, Movable):
    var score_func: Self.S
    var mode: String
    var param: SelectionParameter

struct _FilterState[dt: DType](Copyable, Movable, Defaultable):
    """Scores plus fitted input metadata; checks raise for selector type `E`."""
    var selection: SelectionState
    var result: Optional[ScoreResult[Self.dt]]

    def commit(
        mut self,
        var result: ScoreResult[Self.dt],
        features: Int,
        names: List[String],
        var warnings: List[FitWarning] = List[FitWarning](),
    ) raises -> List[FitWarning]:
        if result.scores.shape[0] != features:
            raise Error("ValueError: scorer returned wrong feature count")
        var mask = List[Bool]()
        for _ in range(features):
            mask.append(True)
        for warning in result.warnings:
            warnings.append(warning.copy())
        self.selection.commit(mask, names)
        self.result = result^
        return warnings^

    def selected[E: AnyType](self, policy: UnivariatePolicy[Self.dt]) raises -> SelectionState:
        self.selection.check[E]()
        var p: Optional[nm.NDArray[Self.dt]] = None
        if self.result.value().pvalues:
            p = self.result.value().pvalues.value().copy()
        var result = ScoreResult[Self.dt](self.result.value().scores.copy(), p^)
        var selected = self.selection.copy()
        selected.commit(policy.select(result), self.selection.names())
        return selected^

    def check_table_names[dtype: DType, //, E: AnyType](self, X: ColumnTable[dtype]) raises:
        self.selection.fitted.check_feature_names[E](optional_names(X.schema().names))

    def transform_table[dtype: DType, //, E: AnyType](
        self, X: nm.NDArray[dtype], policy: UnivariatePolicy[Self.dt],
    ) raises -> ColumnTable[dtype]:
        validate_selector_input[E](X)
        var selection = self.selected[E](policy)
        return ColumnTable[dtype](selection.transform[E](X), selection.get_feature_names_out[E]())

    def feature_names_out[E: AnyType](
        self,
        policy: UnivariatePolicy[Self.dt],
        input_features: Optional[List[String]],
    ) raises -> List[String]:
        return self.selected[E](policy).get_feature_names_out[E](input_features)

struct SelectKBest[S: ConfiguredScorer & Deinitable = BuiltinScorer[DType.float64]](
    UnsupervisedSelector, FitTransformer, Copyable, FeatureNamesOut,
    LabeledTransformer, ConfigurableTransformOutput,
):
    comptime Input = nm.NDArray[Self.S.dtype]
    comptime Target = Self.S.Target
    comptime Transformed = Self.Input
    comptime LabeledOutput = ColumnTable[Self.S.dtype]
    comptime TransformOutput = Variant[Self.Transformed, Self.LabeledOutput]
    comptime Support = SupportResult
    comptime Params = SelectorParams[Self.S]
    var score_func: Self.S
    var k: SelectionParameter
    var fit_warnings: List[FitWarning]
    var _state: _FilterState[Self.S.score_dtype]
    var _table_output: Bool

    def __init__(out self, var score_func: Self.S = Self.S(), *, k: SelectionParameter = SelectionParameter(10)):
        self.score_func = score_func^
        self.k = k.copy()
        self.fit_warnings = List[FitWarning]()
        self._state = _FilterState[Self.S.score_dtype]()
        self._table_output = False

    def _policy(self) raises -> UnivariatePolicy[Self.S.score_dtype]:
        return _policy[Self.S.score_dtype]("k_best", self.k.copy())

    def fit[origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None) raises -> ref[self] Self:
        self.fit_named(X, y, List[String]())
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        self.fit_named(X.values(), y, X.schema().names)
        return self

    def fit_named(mut self, X: Self.Input, y: Optional[Self.Target], names: List[String]) raises:
        validate_selector_input[Self](X)
        self._policy().validate()
        var warnings = _k_best_warnings("k_best", self.k, X.shape[1])
        var result = self.score_func.score(X, y)
        self.fit_warnings = self._state.commit(result^, X.shape[1], names, warnings^)

    def get_support(self, indices: Bool = False) raises -> Self.Support:
        return self._state.selected[Self](self._policy()).get_support[Self](indices)

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        validate_selector_input[Self](X)
        return self._state.selected[Self](self._policy()).transform[Self](X)

    def inverse_transform(self, X: Self.Transformed) raises -> Self.Input:
        var selected = self._state.selected[Self](self._policy())
        validate_selector_input[Self](X)
        return selected.inverse_transform[Self](X)

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        _set_table_output(transform, self._table_output)
        return self

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        return self._state.transform_table[Self](X, self._policy())

    def transform_table(self, X: Self.LabeledOutput) raises -> Self.LabeledOutput:
        self._state.check_table_names[Self](X)
        return self.transform_table(X.values())

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X)

    def fit_transform_table(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X.values())

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(self.transform_table(X))
        return Self.TransformOutput(self.transform(X))

    def transform_output(self, X: Self.LabeledOutput) raises -> Self.TransformOutput:
        self._state.check_table_names[Self](X)
        return self.transform_output(X.values())

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X)

    def fit_transform_output(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X.values())

    def get_feature_names_out(self, input_features: List[String]) raises -> List[String]:
        return self._state.selected[Self](self._policy()).get_feature_names_out[Self](input_features)

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        return self._state.feature_names_out[Self](self._policy(), input_features)

    def scores_(self) raises -> nm.NDArray[Self.S.score_dtype]:
        self._state.selection.check[Self]()
        return self._state.result.value().scores.copy()

    def pvalues_(self) raises -> Optional[nm.NDArray[Self.S.score_dtype]]:
        self._state.selection.check[Self]()
        if self._state.result.value().pvalues:
            return self._state.result.value().pvalues.value().copy()
        return None

    def n_features_in_(self) raises -> Int:
        return self._state.selection.n_features[Self]()

    def feature_names_in_(self) raises -> List[String]:
        return self._state.selection.feature_names_in[Self]()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.score_func.clone_config(), "k_best", self.k.copy())

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        var policy = _policy[Self.S.score_dtype](params.mode, params.param)
        policy.validate()
        if params.mode != "k_best":
            raise Error("ValueError: selector mode is fixed")
        self.score_func = params.score_func.clone_config()
        self.k = params.param.copy()
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, k: SelectionParameter) raises -> ref[self] Self:
        var params = self.get_params()
        params.param = k.copy()
        _ = self.set_params(params)
        return self

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(self.score_func.clone_config(), k=self.k.copy())
        cloned._table_output = self._table_output
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.selection.is_fitted()

struct SelectPercentile[S: ConfiguredScorer & Deinitable = BuiltinScorer[DType.float64]](
    UnsupervisedSelector, FitTransformer, Copyable, FeatureNamesOut,
    LabeledTransformer, ConfigurableTransformOutput,
):
    comptime Input = nm.NDArray[Self.S.dtype]
    comptime Target = Self.S.Target
    comptime Transformed = Self.Input
    comptime LabeledOutput = ColumnTable[Self.S.dtype]
    comptime TransformOutput = Variant[Self.Transformed, Self.LabeledOutput]
    comptime Support = SupportResult
    comptime Params = SelectorParams[Self.S]
    var score_func: Self.S
    var percentile: Float64
    var fit_warnings: List[FitWarning]
    var _state: _FilterState[Self.S.score_dtype]
    var _table_output: Bool

    def __init__(out self, var score_func: Self.S = Self.S(), *, percentile: Float64 = 10):
        self.score_func = score_func^
        self.percentile = percentile
        self.fit_warnings = List[FitWarning]()
        self._state = _FilterState[Self.S.score_dtype]()
        self._table_output = False

    def _policy(self) raises -> UnivariatePolicy[Self.S.score_dtype]:
        return _policy[Self.S.score_dtype]("percentile", SelectionParameter(self.percentile))

    def fit[origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None) raises -> ref[self] Self:
        self.fit_named(X, y, List[String]())
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        self.fit_named(X.values(), y, X.schema().names)
        return self

    def fit_named(mut self, X: Self.Input, y: Optional[Self.Target], names: List[String]) raises:
        validate_selector_input[Self](X)
        self._policy().validate()
        var result = self.score_func.score(X, y)
        self.fit_warnings = self._state.commit(result^, X.shape[1], names)

    def get_support(self, indices: Bool = False) raises -> Self.Support:
        return self._state.selected[Self](self._policy()).get_support[Self](indices)

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        validate_selector_input[Self](X)
        return self._state.selected[Self](self._policy()).transform[Self](X)

    def inverse_transform(self, X: Self.Transformed) raises -> Self.Input:
        var selected = self._state.selected[Self](self._policy())
        validate_selector_input[Self](X)
        return selected.inverse_transform[Self](X)

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        _set_table_output(transform, self._table_output)
        return self

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        return self._state.transform_table[Self](X, self._policy())

    def transform_table(self, X: Self.LabeledOutput) raises -> Self.LabeledOutput:
        self._state.check_table_names[Self](X)
        return self.transform_table(X.values())

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X)

    def fit_transform_table(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X.values())

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(self.transform_table(X))
        return Self.TransformOutput(self.transform(X))

    def transform_output(self, X: Self.LabeledOutput) raises -> Self.TransformOutput:
        self._state.check_table_names[Self](X)
        return self.transform_output(X.values())

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X)

    def fit_transform_output(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X.values())

    def get_feature_names_out(self, input_features: List[String]) raises -> List[String]:
        return self._state.selected[Self](self._policy()).get_feature_names_out[Self](input_features)

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        return self._state.feature_names_out[Self](self._policy(), input_features)

    def scores_(self) raises -> nm.NDArray[Self.S.score_dtype]:
        self._state.selection.check[Self]()
        return self._state.result.value().scores.copy()

    def pvalues_(self) raises -> Optional[nm.NDArray[Self.S.score_dtype]]:
        self._state.selection.check[Self]()
        if self._state.result.value().pvalues:
            return self._state.result.value().pvalues.value().copy()
        return None

    def n_features_in_(self) raises -> Int:
        return self._state.selection.n_features[Self]()

    def feature_names_in_(self) raises -> List[String]:
        return self._state.selection.feature_names_in[Self]()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.score_func.clone_config(), "percentile", SelectionParameter(self.percentile))

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        var policy = _policy[Self.S.score_dtype](params.mode, params.param)
        policy.validate()
        if params.mode != "percentile":
            raise Error("ValueError: selector mode is fixed")
        self.score_func = params.score_func.clone_config()
        self.percentile = policy.param
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, percentile: Float64) raises -> ref[self] Self:
        var params = self.get_params()
        params.param = SelectionParameter(percentile)
        _ = self.set_params(params)
        return self

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(self.score_func.clone_config(), percentile=self.percentile)
        cloned._table_output = self._table_output
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.selection.is_fitted()

struct SelectFpr[S: ConfiguredScorer & Deinitable = BuiltinScorer[DType.float64]](
    UnsupervisedSelector, FitTransformer, Copyable, FeatureNamesOut,
    LabeledTransformer, ConfigurableTransformOutput,
):
    comptime Input = nm.NDArray[Self.S.dtype]
    comptime Target = Self.S.Target
    comptime Transformed = Self.Input
    comptime LabeledOutput = ColumnTable[Self.S.dtype]
    comptime TransformOutput = Variant[Self.Transformed, Self.LabeledOutput]
    comptime Support = SupportResult
    comptime Params = SelectorParams[Self.S]
    var score_func: Self.S
    var alpha: Float64
    var fit_warnings: List[FitWarning]
    var _state: _FilterState[Self.S.score_dtype]
    var _table_output: Bool

    def __init__(out self, var score_func: Self.S = Self.S(), *, alpha: Float64 = 0.05):
        self.score_func = score_func^
        self.alpha = alpha
        self.fit_warnings = List[FitWarning]()
        self._state = _FilterState[Self.S.score_dtype]()
        self._table_output = False

    def _policy(self) raises -> UnivariatePolicy[Self.S.score_dtype]:
        return _policy[Self.S.score_dtype]("fpr", SelectionParameter(self.alpha))

    def fit[origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None) raises -> ref[self] Self:
        self.fit_named(X, y, List[String]())
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        self.fit_named(X.values(), y, X.schema().names)
        return self

    def fit_named(mut self, X: Self.Input, y: Optional[Self.Target], names: List[String]) raises:
        validate_selector_input[Self](X)
        self._policy().validate()
        var result = self.score_func.score(X, y)
        self.fit_warnings = self._state.commit(result^, X.shape[1], names)

    def get_support(self, indices: Bool = False) raises -> Self.Support:
        return self._state.selected[Self](self._policy()).get_support[Self](indices)

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        validate_selector_input[Self](X)
        return self._state.selected[Self](self._policy()).transform[Self](X)

    def inverse_transform(self, X: Self.Transformed) raises -> Self.Input:
        var selected = self._state.selected[Self](self._policy())
        validate_selector_input[Self](X)
        return selected.inverse_transform[Self](X)

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        _set_table_output(transform, self._table_output)
        return self

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        return self._state.transform_table[Self](X, self._policy())

    def transform_table(self, X: Self.LabeledOutput) raises -> Self.LabeledOutput:
        self._state.check_table_names[Self](X)
        return self.transform_table(X.values())

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X)

    def fit_transform_table(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X.values())

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(self.transform_table(X))
        return Self.TransformOutput(self.transform(X))

    def transform_output(self, X: Self.LabeledOutput) raises -> Self.TransformOutput:
        self._state.check_table_names[Self](X)
        return self.transform_output(X.values())

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X)

    def fit_transform_output(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X.values())

    def get_feature_names_out(self, input_features: List[String]) raises -> List[String]:
        return self._state.selected[Self](self._policy()).get_feature_names_out[Self](input_features)

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        return self._state.feature_names_out[Self](self._policy(), input_features)

    def scores_(self) raises -> nm.NDArray[Self.S.score_dtype]:
        self._state.selection.check[Self]()
        return self._state.result.value().scores.copy()

    def pvalues_(self) raises -> Optional[nm.NDArray[Self.S.score_dtype]]:
        self._state.selection.check[Self]()
        if self._state.result.value().pvalues:
            return self._state.result.value().pvalues.value().copy()
        return None

    def n_features_in_(self) raises -> Int:
        return self._state.selection.n_features[Self]()

    def feature_names_in_(self) raises -> List[String]:
        return self._state.selection.feature_names_in[Self]()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.score_func.clone_config(), "fpr", SelectionParameter(self.alpha))

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        var policy = _policy[Self.S.score_dtype](params.mode, params.param)
        policy.validate()
        if params.mode != "fpr":
            raise Error("ValueError: selector mode is fixed")
        self.score_func = params.score_func.clone_config()
        self.alpha = policy.param
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, alpha: Float64) raises -> ref[self] Self:
        var params = self.get_params()
        params.param = SelectionParameter(alpha)
        _ = self.set_params(params)
        return self

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(self.score_func.clone_config(), alpha=self.alpha)
        cloned._table_output = self._table_output
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.selection.is_fitted()

struct SelectFdr[S: ConfiguredScorer & Deinitable = BuiltinScorer[DType.float64]](
    UnsupervisedSelector, FitTransformer, Copyable, FeatureNamesOut,
    LabeledTransformer, ConfigurableTransformOutput,
):
    comptime Input = nm.NDArray[Self.S.dtype]
    comptime Target = Self.S.Target
    comptime Transformed = Self.Input
    comptime LabeledOutput = ColumnTable[Self.S.dtype]
    comptime TransformOutput = Variant[Self.Transformed, Self.LabeledOutput]
    comptime Support = SupportResult
    comptime Params = SelectorParams[Self.S]
    var score_func: Self.S
    var alpha: Float64
    var fit_warnings: List[FitWarning]
    var _state: _FilterState[Self.S.score_dtype]
    var _table_output: Bool

    def __init__(out self, var score_func: Self.S = Self.S(), *, alpha: Float64 = 0.05):
        self.score_func = score_func^
        self.alpha = alpha
        self.fit_warnings = List[FitWarning]()
        self._state = _FilterState[Self.S.score_dtype]()
        self._table_output = False

    def _policy(self) raises -> UnivariatePolicy[Self.S.score_dtype]:
        return _policy[Self.S.score_dtype]("fdr", SelectionParameter(self.alpha))

    def fit[origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None) raises -> ref[self] Self:
        self.fit_named(X, y, List[String]())
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        self.fit_named(X.values(), y, X.schema().names)
        return self

    def fit_named(mut self, X: Self.Input, y: Optional[Self.Target], names: List[String]) raises:
        validate_selector_input[Self](X)
        self._policy().validate()
        var result = self.score_func.score(X, y)
        self.fit_warnings = self._state.commit(result^, X.shape[1], names)

    def get_support(self, indices: Bool = False) raises -> Self.Support:
        return self._state.selected[Self](self._policy()).get_support[Self](indices)

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        validate_selector_input[Self](X)
        return self._state.selected[Self](self._policy()).transform[Self](X)

    def inverse_transform(self, X: Self.Transformed) raises -> Self.Input:
        var selected = self._state.selected[Self](self._policy())
        validate_selector_input[Self](X)
        return selected.inverse_transform[Self](X)

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        _set_table_output(transform, self._table_output)
        return self

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        return self._state.transform_table[Self](X, self._policy())

    def transform_table(self, X: Self.LabeledOutput) raises -> Self.LabeledOutput:
        self._state.check_table_names[Self](X)
        return self.transform_table(X.values())

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X)

    def fit_transform_table(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X.values())

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(self.transform_table(X))
        return Self.TransformOutput(self.transform(X))

    def transform_output(self, X: Self.LabeledOutput) raises -> Self.TransformOutput:
        self._state.check_table_names[Self](X)
        return self.transform_output(X.values())

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X)

    def fit_transform_output(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X.values())

    def get_feature_names_out(self, input_features: List[String]) raises -> List[String]:
        return self._state.selected[Self](self._policy()).get_feature_names_out[Self](input_features)

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        return self._state.feature_names_out[Self](self._policy(), input_features)

    def scores_(self) raises -> nm.NDArray[Self.S.score_dtype]:
        self._state.selection.check[Self]()
        return self._state.result.value().scores.copy()

    def pvalues_(self) raises -> Optional[nm.NDArray[Self.S.score_dtype]]:
        self._state.selection.check[Self]()
        if self._state.result.value().pvalues:
            return self._state.result.value().pvalues.value().copy()
        return None

    def n_features_in_(self) raises -> Int:
        return self._state.selection.n_features[Self]()

    def feature_names_in_(self) raises -> List[String]:
        return self._state.selection.feature_names_in[Self]()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.score_func.clone_config(), "fdr", SelectionParameter(self.alpha))

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        var policy = _policy[Self.S.score_dtype](params.mode, params.param)
        policy.validate()
        if params.mode != "fdr":
            raise Error("ValueError: selector mode is fixed")
        self.score_func = params.score_func.clone_config()
        self.alpha = policy.param
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, alpha: Float64) raises -> ref[self] Self:
        var params = self.get_params()
        params.param = SelectionParameter(alpha)
        _ = self.set_params(params)
        return self

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(self.score_func.clone_config(), alpha=self.alpha)
        cloned._table_output = self._table_output
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.selection.is_fitted()

struct SelectFwe[S: ConfiguredScorer & Deinitable = BuiltinScorer[DType.float64]](
    UnsupervisedSelector, FitTransformer, Copyable, FeatureNamesOut,
    LabeledTransformer, ConfigurableTransformOutput,
):
    comptime Input = nm.NDArray[Self.S.dtype]
    comptime Target = Self.S.Target
    comptime Transformed = Self.Input
    comptime LabeledOutput = ColumnTable[Self.S.dtype]
    comptime TransformOutput = Variant[Self.Transformed, Self.LabeledOutput]
    comptime Support = SupportResult
    comptime Params = SelectorParams[Self.S]
    var score_func: Self.S
    var alpha: Float64
    var fit_warnings: List[FitWarning]
    var _state: _FilterState[Self.S.score_dtype]
    var _table_output: Bool

    def __init__(out self, var score_func: Self.S = Self.S(), *, alpha: Float64 = 0.05):
        self.score_func = score_func^
        self.alpha = alpha
        self.fit_warnings = List[FitWarning]()
        self._state = _FilterState[Self.S.score_dtype]()
        self._table_output = False

    def _policy(self) raises -> UnivariatePolicy[Self.S.score_dtype]:
        return _policy[Self.S.score_dtype]("fwe", SelectionParameter(self.alpha))

    def fit[origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None) raises -> ref[self] Self:
        self.fit_named(X, y, List[String]())
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        self.fit_named(X.values(), y, X.schema().names)
        return self

    def fit_named(mut self, X: Self.Input, y: Optional[Self.Target], names: List[String]) raises:
        validate_selector_input[Self](X)
        self._policy().validate()
        var result = self.score_func.score(X, y)
        self.fit_warnings = self._state.commit(result^, X.shape[1], names)

    def get_support(self, indices: Bool = False) raises -> Self.Support:
        return self._state.selected[Self](self._policy()).get_support[Self](indices)

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        validate_selector_input[Self](X)
        return self._state.selected[Self](self._policy()).transform[Self](X)

    def inverse_transform(self, X: Self.Transformed) raises -> Self.Input:
        var selected = self._state.selected[Self](self._policy())
        validate_selector_input[Self](X)
        return selected.inverse_transform[Self](X)

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        _set_table_output(transform, self._table_output)
        return self

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        return self._state.transform_table[Self](X, self._policy())

    def transform_table(self, X: Self.LabeledOutput) raises -> Self.LabeledOutput:
        self._state.check_table_names[Self](X)
        return self.transform_table(X.values())

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X)

    def fit_transform_table(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X.values())

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(self.transform_table(X))
        return Self.TransformOutput(self.transform(X))

    def transform_output(self, X: Self.LabeledOutput) raises -> Self.TransformOutput:
        self._state.check_table_names[Self](X)
        return self.transform_output(X.values())

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X)

    def fit_transform_output(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X.values())

    def get_feature_names_out(self, input_features: List[String]) raises -> List[String]:
        return self._state.selected[Self](self._policy()).get_feature_names_out[Self](input_features)

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        return self._state.feature_names_out[Self](self._policy(), input_features)

    def scores_(self) raises -> nm.NDArray[Self.S.score_dtype]:
        self._state.selection.check[Self]()
        return self._state.result.value().scores.copy()

    def pvalues_(self) raises -> Optional[nm.NDArray[Self.S.score_dtype]]:
        self._state.selection.check[Self]()
        if self._state.result.value().pvalues:
            return self._state.result.value().pvalues.value().copy()
        return None

    def n_features_in_(self) raises -> Int:
        return self._state.selection.n_features[Self]()

    def feature_names_in_(self) raises -> List[String]:
        return self._state.selection.feature_names_in[Self]()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.score_func.clone_config(), "fwe", SelectionParameter(self.alpha))

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        var policy = _policy[Self.S.score_dtype](params.mode, params.param)
        policy.validate()
        if params.mode != "fwe":
            raise Error("ValueError: selector mode is fixed")
        self.score_func = params.score_func.clone_config()
        self.alpha = policy.param
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, alpha: Float64) raises -> ref[self] Self:
        var params = self.get_params()
        params.param = SelectionParameter(alpha)
        _ = self.set_params(params)
        return self

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(self.score_func.clone_config(), alpha=self.alpha)
        cloned._table_output = self._table_output
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.selection.is_fitted()

struct GenericUnivariateSelect[S: ConfiguredScorer & Deinitable = BuiltinScorer[DType.float64]](
    UnsupervisedSelector, FitTransformer, Copyable, FeatureNamesOut,
    LabeledTransformer, ConfigurableTransformOutput,
):
    comptime Input = nm.NDArray[Self.S.dtype]
    comptime Target = Self.S.Target
    comptime Transformed = Self.Input
    comptime LabeledOutput = ColumnTable[Self.S.dtype]
    comptime TransformOutput = Variant[Self.Transformed, Self.LabeledOutput]
    comptime Support = SupportResult
    comptime Params = SelectorParams[Self.S]
    var score_func: Self.S
    var param: SelectionParameter
    var mode: String
    var fit_warnings: List[FitWarning]
    var _state: _FilterState[Self.S.score_dtype]
    var _table_output: Bool

    def __init__(out self, var score_func: Self.S = Self.S(), *, param: SelectionParameter = SelectionParameter(Float64(1e-5)), mode: String = "percentile"):
        self.score_func = score_func^
        self.param = param.copy()
        self.mode = mode
        self.fit_warnings = List[FitWarning]()
        self._state = _FilterState[Self.S.score_dtype]()
        self._table_output = False

    def _policy(self) raises -> UnivariatePolicy[Self.S.score_dtype]:
        return _policy[Self.S.score_dtype](self.mode, self.param.copy())

    def fit[origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None) raises -> ref[self] Self:
        self.fit_named(X, y, List[String]())
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        self.fit_named(X.values(), y, X.schema().names)
        return self

    def fit_named(mut self, X: Self.Input, y: Optional[Self.Target], names: List[String]) raises:
        validate_selector_input[Self](X)
        self._policy().validate()
        var warnings = _k_best_warnings(self.mode, self.param, X.shape[1])
        var result = self.score_func.score(X, y)
        self.fit_warnings = self._state.commit(result^, X.shape[1], names, warnings^)

    def get_support(self, indices: Bool = False) raises -> Self.Support:
        return self._state.selected[Self](self._policy()).get_support[Self](indices)

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        validate_selector_input[Self](X)
        return self._state.selected[Self](self._policy()).transform[Self](X)

    def inverse_transform(self, X: Self.Transformed) raises -> Self.Input:
        var selected = self._state.selected[Self](self._policy())
        validate_selector_input[Self](X)
        return selected.inverse_transform[Self](X)

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        _set_table_output(transform, self._table_output)
        return self

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        return self._state.transform_table[Self](X, self._policy())

    def transform_table(self, X: Self.LabeledOutput) raises -> Self.LabeledOutput:
        self._state.check_table_names[Self](X)
        return self.transform_table(X.values())

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X)

    def fit_transform_table(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y)
        return self.transform_table(X.values())

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(self.transform_table(X))
        return Self.TransformOutput(self.transform(X))

    def transform_output(self, X: Self.LabeledOutput) raises -> Self.TransformOutput:
        self._state.check_table_names[Self](X)
        return self.transform_output(X.values())

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X)

    def fit_transform_output(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y)
        return self.transform_output(X.values())

    def get_feature_names_out(self, input_features: List[String]) raises -> List[String]:
        return self._state.selected[Self](self._policy()).get_feature_names_out[Self](input_features)

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        return self._state.feature_names_out[Self](self._policy(), input_features)

    def scores_(self) raises -> nm.NDArray[Self.S.score_dtype]:
        self._state.selection.check[Self]()
        return self._state.result.value().scores.copy()

    def pvalues_(self) raises -> Optional[nm.NDArray[Self.S.score_dtype]]:
        self._state.selection.check[Self]()
        if self._state.result.value().pvalues:
            return self._state.result.value().pvalues.value().copy()
        return None

    def n_features_in_(self) raises -> Int:
        return self._state.selection.n_features[Self]()

    def feature_names_in_(self) raises -> List[String]:
        return self._state.selection.feature_names_in[Self]()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.score_func.clone_config(), self.mode, self.param.copy())

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        var policy = _policy[Self.S.score_dtype](params.mode, params.param)
        policy.validate()
        self.mode = params.mode
        self.score_func = params.score_func.clone_config()
        self.param = params.param.copy()
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, param: SelectionParameter) raises -> ref[self] Self:
        var params = self.get_params()
        params.param = param.copy()
        _ = self.set_params(params)
        return self

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(self.score_func.clone_config(), param=self.param.copy(), mode=self.mode)
        cloned._table_output = self._table_output
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.selection.is_fitted()
