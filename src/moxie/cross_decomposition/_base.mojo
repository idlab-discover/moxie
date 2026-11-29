"""Capabilities shared by the dense cross-decomposition estimators."""
from std.utils import Variant
from numojo import NDArray
from moxie._feature_metadata import EstimatorClassName, FeatureNamesOut, InputFeatureCount
from moxie.base import RegressorMixin, SupervisedEstimator, TransformerMixin, UnsupervisedEstimator, clone
from moxie.compose._table import ColumnTable
from moxie.cross_decomposition._contracts import Matrix, PairedScores
from moxie.metadata_routing import MetadataRequest, MutableTransformCopyRequestProvider


@fieldwise_init
struct PairedTableScores(Copyable, Movable):
    """An owned X score table and the corresponding dense Y scores."""

    var x_scores: ColumnTable[DType.float64]
    var y_scores: Matrix


def _as_table_scores(
    var scores: PairedScores, names: List[String]
) raises -> PairedTableScores:
    var x_table = ColumnTable[DType.float64](scores.x_scores, names)
    return PairedTableScores(x_table^, scores^._take_y_scores())


comptime _TransformOutput = Variant[Matrix, ColumnTable[DType.float64]]
comptime _PairedTransformOutput = Variant[PairedScores, PairedTableScores]


def _check_table_output(mode: String) raises -> Bool:
    if mode != "default" and mode != "table":
        raise Error(t"ValueError: transform output must be 'default' or 'table', got '{mode}'")
    return mode == "table"


def _selected_output[E: FeatureNamesOut](
    estimator: E, table_output: Bool, var scores: Matrix,
) raises -> _TransformOutput:
    if table_output:
        return _TransformOutput(ColumnTable(scores, estimator.get_feature_names_out()))
    return _TransformOutput(scores^)


def _selected_output[E: FeatureNamesOut](
    estimator: E, table_output: Bool, var scores: PairedScores,
) raises -> _PairedTransformOutput:
    if table_output:
        return _PairedTransformOutput(_as_table_scores(scores^, estimator.get_feature_names_out()))
    return _PairedTransformOutput(scores^)


def _mutable_table_workspace[dtype: DType](
    mut table: ColumnTable[dtype],
) raises -> NDArray[dtype]:
    """Share writable matrix storage, or gather individually stored columns."""
    try:
        return table.values().view()
    except:
        return table._numeric_input()


trait CrossDecompositionTransformer(SupervisedEstimator, TransformerMixin):
    comptime PairedTransform: Movable

    def transform(
        self, X: Self.Input, y: Self.Target
    ) raises -> Self.PairedTransform:
        ...


trait PLSPredictor(RegressorMixin):
    pass


@fieldwise_init
struct TableProjection[
    E: CrossDecompositionTransformer & EstimatorClassName & FeatureNamesOut
        & InputFeatureCount & Copyable & Deinitable,
](
    Copyable, TransformerMixin, UnsupervisedEstimator,
    EstimatorClassName, FeatureNamesOut, InputFeatureCount,
    MutableTransformCopyRequestProvider where conforms_to(E, MutableTransformCopyRequestProvider),
):
    """Expose the labeled X projection as a typed pipeline step."""

    comptime Input = Self.E.Input
    comptime Target = Self.E.Target
    comptime Transformed = ColumnTable[DType.float64]
    comptime Params = Self.E.Params

    var estimator: Self.E

    @staticmethod
    def name() -> String:
        return Self.E.name()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.estimator.get_params(deep)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _ = self.estimator.set_params(params)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(clone(self.estimator))

    def __sklearn_is_fitted__(self) -> Bool:
        return self.estimator.__sklearn_is_fitted__()

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        if not y:
            raise Error("ValueError: " + Self.name() + " requires y")
        _ = self.estimator.fit(X, y.value())
        return self

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        comptime assert Self.E.Transformed == Matrix, "TableProjection requires Float64 matrix scores"
        var scores = rebind_var[Matrix](self.estimator.transform(X))
        return ColumnTable(scores, self.get_feature_names_out())

    def get_transform_request(self) -> MetadataRequest["copy"] where conforms_to(
        Self.E, MutableTransformCopyRequestProvider
    ):
        """Return the wrapped estimator's transform copy request."""
        return self.estimator.get_transform_request()

    def transform(
        self, mut X: Self.Input, *, copy: Optional[Bool]
    ) raises -> Self.Transformed where conforms_to(Self.E, MutableTransformCopyRequestProvider):
        """Label the scores after applying the wrapped estimator's copy argument."""
        comptime assert Self.E.Transformed == Matrix, "TableProjection requires Float64 matrix scores"
        var scores = rebind_var[Matrix](self.estimator.transform(X, copy=copy))
        return ColumnTable(scores, self.get_feature_names_out())

    def get_n_features_in(self) raises -> Int:
        return self.estimator.get_n_features_in()

    def get_feature_names_out(
        self, input_features: Optional[List[String]] = None,
    ) raises -> List[String]:
        return self.estimator.get_feature_names_out(input_features)
