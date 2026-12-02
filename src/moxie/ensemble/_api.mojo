# Adapted from scikit-learn sklearn/ensemble/_forest.py.
# scikit-learn developers, BSD-3-Clause; see LICENSES/scikit-learn.txt.
"""Dense one-hot leaf embeddings from randomized extra trees."""

from std.utils import Variant
from numojo import NDArray, NDArrayStrides, Shape
from moxie._categorical import categorical_column
from moxie._feature_metadata import FeatureNamesOut, InputFeatureCount
from moxie.utils._random import RandomState, check_random_state
from moxie.base import (
    BaseEstimator, ConfigurableTransformOutput, FeatureImportancesProvider,
    LabeledTransformer, TransformerMixin, WeightedFitTransformer,
    WeightedUnsupervisedEstimator,
)
from moxie.compose import ColumnTable
from ._api_types import RandomTreesEmbeddingParams
from moxie.ensemble._engine_api import DenseForestInspection
from moxie.ensemble._forest_engine import ForestEngine
from moxie.ensemble._records import Indices, Values
from moxie.preprocessing import OneHotEncoder
from moxie.preprocessing._vocabulary import NumericKind
from moxie.preprocessing._scalers import _table_output_mode
from moxie.tree._classes import SampleCount, _float32_features
from moxie.utils.validation import check_is_fitted


struct RandomTreesEmbedding[feature_dtype: DType = DType.float64](
    BaseEstimator, Copyable, Sized, DenseForestInspection,
    WeightedUnsupervisedEstimator, TransformerMixin, WeightedFitTransformer,
    FeatureNamesOut, InputFeatureCount, FeatureImportancesProvider,
    LabeledTransformer, ConfigurableTransformOutput,
):
    """Map dense samples to one Float64 indicator per observed leaf."""
    comptime Params = RandomTreesEmbeddingParams
    comptime Input = NDArray[Self.feature_dtype]
    comptime Target = Values
    comptime FitWeight = Values
    comptime FitTransformWeight = Values
    comptime Transformed = Values
    comptime LabeledOutput = ColumnTable[DType.float64]
    comptime TransformOutput = Variant[Values, Self.LabeledOutput]
    comptime Leaves = Indices
    comptime FeatureImportances = Values
    comptime Tree = ForestEngine[False, True].Tree
    comptime Encoder = OneHotEncoder[NumericKind[DType.int64]]

    var _params: Self.Params
    var _engine: ForestEngine[False, True]
    var _table_output: Bool
    var one_hot_encoder_: Self.Encoder
    var n_features_in_: Int
    var n_outputs_: Int
    var feature_names_in_: Optional[List[String]]
    var feature_importances_: Values
    var _n_features_out: Int

    def __init__(
        out self, n_estimators: Int = 100, *, max_depth: Optional[Int] = 5,
        min_samples_split: SampleCount = 2, min_samples_leaf: SampleCount = 1,
        min_weight_fraction_leaf: Float64 = 0, max_leaf_nodes: Optional[Int] = None,
        min_impurity_decrease: Float64 = 0, sparse_output: Bool = True,
        n_jobs: Optional[Int] = None, random_state: Optional[Int] = None,
        verbose: Int = 0, warm_start: Bool = False,
    ) raises:
        comptime assert Self.feature_dtype in (
            DType.float32, DType.float64,
        ), "tree embedding requires Float32 or Float64"
        self._params = Self.Params(
            n_estimators, max_depth, min_samples_split.copy(), min_samples_leaf.copy(),
            min_weight_fraction_leaf, max_leaf_nodes, min_impurity_decrease,
            sparse_output, n_jobs, random_state, verbose, warm_start,
        )
        self._engine = ForestEngine[False, True](Self.Tree(), bootstrap=False)
        self._table_output = False
        self.one_hot_encoder_ = Self.Encoder(sparse_output=False)
        self.n_features_in_ = 0
        self.n_outputs_ = 0
        self.feature_names_in_ = None
        self.feature_importances_ = Values(Shape(0))
        self._n_features_out = 0

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[origin: MutOrigin, p_origin: ImmOrigin](
        ref[origin] self, ref[p_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self._params = params.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *, n_estimators: Optional[Int] = None,
        max_depth: Optional[Optional[Int]] = None,
        min_samples_split: Optional[SampleCount] = None,
        min_samples_leaf: Optional[SampleCount] = None,
        min_weight_fraction_leaf: Optional[Float64] = None,
        max_leaf_nodes: Optional[Optional[Int]] = None,
        min_impurity_decrease: Optional[Float64] = None,
        sparse_output: Optional[Bool] = None, n_jobs: Optional[Optional[Int]] = None,
        random_state: Optional[Optional[Int]] = None, verbose: Optional[Int] = None,
        warm_start: Optional[Bool] = None,
    ) raises -> ref[self] Self:
        ref p = self._params
        p.n_estimators = n_estimators.or_else(p.n_estimators)
        p.max_depth = max_depth.or_else(p.max_depth)
        p.min_samples_split = min_samples_split.or_else(p.min_samples_split)
        p.min_samples_leaf = min_samples_leaf.or_else(p.min_samples_leaf)
        p.min_weight_fraction_leaf = min_weight_fraction_leaf.or_else(
            p.min_weight_fraction_leaf,
        )
        p.max_leaf_nodes = max_leaf_nodes.or_else(p.max_leaf_nodes)
        p.min_impurity_decrease = min_impurity_decrease.or_else(p.min_impurity_decrease)
        p.sparse_output = sparse_output.or_else(p.sparse_output)
        p.n_jobs = n_jobs.or_else(p.n_jobs)
        p.random_state = random_state.or_else(p.random_state)
        p.verbose = verbose.or_else(p.verbose)
        p.warm_start = warm_start.or_else(p.warm_start)
        return self

    def __sklearn_clone__(self) raises -> Self:
        var result = Self()
        _ = result.set_params(self.get_params())
        result._table_output = self._table_output
        return result^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._engine.is_fitted()

    def __len__(self) -> Int:
        return len(self._engine)

    def __getitem__(
        ref self, index: Int,
    ) raises -> ref[self._engine.base.estimators_[0]] Self.Tree:
        return self._engine.base[index]

    def estimators_(ref self) -> ref[self._engine.base.estimators_] List[Self.Tree]:
        return self._engine.base.estimators_

    def estimator_(ref self) -> ref[self._engine.base.estimator_] Self.Tree:
        return self._engine.base.estimator_

    def estimators_samples_(self) raises -> List[Indices]:
        return self._engine.estimators_samples_()

    def get_n_features_in(self) raises -> Int:
        check_is_fitted(self)
        return self.n_features_in_

    def get_feature_importances(self) raises -> Values:
        check_is_fitted(self)
        return self.feature_importances_.copy()

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        _ = self._fit[MutUntrackedOrigin](X, None, None, None, False)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, sample_weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, *,
        ref[sample_weight_origin] sample_weight: Values,
    ) raises -> ref[self] Self:
        return self.fit(X, None, Self._weight_view(sample_weight))

    def fit[origin: MutOrigin](
        ref[origin] self, X: Self.Input, y: Optional[Self.Target],
        sample_weight: Optional[Values],
    ) raises -> ref[self] Self:
        _ = self._fit[MutUntrackedOrigin](X, sample_weight, None, None, False)
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype],
        y: Optional[Self.Target] = None, sample_weight: Optional[Values] = None,
    ) raises -> ref[self] Self:
        _ = self._fit[MutUntrackedOrigin](
            X._numeric_input(), sample_weight, X.schema().names.copy(), None, False,
        )
        return self

    def fit_with_random_state[origin: MutOrigin](
        ref[origin] self, X: Self.Input, mut rng: RandomState,
        sample_weight: Optional[Values] = None,
    ) raises -> ref[self] Self:
        _ = self._fit(X, sample_weight, None, Pointer(to=rng), False)
        return self

    @staticmethod
    def _weight_view(weights: Values) raises -> Values:
        return weights.view_with_layout(weights.shape, weights.strides, weights.offset)

    @staticmethod
    def _leaf_columns(leaves: Indices) raises -> Self.Encoder.Input:
        var columns = Self.Encoder.Input(capacity=leaves.shape[1])
        for tree in range(leaves.shape[1]):
            var leaf_ids = leaves.view_with_layout(
                Shape(leaves.shape[0]), NDArrayStrides(leaves.strides[0]),
                leaves.offset + tree * Int(leaves.strides[1]),
            )
            columns.append(categorical_column(leaf_ids))
        return columns^

    @staticmethod
    def _draw_target(mut target: Values, mut rng: RandomState) raises:
        for row in range(target.size):
            target.unsafe_set(row, rng.uniform())

    def _fit[rng_origin: MutOrigin](
        mut self, X: Self.Input, weights: Optional[Values], names: Optional[List[String]],
        stream: Optional[Pointer[RandomState, rng_origin]], transform_training: Bool,
    ) raises -> Optional[Values]:
        ref p = self._params
        if p.sparse_output:
            raise Error(
                "NotImplementedError: RandomTreesEmbedding requires sparse_output=False"
            )
        if p.n_estimators < 1:
            raise Error("ValueError: n_estimators must be positive")
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise Error("ValueError: X must be a nonempty matrix")
        if p.n_jobs.or_else(1) == 0 or p.verbose < 0:
            raise Error("ValueError: n_jobs must be nonzero and verbose nonnegative")

        var tree = Self.Tree(
            max_depth=p.max_depth, min_samples_split=p.min_samples_split,
            min_samples_leaf=p.min_samples_leaf,
            min_weight_fraction_leaf=p.min_weight_fraction_leaf,
            max_features=1, max_leaf_nodes=p.max_leaf_nodes,
            min_impurity_decrease=p.min_impurity_decrease,
        )
        # Stage the forest and encoder together so a failed fit keeps the previous mapping.
        var engine = ForestEngine[False, True](
            tree^, p.n_estimators, bootstrap=False, warm_start=p.warm_start,
        )
        if p.warm_start and self.__sklearn_is_fitted__():
            if p.n_estimators < len(self):
                raise Error("ValueError: n_estimators cannot decrease during a warm start")
            self._engine._encoder.check_feature_names(names)
            if X.shape[1] != self.n_features_in_:
                raise Error("ValueError: warm start requires the fitted feature count")
            engine.base.estimators_ = self._engine.base.estimators_.copy()

        var features = _float32_features(X, writable=False)
        var target = Values(Shape(X.shape[0]))
        if stream:
            var borrowed = stream.value()
            Self._draw_target(target, borrowed[])
            engine.fit(features, target, weights, borrowed[], verbose=p.verbose)
        else:
            # Integer seeds restart for members. None continues the global stream.
            with check_random_state(p.random_state) as rng:
                Self._draw_target(target, rng[])
            with check_random_state(p.random_state) as rng:
                engine.fit(features, target, weights, rng[], verbose=p.verbose)

        var columns = Self._leaf_columns(engine.apply(features))
        var encoder = Self.Encoder(sparse_output=False)
        var result: Optional[Values] = None
        if transform_training:
            result = encoder.fit_transform(columns)
        else:
            _ = encoder.fit(columns)
        var width = 0
        for categories in encoder.categories_:
            width += len(categories)
        var importances = engine.feature_importances_()

        engine._encoder.feature_names = names.copy()
        self.n_features_in_ = engine.n_features_in_
        self.n_outputs_ = engine.n_outputs_
        self.feature_names_in_ = names.copy()
        self.feature_importances_ = importances^
        self._n_features_out = width
        self.one_hot_encoder_ = encoder^
        self._engine = engine^
        return result^

    def apply(self, X: Self.Input) raises -> Indices:
        check_is_fitted(self)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != self.n_features_in_:
            raise Error("ValueError: prediction requires nonempty X with fitted feature count")
        if self._params.n_jobs.or_else(1) == 0:
            raise Error("ValueError: n_jobs must be nonzero")
        return self._engine.apply(_float32_features(X, writable=False))

    def apply(self, X: ColumnTable[Self.feature_dtype]) raises -> Indices:
        check_is_fitted(self)
        self._engine._encoder.check_feature_names(X.schema().names.copy())
        return self.apply(X._numeric_input())

    def get_feature_names_out(self, input_features: List[String]) raises -> List[String]:
        return self.get_feature_names_out(Optional[List[String]](input_features.copy()))

    def get_feature_names_out(
        self, input_features: Optional[List[String]] = None,
    ) raises -> List[String]:
        check_is_fitted(self)
        if input_features:
            if len(input_features.value()) != self.n_features_in_:
                raise Error("ValueError: input_features must match the fitted feature count")
            self._engine._encoder.check_feature_names(input_features)
        var names = List[String](capacity=self._n_features_out)
        for tree in range(len(self.one_hot_encoder_.categories_)):
            for leaf in self.one_hot_encoder_.categories_[tree]:
                names.append(String(t"randomtreesembedding_{tree}_{leaf.value()}"))
        return names^

    def transform(self, X: Self.Input) raises -> Values:
        return self.one_hot_encoder_.transform(Self._leaf_columns(self.apply(X)))

    def transform(self, X: ColumnTable[Self.feature_dtype]) raises -> Values:
        return self.one_hot_encoder_.transform(Self._leaf_columns(self.apply(X)))

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Values:
        return self.fit_transform(X, y, None)

    def fit_transform(mut self, X: Self.Input, *, sample_weight: Values) raises -> Values:
        return self.fit_transform(X, None, Self._weight_view(sample_weight))

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target], sample_weight: Optional[Values],
    ) raises -> Values:
        var result = self._fit[MutUntrackedOrigin](X, sample_weight, None, None, True)
        return result.take()

    def fit_transform(
        mut self, X: ColumnTable[Self.feature_dtype],
        y: Optional[Self.Target] = None, sample_weight: Optional[Values] = None,
    ) raises -> Values:
        var result = self._fit[MutUntrackedOrigin](
            X._numeric_input(), sample_weight, X.schema().names.copy(), None, True,
        )
        return result.take()

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        self._table_output = _table_output_mode(
            transform, self._table_output, "RandomTreesEmbedding",
        )
        return self

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        return Self.LabeledOutput(self.transform(X), self.get_feature_names_out())

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        var values = self.fit_transform(X, y)
        return Self.LabeledOutput(values, self.get_feature_names_out())

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(self.transform_table(X))
        return Self.TransformOutput(self.transform(X))

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(self.fit_transform_table(X, y))
        return Self.TransformOutput(self.fit_transform(X, y))
