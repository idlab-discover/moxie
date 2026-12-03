import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie import clone
from moxie.base import WeightedSupervisedEstimator
from moxie.compose import ColumnTable
from moxie.impute import IterativeImputer, IterativePosteriorRegressor
from moxie.impute._plumbing import MissingValue
from moxie.metadata_routing import (
    FitMetadataRequestProvider, FitScoreMetadataRequest, FitScoreMetadataRequestProvider,
    SampleWeightRequest, SampleWeightUpdate,
)
from moxie.pipeline import Pipeline, TransformerPipeline, make_pipeline
from moxie.preprocessing import StandardScaler


struct RecordingRegressor[dtype: DType, with_score_request: Bool](
    IterativePosteriorRegressor, WeightedSupervisedEstimator, Copyable,
    FitMetadataRequestProvider where not with_score_request,
    FitScoreMetadataRequestProvider where with_score_request,
):
    comptime Input = nm.NDArray[Self.dtype]
    comptime Target = Self.Input
    comptime Prediction = Self.Input
    comptime SampleWeight = Self.Input
    comptime Params = SampleWeightRequest

    var request: SampleWeightRequest
    var seen_rows: Int
    var weight_rows: Int
    var prediction: Scalar[Self.dtype]

    def __init__(out self, request: SampleWeightRequest = SampleWeightRequest()):
        self.request = request.copy()
        self.seen_rows = 0
        self.weight_rows = 0
        self.prediction = 0

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.request.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.request = params.copy()
        return self

    def get_metadata_routing(self) -> SampleWeightRequest where not Self.with_score_request:
        return self.request.copy()

    def get_metadata_routing(self) -> FitScoreMetadataRequest where Self.with_score_request:
        return FitScoreMetadataRequest(self.request.copy(), SampleWeightRequest())

    def __sklearn_clone__(self) raises -> Self:
        return Self(self.request)

    def __sklearn_is_fitted__(self) -> Bool:
        return self.seen_rows > 0

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self.seen_rows = X.shape[0]
        self.weight_rows = 0
        self.prediction = -1
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        if sample_weight.ndim != 1 or sample_weight.size != 4:
            raise Error("ValueError: expected four original weights")
        self.seen_rows = X.shape[0]
        self.weight_rows = sample_weight.size
        self.prediction = sample_weight.unsafe_get(0) + sample_weight.unsafe_get(
            3 * sample_weight.strides[0],
        )
        return self

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        var result = nm.zeros[Self.dtype](nm.Shape(X.shape[0]))
        for i in range(result.size):
            result.unsafe_set(i, self.prediction)
        return result^

    def predict_std(self, X: Self.Input) raises -> Tuple[Self.Prediction, Self.Prediction]:
        return (self.predict(X), nm.ones[Self.dtype](nm.Shape(X.shape[0])))


def check[dtype: DType, with_score_request: Bool]() raises:
    comptime Regressor = RecordingRegressor[dtype, with_score_request]
    var X = nm.ones[dtype](nm.Shape(4, 2))
    X.unsafe_set(3, Scalar[dtype](-99))
    var weights = nm.ones[dtype](nm.Shape(4))
    weights.unsafe_set(0, 5)
    weights.unsafe_set(3, 8)
    var request = SampleWeightRequest()
    request.set(SampleWeightUpdate("training_weights"))
    var model = IterativeImputer[dtype, Regressor](
        Regressor(request), max_iter=2, tol=0, random_state=0,
        missing_values=MissingValue[dtype](-99), add_indicator=True,
    )
    var snapshot = model.get_metadata_routing().value().copy()
    snapshot.set(False)
    assert_equal(model.get_metadata_routing().value().requested_name().value(), "training_weights")
    var metadata = {"training_weights": weights.view()}
    var fitted = model.fit_transform(X, metadata=metadata)
    var replay = model.transform(X)
    assert_equal(fitted.shape[1], 3)
    assert_equal(replay.unsafe_get(4), Scalar[dtype](13))
    print(model.n_iter_, len(model.imputation_sequence_))
    for step in model.imputation_sequence_:
        print(step.feat_idx, step.estimator.seen_rows, step.estimator.weight_rows)
    for i in range(fitted.size):
        print(Float64(fitted.unsafe_get(i)), Float64(replay.unsafe_get(i)))

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.fit(X, metadata=metadata).transform(X).unsafe_get(4), Scalar[dtype](13))
    var names: List[String] = ["age", "size"]
    fresh.fit_named(X, names, metadata=metadata)
    assert_equal(fresh.get_feature_names_out()[2], "missingindicator_size")
    var array_output = fresh.fit_transform_table(X, metadata=metadata)
    assert_equal(array_output.schema().names[2], "missingindicator_x1")
    assert_equal(array_output.values().unsafe_get(4), Scalar[dtype](13))
    var table = ColumnTable(nm.zeros[dtype](nm.Shape(4, 0)), List[String]())
    table.add_numeric("age", nm.ones[DType.bool](nm.Shape(4)))
    table.add_numeric("size", nm.array[DType.int64]([1, -99, 1, 1], [4]))
    var named_output = fresh.fit_transform_table(table, metadata=metadata)
    assert_equal(named_output.schema().names[2], "missingindicator_size")
    assert_equal(named_output.values().unsafe_get(4), Scalar[dtype](13))
    var selected_array = fresh.fit_transform_output(X, metadata=metadata)
    assert_equal(selected_array[nm.NDArray[dtype]].unsafe_get(4), Scalar[dtype](13))
    _ = fresh.set_output(transform="table")
    var selected_table = fresh.fit_transform_output(table, metadata=metadata)
    assert_equal(selected_table[ColumnTable[dtype]].schema().names[2], "missingindicator_size")
    assert_equal(selected_table[ColumnTable[dtype]].values().unsafe_get(4), Scalar[dtype](13))
    var dense_named_fit = fresh.fit_transform(table, metadata=metadata)
    var dense_named_replay = fresh.fit(table, metadata=metadata).transform(table)
    assert_equal(fresh.get_feature_names_out()[2], "missingindicator_size")
    for i in range(dense_named_fit.size):
        print(Float64(dense_named_fit.unsafe_get(i)), Float64(dense_named_replay.unsafe_get(i)))
    var wrong_names = ColumnTable(X, [String("one"), String("two")])
    with assert_raises(contains="expected four original weights"):
        _ = fresh.fit(wrong_names, metadata={"training_weights": nm.ones[dtype](nm.Shape(3))})
    assert_equal(fresh.feature_names_in_.value(), names)
    assert_equal(fresh.transform(table).unsafe_get(4), Scalar[dtype](13))
    with assert_raises(contains="unexpected metadata keys"):
        _ = model.fit(X, metadata={"sample_weight": weights.view()})
    with assert_raises(contains="unexpected metadata keys"):
        _ = model.fit(X, metadata={"training_weights": weights.view(), "extra": weights.view()})
    with assert_raises(contains="expected four original weights"):
        _ = model.fit(X, metadata={"training_weights": nm.ones[dtype](nm.Shape(3))})
    assert_equal(model.transform(X).unsafe_get(4), Scalar[dtype](13))
    var empty = Dict[String, nm.NDArray[dtype]]()
    assert_equal(model.fit_transform(X, metadata=empty).unsafe_get(4), Scalar[dtype](-1))

    for state in [SampleWeightUpdate(), SampleWeightUpdate(False), SampleWeightUpdate(True)]:
        var standard = SampleWeightRequest()
        standard.set(state)
        var direct = IterativeImputer[dtype, Regressor](
            Regressor(standard), max_iter=1, missing_values=MissingValue[dtype](-99),
        )
        var canonical = {"sample_weight": weights.view()}
        assert_true(Bool(direct.get_metadata_routing()))
        var value = standard.value()
        if value.isa[NoneType]():
            with assert_raises(contains="UnsetMetadataPassedError"):
                _ = direct.fit(X, metadata=canonical)
        elif value[Bool]:
            assert_equal(direct.fit_transform(X, metadata=canonical).unsafe_get(3), Scalar[dtype](13))
        else:
            with assert_raises(contains="unexpected metadata keys"):
                _ = direct.fit(X, metadata=canonical)

    comptime if dtype == DType.float64:
        var integer = X.astype[DType.int32]()
        assert_equal(fresh.fit_transform(integer, metadata=metadata).unsafe_get(4), Scalar[dtype](13))
        var selected = fresh.fit_transform_output(integer, metadata=metadata)
        ref labeled = selected[ColumnTable[dtype]]
        ref labeled_values = labeled.values()
        print(labeled_values.shape[0], labeled_values.shape[1], String(dtype))
        for name in labeled.schema().names:
            print(name)
        for i in range(labeled_values.size):
            print(labeled_values.unsafe_get(i))
        fresh.fit_named(integer, names, metadata=metadata)
        assert_equal(fresh.get_feature_names_out()[2], "missingindicator_size")
        assert_equal(fresh.transform_table(integer).schema().names[2], "missingindicator_size")
        assert_equal(fresh.fit(integer, metadata=metadata).transform(integer).unsafe_get(4), Scalar[dtype](13))


def check_nested() raises:
    comptime Regressor = RecordingRegressor[DType.float64, False]
    comptime Nested = Pipeline[StandardScaler[], Regressor]
    var X = nm.array[DType.float64]([1, 1, 10, -99, 3, 1, 5, 1], [4, 2])
    var prefix_weights = nm.array[DType.float64]([1, 1, 2], [3])
    var training_weights = nm.array[DType.float64]([5, 1, 1, 8], [4])
    var scaler = StandardScaler()
    _ = scaler.set_fit_request(sample_weight="scaling_weights")
    var request = SampleWeightRequest()
    request.set("training_weights")
    var model = IterativeImputer[DType.float64, Nested](
        make_pipeline(scaler^, Regressor(request)),
        max_iter=2, tol=0, skip_complete=True, random_state=0,
        missing_values=MissingValue[DType.float64](-99),
    )
    var requests = model.get_fit_weight_requests()
    assert_equal(len(requests), 2)
    assert_equal(requests[0].requested_name().value(), "scaling_weights")
    assert_equal(requests[1].requested_name().value(), "training_weights")
    requests[0].set(False)
    assert_equal(model.get_fit_weight_requests()[0].requested_name().value(), "scaling_weights")
    var metadata = {"scaling_weights": prefix_weights.view(), "training_weights": training_weights.view()}
    var fitted = model.fit_transform(X, metadata=metadata)
    var replay = model.transform(X)
    print(model.n_iter_, len(model.imputation_sequence_))
    for step in model.imputation_sequence_:
        print(step.feat_idx, step.estimator.estimator.seen_rows, step.estimator.estimator.weight_rows)
        print(step.estimator.transformer.mean_.value().unsafe_get(0))
    for i in range(fitted.size):
        print(fitted.unsafe_get(i), replay.unsafe_get(i))

    with assert_raises(contains="unexpected metadata keys"):
        _ = model.fit(X, metadata={"scaling_weights": prefix_weights.view(), "extra": training_weights.view()})
    with assert_raises():
        _ = model.fit(X, metadata={"scaling_weights": training_weights.view()})
    assert_equal(model.transform(X).unsafe_get(3), 13)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.fit_transform(X, metadata={"scaling_weights": prefix_weights.view()}).unsafe_get(3), -1)
    assert_equal(fresh.imputation_sequence_[0].estimator.transformer.mean_.value().unsafe_get(0), 3.5)
    assert_equal(fresh.fit_transform(X, metadata={}).unsafe_get(3), -1)
    assert_equal(fresh.imputation_sequence_[0].estimator.transformer.mean_.value().unsafe_get(0), 3)

    var unset = IterativeImputer[DType.float64, Nested](
        make_pipeline(StandardScaler(), Regressor(request)),
    )
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset.fit(X, metadata={"sample_weight": training_weights.view(), "training_weights": training_weights.view()})
    assert_false(unset.__sklearn_is_fitted__())


def check_parent[nested: Bool]() raises:
    comptime Array = nm.NDArray[DType.float64]
    comptime Leaf = RecordingRegressor[DType.float64, False]
    comptime Regressor = Pipeline[StandardScaler[], Leaf] if nested else Leaf
    var X = nm.array[DType.float64]([1, 1, 10, -99, 3, 1, 5, 1], [4, 2])
    var y = nm.zeros[DType.float64](nm.Shape(4))
    var training_weights = nm.array[DType.float64]([5, 1, 1, 8], [4])
    var outer_weights = nm.array[DType.float64]([10, 1, 1, 20], [4])
    var request = SampleWeightRequest()
    request.set("training_weights")
    var regressor: Regressor
    var metadata: Dict[String, Array] = {
        "training_weights": training_weights.view(), "outer_weights": outer_weights.view(),
    }
    comptime if nested:
        var scaler = StandardScaler()
        _ = scaler.set_fit_request(sample_weight="scaling_weights")
        regressor = rebind_var[Regressor](make_pipeline(scaler^, Leaf(request)))
        metadata["scaling_weights"] = nm.array[DType.float64]([1, 1, 2], [3])
    else:
        regressor = rebind_var[Regressor](Leaf(request))
    var imputer = IterativeImputer[DType.float64, Regressor](
        regressor^, max_iter=2, tol=0, skip_complete=True, random_state=0,
        missing_values=MissingValue[DType.float64](-99),
    )
    request.set("outer_weights")
    comptime Outer = Pipeline[IterativeImputer[DType.float64, Regressor], Leaf]
    var model = Outer(imputer^, Leaf(request))

    var invalid = metadata.copy()
    invalid["extra"] = outer_weights.view()
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = model.fit(X, y, metadata=rebind[Dict[String, Outer.FitMetadataWeight]](invalid))
    assert_false(model.transformer.__sklearn_is_fitted__())
    assert_false(model.estimator.__sklearn_is_fitted__())

    _ = model.fit(X, y, metadata=rebind[Dict[String, Outer.FitMetadataWeight]](metadata))
    var replay = model.transformer.transform(X)
    var predictions = model.predict(X)
    assert_equal(replay.unsafe_get(3), 13)
    assert_equal(model.estimator.weight_rows, 4)
    assert_equal(predictions.unsafe_get(0), 30)
    for i in range(replay.size):
        print(replay.unsafe_get(i))
    for i in range(predictions.size):
        print(predictions.unsafe_get(i))
    comptime if nested:
        ref estimator = rebind[Pipeline[StandardScaler[], Leaf]](model.transformer.imputation_sequence_[0].estimator)
        print(estimator.transformer.mean_.value().unsafe_get(0))

    var terminal_only = {"outer_weights": outer_weights.view()}
    _ = model.fit(X, y, metadata=rebind[Dict[String, Outer.FitMetadataWeight]](terminal_only))
    assert_equal(model.transformer.transform(X).unsafe_get(3), -1)
    assert_equal(model.predict(X).unsafe_get(0), 30)


def check_terminal_fit() raises:
    comptime Leaf = RecordingRegressor[DType.float64, False]
    var X = nm.array[DType.float64]([1, 1, 10, -99, 3, 1, 5, 1], [4, 2])
    var weights = nm.array[DType.float64]([5, 1, 1, 8], [4])
    var request = SampleWeightRequest()
    request.set("training_weights")
    var imputer = IterativeImputer[DType.float64, Leaf](
        Leaf(request), max_iter=1, skip_complete=True, random_state=0,
        missing_values=MissingValue[DType.float64](-99),
    )
    var scaler = StandardScaler(with_mean=False, with_std=False)
    _ = scaler.set_fit_request(sample_weight="scaling_weights")
    var direct = TransformerPipeline(scaler^, imputer^)
    var nested = TransformerPipeline(
        StandardScaler(with_mean=False, with_std=False), clone(direct),
        transformer_name="outer_scaler", estimator_name="inner",
    )
    var metadata = {"training_weights": weights.view(), "scaling_weights": weights.view()}
    var invalid = metadata.copy()
    invalid["extra"] = weights.view()
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = direct.fit(X, metadata=invalid)
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = nested.fit(X, metadata=invalid)
    assert_false(direct.transformer.__sklearn_is_fitted__())
    assert_false(nested.transformer.__sklearn_is_fitted__())
    assert_false(direct.__sklearn_is_fitted__())
    assert_false(nested.__sklearn_is_fitted__())

    _ = direct.fit(X, metadata=metadata)
    _ = nested.fit(X, metadata=metadata)
    var direct_replay = direct.transform(X)
    var nested_replay = nested.transform(X)
    assert_equal(direct_replay.unsafe_get(3), 13)
    assert_equal(nested_replay.unsafe_get(3), 13)
    for i in range(direct_replay.size):
        print(direct_replay.unsafe_get(i))
    for i in range(nested_replay.size):
        print(nested_replay.unsafe_get(i))

    var prefix_only = {"scaling_weights": weights.view()}
    _ = direct.fit(X, metadata=prefix_only)
    _ = nested.fit(X, metadata=prefix_only)
    assert_equal(direct.transform(X).unsafe_get(3), -1)
    assert_equal(nested.transform(X).unsafe_get(3), -1)


def check_posterior_outputs(
    dense: nm.NDArray[DType.float64], training: ColumnTable[DType.float64],
    selected: ColumnTable[DType.float64], replay: nm.NDArray[DType.float64],
) raises:
    assert_equal(training.schema().names, selected.schema().names)
    assert_equal(training.values().shape, nm.Shape(4, 3))
    ref training_values = training.values()
    ref selected_values = selected.values()
    for i in range(training_values.size):
        assert_equal(training_values.unsafe_get(i), dense.unsafe_get(i))
        assert_equal(training_values.unsafe_get(i), selected_values.unsafe_get(i))
        print(training_values.unsafe_get(i), replay.unsafe_get(i))
    for name in training.schema().names:
        print(name)
    # A fit followed by replay would draw a different posterior sample.
    assert_true(training_values.unsafe_get(4) != replay.unsafe_get(4))


def check_terminal_projections() raises:
    comptime Array = nm.NDArray[DType.float64]
    comptime Table = ColumnTable[DType.float64]
    comptime Leaf = RecordingRegressor[DType.float64, False]
    var X = nm.array[DType.float64]([1, 1, 10, -99, 3, 1, 5, 1], [4, 2])
    var weights = nm.array[DType.float64]([5, 1, 1, 8], [4])
    var request = SampleWeightRequest()
    request.set("training_weights")
    var imputer = IterativeImputer[DType.float64, Leaf](
        Leaf(request), max_iter=1, skip_complete=True, random_state=0,
        missing_values=MissingValue[DType.float64](-99), sample_posterior=True,
        add_indicator=True,
    )
    var direct = TransformerPipeline(StandardScaler(with_mean=False, with_std=False), imputer^)
    var tail = clone(direct)
    _ = tail.transformer.set_fit_request(sample_weight="scaling_weights")
    var nested = TransformerPipeline(
        StandardScaler(with_mean=False, with_std=False), tail^,
        transformer_name="outer_scaler", estimator_name="inner",
    )
    var metadata = {"training_weights": weights.view()}
    var invalid = metadata.copy()
    invalid["extra"] = weights.view()
    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = direct.fit_transform_table(X, metadata=invalid)
    with assert_raises(contains="Pipeline.fit_transform_output got unexpected metadata keys"):
        _ = nested.fit_transform_output(X, metadata=invalid)
    assert_false(direct.transformer.__sklearn_is_fitted__())
    assert_false(nested.transformer.__sklearn_is_fitted__())

    var dense_model = clone(direct)
    var table_model = clone(direct)
    var dense = dense_model.fit_transform_output(X, metadata=metadata)
    var training = table_model.fit_transform_table(X, metadata=metadata)
    _ = direct.set_output(transform="table")
    var selected = direct.fit_transform_output(X, metadata=metadata)
    check_posterior_outputs(dense[Array], training, selected[Table], direct.transform(X))

    metadata["scaling_weights"] = weights.view()
    var nested_dense_model = clone(nested)
    var nested_table_model = clone(nested)
    var prefix_only_model = clone(nested)
    var nested_dense = nested_dense_model.fit_transform_output(X, metadata=metadata)
    var nested_training = nested_table_model.fit_transform_table(X, metadata=metadata)
    _ = nested.set_output(transform="table")
    var nested_selected = nested.fit_transform_output(X, metadata=metadata)
    check_posterior_outputs(
        nested_dense[Array], nested_training, nested_selected[Table], nested.transform(X),
    )
    var prefix_only = prefix_only_model.fit_transform_table(X, metadata={"scaling_weights": weights.view()})
    var expected = nested_training.values().unsafe_get(4) - 14
    assert_true(abs(prefix_only.values().unsafe_get(4) - expected) < 1e-12)


def main() raises:
    check[DType.float32, False]()
    check[DType.float64, True]()
    check_nested()
    check_parent[False]()
    check_parent[True]()
    check_terminal_fit()
    check_terminal_projections()
    var model = IterativeImputer(max_iter=0)
    assert_false(Bool(model.get_metadata_routing()))
    var X = nm.ones[DType.float64](nm.Shape(2, 2))
    with assert_raises(contains="unexpected metadata keys"):
        _ = model.fit(X, metadata={"sample_weight": nm.ones[DType.float64](nm.Shape(2))})
