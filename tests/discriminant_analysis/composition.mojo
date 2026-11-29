"""Discriminant analysis inside clone, Pipeline, cross-validation and grid search.

Pipeline results are checked against the steps run by hand. The optional
parity output also compares scaled projections and stratified LDA shrinkage
selection with pinned scikit-learn.
"""
from numojo import NDArray, Shape, zeros
from std.math import sin, cos
from std.sys import argv
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from std.utils import Variant
from moxie.base import (
    ConfigurableTransformOutput, DecisionFunction, FitTransformer, LabeledTransformer,
    LogProbabilityPredictor, ProbabilityPredictor, SupervisedEstimator,
    WeightedSupervisedEstimator, clone,
)
from moxie.compose import ColumnTable
from moxie.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis, Shrinkage
from moxie.preprocessing import StandardScaler
from moxie.pipeline import Pipeline, TransformingPipeline, make_pipeline
from moxie.model_selection import (
    DenseSupervisedAdapter, GridSearchCV, IndexArray, cross_val_score, select_rows,
)

comptime LDA = LinearDiscriminantAnalysis[DType.float64, Int]


def blobs[dtype: DType](n: Int, p: Int, offset: Int = 0) raises -> NDArray[dtype]:
    """Three shifted, unevenly scaled classes (label i % 3) with deterministic noise."""
    var x = zeros[dtype](Shape(n, p))
    for row in range(n):
        var i = row + offset
        var c = i % 3
        for j in range(p):
            var noise = sin(Float64(i * 31 + j * 17) * 12.9898) + 0.5 * cos(Float64(i * 7 + j) * 3.1)
            var v = Float64(c) * Float64(j % 2 + 1) * 1.5 + noise * Float64(j + 1) + 10.0 * Float64(j)
            x.unsafe_set(row * p + j, Scalar[dtype](v))
    return x^


def labels(n: Int) -> List[Int]:
    var y = List[Int](capacity=n)
    for i in range(n):
        y.append(i % 3)
    return y^


def same[dtype: DType](a: NDArray[dtype], b: NDArray[dtype]) raises:
    assert_equal(a.ndim, b.ndim)
    assert_equal(a.size, b.size)
    for k in range(a.size):
        assert_equal(a.unsafe_get(k), b.unsafe_get(k))


def same_labels(a: List[Int], b: List[Int]) raises:
    assert_equal(len(a), len(b))
    for i in range(len(a)):
        assert_equal(a[i], b[i])


def scaled_lda[dtype: DType]() raises:
    # plot_classifier_comparison / plot_nca_dim_reduction: make_pipeline(StandardScaler(), LDA(...)).
    var x = blobs[dtype](45, 4)
    var y = labels(45)
    var pipe = make_pipeline(
        StandardScaler[dtype](),
        LinearDiscriminantAnalysis[dtype, Int](solver="eigen", shrinkage="auto"),
    )
    assert_equal(pipe.transformer_name, "standardscaler")
    assert_equal(pipe.estimator_name, "lineardiscriminantanalysis")
    _ = pipe.fit(x, y)
    var scaler = StandardScaler[dtype]()
    var z = scaler.fit_transform(x)
    var lda = LinearDiscriminantAnalysis[dtype, Int](solver="eigen", shrinkage="auto")
    _ = lda.fit(z, y)
    var zt = scaler.transform(x)
    same_labels(pipe.predict(x), lda.predict(zt))
    same(pipe.predict_proba(x), lda.predict_proba(zt))
    same(pipe.predict_log_proba(x), lda.predict_log_proba(zt))
    same(pipe.decision_function(x), lda.decision_function(zt))
    assert_equal(pipe.score(x, y), lda.score(zt, y))
    # sklearn: n_features_in_ comes from the first step, names from the last step.
    assert_equal(pipe.n_features_in_(), 4)
    var names = pipe.get_feature_names_out()
    assert_equal(len(names), 2)
    assert_equal(names[0], "lineardiscriminantanalysis0")
    assert_equal(names[1], "lineardiscriminantanalysis1")


def fit_projection[P: FitTransformer](mut pipe: P, X: P.Input, y: Optional[P.Target]) raises -> P.Transformed:
    return pipe.fit_transform(X, y)


def routed_inference[
    dtype: DType,
    E: SupervisedEstimator & LogProbabilityPredictor & DecisionFunction & Deinitable,
](var estimator: E, kind: String, emit: Bool) raises where (
    E.Input == NDArray[dtype] and E.Target == List[Int] and
    E.Prediction == List[Int] and E.Probabilities == NDArray[dtype] and
    E.Decision == NDArray[dtype]
):
    comptime Predictions = List[Int]
    comptime Values = NDArray[dtype]
    var x = blobs[dtype](45, 4)
    var query = blobs[dtype](7, 4, offset=45)
    var original_query = query.copy()
    var y = labels(45)
    var pipe = make_pipeline(StandardScaler[dtype](), estimator^)
    var standard = {"copy": False}
    var aliased = {"query_copy": False}
    var empty = Dict[String, Bool]()

    with assert_raises(contains="NotFittedError"):
        _ = rebind_var[Predictions](pipe.predict(query, metadata=standard))
    _ = pipe.fit(x, rebind[E.Target](y))
    var plain_prediction = rebind_var[Predictions](pipe.predict(query))
    same_labels(rebind_var[Predictions](pipe.predict(query, metadata=empty)), plain_prediction)
    same(
        rebind_var[Values](pipe.predict_proba(query, metadata=empty)),
        rebind_var[Values](pipe.predict_proba(query)),
    )
    same(
        rebind_var[Values](pipe.predict_log_proba(query, metadata=empty)),
        rebind_var[Values](pipe.predict_log_proba(query)),
    )
    same(
        rebind_var[Values](pipe.decision_function(query, metadata=empty)),
        rebind_var[Values](pipe.decision_function(query)),
    )
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = rebind_var[Predictions](pipe.predict(query, metadata=standard))
    _ = pipe.transformer.set_transform_request(copy=False)
    with assert_raises(contains="Pipeline.predict_proba got unexpected metadata keys"):
        _ = rebind_var[Values](pipe.predict_proba(query, metadata=standard))
    _ = pipe.transformer.set_transform_request(copy=True)
    same_labels(rebind_var[Predictions](pipe.predict(query, metadata=standard)), plain_prediction)
    _ = pipe.transformer.set_transform_request(copy=String("query_copy"))
    with assert_raises(contains="Pipeline.predict_log_proba got unexpected metadata keys"):
        _ = rebind_var[Values](pipe.predict_log_proba(query, metadata=standard))
    with assert_raises(contains="Pipeline.decision_function got unexpected metadata keys"):
        _ = rebind_var[Values](
            pipe.decision_function(query, metadata={"query_copy": False, "extra": True})
        )

    var predicted = rebind_var[Predictions](pipe.predict(query, metadata=aliased))
    var probabilities = rebind_var[Values](pipe.predict_proba(query, metadata=aliased))
    var log_probabilities = rebind_var[Values](pipe.predict_log_proba(query, metadata=aliased))
    var decisions = rebind_var[Values](pipe.decision_function(query, metadata=aliased))
    var scaled_values = pipe.transformer.transform(query, copy=False)
    ref scaled = rebind[E.Input](scaled_values)
    same_labels(predicted, rebind_var[Predictions](pipe.estimator.predict(scaled)))
    same(probabilities, rebind_var[Values](pipe.estimator.predict_proba(scaled)))
    same(log_probabilities, rebind_var[Values](pipe.estimator.predict_log_proba(scaled)))
    same(decisions, rebind_var[Values](pipe.estimator.decision_function(scaled)))
    same(query, original_query)

    if emit:
        for row in range(len(predicted)):
            print("routed_inference", String(dtype), kind, predicted[row],
                  probabilities.item(row, 0), probabilities.item(row, 1), probabilities.item(row, 2),
                  log_probabilities.item(row, 0), log_probabilities.item(row, 1), log_probabilities.item(row, 2),
                  decisions.item(row, 0), decisions.item(row, 1), decisions.item(row, 2))


def nested_routed_inference[
    dtype: DType,
    E: SupervisedEstimator & LogProbabilityPredictor & DecisionFunction & Deinitable,
](var estimator: E, kind: String, emit: Bool) raises where (
    E.Input == NDArray[dtype] and E.Target == List[Int] and
    E.Prediction == List[Int] and E.Probabilities == NDArray[dtype] and
    E.Decision == NDArray[dtype]
):
    comptime Predictions = List[Int]
    comptime Values = NDArray[dtype]
    var x = blobs[dtype](45, 4)
    var query = blobs[dtype](7, 4, offset=45)
    var original_query = query.copy()
    var y = labels(45)
    var pipe = make_pipeline(StandardScaler[dtype](), StandardScaler[dtype](), estimator^)
    _ = pipe.fit(x, rebind[E.Target](y))
    _ = pipe.transformer.set_transform_request(copy=String("outer_copy"))
    _ = pipe.estimator.transformer.set_transform_request(copy=String("inner_copy"))
    var metadata = {"outer_copy": True, "inner_copy": False}
    var predicted = rebind_var[Predictions](pipe.predict(query, metadata=metadata))
    var probabilities = rebind_var[Values](pipe.predict_proba(query, metadata=metadata))
    var log_probabilities = rebind_var[Values](pipe.predict_log_proba(query, metadata=metadata))
    var decisions = rebind_var[Values](pipe.decision_function(query, metadata=metadata))

    var outer = pipe.transformer.transform(query, copy=True)
    var inner = pipe.estimator.transformer.transform(outer, copy=False)
    ref terminal = pipe.estimator.estimator
    ref scaled = rebind[E.Input](inner)
    same_labels(predicted, rebind_var[Predictions](terminal.predict(scaled)))
    same(probabilities, rebind_var[Values](terminal.predict_proba(scaled)))
    same(log_probabilities, rebind_var[Values](terminal.predict_log_proba(scaled)))
    same(decisions, rebind_var[Values](terminal.decision_function(scaled)))
    same(query, original_query)

    if emit:
        for row in range(len(predicted)):
            print("nested_routed_inference", String(dtype), kind, predicted[row],
                  probabilities.item(row, 0), probabilities.item(row, 1), probabilities.item(row, 2),
                  log_probabilities.item(row, 0), log_probabilities.item(row, 1), log_probabilities.item(row, 2),
                  decisions.item(row, 0), decisions.item(row, 1), decisions.item(row, 2))


def project[P: TransformingPipeline](pipe: P, X: P.Input) raises -> P.Transformed:
    return pipe.transform(X)


def fit_labeled[P: LabeledTransformer](
    mut pipe: P, X: P.Input, y: Optional[P.Target],
) raises -> P.LabeledOutput:
    return pipe.fit_transform_table(X, y)


def selected_projection[
    dtype: DType, P: ConfigurableTransformOutput & TransformingPipeline & Deinitable,
](
    var pipe: P, tag: String, emit: Bool,
) raises where P.Input == NDArray[dtype] and P.Target == List[Int] and (
    P.Transformed == NDArray[dtype]
    and P.TransformOutput == Variant[NDArray[dtype], ColumnTable[dtype]]
):
    comptime Array = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    comptime Output = Variant[Array, Table]
    var x = blobs[dtype](45, 4)
    var query = blobs[dtype](7, 4, offset=45)
    var y = Optional(labels(45))
    var no_target = Optional[List[Int]]()
    ref training_input = rebind[P.Input](x)
    ref query_input = rebind[P.Input](query)
    ref target = rebind[Optional[P.Target]](y)
    with assert_raises(contains="NotFittedError"):
        _ = rebind_var[Output](pipe.transform_output(query_input))
    with assert_raises(contains="requires y"):
        _ = rebind_var[Output](
            pipe.fit_transform_output(training_input, rebind[Optional[P.Target]](no_target))
        )
    assert_false(pipe.__sklearn_is_fitted__())
    var default_training = rebind_var[Output](pipe.fit_transform_output(training_input, target))
    assert_true(default_training.isa[Array]())
    var default_query = rebind_var[Output](pipe.transform_output(query_input))
    same(default_query[Array], rebind_var[Array](pipe.transform(query_input)))

    _ = pipe.set_output(transform="table").set_output(transform=None)
    with assert_raises(contains="ValueError"):
        _ = pipe.set_output(transform="pandas")
    var selected_query = rebind_var[Output](pipe.transform_output(query_input))
    same(selected_query[Table].values(), default_query[Array])

    var fresh = clone(pipe)
    with assert_raises(contains="NotFittedError"):
        _ = rebind_var[Output](fresh.transform_output(query_input))
    var training = rebind_var[Output](fresh.fit_transform_output(training_input, target))
    var projected = rebind_var[Output](fresh.transform_output(query_input))
    ref train = training[Table].values()
    ref held_out = projected[Table].values()
    same(train, default_training[Array])
    same(held_out, default_query[Array])
    assert_equal(train.shape.tolist(), [45, 2])
    assert_equal(held_out.shape.tolist(), [7, 2])
    var names: List[String] = ["lineardiscriminantanalysis0", "lineardiscriminantanalysis1"]
    for schema in [training[Table].schema(), projected[Table].schema()]:
        assert_equal(schema.names, names)
        assert_equal(schema.dtypes, [String(dtype), String(dtype)])
    same(rebind_var[Array](fresh.transform(query_input)), held_out)

    _ = pipe.set_output(transform="default")
    var reset_query = rebind_var[Output](pipe.transform_output(query_input))
    same(reset_query[Array], default_query[Array])
    assert_true(rebind_var[Output](fresh.transform_output(query_input)).isa[Table]())

    if emit:
        emit_projection(tag, "train", training[Table])
        emit_projection(tag, "query", projected[Table])


def emit_projection[dtype: DType](tag: String, split: String, table: ColumnTable[dtype]) raises:
    for name in table.schema().names:
        print(tag + "_column", String(dtype), split, name)
    ref values = table.values()
    for row in range(values.shape[0]):
        print(tag, String(dtype), split, values.item(row, 0), values.item(row, 1))


def runtime_output_projections[dtype: DType](emit: Bool) raises:
    selected_projection[dtype](
        make_pipeline(StandardScaler[dtype](), LinearDiscriminantAnalysis[dtype](n_components=2)),
        "runtime_projection", emit,
    )
    selected_projection[dtype](
        make_pipeline(
            StandardScaler[dtype](), StandardScaler[dtype](),
            LinearDiscriminantAnalysis[dtype](n_components=2),
        ),
        "nested_runtime_projection", emit,
    )


def scaled_lda_projection[dtype: DType](emit: Bool) raises:
    var x = blobs[dtype](45, 4)
    var query = blobs[dtype](7, 4, offset=45)
    var y = labels(45)
    var pipe = make_pipeline(
        StandardScaler[dtype](),
        LinearDiscriminantAnalysis[dtype, Int](n_components=2),
    )
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform(query)
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform(query, metadata={"copy": True})
    with assert_raises(contains="requires y"):
        _ = pipe.fit_transform(x)
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_table(query)
    with assert_raises(contains="requires y"):
        _ = pipe.fit_transform_table(x)
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    var training = fit_labeled(pipe, x, Optional(y.copy()))
    var original_query = query.copy()
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.transform(query, metadata={"copy": True})
    _ = pipe.transformer.set_transform_request(copy=False)
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.transform_table(query, metadata={"copy": True})
    _ = pipe.transformer.set_transform_request(copy=True)
    same(pipe.transform(query, metadata={"copy": False}), project(pipe, query))
    var dense_output = pipe.transform_output(query, metadata={"copy": False})
    same(dense_output[NDArray[dtype]], project(pipe, query))
    _ = pipe.transformer.set_transform_request(copy=String("scaler_copy"))
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.transform(query, metadata={"copy": True})
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.transform_table(query, metadata={"scaler_copy": True, "extra": False})
    _ = pipe.set_output(transform="table")
    var table_output = pipe.transform_output(query, metadata={"scaler_copy": False})
    ref validation = table_output[ColumnTable[dtype]]
    same(query, original_query)
    same(validation.values(), pipe.transform_table(query, metadata={"scaler_copy": False}).values())
    var default_table = pipe.transform_table(query, metadata=Dict[String, Bool]())
    same(validation.values(), default_table.values())
    ref transformed = training.values()
    ref labeled_query = validation.values()
    var projected = project(pipe, query)
    same(labeled_query, projected)
    var expected_names: List[String] = ["lineardiscriminantanalysis0", "lineardiscriminantanalysis1"]
    for schema in [training.schema(), validation.schema()]:
        assert_equal(schema.names, expected_names)
        assert_equal(schema.dtypes, [String(dtype), String(dtype)])
    assert_equal(transformed.shape[0], 45)
    assert_equal(transformed.shape[1], 2)
    assert_equal(projected.shape[0], 7)
    assert_equal(projected.shape[1], 2)
    assert_equal(pipe.n_features_in_(), 4)
    var scaler = StandardScaler[dtype]()
    var scaled = scaler.fit_transform(x)
    var lda = LinearDiscriminantAnalysis[dtype, Int](n_components=2)
    same(transformed, lda.fit_transform(scaled, y.copy()))
    var scaled_query = scaler.transform(query)
    same(projected, lda.transform(scaled_query))
    same_labels(pipe.predict(query), lda.predict(scaled_query))

    var fresh = clone(pipe)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.transform_table(query)
    same(fit_projection(fresh, x, Optional(y.copy())), transformed)
    same(project(fresh, query), projected)
    if emit:
        for name in training.schema().names:
            print("projection_column", String(dtype), "train", name)
        for name in validation.schema().names:
            print("projection_column", String(dtype), "query", name)
        for row in range(transformed.shape[0]):
            print("projection", String(dtype), "train", transformed.unsafe_get(2 * row), transformed.unsafe_get(2 * row + 1))
        for row in range(labeled_query.shape[0]):
            print("projection", String(dtype), "query", labeled_query.unsafe_get(2 * row), labeled_query.unsafe_get(2 * row + 1))

    var lsqr = make_pipeline(StandardScaler[dtype](), LinearDiscriminantAnalysis[dtype, Int](solver="lsqr"))
    with assert_raises(contains="NotImplementedError"):
        _ = lsqr.fit_transform(x, y.copy())
    with assert_raises(contains="NotImplementedError"):
        _ = lsqr.transform_table(query)
    with assert_raises(contains="NotImplementedError"):
        _ = lsqr.fit_transform_table(x, y.copy())

    var one_class = List[Int](length=45, fill=0)
    pipe.estimator.n_components = None
    var empty_training = pipe.fit_transform_table(x, one_class^)
    var empty_query = pipe.transform_table(query)
    assert_equal(empty_training.values().shape.tolist(), [45, 0])
    assert_equal(empty_query.values().shape.tolist(), [7, 0])
    assert_equal(len(empty_training.schema().names), 0)
    assert_equal(len(empty_query.schema().names), 0)


def lda_then_qda[dtype: DType]() raises:
    # Supervised reduction: LDA(n_components=2) feeds QDA, predicting through transform.
    var x = blobs[dtype](60, 5)
    var y = labels(60)
    var pipe = Pipeline(
        LinearDiscriminantAnalysis[dtype, Int](n_components=2),
        QuadraticDiscriminantAnalysis[dtype, Int](reg_param=0.1),
        transformer_name="lda", estimator_name="qda",
    )
    _ = pipe.fit(x, y)
    var lda = LinearDiscriminantAnalysis[dtype, Int](n_components=2)
    var z = lda.fit_transform(x, y.copy())
    var qda = QuadraticDiscriminantAnalysis[dtype, Int](reg_param=0.1)
    _ = qda.fit(z, y)
    var zt = lda.transform(x)
    same_labels(pipe.predict(x), qda.predict(zt))
    same(pipe.predict_proba(x), qda.predict_proba(zt))
    same(pipe.decision_function(x), qda.decision_function(zt))
    assert_equal(pipe.n_features_in_(), 5)
    assert_equal(pipe.transformer.get_n_features_in(), 5)
    assert_equal(pipe.estimator.get_n_features_in(), 2)


def score_weights[dtype: DType](n: Int, offset: Int = 0) raises -> NDArray[dtype]:
    var weights = zeros[dtype](Shape(n))
    for i in range(n):
        weights.unsafe_set(i, Scalar[dtype](1 + (i + offset) % 7))
    return weights^


def routed_projection[dtype: DType](emit: Bool) raises:
    comptime Table = ColumnTable[dtype]
    comptime Array = NDArray[dtype]
    var x = blobs[dtype](45, 4)
    var query = blobs[dtype](7, 4, offset=45)
    var y = labels(45)
    var weights = score_weights[dtype](45)
    var standard = {"sample_weight": weights.copy()}
    var aliased = {"training_weight": weights.copy()}
    var pipe = make_pipeline(
        StandardScaler[dtype](), LinearDiscriminantAnalysis[dtype](n_components=2),
    )
    with assert_raises(contains="requires y"):
        _ = pipe.fit_transform(x, metadata=standard)
    with assert_raises(contains="requires y"):
        _ = pipe.fit_transform_table(x, metadata=standard)
    with assert_raises(contains="requires y"):
        _ = pipe.fit_transform_output(x, metadata=standard)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit_transform(x, y.copy(), metadata=standard)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit_transform_table(x, y.copy(), metadata=standard)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit_transform_output(x, y.copy(), metadata=standard)
    _ = pipe.transformer.set_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.fit_transform(x, y.copy(), metadata=standard)
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.fit_transform_table(x, y.copy(), metadata=standard)
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.fit_transform_output(x, y.copy(), metadata=standard)
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.__sklearn_is_fitted__())

    var scaler = StandardScaler[dtype]()
    var scaled = scaler.fit_transform(x, sample_weight=weights)
    var lda = LinearDiscriminantAnalysis[dtype](n_components=2)
    var expected = lda.fit_transform(scaled, y.copy())
    _ = pipe.transformer.set_fit_request(sample_weight=True)
    same(pipe.fit_transform(x, y.copy(), metadata=standard), expected)
    var dense = pipe.fit_transform_output(x, y.copy(), metadata=standard)
    assert_true(dense.isa[Array]())
    same(dense[Array], expected)
    same(pipe.transformer.mean_.value(), scaler.mean_.value())

    _ = pipe.transformer.set_fit_request(sample_weight=String("training_weight"))
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.fit_transform_table(x, y.copy(), metadata=standard)
    same(pipe.transform(x), expected)
    var train = pipe.fit_transform_table(x, y.copy(), metadata=aliased)
    var validation = pipe.transform_table(query)
    same(train.values(), expected)
    same(validation.values(), lda.transform(scaler.transform(query)))
    same(pipe.transformer.mean_.value(), scaler.mean_.value())
    var names = pipe.get_feature_names_out()
    for schema in [train.schema(), validation.schema()]:
        assert_equal(schema.names, names)
        assert_equal(schema.dtypes, [String(dtype), String(dtype)])

    var selected = pipe.set_output(transform="table").fit_transform_output(x, y.copy(), metadata=aliased)
    assert_true(selected.isa[Table]())
    same(selected[Table].values(), train.values())
    var projected = pipe.transform_output(query)
    same(projected[Table].values(), validation.values())
    assert_equal(selected[Table].schema().names, names)
    assert_equal(selected[Table].schema().dtypes, train.schema().dtypes)

    var empty = Dict[String, NDArray[dtype]]()
    var plain = clone(pipe)
    var unweighted = plain.fit_transform(x, y.copy())
    same(pipe.fit_transform(x, y.copy(), metadata=empty), unweighted)
    same(pipe.fit_transform_table(x, y.copy(), metadata=empty).values(), unweighted)
    var empty_output = pipe.fit_transform_output(x, y.copy(), metadata=empty)
    same(empty_output[Table].values(), unweighted)
    if emit:
        emit_projection("routed_projection", "train", selected[Table])
        emit_projection("routed_projection", "query", projected[Table])


def nested_routed_output_projection[dtype: DType](emit: Bool) raises:
    comptime Table = ColumnTable[dtype]
    comptime Array = NDArray[dtype]
    var x = blobs[dtype](45, 4)
    var query = blobs[dtype](7, 4, offset=45)
    var y = labels(45)
    var outer_weights = score_weights[dtype](45)
    var inner_weights = score_weights[dtype](45, offset=3)
    var metadata = {"outer_weight": outer_weights.copy(), "inner_weight": inner_weights.copy()}
    var pipe = make_pipeline(
        StandardScaler[dtype](), StandardScaler[dtype](),
        LinearDiscriminantAnalysis[dtype](n_components=2),
    )
    _ = pipe.transformer.set_fit_request(sample_weight=String("outer_weight"))
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit_transform_output(
            x, y.copy(), metadata={"outer_weight": outer_weights.copy(), "sample_weight": inner_weights.copy()},
        )
    _ = pipe.estimator.transformer.set_fit_request(sample_weight=String("inner_weight"))
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.fit_transform_output(x, y.copy(), metadata={"extra": outer_weights.copy()})
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.estimator.__sklearn_is_fitted__())

    var outer = StandardScaler[dtype]()
    var inner = StandardScaler[dtype]()
    var lda = LinearDiscriminantAnalysis[dtype](n_components=2)
    var scaled = outer.fit_transform(x, sample_weight=outer_weights)
    var twice_scaled = inner.fit_transform(scaled, sample_weight=inner_weights)
    var expected = lda.fit_transform(twice_scaled, y.copy())
    var expected_query = lda.transform(inner.transform(outer.transform(query)))
    var dense = pipe.fit_transform_output(x, y.copy(), metadata=metadata)
    assert_true(dense.isa[Array]())
    same(dense[Array], expected)

    var fresh = clone(pipe.set_output(transform="table"))
    var training = fresh.fit_transform_output(x, y.copy(), metadata=metadata)
    var projected = fresh.transform_output(query)
    assert_true(training.isa[Table]())
    assert_true(projected.isa[Table]())
    same(training[Table].values(), expected)
    same(projected[Table].values(), expected_query)
    same(fresh.transformer.mean_.value(), outer.mean_.value())
    same(fresh.estimator.transformer.mean_.value(), inner.mean_.value())
    for schema in [training[Table].schema(), projected[Table].schema()]:
        assert_equal(schema.names, lda.get_feature_names_out())
        assert_equal(schema.dtypes, [String(dtype), String(dtype)])
    if emit:
        emit_projection("nested_weighted_output_projection", "train", training[Table])
        emit_projection("nested_weighted_output_projection", "query", projected[Table])


def nested_copy_projection[dtype: DType](emit: Bool) raises:
    var x = blobs[dtype](45, 4)
    var query = blobs[dtype](7, 4, offset=45)
    var before = query.copy()
    var pipe = make_pipeline(
        StandardScaler[dtype](), StandardScaler[dtype](),
        LinearDiscriminantAnalysis[dtype](n_components=2),
    )
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_output(query, metadata={"copy": False})
    _ = pipe.fit(x, labels(45))
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.transform_output(query, metadata={"copy": False})
    _ = pipe.transformer.set_transform_request(copy=String("outer_copy"))
    _ = pipe.estimator.transformer.set_transform_request(copy=String("inner_copy"))
    var wrong_width = blobs[dtype](7, 3, offset=45)
    with assert_raises(contains="TypeError: Pipeline.transform_table"):
        _ = pipe.transform_table(wrong_width, metadata={"inner_copy": False, "unknown": True})
    with assert_raises(contains="TypeError: Pipeline.transform_output"):
        _ = pipe.transform_output(wrong_width, metadata={"inner_copy": False, "unknown": True})
    var copy_metadata = {"outer_copy": True, "inner_copy": False}
    var projected = pipe.transform(query, metadata=copy_metadata)
    var dense_output = pipe.transform_output(query, metadata=copy_metadata)
    same(dense_output[NDArray[dtype]], projected)
    _ = pipe.set_output(transform="table")
    var table_output = pipe.transform_output(query, metadata=copy_metadata)
    ref table = table_output[ColumnTable[dtype]]
    var default_output = pipe.transform_output(query, metadata=Dict[String, Bool]())
    same(default_output[ColumnTable[dtype]].values(), projected)
    same(pipe.transform_table(query, metadata=copy_metadata).values(), projected)
    assert_equal(table.values().shape[0], 7)
    assert_equal(table.values().shape[1], 2)
    same(table.values(), projected)
    same(table.values(), pipe.transform(query))
    var prefix = make_pipeline(StandardScaler[dtype](), StandardScaler[dtype]())
    var nested_prefix = make_pipeline(prefix^, LinearDiscriminantAnalysis[dtype](n_components=2))
    _ = nested_prefix.fit(x, labels(45))
    _ = nested_prefix.transformer.transformer.set_transform_request(copy="outer_copy")
    _ = nested_prefix.transformer.estimator.set_transform_request(copy="inner_copy")
    same(nested_prefix.transform(query, metadata=copy_metadata), projected)
    _ = nested_prefix.set_output(transform="table")
    var prefix_output = nested_prefix.transform_output(query, metadata=copy_metadata)
    same(prefix_output[ColumnTable[dtype]].values(), projected)
    assert_equal(prefix_output[ColumnTable[dtype]].schema().names, table.schema().names)
    assert_equal(table.schema().names, pipe.get_feature_names_out())
    assert_equal(table.schema().dtypes, [String(dtype), String(dtype)])
    _ = pipe.transformer.set_transform_request(copy=True)
    _ = pipe.estimator.transformer.set_transform_request(copy=True)
    var shared_output = pipe.transform_output(query, metadata={"copy": False})
    same(shared_output[ColumnTable[dtype]].values(), projected)
    same(query, before)
    if emit:
        var train = pipe.transform_table(x)
        for name in train.schema().names:
            print("nested_copy_projection_column", String(dtype), "train", name)
        for name in table.schema().names:
            print("nested_copy_projection_column", String(dtype), "query", name)
        for row in range(train.values().shape[0]):
            print("nested_copy_projection", String(dtype), "train",
                train.values().item(row, 0), train.values().item(row, 1))
        for row in range(table.values().shape[0]):
            print("nested_copy_projection", String(dtype), "query",
                table.values().item(row, 0), table.values().item(row, 1))


def routed_fit_weights[
    dtype: DType, Model: SupervisedEstimator & ProbabilityPredictor & Deinitable,
](var model: Model, kind: String, emit: Bool) raises where not conforms_to(
    Model, WeightedSupervisedEstimator
) and Model.Input == NDArray[dtype] and Model.Target == List[Int] and Model.Probabilities == NDArray[dtype]:
    var x = blobs[dtype](45, 4)
    var query = blobs[dtype](7, 4, offset=45)
    var targets = labels(45)
    ref y = rebind[Model.Target](targets)
    var weights = score_weights[dtype](45)
    var standard = {"sample_weight": weights.copy()}
    var alias_weights = {"training_weight": weights.copy()}
    var pipe = make_pipeline(StandardScaler[dtype](), clone(model))

    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit(x, y, metadata=standard)
    _ = pipe.transformer.set_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.fit(x, y, metadata=standard)
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.__sklearn_is_fitted__())

    var scaler = StandardScaler[dtype]()
    var scaled = scaler.fit_transform(x, sample_weight=weights)
    _ = model.fit(rebind[Model.Input](scaled), y)
    var expected = rebind_var[NDArray[dtype]](model.predict_proba(rebind[Model.Input](scaler.transform(query))))
    _ = pipe.transformer.set_fit_request(sample_weight=True)
    _ = pipe.fit(x, y, metadata=standard)
    same(pipe.transformer.mean_.value(), scaler.mean_.value())
    same(rebind_var[NDArray[dtype]](pipe.predict_proba(query)), expected)
    var unexpected = standard.copy()
    unexpected["unknown"] = weights.copy()
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.fit(x, y, metadata=unexpected)
    same(rebind_var[NDArray[dtype]](pipe.predict_proba(query)), expected)

    _ = pipe.transformer.set_fit_request(sample_weight=String("training_weight"))
    var fresh = clone(pipe)
    with assert_raises(contains="unexpected metadata"):
        _ = fresh.fit(x, y, metadata=standard)
    _ = fresh.fit(x, y, metadata=alias_weights)
    var routed = rebind_var[NDArray[dtype]](fresh.predict_proba(query))
    var routed_mean = fresh.transformer.mean_.value().copy()
    same(routed_mean, scaler.mean_.value())
    same(routed, expected)

    var plain = make_pipeline(StandardScaler[dtype](), clone(model))
    _ = plain.fit(x, y)
    assert_true(plain.transformer.mean_.value().item(0) != scaler.mean_.value().item(0))
    _ = fresh.fit(x, y, metadata=Dict[String, NDArray[dtype]]())
    same(fresh.transformer.mean_.value(), plain.transformer.mean_.value())
    same(
        rebind_var[NDArray[dtype]](fresh.predict_proba(query)),
        rebind_var[NDArray[dtype]](plain.predict_proba(query)),
    )

    if emit:
        for feature in range(routed_mean.size):
            print("routed_fit_mean", String(dtype), kind, routed_mean.item(feature))
        for row in range(routed.shape[0]):
            print("routed_fit", String(dtype), kind,
                  routed.item(row, 0), routed.item(row, 1), routed.item(row, 2))


def routed_scores[dtype: DType](emit: Bool) raises:
    var pipe = make_pipeline(StandardScaler[dtype](), LinearDiscriminantAnalysis[dtype]())
    var x = blobs[dtype](45, 4)
    var y = labels(45)
    var weights = score_weights[dtype](45)
    var standard = {"sample_weight": weights.copy()}
    with assert_raises(contains="NotFittedError"):
        _ = pipe.score(x, y, metadata=standard)

    _ = pipe.fit(x, y)
    # Use the same labels on both reference and native sides, with one flipped.
    y[0] = 1
    var plain = pipe.score(x, y)
    var weighted = pipe.score(x, y, sample_weight=weights.copy())
    assert_true(plain != weighted)
    assert_equal(pipe.score(x, y, metadata=Dict[String, NDArray[dtype]]()), plain)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.score(x, y, metadata=standard)

    _ = pipe.estimator.set_score_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.score(x, y, metadata=standard)
    _ = pipe.estimator.set_score_request(sample_weight=True)
    assert_equal(pipe.score(x, y, metadata=standard), weighted)

    _ = pipe.estimator.set_score_request(sample_weight=String("validation_weight"))
    var aliased = {"validation_weight": weights.copy()}
    var routed = pipe.score(x, y, metadata=aliased)
    assert_equal(routed, weighted)
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.score(x, y, metadata=standard)

    var qda = make_pipeline(StandardScaler[dtype](), QuadraticDiscriminantAnalysis[dtype]())
    _ = qda.estimator.set_score_request(sample_weight=String("validation_weight"))
    _ = qda.fit(x, labels(45))
    var qda_routed = qda.score(x, y, metadata=aliased)
    assert_equal(qda_routed, qda.score(x, y, sample_weight=weights.copy()))
    assert_true(qda_routed != qda.score(x, y))

    _ = pipe.transformer.set_transform_request(copy=String("query_copy"))
    _ = qda.transformer.set_transform_request(copy=String("query_copy"))
    var copy_metadata = {"query_copy": False}
    var query_before = x.copy()
    var lda_copy = pipe.score(x, y, copy_metadata=copy_metadata)
    var qda_copy = qda.score(x, y, copy_metadata=copy_metadata)
    var lda_combined = pipe.score(x, y, copy_metadata=copy_metadata, metadata=aliased)
    var qda_combined = qda.score(x, y, copy_metadata=copy_metadata, metadata=aliased)
    assert_equal(lda_copy, plain)
    assert_equal(qda_copy, qda.score(x, y))
    assert_equal(lda_combined, routed)
    assert_equal(qda_combined, qda_routed)
    assert_equal(pipe.score(x, y, copy_metadata=Dict[String, Bool](), metadata=aliased), routed)
    assert_equal(pipe.score(x, y, copy_metadata=copy_metadata, metadata=Dict[String, NDArray[dtype]]()), plain)
    with assert_raises(contains="TypeError: Pipeline.score"):
        _ = pipe.score(x, y, copy_metadata={"unknown": False}, metadata=aliased)
    same(x, query_before)

    aliased["unexpected"] = weights.copy()
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.score(x, y, metadata=aliased)
    with assert_raises(contains="TypeError: Pipeline.score"):
        _ = pipe.score(x, y, copy_metadata=copy_metadata, metadata=aliased)
    if emit:
        print("routed_score", String(dtype), "lda", routed)
        print("routed_score", String(dtype), "qda", qda_routed)
        print("routed_score_copy", String(dtype), "lda", lda_copy, lda_combined)
        print("routed_score_copy", String(dtype), "qda", qda_copy, qda_combined)


def nested_routed_scores[dtype: DType](emit: Bool) raises:
    var pipe = make_pipeline(
        StandardScaler[dtype](),
        make_pipeline(StandardScaler[dtype](), LinearDiscriminantAnalysis[dtype]()),
    )
    var x = blobs[dtype](45, 4)
    var y = labels(45)
    var weights = score_weights[dtype](45)
    var standard = {"sample_weight": weights.copy()}
    var aliased = {"validation_weight": weights.copy()}
    with assert_raises(contains="NotFittedError"):
        _ = pipe.score(x, y, metadata=standard)

    _ = pipe.fit(x, y)
    y[0] = 1
    var plain = pipe.score(x, y)
    var weighted = pipe.score(x, y, sample_weight=weights.copy())
    assert_true(plain != weighted)
    assert_equal(pipe.score(x, y, metadata=Dict[String, NDArray[dtype]]()), plain)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.score(x, y, metadata=standard)

    _ = pipe.estimator.estimator.set_score_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.score(x, y, metadata=standard)
    _ = pipe.estimator.estimator.set_score_request(sample_weight=True)
    assert_equal(pipe.score(x, y, metadata=standard), weighted)
    _ = pipe.estimator.estimator.set_score_request(sample_weight=String("validation_weight"))
    var routed = pipe.score(x, y, metadata=aliased)
    assert_equal(routed, weighted)
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.score(x, y, metadata=standard)

    var qda = make_pipeline(
        StandardScaler[dtype](),
        make_pipeline(StandardScaler[dtype](), QuadraticDiscriminantAnalysis[dtype]()),
    )
    _ = qda.estimator.estimator.set_score_request(sample_weight=String("validation_weight"))
    _ = qda.fit(x, labels(45))
    var qda_routed = qda.score(x, y, metadata=aliased)
    assert_equal(qda_routed, qda.score(x, y, sample_weight=weights.copy()))
    assert_true(qda_routed != qda.score(x, y))

    _ = pipe.transformer.set_transform_request(copy=String("outer_copy"))
    _ = pipe.estimator.transformer.set_transform_request(copy=String("inner_copy"))
    _ = qda.transformer.set_transform_request(copy=String("outer_copy"))
    _ = qda.estimator.transformer.set_transform_request(copy=String("inner_copy"))
    var query_before = x.copy()
    var both = {"outer_copy": True, "inner_copy": False}
    var lda_inner = pipe.score(x, y, copy_metadata={"inner_copy": False})
    var qda_inner = qda.score(x, y, copy_metadata={"inner_copy": False})
    var lda_both = pipe.score(x, y, copy_metadata=both, metadata=aliased)
    var qda_both = qda.score(x, y, copy_metadata=both, metadata=aliased)
    assert_equal(lda_inner, plain)
    assert_equal(qda_inner, qda.score(x, y))
    assert_equal(lda_both, routed)
    assert_equal(qda_both, qda_routed)
    same(x, query_before)

    aliased["unexpected"] = weights.copy()
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.score(x, y, metadata=aliased)
    if emit:
        print("routed_score", String(dtype), "nested_lda", routed)
        print("routed_score", String(dtype), "nested_qda", qda_routed)
        print("routed_score_copy", String(dtype), "nested_lda", lda_inner, lda_both)
        print("routed_score_copy", String(dtype), "nested_qda", qda_inner, qda_both)


def cloned_pipeline() raises:
    var x = blobs[DType.float64](45, 4)
    var y = labels(45)
    var pipe = make_pipeline(StandardScaler(), LDA(solver="svd"))
    _ = pipe.fit(x, y)
    var fresh = clone(pipe)
    assert_false(fresh.estimator.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = fresh.estimator.get_n_features_in()
    # Typed nested set_params (sklearn: set_params(lineardiscriminantanalysis__solver="lsqr")).
    var params = fresh.get_params()
    params.estimator.solver = "lsqr"
    params.estimator.shrinkage = 0.3
    _ = fresh.set_params(params)
    _ = fresh.fit(x, y)
    var scaler = StandardScaler()
    var z = scaler.fit_transform(x)
    var lda = LDA(solver="lsqr", shrinkage=0.3)
    _ = lda.fit(z, y)
    same_labels(fresh.predict(x), lda.predict(scaler.transform(x)))
    assert_equal(pipe.estimator.solver, "svd")
    assert_true(pipe.estimator.xbar_.__bool__())
    assert_false(fresh.estimator.xbar_.__bool__())


def apply_shrinkage[dtype: DType](
    mut estimator: LinearDiscriminantAnalysis[dtype], params: Dict[String, Float64],
) raises:
    for key in params.keys():
        if key != "shrinkage":
            raise Error("ValueError: unsupported LDA search parameter " + key)
        _ = estimator.set_params(shrinkage=Shrinkage(params[key]))


def cross_validation_and_search[dtype: DType](emit: Bool) raises:
    comptime Model = LinearDiscriminantAnalysis[dtype]
    comptime Adapter = DenseSupervisedAdapter[Model, List[Int], dtype]
    # Grouped, unequal class counts make default stratification observable.
    var order = IndexArray(Shape(61))
    var y = List[Int](capacity=61)
    for label in range(3):
        for source_row in range(label, 61, 3):
            order.unsafe_set(len(y), Int64(source_row))
            y.append(label)
    var x = select_rows(blobs[dtype](61, 4), order)

    var model = Model(solver="lsqr", shrinkage=0.25)
    var adapter = Adapter()
    var scores = cross_val_score[Adapter](model, x, y, adapter)
    var splits = adapter.default_cv(x, y)
    assert_equal(scores.size, 5)
    for fold in range(scores.size):
        ref split = splits[fold]
        var train_x = adapter.input_rows(x, split.train, split.train)
        var train_y = adapter.target_rows(y, split.train)
        var test_x = adapter.input_rows(x, split.test, split.train)
        var test_y = adapter.target_rows(y, split.test)
        var by_hand = clone(model)
        _ = by_hand.fit(train_x, train_y)
        assert_equal(scores.item(fold), by_hand.score(test_x, test_y))
        if emit:
            print("lda_cv", String(dtype), fold, scores.item(fold))
            for row in range(split.test.size):
                print("lda_index", String(dtype), fold, split.test.item(row))

    var grid = Dict[String, List[Float64]]()
    grid["shrinkage"] = [1.0, 0.25, 0.0, 0.7]
    var search = GridSearchCV[Adapter](model, grid, Adapter(apply_shrinkage[dtype]))
    _ = search.fit(x, y)
    assert_false(model.__sklearn_is_fitted__())
    assert_equal(search.n_splits_(), 5)
    assert_equal(search.best_index_(), 2)
    assert_equal(search.best_params_()["shrinkage"], 0.0)
    assert_equal(search.best_score_(), 1.0)
    assert_false(clone(search).__sklearn_is_fitted__())

    var expected = Model(solver="lsqr", shrinkage=0.0)
    _ = expected.fit(x, y)
    var prediction = search.predict(x)
    same_labels(prediction, expected.predict(x))
    var results = search.cv_results_()
    for fold in range(scores.size):
        assert_equal(results.scores.test_scores.item(1, fold, 0), scores.item(fold))
    if emit:
        for candidate in range(len(results.params)):
            print("lda_mean", String(dtype), candidate, results.mean_test_score.item(candidate, 0))
            print("lda_rank", String(dtype), candidate, results.rank_test_score.item(candidate, 0))
            for fold in range(scores.size):
                print("lda_fold", String(dtype), candidate, fold, results.scores.test_scores.item(candidate, fold, 0))
        print("lda_best", String(dtype), search.best_index_())
        for row in range(len(prediction)):
            print("lda_predict", String(dtype), prediction[row])


def main() raises:
    comptime assert not conforms_to(
        Pipeline[StandardScaler[], QuadraticDiscriminantAnalysis[]], TransformingPipeline,
    )
    comptime assert not conforms_to(
        Pipeline[StandardScaler[], QuadraticDiscriminantAnalysis[]], FitTransformer,
    )
    comptime assert not conforms_to(
        Pipeline[StandardScaler[], QuadraticDiscriminantAnalysis[]], LabeledTransformer,
    )
    comptime assert not conforms_to(
        Pipeline[StandardScaler[], QuadraticDiscriminantAnalysis[]], ConfigurableTransformOutput,
    )
    scaled_lda[DType.float64]()
    scaled_lda[DType.float32]()
    var args = argv()
    var emit = len(args) == 2 and args[1] == "--composition-parity"
    routed_inference[DType.float64](LinearDiscriminantAnalysis[DType.float64](), "lda", emit)
    routed_inference[DType.float32](LinearDiscriminantAnalysis[DType.float32](), "lda", emit)
    routed_inference[DType.float64](QuadraticDiscriminantAnalysis[DType.float64](), "qda", emit)
    routed_inference[DType.float32](QuadraticDiscriminantAnalysis[DType.float32](), "qda", emit)
    nested_routed_inference[DType.float64](LinearDiscriminantAnalysis[DType.float64](), "lda", emit)
    nested_routed_inference[DType.float32](LinearDiscriminantAnalysis[DType.float32](), "lda", emit)
    nested_routed_inference[DType.float64](QuadraticDiscriminantAnalysis[DType.float64](), "qda", emit)
    nested_routed_inference[DType.float32](QuadraticDiscriminantAnalysis[DType.float32](), "qda", emit)
    scaled_lda_projection[DType.float64](emit)
    scaled_lda_projection[DType.float32](emit)
    runtime_output_projections[DType.float64](emit)
    runtime_output_projections[DType.float32](emit)
    routed_projection[DType.float64](emit)
    routed_projection[DType.float32](emit)
    nested_routed_output_projection[DType.float64](emit)
    nested_routed_output_projection[DType.float32](emit)
    nested_copy_projection[DType.float64](emit)
    nested_copy_projection[DType.float32](emit)
    lda_then_qda[DType.float64]()
    lda_then_qda[DType.float32]()
    routed_fit_weights[DType.float64](LinearDiscriminantAnalysis[](), "lda", emit)
    routed_fit_weights[DType.float32](LinearDiscriminantAnalysis[DType.float32](), "lda", emit)
    routed_fit_weights[DType.float64](QuadraticDiscriminantAnalysis[](), "qda", emit)
    routed_fit_weights[DType.float32](QuadraticDiscriminantAnalysis[DType.float32](), "qda", emit)
    routed_scores[DType.float64](emit)
    routed_scores[DType.float32](emit)
    nested_routed_scores[DType.float64](emit)
    nested_routed_scores[DType.float32](emit)
    cloned_pipeline()
    cross_validation_and_search[DType.float64](emit)
    cross_validation_and_search[DType.float32](emit)
    print("PASS: discriminant analysis pipeline, clone, cross-validation and grid search")
