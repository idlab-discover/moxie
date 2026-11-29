"""Metadata requests through frozen production estimators."""

from std.testing import assert_equal, assert_false, assert_raises, assert_true

from moxie.base import (
    ConfigurableTransformOutput, FitTransformer, LabeledTransformer,
    SupervisedEstimator, UnsupervisedEstimator, WeightedIncrementalClassifier,
    WeightedUnsupervisedEstimator, clone,
)
from moxie.compose import ColumnTable
from moxie.cross_decomposition import PLSRegression, TableProjection
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.frozen import FrozenEstimator
from moxie.isotonic import IsotonicRegression
from moxie.metadata_routing import (
    FitMetadataRequestProvider,
    FitScoreMetadataRequestProvider,
    InverseTransformCopyRequestProvider,
    MetadataRequest,
    MutableTransformCopyRequestProvider,
    PartialFitClassesRequestProvider,
    PartialFitMetadataRequestProvider,
    PredictCopyRequestProvider,
    TransformCopyRequestProvider,
)
from moxie.naive_bayes import GaussianNB
from moxie.pipeline import (
    FeatureUnion, Passthrough, Pipeline, TransformerPipeline, UnionPair,
    UnionSentinel, make_pipeline, union_step,
)
from moxie.preprocessing import StandardScaler
from numojo import NDArray, NDArrayStrides, Shape, array


def consume_requests[M: FitScoreMetadataRequestProvider](model: M):
    var requests = model.get_metadata_routing()
    print("fit_alias", requests.fit.requested_name().or_else(""))
    print("score_alias", requests.score.requested_name().or_else(""))


def resolve_fit_only_request[M: FitMetadataRequestProvider](
    model: M, metadata: Dict[String, NDArray[DType.float64]],
) raises -> Optional[NDArray[DType.float64]]:
    return model.get_metadata_routing().route(metadata)


def check_fit_only_request() raises:
    comptime assert not conforms_to(
        FrozenEstimator[IsotonicRegression[]], FitMetadataRequestProvider
    )
    var frozen = FrozenEstimator(StandardScaler())
    var metadata = Dict[String, NDArray[DType.float64]]()
    metadata["sample_weight"] = array[DType.float64]([1.0, 2.0], [2])
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = resolve_fit_only_request(frozen, metadata)

    var configured = StandardScaler()
    _ = configured.set_fit_request(sample_weight="scaler_fit_weights")
    _ = frozen.set_params(estimator=configured^)
    var nested = FrozenEstimator(clone(frozen))
    assert_false(nested.__sklearn_is_fitted__())
    assert_false(Bool(resolve_fit_only_request(nested, metadata)))
    var snapshot = nested.get_metadata_routing()
    var alias_name = snapshot.requested_name().or_else("")
    assert_equal(alias_name, "scaler_fit_weights")
    snapshot.set(False)
    metadata[alias_name] = array[DType.float64]([1.0, 2.0], [2])

    var replacement = StandardScaler()
    _ = replacement.set_fit_request(sample_weight=False)
    _ = frozen.set_params(estimator=replacement^)
    assert_false(Bool(resolve_fit_only_request(frozen, metadata)))
    var weights = resolve_fit_only_request(nested, metadata)
    assert_true(Bool(weights))
    var values = weights.value().tolist()
    assert_equal(values, [1.0, 2.0])
    print("fit_only_alias", alias_name)
    print("fit_only_weights", values[0], values[1])


def check_routed_fit_weight() raises:
    comptime FrozenScaler = FrozenEstimator[StandardScaler[]]
    comptime assert conforms_to(FrozenScaler, WeightedUnsupervisedEstimator)
    comptime assert not conforms_to(FrozenScaler, FitTransformer)
    var X = array[DType.float64]([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], [6, 1])
    var y: List[Int] = [0, 0, 0, 1, 1, 1]
    var query = array[DType.float64]([-2.0, 2.0], [2, 1])
    var metadata: Dict[String, NDArray[DType.float64]] = {
        "scaler_fit_weights": array[DType.float64]([99.0, 1.0, 1.0, 1.0, 1.0, 1.0], [6]),
    }
    var scaler = StandardScaler()
    _ = scaler.set_fit_request(sample_weight="scaler_fit_weights")
    var unfitted = Pipeline(FrozenEstimator(clone(scaler)), LinearDiscriminantAnalysis())
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.fit(X, y, metadata=metadata)
    assert_false(unfitted.estimator.__sklearn_is_fitted__())

    _ = scaler.fit(array[DType.float64]([0.0, 2.0], [2, 1]))
    var frozen = FrozenEstimator(scaler^)
    var prefix = FrozenEstimator(clone(frozen))
    var pipe = Pipeline(prefix^, LinearDiscriminantAnalysis())
    var unknown: Dict[String, NDArray[DType.float64]] = {"unknown": metadata["scaler_fit_weights"].copy()}
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.fit(X, y, metadata=unknown)
    assert_false(pipe.estimator.__sklearn_is_fitted__())

    _ = pipe.fit(X, y, metadata=metadata)
    var predictions = pipe.predict(query)
    assert_equal(predictions, [0, 1])
    var scaled = pipe.transformer.transform(query).tolist()
    assert_equal(scaled, [-3.0, 1.0])
    assert_equal(frozen.transform(query).tolist(), scaled)

    var projection = pipe.fit_transform(X, y.copy(), metadata=metadata)
    var explicit = LinearDiscriminantAnalysis()
    var expected = explicit.fit_transform(frozen.transform(X), y^)
    assert_equal(projection.tolist(), expected.tolist())
    print("routed_fit_predictions", predictions[0], predictions[1])
    print("routed_fit_scaled", scaled[0], scaled[1])


def check_transform_request() raises:
    comptime assert not conforms_to(
        FrozenEstimator[IsotonicRegression[]], TransformCopyRequestProvider
    )
    var X = array[DType.float64]([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], [6, 1])
    var y: List[Int] = [0, 0, 0, 1, 1, 1]
    var query = array[DType.float64]([-2.0, 2.0], [2, 1])
    var scaler = StandardScaler()
    _ = scaler.set_transform_request(copy="scaler_copy").fit(X)
    var frozen = FrozenEstimator(scaler^)
    var nested = FrozenEstimator(clone(frozen))
    var request = nested.get_transform_request()
    var alias_name = request.requested_name().or_else("")
    request.set(False)
    assert_equal(nested.get_transform_request().requested_name().or_else(""), alias_name)

    var pipe = Pipeline(nested^, LinearDiscriminantAnalysis())
    _ = pipe.fit(X, y)
    var predictions = pipe.predict(query, metadata={"scaler_copy": False})
    assert_equal(predictions, pipe.predict(query))
    assert_equal(query.tolist(), [-2.0, 2.0])
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.predict(query, metadata={"unknown": False})
    print("transform_alias", alias_name)
    print("routed_predictions", predictions[0], predictions[1])


def transform_with_copy[M: MutableTransformCopyRequestProvider](
    model: M, mut X: M.Input, metadata: Dict[String, Bool],
) raises -> M.Transformed:
    var copy = model.get_transform_request().route(metadata)
    return model.transform(X, copy=copy)


def check_transform_results[dtype: DType]() raises:
    comptime Dense = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var X = array[dtype]([1.0, 3.0, 5.0, 7.0], [4, 1])
    var query = array[dtype]([2.0, 6.0], [2, 1])
    var scaler = StandardScaler[dtype](with_std=False)
    _ = scaler.set_transform_request(copy="scaler_copy")
    var unfitted = FrozenEstimator(clone(scaler))
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.transform_table(query)
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.transform_output(query, copy=False)

    _ = scaler.fit(X)
    var labeled = scaler.copy()
    _ = labeled.set_output(transform="table")
    var frozen = FrozenEstimator(scaler^)
    var configured = FrozenEstimator(clone(FrozenEstimator(labeled^)))
    comptime assert not conforms_to(type_of(configured), ConfigurableTransformOutput)
    comptime assert not conforms_to(type_of(configured), LabeledTransformer)
    _ = configured.fit(query)
    var copy = configured.get_transform_request().route({"scaler_copy": False})
    var dense = frozen.transform_output(query)
    var table = configured.transform_table(query, copy=copy)
    var selected = configured.transform_output(query, copy=copy)
    var ordinary = configured.transform_output(query)
    assert_true(dense.isa[Dense]())
    assert_true(selected.isa[Table]())
    assert_true(ordinary.isa[Table]())
    assert_equal(configured.transform_table(query).values().tolist(), table.values().tolist())
    assert_equal(ordinary[Table].values().tolist(), table.values().tolist())
    assert_equal(dense[Dense].tolist(), table.values().tolist())
    assert_equal(selected[Table].values().tolist(), table.values().tolist())
    ref names = table.schema().names
    assert_equal(selected[Table].schema().names, names)
    assert_equal(ordinary[Table].schema().names, names)
    var pipe = TransformerPipeline(Passthrough[Dense](), clone(configured))
    _ = pipe.fit(X)
    var pipe_table = pipe.transform_table(query, metadata={"scaler_copy": False})
    var pipe_output = pipe.transform_output(query, metadata={"scaler_copy": False})
    assert_equal(pipe.transform_table(query).schema().names, names)
    assert_true(pipe.transform_output(query).isa[Table]())
    assert_equal(pipe_table.schema().names, names)
    assert_equal(pipe_output[Table].schema().names, names)
    assert_equal(pipe_table.values().tolist(), table.values().tolist())
    assert_equal(pipe_output[Table].values().tolist(), table.values().tolist())
    with assert_raises(contains="unexpected"):
        _ = pipe.transform_output(query, metadata={"unknown_copy": False})
    var wrapped = FrozenEstimator(clone(FrozenEstimator(pipe^)))
    var metadata: Dict[String, Bool] = {"scaler_copy": False}
    var wrapped_table = wrapped.transform_table(query, metadata=metadata)
    var wrapped_output = wrapped.transform_output(query, metadata=metadata)
    assert_equal(wrapped_table.schema().names, names)
    assert_equal(wrapped_table.values().tolist(), table.values().tolist())
    assert_equal(wrapped_output[Table].schema().names, names)
    assert_equal(wrapped_output[Table].values().tolist(), table.values().tolist())
    var outer = TransformerPipeline(Passthrough[Dense](), clone(wrapped))
    assert_equal(outer.transform_table(query, metadata=metadata).values().tolist(), table.values().tolist())
    var outer_output = outer.transform_output(query, metadata=metadata)
    assert_equal(outer_output[Table].values().tolist(), table.values().tolist())
    var wrapped_dense = wrapped.transform(query, metadata=metadata)
    assert_equal(wrapped_dense.tolist(), table.values().tolist())
    assert_equal(wrapped_dense.shape[0], query.shape[0])
    assert_equal(wrapped_dense.shape[1], query.shape[1])
    assert_equal(outer.transform(query, metadata=metadata).tolist(), wrapped_dense.tolist())
    var inplace_query = query.copy()
    assert_equal(wrapped.transform_inplace(inplace_query, metadata=metadata).tolist(), wrapped_dense.tolist())
    assert_equal(inplace_query.tolist(), query.tolist())
    with assert_raises(contains="unexpected"):
        _ = wrapped.transform(query, metadata={"unknown_copy": False})
    var unfitted_pipe = FrozenEstimator(TransformerPipeline(Passthrough[Dense](), unfitted^))
    with assert_raises(contains="NotFittedError"):
        _ = unfitted_pipe.transform_table(query, metadata=metadata)
    with assert_raises(contains="NotFittedError"):
        _ = unfitted_pipe.transform(query, metadata=metadata)
    assert_equal(query.tolist(), [2.0, 6.0])
    var values = table.values().tolist()
    print("frozen_scaler_" + String(dtype) + "_names", names[0])
    print("frozen_scaler_" + String(dtype) + "_scores", values[0], values[1])


def check_mutable_transform_results() raises:
    comptime Table = ColumnTable[DType.float64]
    var X = array[DType.float64]([1.0, 3.0, 5.0, 7.0], [4, 1])
    var y = array[DType.float64]([5.0, 11.0, 17.0, 23.0], [4])
    var query = array[DType.float64]([2.0, 6.0], [2, 1])
    var model = PLSRegression(1, scale=False)
    _ = model.set_transform_request(copy="projection_copy")
    _ = model.set_output(transform="table")
    _ = model.fit(X, y)
    var frozen = FrozenEstimator(clone(FrozenEstimator(model^)))
    var copy = frozen.get_transform_request().route({"projection_copy": False})

    var ordinary = frozen.transform_table(query)
    var copied = frozen.transform_output(query, copy=True)
    assert_true(copied.isa[Table]())
    assert_equal(copied[Table].values().tolist(), ordinary.values().tolist())
    assert_equal(query.tolist(), [2.0, 6.0])
    var table_query = query.copy()
    var table = frozen.transform_table(table_query, copy=copy)
    var selected = frozen.transform_output(query, copy=copy)
    assert_true(selected.isa[Table]())
    ref names = table.schema().names
    var values = table.values().tolist()
    assert_equal(selected[Table].schema().names, names)
    assert_equal(ordinary.schema().names, names)
    assert_equal(ordinary.values().tolist(), values)
    assert_equal(selected[Table].values().tolist(), values)
    var centered = query.tolist()
    assert_equal(centered, [-2.0, 2.0])
    assert_equal(table_query.tolist(), centered)
    var pipe = Pipeline(Passthrough[NDArray[DType.float64]](), clone(frozen))
    _ = pipe.fit(X, y)
    var pipe_query = array[DType.float64]([2.0, 6.0], [2, 1])
    var pipe_table = pipe.transform_table(pipe_query, metadata={"projection_copy": False})
    var pipe_output = pipe.transform_output(pipe_query, metadata={"projection_copy": False})
    assert_equal(pipe_table.schema().names, names)
    assert_equal(pipe_output[Table].schema().names, names)
    assert_equal(pipe_table.values().tolist(), values)
    assert_equal(pipe_output[Table].values().tolist(), values)
    assert_equal(pipe_query.tolist(), [2.0, 6.0])
    var supervised = FrozenEstimator(pipe^)
    var supervised_table = supervised.transform_table(pipe_query, metadata={"projection_copy": False})
    var supervised_output = supervised.transform_output(pipe_query, metadata={"projection_copy": False})
    assert_equal(supervised_table.values().tolist(), values)
    assert_equal(supervised_output[Table].values().tolist(), values)
    assert_equal(pipe_query.tolist(), [2.0, 6.0])
    print("frozen_projection_names", names[0])
    print("frozen_projection_output_input", centered[0], centered[1])
    print("frozen_projection_output_scores", values[0], values[1])

    var final_model = PLSRegression(1, scale=False)
    _ = final_model.set_transform_request(copy="final_copy")
    _ = final_model.set_output(transform="table")
    _ = final_model.fit(X, y)
    var wrapped = FrozenEstimator(Pipeline(clone(frozen), final_model^))
    var metadata: Dict[String, Bool] = {"projection_copy": False, "final_copy": True}
    var wrapped_table = wrapped.transform_table(pipe_query, metadata=metadata)
    var wrapped_output = wrapped.transform_output(pipe_query, metadata=metadata)
    assert_equal(pipe_query.tolist(), [2.0, 6.0])
    var mutable_query = pipe_query.copy()
    with assert_raises(contains="unexpected"):
        _ = wrapped.transform_output_inplace(
            mutable_query, metadata={"projection_copy": False, "unknown_copy": False},
        )
    assert_equal(mutable_query.tolist(), pipe_query.tolist())
    var dense = wrapped.transform(pipe_query, metadata=metadata)
    assert_equal(dense.tolist(), wrapped_table.values().tolist())
    assert_equal(pipe_query.tolist(), [2.0, 6.0])
    with assert_raises(contains="unexpected"):
        _ = wrapped.transform_inplace(
            mutable_query, metadata={"projection_copy": False, "unknown_copy": False},
        )
    assert_equal(mutable_query.tolist(), pipe_query.tolist())
    assert_equal(wrapped.transform_inplace(mutable_query, metadata={}).tolist(), dense.tolist())
    assert_equal(wrapped.transform_inplace(
        mutable_query, metadata={"projection_copy": True, "final_copy": False},
    ).tolist(), dense.tolist())
    assert_equal(mutable_query.tolist(), pipe_query.tolist())
    var dense_inplace = wrapped.transform_inplace(mutable_query, metadata=metadata)
    assert_equal(dense_inplace.tolist(), dense.tolist())
    assert_equal(mutable_query.tolist(), centered)
    var dense_values = dense.tolist()
    print("frozen_pipeline_dense_scores", dense_values[0], dense_values[1])
    print("frozen_pipeline_dense_inplace_input", centered[0], centered[1])
    mutable_query = pipe_query.copy()
    var inplace_output = wrapped.transform_output_inplace(mutable_query, metadata=metadata)
    assert_equal(mutable_query.tolist(), centered)
    var inplace_table = wrapped.transform_table_inplace(pipe_query, metadata=metadata)
    assert_equal(pipe_query.tolist(), centered)
    assert_equal(inplace_table.schema().names, wrapped_table.schema().names)
    assert_equal(inplace_output[Table].schema().names, wrapped_table.schema().names)
    assert_equal(wrapped_output[Table].values().tolist(), wrapped_table.values().tolist())
    assert_equal(inplace_table.values().tolist(), wrapped_table.values().tolist())
    assert_equal(inplace_output[Table].values().tolist(), wrapped_table.values().tolist())
    var wrapped_values = wrapped_table.values().tolist()
    print("frozen_pipeline_output_names", wrapped_table.schema().names[0])
    print("frozen_pipeline_output_input", centered[0], centered[1])
    print("frozen_pipeline_output_scores", wrapped_values[0], wrapped_values[1])


def check_mutable_transform_request() raises:
    comptime assert not conforms_to(
        FrozenEstimator[StandardScaler[]], MutableTransformCopyRequestProvider
    )
    comptime assert not conforms_to(
        FrozenEstimator[PLSRegression[]], TransformCopyRequestProvider
    )
    var X = array[DType.float64]([1.0, 3.0, 5.0, 7.0], [4, 1])
    var y = array[DType.float64]([5.0, 11.0, 17.0, 23.0], [4])
    var query = array[DType.float64]([2.0, 6.0], [2, 1])
    var model = PLSRegression(1, scale=False)
    _ = model.set_transform_request(copy="projection_copy")
    var unfitted = FrozenEstimator(clone(model))
    with assert_raises(contains="NotFittedError"):
        _ = transform_with_copy(unfitted, query, {"projection_copy": False})
    assert_equal(query.tolist(), [2.0, 6.0])

    _ = model.fit(X, y)
    var frozen = FrozenEstimator(model^)
    var nested = FrozenEstimator(clone(frozen))
    var snapshot = nested.get_transform_request()
    assert_equal(snapshot.requested_name().or_else(""), "projection_copy")
    snapshot.set(False)
    var alias_name = nested.get_transform_request().requested_name().or_else("")
    assert_equal(alias_name, "projection_copy")

    var ordinary = nested.transform(query).tolist()
    assert_equal(nested.transform(query, copy=True).tolist(), ordinary)
    assert_equal(query.tolist(), [2.0, 6.0])
    assert_equal(transform_with_copy(nested, query, Dict[String, Bool]()).tolist(), ordinary)
    var unchanged = query.tolist()
    assert_equal(unchanged, [2.0, 6.0])
    var in_place = transform_with_copy(nested, query, {alias_name: False})
    assert_equal(in_place.ndim, 2)
    assert_equal(in_place.shape[0], 2)
    assert_equal(in_place.shape[1], 1)
    assert_equal(in_place.tolist(), ordinary)
    var centered = query.tolist()
    assert_equal(centered, [-2.0, 2.0])
    print("mutable_transform_copy_alias", alias_name)
    print("mutable_transform_copy_unchanged", unchanged[0], unchanged[1])
    print("mutable_transform_copy_centered", centered[0], centered[1])
    print("mutable_transform_copy_scores", ordinary[0], ordinary[1])

    var scaler = StandardScaler(with_std=False)
    _ = scaler.set_transform_request(copy="scale_copy").fit(X)
    var pipe = make_pipeline(scaler^, clone(nested), clone(frozen))
    var pipeline_query = array[DType.float64]([2.0, 6.0], [2, 1])
    var projected = pipe.transform(pipeline_query, metadata={alias_name: False})
    assert_equal(projected.tolist(), pipe.transform(pipeline_query).tolist())
    assert_equal(projected.tolist(), pipe.transform(
        pipeline_query, metadata={alias_name: True},
    ).tolist())
    assert_equal(projected.tolist(), pipe.transform(
        pipeline_query, metadata={"scale_copy": True},
    ).tolist())
    var after = pipeline_query.tolist()
    assert_equal(after, [2.0, 6.0])
    var scores = projected.tolist()
    print("nested_pipeline_transform_copy_scores", scores[0], scores[1])
    print("nested_pipeline_transform_copy_input", after[0], after[1])

    var expected = array[DType.float64]([7.0, 17.0], [2])
    var weights = array[DType.float64]([1.0, 3.0], [2])
    var regressor = PLSRegression(1, scale=False)
    _ = regressor.set_score_request(sample_weight="validation_weight")
    var tail = make_pipeline(clone(nested), regressor^)
    var predictor = Pipeline(StandardScaler(with_std=False), tail^)
    _ = predictor.fit(X, y)
    var metadata = {alias_name: False}
    var predictions = predictor.predict(pipeline_query, metadata=metadata).tolist()
    assert_equal(predictions, predictor.predict(pipeline_query).tolist())
    assert_equal(predictions, predictor.predict(pipeline_query, metadata={alias_name: True}).tolist())
    var score = predictor.score(
        pipeline_query, expected, copy_metadata=metadata,
        metadata={"validation_weight": weights.copy()},
    )
    assert_equal(score, predictor.score(pipeline_query, expected, sample_weight=weights^))
    with assert_raises(contains="unexpected metadata keys"):
        _ = predictor.predict(pipeline_query, metadata={alias_name: False, "extra": True})
    assert_equal(pipeline_query.tolist(), after)
    print("nested_mutable_prefix_predictions", predictions[0], predictions[1])
    print("nested_mutable_prefix_score", score)

    var first = predictor.estimator.predict(pipeline_query, metadata=metadata).tolist()
    assert_equal(first, predictor.estimator.predict(pipeline_query).tolist())
    assert_equal(first, predictor.estimator.predict(
        pipeline_query, metadata={alias_name: True},
    ).tolist())
    var first_weights: Dict[String, NDArray[DType.float64]] = {
        "validation_weight": array[DType.float64]([1.0, 3.0], [2]),
    }
    var first_score = predictor.estimator.score(
        pipeline_query, expected, copy_metadata=metadata, metadata=first_weights,
    )
    assert_equal(first_score, predictor.estimator.score(
        pipeline_query, expected, metadata=first_weights,
    ))
    with assert_raises(contains="unexpected metadata keys"):
        _ = predictor.estimator.predict(
            pipeline_query, metadata={alias_name: False, "extra": True},
        )
    var first_input = pipeline_query.tolist()
    assert_equal(first_input, [2.0, 6.0])
    print("first_mutable_prefix_predictions", first[0], first[1])
    print("first_mutable_prefix_score", first_score)
    print("first_mutable_prefix_input", first_input[0], first_input[1])

    var first_projection = make_pipeline(clone(nested), clone(frozen))
    var first_scores = first_projection.transform(pipeline_query, metadata=metadata).tolist()
    assert_equal(first_scores, first_projection.transform(pipeline_query).tolist())
    assert_equal(pipeline_query.tolist(), first_input)
    print("first_mutable_prefix_scores", first_scores[0], first_scores[1])

    # Fit the classifier separately because PLS and LDA use different target types.
    var classifier_scaler = StandardScaler(with_std=False)
    _ = classifier_scaler.fit(X)
    var classifier_projection = clone(nested)
    var lda = LinearDiscriminantAnalysis()
    _ = lda.fit(classifier_projection.transform(classifier_scaler.transform(X)), [0, 0, 1, 1])
    var classifier = Pipeline(classifier_scaler^, Pipeline(classifier_projection^, lda^))
    var classification_query = array[DType.float64]([3.5, 4.5], [2, 1])
    var copy_metadata = {alias_name: True}
    var probability = classifier.predict_proba(classification_query, metadata=metadata)
    var log_probability = classifier.predict_log_proba(classification_query, metadata=metadata)
    var decision = classifier.decision_function(classification_query, metadata=metadata)
    assert_equal(probability.tolist(), classifier.predict_proba(
        classification_query, metadata=copy_metadata,
    ).tolist())
    assert_equal(log_probability.tolist(), classifier.predict_log_proba(
        classification_query, metadata=copy_metadata,
    ).tolist())
    assert_equal(decision.tolist(), classifier.decision_function(
        classification_query, metadata=copy_metadata,
    ).tolist())
    assert_equal(classification_query.tolist(), [3.5, 4.5])
    var probabilities = probability.tolist()
    var log_probabilities = log_probability.tolist()
    var decisions = decision.tolist()
    print("nested_mutable_prefix_probability",
          probabilities[0], probabilities[1], probabilities[2], probabilities[3])
    print("nested_mutable_prefix_log_probability",
          log_probabilities[0], log_probabilities[1], log_probabilities[2], log_probabilities[3])
    print("nested_mutable_prefix_decision", decisions[0], decisions[1])

    var first_probability = classifier.estimator.predict_proba(
        classification_query, metadata=metadata,
    ).tolist()
    var first_log_probability = classifier.estimator.predict_log_proba(
        classification_query, metadata=metadata,
    ).tolist()
    var first_decision = classifier.estimator.decision_function(
        classification_query, metadata=metadata,
    ).tolist()
    assert_equal(first_probability, classifier.estimator.predict_proba(classification_query).tolist())
    assert_equal(first_log_probability, classifier.estimator.predict_log_proba(classification_query).tolist())
    assert_equal(first_decision, classifier.estimator.decision_function(classification_query).tolist())
    assert_equal(classification_query.tolist(), [3.5, 4.5])
    print("first_mutable_prefix_probability",
          first_probability[0], first_probability[1], first_probability[2], first_probability[3])
    print("first_mutable_prefix_log_probability",
          first_log_probability[0], first_log_probability[1], first_log_probability[2], first_log_probability[3])
    print("first_mutable_prefix_decision", first_decision[0], first_decision[1])

    var wrapped = FrozenEstimator(FrozenEstimator(classifier.estimator.copy()))
    assert_equal(wrapped.predict_proba(classification_query, metadata=metadata).tolist(), first_probability)
    assert_equal(wrapped.predict_log_proba(classification_query, metadata=metadata).tolist(), first_log_probability)
    assert_equal(wrapped.decision_function(classification_query, metadata=metadata).tolist(), first_decision)
    assert_equal(wrapped.decision_function(classification_query, metadata={}).tolist(), first_decision)

    var outer_scaler = classifier.transformer.copy()
    _ = outer_scaler.set_transform_request(copy="outer_copy")
    var outer = Pipeline(outer_scaler^, clone(wrapped))
    var outer_metadata = {alias_name: False, "outer_copy": True}
    assert_equal(outer.predict_proba(classification_query, metadata=outer_metadata).tolist(), probabilities)
    assert_equal(outer.predict_log_proba(classification_query, metadata=outer_metadata).tolist(), log_probabilities)
    assert_equal(outer.decision_function(classification_query, metadata=outer_metadata).tolist(), decisions)
    outer_metadata["unknown"] = True
    with assert_raises(contains="unexpected metadata keys"):
        _ = outer.decision_function(classification_query, metadata=outer_metadata)
    assert_equal(classification_query.tolist(), [3.5, 4.5])


def check_first_mutable_transform_view[dtype: DType](observation: String) raises:
    var X = array[dtype]([1, 3, 5, 7], [4, 1])
    var y = array[dtype]([5, 11, 17, 23], [4])
    var model = PLSRegression[dtype](1, scale=False)
    _ = model.set_transform_request(copy="projection_copy").fit(X, y)
    var pipe = TransformerPipeline(
        FrozenEstimator(TableProjection(model^)),
        Passthrough[ColumnTable[DType.float64], NDArray[dtype]](),
    )
    var backing = array[dtype]([99, 2, 99, 6], [2, 2])
    var query = backing.view_with_layout(Shape(2, 1), NDArrayStrides(-2, 1), 3)
    var projected = pipe.transform(query, metadata={"projection_copy": False})
    var copied = pipe.transform(query, metadata={"projection_copy": True})
    var ordinary = pipe.transform(query)
    var scores = projected.values().tolist()
    assert_equal(scores, copied.values().tolist())
    assert_equal(scores, ordinary.values().tolist())
    assert_equal(backing.tolist(), [99, 2, 99, 6])
    print(observation, scores[0], scores[1])


def check_pipeline_training_copy() raises:
    var X = array[DType.float64]([1, 3, 5, 7], [4, 1])
    var targets = array[DType.float64]([5, 11, 17, 23], [4])
    var pls = PLSRegression[DType.float64](1, scale=False)
    _ = pls.set_transform_request(copy="projection_copy").fit(X, targets)
    var scaler = StandardScaler[DType.float64](with_std=False)
    _ = scaler.set_transform_request(copy="fused_copy")
    var pipe = Pipeline(
        scaler^, Pipeline(FrozenEstimator(pls^), PLSRegression[DType.float64](1, scale=False)),
    )
    var queries = array[DType.float64]([3.5, 4.5], [2, 1])
    var backing = array[DType.float64]([99, 7, 99, 5, 99, 3, 99, 1], [4, 2])
    var training = backing.view_with_layout(Shape(4, 1), NDArrayStrides(-2, 1), 7)
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.fit(training, targets, metadata={"projection_copy": False, "fused_copy": False})
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    assert_false(pipe.__sklearn_is_fitted__())

    var unset_scaler = StandardScaler[DType.float64]()
    _ = unset_scaler.fit(X)
    var unset = Pipeline(FrozenEstimator(unset_scaler^), PLSRegression[DType.float64](1, scale=False))
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset.fit(training, targets, metadata={"copy": False})
    assert_false(unset.__sklearn_is_fitted__())

    var scores = pipe.fit(
        training, targets, metadata={"projection_copy": False},
    ).predict(queries).tolist()
    _ = pipe.fit(training, targets, metadata={"projection_copy": True})
    assert_equal(pipe.predict(queries).tolist(), scores)
    _ = pipe.fit(training, targets, metadata=Dict[String, Bool]())
    assert_equal(pipe.predict(queries).tolist(), scores)

    # A mutable-only first step works with strided borrowed input as well.
    _ = pipe.estimator.fit(training, targets, metadata={"projection_copy": False})
    var direct_scores = pipe.estimator.predict(queries).tolist()
    assert_equal(backing.tolist(), [99, 7, 99, 5, 99, 3, 99, 1])
    print("nested_pipeline_training_copy_predictions", scores[0], scores[1])
    print("first_pipeline_training_copy_predictions", direct_scores[0], direct_scores[1])
    var input_values = training.tolist()
    print("first_pipeline_training_copy_input", input_values[0], input_values[3])


def check_pipeline_fit_transform_copy() raises:
    var backing = array[DType.float64]([99, 7, 99, 5, 99, 3, 99, 1], [4, 2])
    var X = backing.view_with_layout(Shape(4, 1), NDArrayStrides(-2, 1), 7)
    var y = array[DType.float64]([5, 11, 17, 23], [4])
    var pls = PLSRegression[DType.float64](1, scale=False)
    _ = pls.set_transform_request(copy="projection_copy").fit(X, y)
    var final = PLSRegression[DType.float64](1, scale=False)
    _ = final.set_transform_request(copy="final_copy").fit(X, y)
    var scaler = StandardScaler[DType.float64](with_mean=False, with_std=False)
    _ = scaler.set_transform_request(copy="fused_copy")
    var pipe = Pipeline(
        scaler^, Pipeline(FrozenEstimator(pls^), FrozenEstimator(final^)),
    )
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.fit_transform(X, y.copy(), metadata={"projection_copy": False, "fused_copy": True})
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.fit(X, y, metadata={"final_copy": False})
    assert_false(pipe.transformer.__sklearn_is_fitted__())

    var result = pipe.fit_transform(
        X, y.copy(), metadata={"projection_copy": False, "final_copy": True},
    ).tolist()
    assert_equal(pipe.fit_transform(
        X, y.copy(), metadata={"projection_copy": True, "final_copy": False},
    ).tolist(), result)
    assert_equal(pipe.estimator.fit_transform(
        X, y.copy(), metadata={"projection_copy": False, "final_copy": True},
    ).tolist(), result)
    assert_equal(backing.tolist(), [99, 7, 99, 5, 99, 3, 99, 1])
    print("nested_pipeline_fit_transform_copy_scores", result[0], result[1], result[2], result[3])

    var union = FeatureUnion(union_step[DType.float64]("pipeline", pipe^))
    assert_equal(union.fit_transform(
        X, y.copy(), metadata={"projection_copy": True, "final_copy": False},
    ).tolist(), result)


def check_optional_pipeline_training_copy() raises:
    var backing = array[DType.float64]([99, 7, 99, 5, 99, 3, 99, 1], [4, 2])
    var X = backing.view_with_layout(Shape(4, 1), NDArrayStrides(-2, 1), 7)
    var center = StandardScaler[DType.float64](with_std=False)
    _ = center.set_transform_request(copy="center_copy").fit(X)
    var pipe = TransformerPipeline(
        StandardScaler[DType.float64](with_mean=False, with_std=False),
        TransformerPipeline(FrozenEstimator(center^), StandardScaler[DType.float64]()),
    )
    _ = pipe.fit(X, metadata={"center_copy": False})
    var query = array[DType.float64]([3.5, 4.5], [2, 1])
    var projected = pipe.transform(query).tolist()
    _ = pipe.fit(X, metadata={"center_copy": True})
    assert_equal(pipe.transform(query).tolist(), projected)
    print("optional_pipeline_fit_copy_scores", projected[0], projected[1])

    var transformed = pipe.fit_transform(X, metadata={"center_copy": False}).tolist()
    assert_equal(pipe.fit_transform(X, metadata={"center_copy": True}).tolist(), transformed)
    assert_equal(backing.tolist(), [99, 7, 99, 5, 99, 3, 99, 1])
    print("optional_pipeline_fit_transform_copy_scores", transformed[0], transformed[1], transformed[2], transformed[3])

    var union = FeatureUnion(union_step[DType.float64]("pipeline", pipe^))
    assert_equal(union.fit_transform(X, metadata={"center_copy": False}).tolist(), transformed)


def check_feature_union_copy() raises:
    comptime dtype = DType.float64  # PLS always returns Float64 scores.
    var X = array[dtype]([1, 3, 5, 7], [4, 1])
    var y = array[dtype]([5, 11, 17, 23], [4])
    var pls = PLSRegression[dtype](1, scale=False)
    _ = pls.set_transform_request(copy="projection_copy").fit(X, y)
    var scaler = StandardScaler[dtype](with_std=False)
    _ = scaler.set_transform_request(copy="scale_copy").fit(X)
    var weights: Dict[String, Float64] = {"scores": 0.5}
    var union = FeatureUnion(UnionPair(
        union_step[dtype]("scores", FrozenEstimator(pls^)),
        UnionPair(
            union_step[dtype]("scale", FrozenEstimator(scaler^)),
            UnionSentinel[dtype]("raw"),
        ),
    ), transformer_weights=weights^)
    var backing = array[dtype]([99, 2, 99, 6], [2, 2])
    var query = backing.view_with_layout(Shape(2, 1), NDArrayStrides(-2, 1), 3)
    var metadata = {"projection_copy": False, "scale_copy": True}
    var result = union.transform(query, metadata=metadata).tolist()
    assert_equal(result, union.transform(query).tolist())
    var training_union = FeatureUnion(union_step[dtype]("nested", union^))
    var query_targets = array[dtype]([0, 0], [2])
    var trained = training_union.fit_transform(query, query_targets^, metadata=metadata).tolist()
    assert_equal(trained, result)
    var training_pipe = Pipeline(clone(training_union), PLSRegression[dtype](1, scale=False))
    var predictions = training_pipe.fit(X, y, metadata=metadata).predict(query).tolist()
    _ = training_pipe.fit(X, y, metadata={"projection_copy": True, "scale_copy": True})
    assert_equal(training_pipe.predict(query).tolist(), predictions)
    assert_equal(X.tolist(), [1, 3, 5, 7])
    var pipe = make_pipeline(Passthrough[NDArray[dtype]](), training_union^)
    assert_equal(pipe.transform(query, metadata=metadata).tolist(), result)
    assert_equal(backing.tolist(), [99, 2, 99, 6])
    print("feature_union_float64_scores", result[0], result[1], result[2], result[3], result[4], result[5])
    print("feature_union_training_float64_scores", trained[0], trained[1], trained[2], trained[3], trained[4], trained[5])
    print("pipeline_union_training_copy_predictions", predictions[0], predictions[1])


def check_inverse_transform_request() raises:
    comptime assert not conforms_to(
        FrozenEstimator[IsotonicRegression[]], InverseTransformCopyRequestProvider
    )
    var X = array[DType.float64]([0.0, 4.0], [2, 1])
    var scaled = array[DType.float64]([-1.0, 1.0], [2, 1])
    var scaler = StandardScaler()
    var unfitted = FrozenEstimator(clone(scaler))
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unfitted.get_inverse_transform_request().route({"copy": False})
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.inverse_transform(scaled, copy=False)

    _ = scaler.set_inverse_transform_request(copy="inverse_copy").fit(X)
    var frozen = FrozenEstimator(scaler^)
    var nested = FrozenEstimator(clone(frozen))
    var request = nested.get_inverse_transform_request()
    var alias_name = request.requested_name().or_else("")
    assert_equal(alias_name, "inverse_copy")
    request.set(False)
    assert_equal(nested.get_inverse_transform_request().requested_name().or_else(""), alias_name)

    var pipe = make_pipeline(StandardScaler(), nested^)
    _ = pipe.fit(X)
    var transformed = pipe.transform(X)
    var recovered = pipe.inverse_transform(transformed, metadata={"inverse_copy": False})
    assert_equal(recovered.tolist(), X.tolist())
    assert_equal(pipe.inverse_transform(transformed, metadata={"inverse_copy": True}).tolist(), X.tolist())
    assert_equal(pipe.inverse_transform(transformed, metadata={}).tolist(), X.tolist())
    assert_equal(transformed.tolist(), [-1.5, -0.5])
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.inverse_transform(transformed, metadata={"unknown": False})
    print("inverse_copy_alias", alias_name)
    var values = recovered.tolist()
    print("inverse_copy_recovered", values[0], values[1])

    var wrapped = FrozenEstimator(FrozenEstimator(pipe^))
    assert_equal(wrapped.inverse_transform(transformed, metadata={}).tolist(), X.tolist())
    assert_equal(wrapped.inverse_transform(transformed, metadata={"inverse_copy": True}).tolist(), X.tolist())
    var direct = wrapped.inverse_transform(transformed, metadata={"inverse_copy": False})
    assert_equal(transformed.tolist(), [-1.5, -0.5])
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = wrapped.inverse_transform(transformed, metadata={"copy": False})
    with assert_raises(contains="unexpected metadata keys"):
        _ = wrapped.inverse_transform(transformed, metadata={"inverse_copy": False, "unknown": True})
    var direct_values = direct.tolist()
    print("frozen_pipeline_inverse_copy", direct_values[0], direct_values[1])

    var outer = StandardScaler()
    _ = outer.set_inverse_transform_request(copy="outer_inverse").fit(X)
    var parent = make_pipeline(FrozenEstimator(outer^), clone(wrapped))
    var parent_input = parent.transform(X)
    var parent_values = parent.inverse_transform(
        parent_input, metadata={"inverse_copy": False, "outer_inverse": True},
    ).tolist()
    assert_equal(parent_values, X.tolist())
    assert_equal(parent_input.tolist(), [-1.75, -1.25])
    print("nested_frozen_pipeline_inverse_copy", parent_values[0], parent_values[1])

    var unfitted_pipeline = FrozenEstimator(make_pipeline(StandardScaler(), StandardScaler()))
    with assert_raises(contains="NotFittedError"):
        _ = unfitted_pipeline.inverse_transform(scaled, metadata={"copy": False})


def predict_with_copy[
    M: PredictCopyRequestProvider,
](
    model: M, mut X: M.Input, metadata: Dict[String, Bool],
) raises -> M.Prediction:
    var copy = model.get_predict_request().route(metadata)
    return model.predict(X, copy=copy)


def check_predict_request() raises:
    comptime assert not conforms_to(
        FrozenEstimator[LinearDiscriminantAnalysis[]], PredictCopyRequestProvider
    )
    var X = array[DType.float64]([1.0, 3.0, 5.0, 7.0], [4, 1])
    var y = array[DType.float64]([5.0, 11.0, 17.0, 23.0], [4])
    var model = PLSRegression(1)
    _ = model.set_predict_request(copy="predict_copy")
    var query = array[DType.float64]([2.0, 6.0], [2, 1])
    var unfitted = FrozenEstimator(clone(model))
    with assert_raises(contains="NotFittedError"):
        _ = predict_with_copy(unfitted, query, {"predict_copy": False})
    assert_equal(query.tolist(), [2.0, 6.0])

    _ = model.fit(X, y)
    var frozen = FrozenEstimator(model^)
    var nested = FrozenEstimator(clone(frozen))
    var snapshot = nested.get_predict_request()
    snapshot.set(False)
    var alias_name = nested.get_predict_request().requested_name().or_else("")
    assert_equal(alias_name, "predict_copy")
    var ordinary = nested.predict(query).tolist()
    var copied = predict_with_copy(nested, query, {alias_name: True}).tolist()
    assert_equal(copied, ordinary)
    assert_equal(query.tolist(), [2.0, 6.0])
    var default_copy = predict_with_copy(nested, query, Dict[String, Bool]()).tolist()
    assert_equal(default_copy, ordinary)
    var unchanged = query.tolist()
    assert_equal(unchanged, [2.0, 6.0])
    var in_place = predict_with_copy(nested, query, {alias_name: False})
    assert_equal(in_place.ndim, 1)
    assert_equal(in_place.tolist(), ordinary)
    var centered = query.tolist()
    assert_equal(centered, [-2.0, 2.0])
    print("predict_copy_alias", alias_name)
    print("predict_copy_unchanged", unchanged[0], unchanged[1])
    print("predict_copy_centered", centered[0], centered[1])
    print("predict_copy_predictions", ordinary[0], ordinary[1])


struct CopyProbe(SupervisedEstimator, UnsupervisedEstimator, PredictCopyRequestProvider):
    comptime Input = Int
    comptime Target = Int
    comptime Prediction = Int
    comptime Params = NoneType
    var request: MetadataRequest["copy"]

    def __init__(out self) raises:
        self.request = MetadataRequest["copy"]()
        self.request.set(True)

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return None

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self()

    def __sklearn_is_fitted__(self) -> Bool:
        return True

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Int, ref[y_origin] y: Int,
    ) raises -> ref[self] Self:
        return self

    def get_predict_request(self) -> MetadataRequest["copy"]:
        return self.request.copy()

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Int, y: Optional[Int] = None,
    ) raises -> ref[self] Self:
        return self

    def predict(self, X: Int) raises -> Int:
        return -1

    def predict(self, mut X: Int, *, copy: Optional[Bool]) raises -> Int:
        return Int(copy.or_else(True))


def check_pipeline_predict_request() raises:
    var probe = Pipeline(
        Passthrough[Int](), Pipeline(Passthrough[Int](), FrozenEstimator(CopyProbe())),
    )
    assert_equal(probe.predict(7, metadata={"copy": False}), 0)
    assert_equal(probe.predict(7, metadata={"copy": True}), 1)
    assert_equal(probe.predict(7, metadata=Dict[String, Bool]()), -1)
    var optional_target = FrozenEstimator(TransformerPipeline(
        Passthrough[Int](), CopyProbe(),
    ))
    assert_equal(optional_target.predict(7, metadata={"copy": False}), 0)
    assert_equal(optional_target.predict(7, metadata={"copy": True}), 1)
    assert_equal(optional_target.predict(7, metadata={}), -1)

    comptime Dense = NDArray[DType.float64]
    var X = array[DType.float64]([1.0, 3.0, 5.0, 7.0], [4, 1])
    var y = array[DType.float64]([5.0, 11.0, 17.0, 23.0], [4])
    var query = array[DType.float64]([2.0, 6.0], [2, 1])
    var model = PLSRegression(1)
    _ = model.set_predict_request(copy="predict_copy")
    var unfitted = Pipeline(Passthrough[Dense](), FrozenEstimator(clone(model)))
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.predict(query, metadata={"predict_copy": False})

    _ = model.fit(X, y)
    var frozen = FrozenEstimator(model^)
    var pipe = Pipeline(Passthrough[Dense](), clone(frozen))
    _ = pipe.fit(X, y)
    var ordinary = pipe.predict(query).tolist()
    assert_equal(pipe.predict(query, metadata={"predict_copy": True}).tolist(), ordinary)
    assert_equal(pipe.predict(query, metadata=Dict[String, Bool]()).tolist(), ordinary)
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.predict(query, metadata={"predict_copy": False, "unknown": True})
    assert_equal(query.tolist(), [2.0, 6.0])
    assert_equal(pipe.predict(query, metadata={"predict_copy": False}).tolist(), ordinary)
    var input_values = query.tolist()
    assert_equal(input_values, [2.0, 6.0])
    print("pipeline_predict_copy_input", input_values[0], input_values[1])
    print("pipeline_predict_copy_predictions", ordinary[0], ordinary[1])

    var scaler = StandardScaler()
    _ = scaler.set_transform_request(copy="scaler_copy")
    var prefix = make_pipeline(scaler^, Passthrough[Dense]())
    var tail = Pipeline(Passthrough[Dense](), clone(frozen))
    var nested = Pipeline(prefix^, tail^)
    var frozen_unfitted = FrozenEstimator(clone(nested))
    with assert_raises(contains="NotFittedError"):
        _ = frozen_unfitted.predict(
            query, metadata={"scaler_copy": True, "predict_copy": False},
        )
    _ = nested.fit(X, y)
    var fresh_query = array[DType.float64]([2.0, 6.0], [2, 1])
    var predicted = nested.predict(
        fresh_query, metadata={"scaler_copy": True, "predict_copy": False},
    ).tolist()
    assert_equal(predicted, nested.predict(fresh_query).tolist())
    assert_equal(fresh_query.tolist(), [2.0, 6.0])
    print("nested_pipeline_predict_copy_predictions", predicted[0], predicted[1])

    var wrapped = FrozenEstimator(FrozenEstimator(nested^))
    var metadata = {"scaler_copy": True, "predict_copy": False}
    var wrapped_predictions = wrapped.predict(fresh_query, metadata=metadata).tolist()
    assert_equal(wrapped_predictions, predicted)
    assert_equal(wrapped.predict(fresh_query, metadata={}).tolist(), predicted)
    var outer_scaler = StandardScaler(with_std=False)
    _ = outer_scaler.set_transform_request(copy="outer_copy")
    var outer = Pipeline(outer_scaler^, clone(wrapped))
    _ = outer.fit(X, y)
    metadata["outer_copy"] = False
    var outer_predictions = outer.predict(fresh_query, metadata=metadata).tolist()
    assert_equal(outer_predictions, outer.predict(fresh_query).tolist())
    metadata["unknown"] = True
    with assert_raises(contains="unexpected metadata keys"):
        _ = outer.predict(fresh_query, metadata=metadata)
    assert_equal(fresh_query.tolist(), [2.0, 6.0])
    print("frozen_pipeline_predict_predictions", wrapped_predictions[0], wrapped_predictions[1])
    print("outer_frozen_pipeline_predict_predictions", outer_predictions[0], outer_predictions[1])

    var unset = PLSRegression(1)
    _ = unset.fit(X, y)
    var unset_pipe = Pipeline(Passthrough[Dense](), FrozenEstimator(unset^))
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset_pipe.predict(fresh_query, metadata={"copy": False})
    assert_equal(fresh_query.tolist(), [2.0, 6.0])


def update_classifier[
    M: (
        WeightedIncrementalClassifier
        & PartialFitClassesRequestProvider
        & PartialFitMetadataRequestProvider
    ),
](
    mut model: M, X: M.Input, y: M.Target,
    classes_metadata: Dict[String, M.Classes],
    weight_metadata: Dict[String, M.PartialFitWeight],
) raises where conforms_to(M.Classes, Copyable & Deinitable) and conforms_to(
    M.PartialFitWeight, Copyable & Deinitable
):
    var classes = model.get_partial_fit_classes_request().route(classes_metadata)
    var weights = model.get_partial_fit_request().route(weight_metadata)
    assert_true(Bool(weights))
    _ = model.partial_fit(X, y, classes, sample_weight=weights.value())


def check_partial_fit_requests() raises:
    comptime FrozenIsotonic = FrozenEstimator[IsotonicRegression[]]
    comptime assert not conforms_to(FrozenIsotonic, WeightedIncrementalClassifier)
    comptime assert not conforms_to(FrozenIsotonic, PartialFitClassesRequestProvider)
    comptime assert not conforms_to(FrozenIsotonic, PartialFitMetadataRequestProvider)

    var model = GaussianNB()
    _ = model.set_partial_fit_request(classes="batch_classes", sample_weight="batch_weights")
    var frozen = FrozenEstimator(model^)
    var nested = FrozenEstimator(clone(frozen))
    var class_request = nested.get_partial_fit_classes_request()
    var weight_request = nested.get_partial_fit_request()
    class_request.set(False)
    weight_request.set(False)
    var classes_alias = nested.get_partial_fit_classes_request().requested_name().or_else("")
    var weight_alias = nested.get_partial_fit_request().requested_name().or_else("")
    assert_equal(classes_alias, "batch_classes")
    assert_equal(weight_alias, "batch_weights")
    var classes_metadata = Dict[String, List[Int]]()
    classes_metadata["batch_classes"] = [9, 3]
    var weight_metadata = Dict[String, List[Float64]]()
    weight_metadata["batch_weights"] = [1.0, 2.0, 3.0, 4.0]
    var X = array[DType.float64]([-4.0, -2.0, 2.0, 4.0], [4, 1])
    var y: List[Int] = [3, 3, 9, 9]
    with assert_raises(contains="NotFittedError"):
        _ = frozen.fit(X, y)
    update_classifier(nested, X, y, classes_metadata, weight_metadata)
    assert_true(frozen.__sklearn_is_fitted__())
    var classes = frozen.get_classes()
    var first_counts = frozen.estimator().class_count_.tolist()
    assert_equal(classes, [3, 9])
    assert_equal(first_counts, [3.0, 7.0])

    var batch = array[DType.float64]([-3.0, 3.0], [2, 1])
    var batch_y: List[Int] = [3, 9]
    weight_metadata["batch_weights"] = [4.0, 1.0]
    update_classifier(nested, batch, batch_y, Dict[String, List[Int]](), weight_metadata)
    var bad_weights: List[Float64] = [1.0]
    with assert_raises(contains="sample_weight"):
        _ = nested.partial_fit(batch, batch_y, sample_weight=bad_weights)
    _ = frozen.fit(X, y)
    var counts = frozen.estimator().class_count_.tolist()
    var predictions = frozen.predict(batch)
    assert_equal(counts, [7.0, 8.0])
    assert_equal(predictions, batch_y)
    print("partial_fit_classes_alias", classes_alias)
    print("partial_fit_weight_alias", weight_alias)
    print("partial_fit_classes", classes[0], classes[1])
    print("partial_fit_first_counts", first_counts[0], first_counts[1])
    print("partial_fit_second_counts", counts[0], counts[1])
    print("partial_fit_predictions", predictions[0], predictions[1])


def main() raises:
    check_fit_only_request()
    check_routed_fit_weight()
    check_transform_request()
    check_mutable_transform_request()
    check_transform_results[DType.float32]()
    check_transform_results[DType.float64]()
    check_mutable_transform_results()
    check_first_mutable_transform_view[DType.float32]("first_mutable_view_float32_scores")
    check_first_mutable_transform_view[DType.float64]("first_mutable_view_float64_scores")
    check_feature_union_copy()
    check_pipeline_training_copy()
    check_pipeline_fit_transform_copy()
    check_optional_pipeline_training_copy()
    check_inverse_transform_request()
    check_predict_request()
    check_pipeline_predict_request()
    check_partial_fit_requests()
    comptime Model = IsotonicRegression[]
    comptime Array = NDArray[DType.float64]
    comptime assert not conforms_to(
        FrozenEstimator[StandardScaler[]], FitScoreMetadataRequestProvider
    )

    var model = Model()
    var default_frozen = FrozenEstimator(Model())
    var defaults = default_frozen.get_metadata_routing()
    assert_true(defaults.fit.value().isa[NoneType]())
    assert_true(defaults.score.value().isa[NoneType]())

    var X = array[DType.float64]([0.0, 1.0, 2.0], [3])
    var y = X.copy()
    var changed = array[DType.float64]([0.0, 9.0, 2.0], [3])
    var weights = array[DType.float64]([1.0, 0.0, 1.0], [3])
    _ = model.set_fit_request(sample_weight="train_weights").set_score_request(
        sample_weight="score_weights"
    )
    var frozen = FrozenEstimator(model^)
    var snapshot = frozen.get_metadata_routing()
    snapshot.score.set(False)
    assert_false(snapshot.score.value()[Bool])
    assert_equal(
        frozen.get_metadata_routing().score.requested_name().or_else(""),
        "score_weights",
    )
    var metadata = Dict[String, Array]()
    metadata["sample_weight"] = weights.copy()
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = defaults.fit.route(metadata)
    assert_false(Bool(snapshot.score.route(metadata)))
    metadata["train_weights"] = array[DType.float64]([1.0, 1.0, 1.0], [3])
    metadata["score_weights"] = weights.copy()
    var train_weights = snapshot.fit.route(metadata)
    assert_true(Bool(train_weights))
    with assert_raises(contains="NotFittedError"):
        _ = frozen.fit(X, y, sample_weight=train_weights.value())

    var fitted = Model()
    _ = fitted.set_fit_request(sample_weight="train_weights").set_score_request(
        sample_weight="score_weights"
    ).fit(X, y)
    _ = frozen.set_params(estimator=fitted^)
    var nested = FrozenEstimator(clone(frozen))
    var score_weights = nested.get_metadata_routing().score.route(metadata)
    assert_true(Bool(score_weights))
    _ = frozen.fit(X, changed, sample_weight=train_weights.value())
    var prediction = nested.predict(X).tolist()[1]
    assert_equal(prediction, 1.0)
    assert_true(nested.score(X, changed) < 1.0)
    var weighted_score = nested.score(X, changed, sample_weight=score_weights^)
    assert_equal(weighted_score, 1.0)
    _ = frozen.set_params(estimator=Model())
    assert_true(frozen.get_metadata_routing().fit.value().isa[NoneType]())
    consume_requests(nested)
    print("prediction", prediction)
    print("weighted_score", weighted_score)
