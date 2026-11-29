"""Copy routing through a transformer pipeline used as a classifier prefix."""
from std.testing import assert_equal, assert_raises

from moxie.base import clone
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.frozen import FrozenEstimator
from moxie.pipeline import Pipeline, make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import array
from parity_io import ResultLine


def check_inference[dtype: DType](name: String) raises:
    var X = array[dtype]([-4, 0, -3, 1, -2, 0, -2, 2, 2, 0, 3, 1, 4, 0, 4, 2], [8, 2])
    var y: List[Int] = [0, 0, 0, 0, 1, 1, 1, 1]
    var query = array[dtype]([-0.5, 1.0, 0.0, 1.0, 0.5, 1.0], [3, 2])
    var targets: List[Int] = [0, 1, 0]
    var weights = array[dtype]([1, 2, 3], [3])
    var prefix = make_pipeline(StandardScaler[dtype](), StandardScaler[dtype]())
    _ = prefix.transformer.set_transform_request(copy=String("first_copy"))
    _ = prefix.estimator.set_transform_request(copy=String("second_copy"))
    var tail = make_pipeline(StandardScaler[dtype](), LinearDiscriminantAnalysis[dtype]())
    _ = tail.transformer.set_transform_request(copy=String("third_copy"))
    var pipe = Pipeline(prefix^, tail^)
    var metadata = {"first_copy": False, "second_copy": True, "third_copy": False}

    with assert_raises(contains="NotFittedError"):
        _ = pipe.predict(query, metadata=metadata)
    _ = pipe.fit(X, y)
    var fresh = clone(pipe)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict_proba(query, metadata=metadata)
    _ = fresh.fit(X, y)
    assert_equal(fresh.predict(query, metadata=metadata), pipe.predict(query))
    assert_equal(pipe.predict(query, metadata={}), pipe.predict(query))

    var invalid = metadata.copy()
    invalid["unknown"] = True
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.decision_function(query, metadata=invalid)
    _ = pipe.transformer.estimator.set_transform_request(copy=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.predict_log_proba(query, metadata={"copy": False})
    _ = pipe.transformer.estimator.set_transform_request(copy=String("second_copy"))

    var prediction = pipe.predict(query, metadata=metadata)
    var result = ResultLine(name)
    for i in range(len(prediction)):
        result.integer(String("prediction_", i), prediction[i])
    result.add("probability", pipe.predict_proba(query, metadata=metadata))
    result.add("log_probability", pipe.predict_log_proba(query, metadata=metadata))
    result.add("decision", pipe.decision_function(query, metadata=metadata))
    result.scalar("score", pipe.score(query, targets, copy_metadata=metadata))
    result.scalar("weighted_score", pipe.score(
        query, targets, sample_weight=weights.copy(), copy_metadata=metadata,
    ))
    _ = pipe.estimator.estimator.set_score_request(sample_weight="validation_weight")
    var frozen = FrozenEstimator(FrozenEstimator(pipe.copy()))
    var score_metadata = {"validation_weight": weights.copy()}
    var expected = pipe.score(query, targets, sample_weight=weights.copy(), copy_metadata=metadata)
    assert_equal(frozen.score(query, targets, metadata=score_metadata), expected)
    assert_equal(frozen.score(query, targets, copy_metadata=metadata), pipe.score(query, targets))
    assert_equal(frozen.score(query, targets, copy_metadata={}), pipe.score(query, targets))
    result.scalar("frozen_score", frozen.score(
        query, targets, metadata=score_metadata, copy_metadata=metadata,
    ))
    with assert_raises(contains="unexpected metadata keys"):
        _ = frozen.score(query, targets, metadata={"sample_weight": weights.copy()})
    with assert_raises(contains="unexpected metadata keys"):
        _ = frozen.score(query, targets, metadata=score_metadata, copy_metadata=invalid)

    var parent = Pipeline(StandardScaler[dtype](with_mean=False, with_std=False), clone(frozen))
    _ = parent.transformer.set_transform_request(copy="outer_copy")
    _ = parent.fit(X, y)
    var combined = metadata.copy()
    combined["outer_copy"] = False
    result.scalar("frozen_nested_score", parent.score(
        query, targets, metadata=score_metadata, copy_metadata=combined,
    ))
    with assert_raises(contains="unexpected metadata keys"):
        _ = parent.score(query, targets, metadata=score_metadata, copy_metadata=invalid)
    var unfitted = FrozenEstimator(clone(pipe))
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.score(query, targets, metadata=score_metadata, copy_metadata=metadata)
    var projection = pipe.transform_table(query, metadata=metadata)
    assert_equal(projection.schema().names, ["lineardiscriminantanalysis0"])
    result.add("projection", projection.values())
    result.add("query_after", query)
    result.emit()


def main() raises:
    check_inference[DType.float32]("float32")
    check_inference[DType.float64]("float64")
