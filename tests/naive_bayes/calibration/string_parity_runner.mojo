"""Compare calibrated Naive Bayes with native StringTarget labels."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises
from moxie._labels import StringTarget
from moxie.base import ClassifierClasses, ProbabilityPredictor, clone
from moxie.calibration import CalibratedStringClassifierCV
from moxie.frozen import FrozenEstimator
from moxie.naive_bayes import (
    BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB, StringDomain,
)
from parity_io import Fixture, ResultLine, fixture_lines


def labels(codes: nm.NDArray[DType.int64], vocabulary: List[String]) raises -> StringTarget:
    var values = List[String](capacity=codes.size)
    for i in range(codes.size):
        values.append(vocabulary[Int(codes[nm.Item(i)])].copy())
    return StringTarget(values)


def indices(values: StringTarget, vocabulary: List[String]) raises -> nm.NDArray[DType.int64]:
    var result = nm.NDArray[DType.int64](nm.Shape(values.rows()))
    for i in range(values.rows()):
        var label = values.get(i)
        var index = 0
        while index < len(vocabulary) and label != vocabulary[index]:
            index += 1
        if index == len(vocabulary):
            raise Error("test: unexpected predicted string " + label)
        result[nm.Item(i)] = Int64(index)
    return result^


def compare[E: ClassifierClasses & ProbabilityPredictor & Copyable & Deinitable, dtype: DType](
    estimator: E, name: String, fixture: Fixture, vocabulary: List[String],
) raises where E.Target == StringTarget and E.Input == nm.NDArray[dtype]:
    var X = fixture.array[DType.float64]("X")
    var y = labels(fixture.array[DType.int64]("y"), vocabulary)
    var weights = fixture.array[DType.float64]("weights")
    var query = fixture.array[DType.float64]("query")
    var query_y = labels(fixture.array[DType.int64]("query_y"), vocabulary)
    var query_weights = fixture.array[DType.float64]("query_weights")
    var score_storage = nm.zeros[DType.float64](nm.Shape(query_weights.size * 2))
    var strided_weights = score_storage.view_with_layout(
        query_weights.shape, nm.NDArrayStrides(-2), 2 * (query_weights.size - 1),
    )
    for i in range(query_weights.size):
        strided_weights[nm.Item(i)] = query_weights[nm.Item(i)]
    var train = fixture.array[dtype]("train")
    var train_y = labels(fixture.array[DType.int64]("train_y"), vocabulary)
    var base = clone(estimator)
    _ = base.fit(rebind[E.Input](train), rebind[E.Target](train_y))

    for method in ["sigmoid", "isotonic"]:
        var model = CalibratedStringClassifierCV(estimator.copy(), method=method, cv=2, n_jobs=2)
        with assert_raises(contains="NotFittedError"):
            _ = model.predict(query)
        _ = model.fit(X, y, sample_weight=weights.copy())
        var result = ResultLine(String(name, "/", fixture.id, "/", method))
        result.add("classes", indices(model.get_classes(), vocabulary))
        result.add("predictions", indices(model.predict(query), vocabulary))
        result.add("probabilities", model.predict_proba(query))
        result.scalar("score", model.score(query, query_y, sample_weight=strided_weights.copy()))
        result.emit()

        var frozen = FrozenEstimator(base.copy())
        var calibrated = CalibratedStringClassifierCV(frozen.copy(), method=method, cv=2)
        _ = calibrated.fit(X, y, sample_weight=weights.copy())
        var frozen_result = ResultLine(String(name, "/", fixture.id, "/", method, "/frozen"))
        frozen_result.add("classes", indices(calibrated.get_classes(), vocabulary))
        frozen_result.add("predictions", indices(calibrated.predict(query), vocabulary))
        frozen_result.add("probabilities", calibrated.predict_proba(query))
        frozen_result.scalar("score", calibrated.score(query, query_y, sample_weight=query_weights.copy()))
        frozen_result.emit()

        var frozen_classes = rebind_var[StringTarget](frozen.estimator().get_classes())
        var base_classes = rebind_var[StringTarget](base.get_classes())
        assert_equal(frozen_classes.values(), base_classes.values())
        assert_false(clone(model).__sklearn_is_fitted__())


def check_fit_lifecycle(fixture: Fixture, vocabulary: List[String]) raises:
    var model = CalibratedStringClassifierCV(GaussianNB[StringDomain](), cv=2)
    var X = fixture.array[DType.float64]("X")
    var target = labels(fixture.array[DType.int64]("y"), vocabulary)
    var query = fixture.array[DType.float64]("query")
    _ = model.fit(X, target)
    var baseline = model.predict(query).values()
    var replacement = List[String](capacity=target.rows())
    for i in range(target.rows()):
        replacement.append("new " + target.get(i))
    with assert_raises(contains="one-dimensional string labels"):
        _ = model.fit(X, StringTarget(replacement, target.rows(), 1))
    with assert_raises(contains="inconsistent sample count"):
        _ = model.fit(X, StringTarget(["short", "target"]))
    assert_equal(model.predict(query).values(), baseline)
    _ = model.fit(X, StringTarget(replacement))
    var expected = List[String](capacity=len(baseline))
    for label in baseline:
        expected.append("new " + label)
    assert_equal(model.predict(query).values(), expected)
    _ = model.fit(X.astype[DType.float32](), StringTarget(replacement))
    assert_equal(model.predict(query.astype[DType.float32]()).values(), expected)
    var exposed = model.get_classes()
    exposed.set(0, "caller edit")
    assert_equal(model.predict(query).values(), expected)


def main() raises:
    var vocabulary: List[String] = ["éclair", "ant", "zebra"]
    for line in fixture_lines():
        var fixture = Fixture(line)
        compare[GaussianNB[StringDomain], DType.float64](GaussianNB[StringDomain](), "GaussianNB", fixture, vocabulary)
        compare[MultinomialNB[StringDomain], DType.float64](MultinomialNB[StringDomain](), "MultinomialNB", fixture, vocabulary)
        compare[ComplementNB[StringDomain, DType.float32], DType.float32](ComplementNB[StringDomain, DType.float32](), "ComplementNB", fixture, vocabulary)
        compare[BernoulliNB[StringDomain], DType.float64](BernoulliNB[StringDomain](), "BernoulliNB", fixture, vocabulary)
        compare[CategoricalNB[StringDomain, DType.float32], DType.float32](CategoricalNB[StringDomain, DType.float32](), "CategoricalNB", fixture, vocabulary)
        if fixture.id == "binary":
            check_fit_lifecycle(fixture, vocabulary)
