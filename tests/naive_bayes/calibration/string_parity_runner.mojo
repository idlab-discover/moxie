"""Compare calibrated Naive Bayes with native StringTarget labels."""
import numojo as nm
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises
from moxie.utils.multiclass import StringTarget
from moxie.base import ClassifierClasses, ProbabilityPredictor, clone
from moxie.calibration import CalibratedStringClassifierCV
from moxie.calibration_serialization import (
    CalibratedStringBernoulliNBSchema, CalibratedFrozenStringBernoulliNBSchema,
    CalibratedStringCategoricalNBSchema, CalibratedFrozenStringCategoricalNBSchema,
    CalibratedStringComplementNBSchema, CalibratedFrozenStringComplementNBSchema,
    CalibratedStringGaussianNBSchema, CalibratedFrozenStringGaussianNBSchema,
    CalibratedStringMultinomialNBSchema, CalibratedFrozenStringMultinomialNBSchema,
)
from moxie.frozen import FrozenEstimator
from moxie.serialization import (
    BinaryReader, BinaryWriter, ModelSchema, dumps, load_model, loads, save_model,
)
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


def round_trip[Schema: ModelSchema, E: ClassifierClasses & Deinitable](
    model: CalibratedStringClassifierCV[E],
) raises -> CalibratedStringClassifierCV[E]:
    var wire = dumps(Schema.encode(rebind[Schema.Model](model)))
    var restored = rebind_var[CalibratedStringClassifierCV[E]](Schema.decode(loads(wire)))
    assert_equal(dumps(Schema.encode(rebind[Schema.Model](restored))), wire)
    return restored^


def compare[
    E: ClassifierClasses & ProbabilityPredictor & Copyable & Deinitable, dtype: DType,
    Schema: ModelSchema, FrozenSchema: ModelSchema,
](
    estimator: E, name: String, fixture: Fixture, vocabulary: List[String],
) raises where E.Target == StringTarget and E.Input == nm.NDArray[dtype]:
    var X = fixture.array[DType.float64]("X")
    var y = labels(fixture.array[DType.int64]("y"), vocabulary)
    var column = StringTarget(y.values(), y.rows(), 1)
    var weights = fixture.array[DType.float64]("weights")
    var query = fixture.array[DType.float64]("query")
    var query_y = labels(fixture.array[DType.int64]("query_y"), vocabulary)
    var query_column = StringTarget(query_y.values(), query_y.rows(), 1)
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

    for method in ["sigmoid", "isotonic", "temperature"]:
        var model = CalibratedStringClassifierCV(estimator.copy(), method=method, cv=2, n_jobs=2)
        model = round_trip[Schema, _](model)
        assert_equal(model.get_params().method, method)
        assert_equal(model.get_params().n_jobs.value(), 2)
        with assert_raises(contains="NotFittedError"):
            _ = model.predict(query)
        _ = model.fit(X, column, sample_weight=weights.copy())
        var restored = round_trip[Schema, _](model)
        assert_equal(restored.predict_proba(query).tolist(), model.predict_proba(query).tolist())
        assert_equal(restored.get_classes().values(), model.get_classes().values())
        assert_equal(restored.predict(query).values(), model.predict(query).values())
        model = restored^
        var result = ResultLine(String(name, "/", fixture.id, "/", method))
        result.add("classes", indices(model.get_classes(), vocabulary))
        result.add("predictions", indices(model.predict(query), vocabulary))
        result.add("probabilities", model.predict_proba(query))
        result.scalar("score", model.score(query, query_column, sample_weight=strided_weights.copy()))
        result.emit()

        var frozen = FrozenEstimator(base.copy())
        var calibrated = CalibratedStringClassifierCV(frozen.copy(), method=method, cv=2)
        calibrated = round_trip[FrozenSchema, _](calibrated)
        assert_false(calibrated.__sklearn_is_fitted__())
        assert_equal(calibrated.get_params().estimator.__sklearn_is_fitted__(), True)
        _ = calibrated.fit(X, column, sample_weight=weights.copy())
        var restored_frozen = round_trip[FrozenSchema, _](calibrated)
        assert_equal(restored_frozen.predict_proba(query).tolist(), calibrated.predict_proba(query).tolist())
        assert_equal(restored_frozen.get_classes().values(), calibrated.get_classes().values())
        assert_equal(restored_frozen.predict(query).values(), calibrated.predict(query).values())
        calibrated = restored_frozen^
        var frozen_result = ResultLine(String(name, "/", fixture.id, "/", method, "/frozen"))
        frozen_result.add("classes", indices(calibrated.get_classes(), vocabulary))
        frozen_result.add("predictions", indices(calibrated.predict(query), vocabulary))
        frozen_result.add("probabilities", calibrated.predict_proba(query))
        frozen_result.scalar("score", calibrated.score(query, query_column, sample_weight=query_weights.copy()))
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
    var invalid = StringTarget(replacement, target.rows() // 2, 2)
    with assert_raises(contains="single-column"):
        _ = model.fit(X, invalid)
    with assert_raises(contains="one string label per sample"):
        _ = model.score(X, invalid)
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples"):
        _ = model.fit(X, StringTarget(["short", "target"]))
    assert_equal(model.predict(query).values(), baseline)
    _ = model.fit(X, StringTarget(replacement, target.rows(), 1))
    var expected = List[String](capacity=len(baseline))
    for label in baseline:
        expected.append("new " + label)
    assert_equal(model.predict(query).values(), expected)
    _ = model.fit(X.astype[DType.float32](), StringTarget(replacement))
    assert_equal(model.predict(query.astype[DType.float32]()).values(), expected)
    var exposed = model.get_classes()
    exposed.set(0, "caller edit")
    assert_equal(model.predict(query).values(), expected)


def check_invalid_archive(fixture: Fixture, vocabulary: List[String]) raises:
    comptime Schema = CalibratedStringGaussianNBSchema[]
    var model = CalibratedStringClassifierCV(GaussianNB[StringDomain](), cv=2)
    _ = model.fit(
        fixture.array[DType.float64]("X"),
        labels(fixture.array[DType.int64]("y"), vocabulary),
    )
    var path = String(argv()[1]) + ".moxie"
    save_model[Schema](model, path)
    var restored = load_model[Schema](path)
    var query = fixture.array[DType.float64]("query")
    assert_equal(restored.predict(query).values(), model.predict(query).values())

    var archive = Schema.encode(model)
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = CalibratedStringBernoulliNBSchema[].decode(archive)
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = CalibratedStringGaussianNBSchema[DType.float32].decode(archive)
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = CalibratedFrozenStringGaussianNBSchema[].decode(archive)

    # Replace the first label while preserving rank, count and sort order.
    var reader = BinaryReader(Span(archive.manifest))
    assert_equal(reader.count(2), 2)
    _ = reader.string()
    var writer = BinaryWriter()
    writer.uint(2)
    writer.string("aardvark")
    writer.raw(reader.take(reader.remaining()))
    var corrupted = archive.copy()
    corrupted.manifest = writer^.finish()
    with assert_raises(contains="previously unseen label"):
        _ = Schema.decode(loads(dumps(corrupted)))

    model.classes_.set(0, "aardvark")
    with assert_raises(contains="string calibration fold class order mismatch"):
        _ = Schema.encode(model)


def main() raises:
    var vocabulary: List[String] = ["éclair", "ant", "zebra"]
    for line in fixture_lines():
        var fixture = Fixture(line)
        compare[
            GaussianNB[StringDomain], DType.float64,
            CalibratedStringGaussianNBSchema[], CalibratedFrozenStringGaussianNBSchema[],
        ](GaussianNB[StringDomain](), "GaussianNB", fixture, vocabulary)
        compare[
            MultinomialNB[StringDomain], DType.float64,
            CalibratedStringMultinomialNBSchema[], CalibratedFrozenStringMultinomialNBSchema[],
        ](MultinomialNB[StringDomain](), "MultinomialNB", fixture, vocabulary)
        compare[
            ComplementNB[StringDomain, DType.float32], DType.float32,
            CalibratedStringComplementNBSchema[DType.float32], CalibratedFrozenStringComplementNBSchema[DType.float32],
        ](ComplementNB[StringDomain, DType.float32](), "ComplementNB", fixture, vocabulary)
        compare[
            BernoulliNB[StringDomain], DType.float64,
            CalibratedStringBernoulliNBSchema[], CalibratedFrozenStringBernoulliNBSchema[],
        ](BernoulliNB[StringDomain](), "BernoulliNB", fixture, vocabulary)
        compare[
            CategoricalNB[StringDomain, DType.float32], DType.float32,
            CalibratedStringCategoricalNBSchema[DType.float32], CalibratedFrozenStringCategoricalNBSchema[DType.float32],
        ](CategoricalNB[StringDomain, DType.float32](), "CategoricalNB", fixture, vocabulary)
        if fixture.id == "binary":
            check_fit_lifecycle(fixture, vocabulary)
            check_invalid_archive(fixture, vocabulary)
