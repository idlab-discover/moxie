"""Round-trip typed Naive Bayes calibrators before comparing with sklearn."""
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import ClassifierMixin
from moxie.calibration import (
    CalibratedClassifierCV,
    ClassifierCalibrationAdapter,
    adapt_classifier,
)
from moxie.calibration_serialization import (
    CalibratedBernoulliNBSchema,
    CalibratedCategoricalNBSchema,
    CalibratedComplementNBSchema,
    CalibratedFrozenBernoulliNBSchema,
    CalibratedFrozenCategoricalNBSchema,
    CalibratedFrozenComplementNBSchema,
    CalibratedFrozenGaussianNBSchema,
    CalibratedFrozenMultinomialNBSchema,
    CalibratedGaussianNBSchema,
    CalibratedMultinomialNBSchema,
)
from moxie.frozen import FrozenEstimator
from moxie.naive_bayes import (
    BernoulliNB,
    CategoricalNB,
    ComplementNB,
    GaussianNB,
    MultinomialNB,
    NumericDomain,
)
from moxie.serialization import ModelSchema, dumps, loads
from parity_io import Fixture, ResultLine, fixture_lines


def check_archive[
    E: ClassifierMixin & Deinitable & Copyable, //, Schema: ModelSchema,
](
    adapter: ClassifierCalibrationAdapter[E], name: String, fixture: Fixture,
) raises where Schema.Model == CalibratedClassifierCV[ClassifierCalibrationAdapter[E]]:
    comptime Model = CalibratedClassifierCV[ClassifierCalibrationAdapter[E]]
    var X = fixture.array[DType.float32]("X")
    var y = fixture.array[DType.float64]("y")
    var weights = fixture.array[DType.float64]("weights")
    var query = fixture.array[DType.float32]("query")
    var frozen = adapter.is_frozen()

    for method in ["sigmoid", "isotonic"]:
        var model = CalibratedClassifierCV(adapter.copy(), method=method, cv=2)
        var unfitted = rebind_var[Model](
            Schema.decode(loads(dumps(Schema.encode(rebind[Schema.Model](model)))))
        )
        assert_false(unfitted.__sklearn_is_fitted__())
        assert_equal(unfitted.estimator.__sklearn_is_fitted__(), frozen)
        assert_equal(unfitted.method, method)
        assert_equal(unfitted.cv[Int], 2)
        with assert_raises(contains="NotFittedError"):
            _ = unfitted.predict(query)

        _ = unfitted.fit(X, y, sample_weight=weights.copy())
        var archive = dumps(Schema.encode(rebind[Schema.Model](unfitted)))
        var restored = rebind_var[Model](Schema.decode(loads(archive)))
        assert_equal(dumps(Schema.encode(rebind[Schema.Model](restored))), archive)
        assert_equal(len(restored.calibrated_classifiers_), 1 if frozen else 2)
        var probabilities = restored.predict_proba(query)
        assert_equal(probabilities.tolist(), unfitted.predict_proba(query).tolist())

        var result = ResultLine(String(name, "/", method))
        result.add("probabilities", probabilities)
        result.add("predictions", restored.predict(query))
        result.add("classes", restored.classes_)
        if frozen:
            result.add(
                "base_probabilities", restored.calibrated_classifiers_[0].estimator.response(
                    fixture.array[DType.float64]("query")
                ),
            )
        result.emit()


def check_base[
    E: ClassifierMixin & Deinitable & Copyable, //, Schema: ModelSchema,
](
    var adapter: ClassifierCalibrationAdapter[E], name: String, fixture: Fixture,
) raises -> FrozenEstimator[E] where (
    Schema.Model == CalibratedClassifierCV[ClassifierCalibrationAdapter[E]]
):
    check_archive[Schema](adapter, name + "/archive_numeric", fixture)
    adapter.fit(fixture.array[DType.float64]("train"), fixture.array[DType.float64]("train_y"))
    return FrozenEstimator(adapter.estimator().copy())


def main() raises:
    var lines = fixture_lines()
    assert_equal(len(lines), 1)
    var fixture = Fixture(lines[0])
    comptime F64 = NumericDomain[DType.float64]
    comptime F32 = NumericDomain[DType.float32]
    comptime I64 = NumericDomain[DType.int64]
    var gaussian = check_base[CalibratedGaussianNBSchema[F64, DType.float32]](
        adapt_classifier(GaussianNB[F64, DType.float32]()), "GaussianNB", fixture,
    )
    check_archive[CalibratedFrozenGaussianNBSchema[F64, DType.float32]](
        adapt_classifier(gaussian^), "GaussianNB/frozen_archive_numeric", fixture,
    )
    var multinomial = check_base[CalibratedMultinomialNBSchema[I64, DType.float32]](
        adapt_classifier(MultinomialNB[I64, DType.float32]()), "MultinomialNB", fixture,
    )
    check_archive[CalibratedFrozenMultinomialNBSchema[I64, DType.float32]](
        adapt_classifier(multinomial^), "MultinomialNB/frozen_archive_numeric", fixture,
    )
    var complement = check_base[CalibratedComplementNBSchema[F32, DType.float32]](
        adapt_classifier(ComplementNB[F32, DType.float32]()), "ComplementNB", fixture,
    )
    check_archive[CalibratedFrozenComplementNBSchema[F32, DType.float32]](
        adapt_classifier(complement^), "ComplementNB/frozen_archive_numeric", fixture,
    )
    var bernoulli = check_base[CalibratedBernoulliNBSchema[F64, DType.float32]](
        adapt_classifier(BernoulliNB[F64, DType.float32]()), "BernoulliNB", fixture,
    )
    check_archive[CalibratedFrozenBernoulliNBSchema[F64, DType.float32]](
        adapt_classifier(bernoulli^), "BernoulliNB/frozen_archive_numeric", fixture,
    )
    var categorical = check_base[CalibratedCategoricalNBSchema[I64, DType.float32]](
        adapt_classifier(CategoricalNB[I64, DType.float32]()), "CategoricalNB", fixture,
    )
    check_archive[CalibratedFrozenCategoricalNBSchema[I64, DType.float32]](
        adapt_classifier(categorical^), "CategoricalNB/frozen_archive_numeric", fixture,
    )

    comptime Schema = CalibratedGaussianNBSchema[F64, DType.float32]
    comptime Float64Schema = CalibratedGaussianNBSchema[F64]
    var model = CalibratedClassifierCV(adapt_classifier(GaussianNB[F64, DType.float32]()))
    var archive = Schema.encode(model)
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = Float64Schema.decode(archive)
    with assert_raises(contains="GaussianNB label domain mismatch"):
        _ = CalibratedGaussianNBSchema[I64, DType.float32].decode(archive)
    archive.type_id = Float64Schema.TypeId
    with assert_raises(contains="GaussianNB dtype mismatch"):
        _ = Float64Schema.decode(archive)
