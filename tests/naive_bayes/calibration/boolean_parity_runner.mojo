"""Exercise Boolean-label calibration and its archive schemas."""
from numojo import NDArray
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import NumericClassifierClasses, clone
from moxie.calibration import (
    CalibratedNumericClassifierCV, adapt_classifier, make_numeric_calibrator,
)
from moxie.calibration_serialization import (
    CalibratedNumericBernoulliNBSchema,
    CalibratedNumericCategoricalNBSchema,
    CalibratedNumericComplementNBSchema,
    CalibratedFrozenNumericGaussianNBSchema,
    CalibratedNumericGaussianNBSchema,
    CalibratedNumericMultinomialNBSchema,
)
from moxie.frozen import FrozenEstimator
from moxie.naive_bayes import (
    BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB, NumericDomain,
)
from moxie.serialization import ModelSchema, dumps, loads
from parity_io import Fixture, ResultLine, fixture_lines

comptime Domain = NumericDomain[DType.bool]
comptime Target = NDArray[DType.bool]
comptime Gaussian = GaussianNB[Domain]


def check[
    E: NumericClassifierClasses & Deinitable, //, Schema: ModelSchema,
](
    estimator: E, name: String, fixture: Fixture,
) raises where (
    E.ClassLabelDType == DType.bool
    and Schema.Model == CalibratedNumericClassifierCV[E, DType.bool]
    and conforms_to(Schema.Model, Deinitable)
    and CalibratedNumericClassifierCV[E, DType.bool].Target == Target
):
    comptime Model = CalibratedNumericClassifierCV[E, DType.bool]
    var X = fixture.array[DType.float64]("X")
    var y = fixture.array[DType.bool]("y")
    var weights = fixture.array[DType.float64]("weights")
    var query = fixture.array[DType.float64]("query")

    for method in ["sigmoid", "isotonic"]:
        var model = make_numeric_calibrator(clone(estimator), method=method, cv=2)
        var blank = dumps(Schema.encode(rebind[Schema.Model](model)))
        var unfitted = rebind_var[Model](Schema.decode(loads(blank)))
        assert_false(unfitted.__sklearn_is_fitted__())
        with assert_raises(contains="NotFittedError"):
            _ = unfitted.get_classes()

        _ = unfitted.fit(X, rebind[Model.Target](y), sample_weight=weights.copy())
        var archive = Schema.encode(rebind[Schema.Model](unfitted))
        var wire = dumps(archive)
        var restored = rebind_var[Model](Schema.decode(loads(wire)))
        assert_equal(dumps(Schema.encode(rebind[Schema.Model](restored))), wire)
        assert_equal(
            restored.predict_proba(query).tolist(), unfitted.predict_proba(query).tolist(),
        )
        var classes = rebind_var[Target](restored.get_classes())
        var predictions = rebind_var[Target](restored.predict(query))
        var result = ResultLine(String(name, "/", method))
        result.add("classes", classes)
        result.add("predictions", predictions)
        result.add("probabilities", restored.predict_proba(query))
        result.emit()

        # Change the second Int64 wire label from 1 to 2.
        archive.payloads[0].data[8] = 2
        with assert_raises(contains="Boolean calibration classes must be 0 or 1"):
            _ = Schema.decode(archive)


def main() raises:
    var lines = fixture_lines()
    assert_equal(len(lines), 1)
    var fixture = Fixture(lines[0])
    check[CalibratedNumericGaussianNBSchema[DType.bool]](
        Gaussian(), "GaussianNB", fixture,
    )
    check[CalibratedNumericMultinomialNBSchema[DType.bool]](
        MultinomialNB[Domain](), "MultinomialNB", fixture,
    )
    check[CalibratedNumericComplementNBSchema[DType.bool]](
        ComplementNB[Domain](), "ComplementNB", fixture,
    )
    check[CalibratedNumericBernoulliNBSchema[DType.bool]](
        BernoulliNB[Domain](), "BernoulliNB", fixture,
    )
    check[CalibratedNumericCategoricalNBSchema[DType.bool]](
        CategoricalNB[Domain](), "CategoricalNB", fixture,
    )

    var base = Gaussian()
    var train = fixture.array[DType.float64]("train")
    var train_y = fixture.array[DType.bool]("train_y")
    _ = base.fit(train, train_y)
    check[CalibratedFrozenNumericGaussianNBSchema[DType.bool]](
        FrozenEstimator(base^), "FrozenGaussianNB", fixture,
    )

    var adapter = adapt_classifier(Gaussian())
    var codes = fixture.array[DType.float64]("train_y")
    adapter.fit(train, codes)
    assert_equal(adapter.class_labels().tolist(), List[Float64]([0.0, 1.0]))
    codes.unsafe_set(0, 2.0)
    with assert_raises(contains="Boolean calibration labels must be 0 or 1"):
        adapter.fit(train, codes)
    assert_equal(adapter.class_labels().tolist(), List[Float64]([0.0, 1.0]))
