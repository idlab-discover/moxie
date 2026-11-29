"""Native files for independent regressors, with a real component schema."""

import numojo as nm
from numojo import Item, Shape
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.dummy import DummyRegressor
from moxie.dummy_serialization import DummyRegressorSchema
from moxie.multioutput import MultiOutputRegressor
from moxie.multioutput_serialization import MultiOutputRegressorSchema
from moxie.serialization import load_model, save_model


def round_trip[dtype: DType]() raises:
    comptime Component = DummyRegressor[dtype]
    comptime Model = MultiOutputRegressor[Component, dtype]
    comptime Schema = MultiOutputRegressorSchema[Component, DummyRegressorSchema[dtype], dtype]

    var path = "builds/tests/multioutput/regressor-" + String(dtype) + ".moxie"
    var x = nm.zeros[dtype](Shape(4, 1))
    var y = nm.zeros[dtype](Shape(4, 2))
    var weights = nm.ones[DType.float64](Shape(4))
    for row in range(4):
        x[Item(row, 0)] = Scalar[dtype](row)
        y[Item(row, 0)] = Scalar[dtype](row * 10)
        y[Item(row, 1)] = Scalar[dtype](3 - row)
        weights[Item(row)] = Float64(row + 1)

    var model = Model(Component(), n_jobs=2)
    save_model[Schema](model, path)
    var fresh = load_model[Schema](path)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.n_jobs.or_else(0), 2)
    with assert_raises():
        _ = fresh.predict(x)

    var table = ColumnTable(x, ["time"])
    _ = fresh.fit(table, y, sample_weight=weights)
    # Constructor changes apply to a later fit, and learned models stay fitted.
    _ = fresh.estimator.set_params(strategy="median")
    _ = fresh.set_params(n_jobs=Optional[Int](-1))
    save_model[Schema](fresh, path)
    var restored = load_model[Schema](path)
    assert_true(restored.__sklearn_is_fitted__())
    assert_equal(restored.n_features_in_.or_else(0), 1)
    assert_equal(restored.feature_names_in_.value()[0], "time")
    assert_equal(restored.n_jobs.or_else(0), -1)
    assert_equal(restored.estimator.strategy, "median")
    assert_equal(len(restored.estimators_), 2)
    assert_equal(restored.estimators_[0].strategy, "mean")
    assert_equal(restored.estimators_[1].strategy, "mean")
    var expected = fresh.predict(table)
    var actual = restored.predict(table)
    assert_equal(actual.ndim, 2)
    assert_equal(actual.shape[0], 4)
    assert_equal(actual.shape[1], 2)
    for row in range(4):
        for col in range(2):
            assert_equal(actual.item(row, col), expected.item(row, col))
    assert_equal(restored.score(table, y), fresh.score(table, y))
    var renamed = ColumnTable(x, ["other"])
    with assert_raises():
        _ = restored.predict(renamed)
    var cloned = clone(restored)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_equal(cloned.estimator.strategy, "median")
    assert_equal(cloned.n_jobs.or_else(0), -1)

    var query = nm.zeros[dtype](Shape(3, 1))
    query[Item(0, 0)] = Scalar[dtype](0.4)
    query[Item(1, 0)] = Scalar[dtype](1.7)
    query[Item(2, 0)] = Scalar[dtype](2.6)
    var predictions = restored.predict(ColumnTable(query, ["time"]))
    print(
        "PARITY", String(dtype),
        predictions.item(0, 0), predictions.item(0, 1), predictions.item(1, 0),
        predictions.item(1, 1), predictions.item(2, 0), predictions.item(2, 1),
    )


    var archive = Schema.encode(restored)
    var wrong_version = archive.copy()
    wrong_version.schema_version += 1
    with assert_raises():
        _ = Schema.decode(wrong_version)
    var trailing_manifest = archive.copy()
    trailing_manifest.manifest.append(UInt8(0))
    with assert_raises():
        _ = Schema.decode(trailing_manifest)
    comptime if dtype == DType.float32:
        comptime OtherSchema = MultiOutputRegressorSchema[DummyRegressor[], DummyRegressorSchema[]]
        with assert_raises():
            _ = OtherSchema.decode(archive)
    var wrong_child_array = archive.copy()
    wrong_child_array.payloads[0].name = "9/constant_"
    with assert_raises():
        _ = Schema.decode(wrong_child_array)
    var extra_array = archive.copy()
    var extra = archive.payloads[0].copy()
    extra.name = "3/constant_"
    extra_array.payloads.append(extra^)
    with assert_raises():
        _ = Schema.decode(extra_array)
    restored.estimators_[0] = Component()
    with assert_raises():
        _ = Schema.encode(restored)
    var wrong_names: List[String] = ["time", "extra"]
    restored.feature_names_in_ = wrong_names^
    with assert_raises():
        _ = Schema.encode(restored)

    _ = restored.fit(x, y)
    assert_false(Bool(restored.feature_names_in_))
    assert_equal(restored.estimators_[0].strategy, "median")
    assert_equal(restored.predict(x).item(0, 0), Scalar[dtype](15))


def main() raises:
    round_trip[DType.float64]()
    round_trip[DType.float32]()
    print("PASS: multioutput regressor fitted and unfitted model files")
