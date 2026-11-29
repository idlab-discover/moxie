"""Preserve discrete class identity through the SVM array target entry points."""

import numojo as nm
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.serialization import ModelSchema, load_model, save_model
from moxie.svm import LinearSVC, NuSVC, SVC
from moxie.svm._contracts import Dense, KernelProvider
from moxie.svm.kernel_serialization import NuSVCSchema, SVCSchema
from moxie.svm.linear_serialization import LinearSVCSchema
from std.testing import assert_equal, assert_raises, assert_true


comptime BooleanLabel = Scalar[DType.bool]


struct LinearKernel(KernelProvider):
    def __init__(out self):
        pass

    def evaluate(self, X: Dense, train: Dense) raises -> Dense:
        return X @ train.T()


def report[Label: Copyable & Deinitable & Writable](
    name: String, classes: List[Label], predictions: List[Label], score: Float64,
) raises:
    print(name, classes[0], classes[1], score)
    for label in predictions:
        print(label)


def round_trip[Schema: ModelSchema](
    model: Schema.Model, path: String,
) raises -> Schema.Model where conforms_to(Schema.Model, Deinitable):
    save_model[Schema](model, path)
    return load_model[Schema](path)


def check_strided_linear_features() raises:
    var backing = nm.zeros[DType.float32](nm.Shape(8, 8))
    var features = backing.view_with_layout(
        nm.Shape(8, 2), nm.NDArrayStrides(-4, 2), 29,
    )
    var low = UInt64(1) << 63
    var labels = List[UInt64]()
    var weights = Dense(nm.Shape(8))
    for row in range(8):
        features[nm.Item(row, 0)] = Float32(row) - 3.5
        features[nm.Item(row, 1)] = Float32(row % 2)
        labels.append(low + 1 if row < 4 else low)
        weights[nm.Item(row)] = Float64(row + 1)

    var packed = features.contiguous().astype[DType.float64]()
    var reference = LinearSVC[UInt64](dual=False, random_state=0, tol=1e-9)
    var sample_weight = Optional(weights^)
    _ = reference.fit(packed, labels, sample_weight)
    var model = clone(reference)
    _ = model.fit(features, labels, sample_weight)
    var predictions = model.predict(features)
    var margins = model.decision_function(features)
    var expected_margins = reference.decision_function(packed)
    assert_equal(model.classes_, reference.classes_)
    assert_equal(predictions, reference.predict(packed))
    assert_equal(margins.shape, expected_margins.shape)
    for row in range(8):
        assert_equal(margins[nm.Item(row)], expected_margins[nm.Item(row)])

    labels[1] = low
    var score = model.score(features, labels, sample_weight)
    assert_equal(score, reference.score(packed, labels, sample_weight))
    report("linear-svc-strided-float32", model.classes_, predictions, score)
    for row in range(8):
        print(margins[nm.Item(row)])


def check_default_label_conversion(X: Dense, table: ColumnTable[DType.float32]) raises:
    var signed = nm.zeros[DType.int64](nm.Shape(8))
    var unsigned = nm.zeros[DType.uint64](nm.Shape(8))
    var signed_min: Int64 = -9223372036854775808
    var signed_exact: Int64 = 9007199254740994
    var unsigned_exact: UInt64 = 18446744073709549568
    for i in range(8):
        signed[nm.Item(i)] = signed_min if i < 4 else signed_exact
        unsigned[nm.Item(i)] = 0 if i < 4 else unsigned_exact

    var svc = SVC(kernel="linear")
    var predictions = svc.fit(X, signed).predict(X)
    assert_equal(svc.classes_, [Float64(signed_min), Float64(signed_exact)])
    report("svc-exact-int64", svc.classes_, predictions, svc.score(X, signed))
    # This value rounds to the fitted class, which used to inflate accuracy.
    signed[nm.Item(0)] = signed_min + 1
    with assert_raises(contains="integer target is not exactly representable as Float64"):
        _ = svc.score(X, signed)
    signed[nm.Item(0)] = 9223372036854775807
    with assert_raises(contains="integer target is not exactly representable as Float64"):
        _ = svc.fit(X, signed)
    assert_equal(svc.predict(X), predictions)

    var nu_svc = NuSVC(kernel="linear", nu=0.25)
    _ = nu_svc.fit(table, unsigned)
    assert_equal(nu_svc.classes_, [Float64(0), Float64(unsigned_exact)])
    report(
        "nu-svc-exact-uint64", nu_svc.classes_, nu_svc.predict(table),
        nu_svc.score(table, unsigned),
    )
    unsigned[nm.Item(4)] = unsigned_exact + 1
    with assert_raises(contains="integer target is not exactly representable as Float64"):
        _ = nu_svc.score(table, unsigned)

    var linear = LinearSVC(dual=False, random_state=0)
    unsigned[nm.Item(4)] = 18446744073709551615
    with assert_raises(contains="integer target is not exactly representable as Float64"):
        _ = linear.fit(X, unsigned)
    assert_true(not linear.__sklearn_is_fitted__())


def check_discrete_labels(
    X: Dense, table: ColumnTable[DType.float32], weights: Optional[Dense],
) raises:
    var unsigned_backing = nm.zeros[DType.uint64](nm.Shape(16))
    var unsigned = unsigned_backing.view_with_layout(
        nm.Shape(8), nm.NDArrayStrides(2), 1,
    )
    var low = UInt64(1) << 63
    var signed = nm.zeros[DType.int16](nm.Shape(8))
    var boolean = nm.zeros[DType.bool](nm.Shape(8))
    for i in range(8):
        unsigned[nm.Item(i)] = low + 1 if i < 4 else low
        signed[nm.Item(i)] = 25 if i < 4 else -12
        boolean[nm.Item(i)] = Scalar[DType.bool](i < 4)

    var svc = round_trip[SVCSchema[UInt64]](
        SVC[UInt64](kernel="linear", tol=1e-9), "builds/svc-uint64.moxie",
    )
    assert_true(not svc.__sklearn_is_fitted__())
    _ = svc.fit(X, unsigned, weights)
    var restored_svc = round_trip[SVCSchema[UInt64]](svc, "builds/svc-uint64.moxie")
    assert_equal(restored_svc.classes_, svc.classes_)
    assert_equal(restored_svc.predict(X), svc.predict(X))
    with assert_raises(contains="label type mismatch"):
        _ = load_model[SVCSchema[Int64]]("builds/svc-uint64.moxie")

    var nu_svc = NuSVC[Bool](kernel="linear", nu=0.25, tol=1e-9)
    _ = nu_svc.fit(table, boolean, sample_weight=weights)
    var restored_nu_svc = round_trip[NuSVCSchema[Bool]](
        nu_svc, "builds/nu-svc-bool.moxie",
    )
    assert_equal(restored_nu_svc.classes_, nu_svc.classes_)
    assert_equal(restored_nu_svc.predict(table), nu_svc.predict(table))
    assert_equal(restored_nu_svc.feature_names_in_.value(), table.schema().names)

    var linear = LinearSVC[Int16](dual=False, random_state=0, tol=1e-9)
    _ = linear.fit(X, signed, weights)
    var restored_linear = round_trip[LinearSVCSchema[Int16]](
        linear, "builds/linear-svc-int16.moxie",
    )
    assert_equal(restored_linear.classes_, linear.classes_)
    assert_equal(restored_linear.predict(X), linear.predict(X))

    unsigned[nm.Item(1)] = low
    boolean[nm.Item(1)] = Scalar[DType.bool](False)
    signed[nm.Item(1)] = -12
    report(
        "svc-uint64", restored_svc.classes_, restored_svc.predict(X),
        restored_svc.score(X, unsigned, weights),
    )
    report(
        "nu-svc-bool", restored_nu_svc.classes_, restored_nu_svc.predict(table),
        restored_nu_svc.score(table, boolean, weights),
    )
    report(
        "linear-svc-int16", restored_linear.classes_, restored_linear.predict(X),
        restored_linear.score(X, signed, weights),
    )


def check_scalar_boolean_labels(
    X: Dense, table: ColumnTable[DType.float32], weights: Optional[Dense],
) raises:
    var storage = nm.zeros[DType.bool](nm.Shape(16))
    var y = storage.view_with_layout(nm.Shape(8), nm.NDArrayStrides(-2), 15)
    for row in range(8):
        y[nm.Item(row)] = BooleanLabel(row < 4)
    var truth = y.contiguous()
    truth[nm.Item(1)] = False
    var classes: List[BooleanLabel] = [False, True]

    var svc = round_trip[SVCSchema[BooleanLabel]](
        SVC[BooleanLabel](kernel="linear", tol=1e-9), "builds/svc-scalar-bool.moxie",
    )
    with assert_raises(contains="NotFittedError"):
        _ = svc.score(X, y)
    _ = svc.fit(X, y, weights)
    var restored_svc = round_trip[SVCSchema[BooleanLabel]](
        svc, "builds/svc-scalar-bool.moxie",
    )
    assert_equal(restored_svc.get_classes(), classes)
    assert_equal(restored_svc.predict(X), svc.predict(X))
    with assert_raises(contains="label type mismatch"):
        _ = load_model[SVCSchema[Bool]]("builds/svc-scalar-bool.moxie")
    report(
        "svc-scalar-bool", restored_svc.get_classes(), restored_svc.predict(X),
        restored_svc.score(X, truth, weights),
    )

    var nu_svc = NuSVC[BooleanLabel](kernel="linear", nu=0.25, tol=1e-9)
    _ = nu_svc.fit(table, y, sample_weight=weights)
    var restored_nu_svc = round_trip[NuSVCSchema[BooleanLabel]](
        nu_svc, "builds/nu-svc-scalar-bool.moxie",
    )
    assert_equal(restored_nu_svc.get_classes(), classes)
    assert_equal(restored_nu_svc.predict(table), nu_svc.predict(table))
    report(
        "nu-svc-scalar-bool", restored_nu_svc.get_classes(),
        restored_nu_svc.predict(table), restored_nu_svc.score(table, truth, weights),
    )

    var linear = LinearSVC[BooleanLabel](dual=False, random_state=0, tol=1e-9)
    _ = linear.fit(X, y, weights)
    var restored_linear = round_trip[LinearSVCSchema[BooleanLabel]](
        linear, "builds/linear-svc-scalar-bool.moxie",
    )
    assert_equal(restored_linear.get_classes(), classes)
    assert_equal(restored_linear.predict(X), linear.predict(X))
    report(
        "linear-svc-scalar-bool", restored_linear.get_classes(),
        restored_linear.predict(X), restored_linear.score(X, truth, weights),
    )


def main() raises:
    var X = nm.zeros[DType.float32](nm.Shape(8, 2))
    var backing = nm.full[DType.int64](nm.Shape(16), -99)
    var weights = nm.zeros[DType.float64](nm.Shape(8))
    var first: Int64 = 9007199254740992
    var second = first + 1
    for i in range(8):
        X[nm.Item(i, 0)] = Float32(i) - 3.5
        X[nm.Item(i, 1)] = Float32(i % 2)
        backing[nm.Item(2 * i + 1)] = second if i < 4 else first
        weights[nm.Item(i)] = Float64(i + 1)
    var y = backing.view_with_layout(nm.Shape(8), nm.NDArrayStrides(2), 1)
    var truth_backing = backing.copy()
    var truth = truth_backing.view_with_layout(nm.Shape(8), nm.NDArrayStrides(2), 1)
    truth[nm.Item(1)] = first
    truth[nm.Item(6)] = second
    var sample_weight = Optional(weights^)
    var X64 = X.astype[DType.float64]()
    var names: List[String] = ["position", "group"]
    var table = ColumnTable(X, names)

    var svc = SVC[Int64](kernel="linear", probability=False, tol=1e-9)
    var predictions = svc.fit(X64, y, sample_weight).predict(X64)
    report("svc", svc.classes_, predictions, svc.score(X64, truth, sample_weight))
    with assert_raises(contains="rank-2 input"):
        _ = svc.fit(nm.zeros[DType.float64](nm.Shape(8)), y)
    with assert_raises(contains="rank-1 vector"):
        _ = svc.fit(X64, nm.zeros[DType.int64](nm.Shape(8, 1)))
    assert_equal(svc.predict(X64), predictions)
    with assert_raises(contains="NotFittedError"):
        _ = clone(svc).score(X64, y)

    var nu_svc = NuSVC[Int64](kernel="linear", probability=False, nu=0.25, tol=1e-9)
    predictions = nu_svc.fit(table, y, sample_weight=sample_weight).predict(table)
    assert_equal(nu_svc.feature_names_in_.value(), names)
    report("nu-svc", nu_svc.classes_, predictions, nu_svc.score(table, truth, sample_weight))

    var linear = LinearSVC[Int64](dual=False, random_state=0, tol=1e-9)
    predictions = linear.fit(
        X, y, feature_names=names, sample_weight=sample_weight,
    ).predict(X, feature_names=names)
    report(
        "linear-svc", linear.classes_, predictions,
        linear.score(X, truth, feature_names=names, sample_weight=sample_weight),
    )

    var kernel = LinearKernel()
    _ = svc.set_params(kernel="callable")
    predictions = svc.fit_with_kernel(X, y, kernel, sample_weight).predict(X, kernel)
    report("svc-callable", svc.classes_, predictions, svc.score(X, truth, kernel, sample_weight))

    _ = nu_svc.set_params(kernel="callable")
    predictions = nu_svc.fit_with_kernel(X64, y, kernel, sample_weight).predict(X64, kernel)
    report(
        "nu-svc-callable", nu_svc.classes_, predictions,
        nu_svc.score(X64, truth, kernel, sample_weight),
    )

    var native_int = SVC[Int](kernel="linear", probability=False)
    _ = native_int.fit(X, y)
    assert_equal(native_int.classes_, [Int(first), Int(second)])
    assert_equal(native_int.score(X, y), 1.0)

    var small = nm.zeros[DType.int32](nm.Shape(8))
    for i in range(8):
        small[nm.Item(i)] = 7 if i < 4 else -3
    var int32_model = LinearSVC[Int32](dual=False, random_state=0)
    _ = int32_model.fit(X, small)
    var expected_int32: List[Int32] = [-3, 7]
    assert_equal(int32_model.classes_, expected_int32)
    assert_equal(int32_model.score(X, small), 1.0)

    var floating = small.astype[DType.float32]()
    var float32_model = NuSVC[Float32](kernel="linear", probability=False, nu=0.25)
    _ = float32_model.fit(X, floating)
    var expected_float32: List[Float32] = [-3, 7]
    assert_equal(float32_model.classes_, expected_float32)
    assert_equal(float32_model.score(X, floating), 1.0)
    floating[nm.Item(0)] = Float32(Float64("nan"))
    with assert_raises(contains="vector must be finite"):
        _ = float32_model.fit(X, floating)
    assert_equal(float32_model.classes_, expected_float32)
    check_default_label_conversion(X64, table)
    check_discrete_labels(X64, table, sample_weight)
    check_scalar_boolean_labels(X64, table, sample_weight)
    check_strided_linear_features()
