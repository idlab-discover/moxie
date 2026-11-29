"""Exercise native OvO files with MultinomialNB and precomputed SVC."""

from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.multiclass import StringLabels, StringTarget
from moxie.multiclass_serialization import BinaryAdapterSchema, OneVsOneClassifierSchema
from moxie.naive_bayes import NumericDomain
from moxie.naive_bayes_serialization import MultinomialNBSchema
from moxie.serialization import BinaryWriter, dumps, loads, load_model, save_model
from moxie.svm.kernel_serialization import SVCSchema
from numojo import NDArray, Item, Shape, zeros
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from test_ovo_metadata import print_nb_result, print_result, training_data


comptime NB[dtype: DType] = MultinomialNBSchema[NumericDomain[DType.int64], dtype]
comptime OvoNB[dtype: DType] = OneVsOneClassifierSchema[NB[dtype].Model, NB[dtype], dtype]
comptime SVC = SVCSchema[]
comptime AdaptedSVC = BinaryAdapterSchema[SVC.Model, SVC]
comptime OvoSVC = OneVsOneClassifierSchema[AdaptedSVC.Model, AdaptedSVC]


def check_nb_pairs[dtype: DType](model: OvoNB[dtype].Model, emit: Bool) raises:
    for component in model.estimators_:
        if component.__sklearn_is_fitted__():
            assert_equal(component.classes_.size, 2)
            assert_equal(component.classes_.item(0), 0)
            assert_equal(component.classes_.item(1), 1)
            if emit:
                print(1, component.class_count_.item(0), component.class_count_.item(1))
        elif emit:
            print(0)


def test_counts[dtype: DType](emit: Bool) raises:
    comptime Schema = OvoNB[dtype]
    var path = "builds/ticket12-ovo-nb-" + String(dtype) + ".moxie"
    var data = training_data[dtype]()
    ref X = data[0]
    ref y = data[1]
    var model = Schema.Model(NB[dtype].Model(alpha=0.5), n_jobs=2)
    _ = model.estimator.set_fit_request(sample_weight=String("training"))
    _ = model.estimator.set_partial_fit_request(sample_weight=String("batch"))
    var weights = Dict[String, List[Float64]]()
    weights["training"] = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]

    save_model[Schema](model, path)
    var unfitted = load_model[Schema](path)
    assert_false(unfitted.__sklearn_is_fitted__())
    assert_equal(unfitted.estimator.alpha, 0.5)
    assert_equal(unfitted.n_jobs.value(), 2)
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.predict(X)

    var names: List[String] = ["tokens", "counts", "flags"]
    var table = ColumnTable(X, names)
    _ = unfitted.fit(table, y.reshape(Shape(y.size, 1)), metadata=weights)
    assert_equal(len(unfitted.fit_warnings), 1)
    var params = unfitted.get_params()
    params.estimator.alpha = 2.0
    params.n_jobs = 1
    _ = unfitted.set_params(params)
    save_model[Schema](unfitted, path)
    var restored = load_model[Schema](path)
    assert_equal(len(restored.fit_warnings), 0)
    assert_equal(restored.n_jobs.value(), 1)
    assert_equal(restored.estimator.alpha, 2.0)
    assert_equal(restored.n_features_in_.value(), 3)
    assert_equal(restored.feature_names_in_.value(), names)
    assert_false(Bool(restored.pairwise_indices_))
    for component in restored.estimators_:
        assert_equal(component.alpha, 0.5)
    check_nb_pairs[dtype](restored, False)
    assert_equal(restored.score(table, y), unfitted.score(table, y))
    with assert_raises(contains="feature names"):
        _ = restored.predict(ColumnTable(X, ["counts", "tokens", "flags"]))
    if emit:
        print(dtype, "batch")
        print_nb_result(restored, X)
    var fresh = clone(restored)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.estimator.alpha, 2.0)
    _ = restored.fit(X, y, metadata=weights)
    assert_false(Bool(restored.feature_names_in_))
    assert_equal(unfitted.feature_names_in_.value(), names)

    var first: List[Int] = [0, 3]
    var declared = zeros[DType.int64](Shape(3))
    declared[Item(0)] = 7
    declared[Item(1)] = -3
    declared[Item(2)] = 2
    var online = clone(model)
    var batch = Dict[String, List[Float64]]()
    batch["batch"] = [3.0, 5.0]
    _ = online.partial_fit(ColumnTable(X[first], names), y[first], declared^, metadata=batch)
    save_model[Schema](online, path)
    var resumed = load_model[Schema](path)
    assert_equal(resumed.feature_names_in_.value(), names)
    assert_false(resumed.estimators_[0].__sklearn_is_fitted__())
    assert_true(resumed.estimators_[1].__sklearn_is_fitted__())
    assert_true(resumed.estimators_[2].__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = resumed.predict(X)
    if emit:
        print(dtype, "online-first")
    check_nb_pairs[dtype](resumed, emit)

    batch["batch"] = weights["training"].copy()
    with assert_raises(contains="feature names"):
        _ = resumed.partial_fit(ColumnTable(X, ["counts", "tokens", "flags"]), y, metadata=batch)
    _ = resumed.partial_fit(table, y, metadata=batch)
    _ = online.partial_fit(X, y, metadata=batch)
    assert_equal(resumed.score(table, y), online.score(X, y))
    check_nb_pairs[dtype](resumed, False)
    if emit:
        print(dtype, "online-resumed")
        print_nb_result(resumed, X)


def test_pairwise(emit: Bool) raises:
    comptime path = "builds/ticket12-ovo-svc.moxie"
    var data = training_data[DType.float64]()
    var kernel = data[0] @ data[0].T()
    var child = SVC.Model(kernel="precomputed", C=0.02, tol=1e-9)
    _ = child.set_fit_request(sample_weight=True)
    var model = OvoSVC.Model(AdaptedSVC.Model(child^), n_jobs=2)
    var metadata = Dict[String, NDArray[DType.float64]]()
    var weights = zeros[DType.float64](Shape(6))
    for i in range(6):
        weights[Item(i)] = Float64(i + 1)
    metadata["sample_weight"] = weights^
    _ = model.fit(kernel, data[1], metadata=metadata)
    # Changing the template must not reinterpret fitted precomputed components.
    _ = model.set_params(estimator=AdaptedSVC.Model(SVC.Model(kernel="linear")))
    save_model[OvoSVC](model, path)
    var restored = load_model[OvoSVC](path)
    assert_false(restored.pairwise_input())
    assert_equal(restored.n_features_in_.value(), 6)
    assert_true(Bool(restored.pairwise_indices_))
    var query_rows: List[Int] = [4, 0, 2]
    var query = kernel[query_rows]
    var actual = restored.decision_function(query)
    var expected = model.decision_function(query)
    for row in range(3):
        for col in range(3):
            assert_equal(actual.item(row, col), expected.item(row, col))
    if emit:
        print_result(restored, query)
    for k in range(3):
        ref component = restored.estimators_[k].estimator
        assert_true(restored.estimators_[k].pairwise_input())
        assert_equal(component.classes_, [0.0, 1.0])
        ref rows = restored.pairwise_indices_.value()[k]
        assert_equal(rows.shape.tolist(), [4])
        for row in range(4):
            assert_equal(rows.item(row), model.pairwise_indices_.value()[k].item(row))
            if emit:
                print(rows.item(row), end=" ")
    if emit:
        print()

    var invalid = OvoSVC.encode(restored)
    for i in range(len(invalid.payloads)):
        if invalid.payloads[i].name == "pairwise_indices_/0":
            var writer = BinaryWriter()
            writer.scalar[DType.int64](-1)
            writer.raw(Span(invalid.payloads[i].data)[8:])
            invalid.payloads[i].data = writer^.finish()
    var bytes = dumps(invalid)
    with assert_raises(contains="indices must be sorted, unique and in range"):
        _ = OvoSVC.decode(loads(Span(bytes)))

    restored.pairwise_indices_ = None
    with assert_raises(contains="missing OvO pairwise indices"):
        _ = OvoSVC.encode(restored)


def test_label_domains_and_invalid_state() raises:
    comptime Child = NB[DType.float64]
    comptime Schema = OvoNB[DType.float64]
    comptime Strings = OneVsOneClassifierSchema[Child.Model, Child, kind=StringLabels]
    comptime FloatLabels = OneVsOneClassifierSchema[Child.Model, Child, label=DType.float32]
    var data = training_data[DType.float64]()
    var strings = Strings.Model(Child.Model())
    _ = strings.fit(data[0], StringTarget(["éd", "猫", "a", "éd", "猫", "a"]))
    var archive = Strings.encode(strings)
    var decoded = Strings.decode(archive)
    assert_equal(decoded.classes_, ["a", "éd", "猫"])
    assert_equal(decoded.predict(data[0]).values(), strings.predict(data[0]).values())
    with assert_raises(contains="label domain mismatch"):
        _ = Schema.decode(archive)

    var numeric = FloatLabels.Model(Child.Model())
    var labels = data[1].astype[DType.float32]()
    var rows: List[Int] = [0, 1, 3, 4]
    _ = numeric.fit(data[0][rows], labels[rows])
    var restored = FloatLabels.decode(FloatLabels.encode(numeric))
    assert_equal(restored.classes_.item(0), 2.0)
    assert_equal(restored.classes_.item(1), 7.0)
    assert_equal(len(restored.estimators_), 1)
    assert_equal(restored.decision_function(data[0]).ndim, 1)

    var model = Schema.Model(Child.Model())
    _ = model.fit(data[0], data[1])
    archive = Schema.encode(model)
    var bad = archive.copy()
    bad.schema_version = 2
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = Schema.decode(bad)
    bad = archive.copy()
    var extra = bad.payloads[0].copy()
    extra.name = "unexpected"
    bad.payloads.append(extra^)
    with assert_raises(contains="unexpected OvO arrays"):
        _ = Schema.decode(bad)

    var wrong = Child.Model()
    _ = wrong.fit(data[0], data[1])
    model.estimators_[0] = wrong^
    with assert_raises(contains="invalid OvO component classes"):
        _ = Schema.encode(model)
    model.estimators_.clear()
    with assert_raises(contains="invalid OvO component count"):
        _ = Schema.encode(model)


def main() raises:
    var args = argv()
    var emit = len(args) > 1 and String(args[1]) == "parity"
    test_counts[DType.float32](emit)
    test_counts[DType.float64](emit)
    test_pairwise(emit)
    test_label_domains_and_invalid_state()
    if not emit:
        print("PASS: OvO model files, incremental continuation, pairwise SVC and malformed state")
