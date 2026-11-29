"""Lifecycle of a production classifier using the native binary target domain."""

import numojo as nm
from numojo import NDArray, Shape, Item
from moxie.base import DecisionFunction, IncrementalClassifier, ProbabilityPredictor, clone
from moxie.compose import ColumnTable
from moxie.multiclass import OneVsRestClassifier, StringLabels, StringTarget
from moxie.multiclass_serialization import OneVsRestClassifierSchema
from moxie.naive_bayes_serialization import MultinomialNBSchema
from moxie.serialization import dumps, load_model, loads, save_model
from moxie.naive_bayes import MultinomialNB, NumericDomain
from moxie.preprocessing._label import LabelBinarizer, LabelKind
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises, assert_true


comptime NB[dtype: DType] = MultinomialNBSchema[NumericDomain[DType.int64], dtype]
comptime OvR[dtype: DType] = OneVsRestClassifierSchema[NB[dtype].Model, NB[dtype], dtype]
comptime StringOvR = OneVsRestClassifierSchema[
    NB[DType.float64].Model, NB[DType.float64], kind=StringLabels,
]


def round_trip[dtype: DType](model: OvR[dtype].Model) raises -> OvR[dtype].Model:
    var path = "builds/ticket12-ovr-" + String(dtype) + ".moxie"
    save_model[OvR[dtype]](model, path)
    return load_model[OvR[dtype]](path)


def check_native_target[dtype: DType]() raises:
    comptime Component = MultinomialNB[NumericDomain[DType.int64], dtype]
    comptime Model = OneVsRestClassifier[Component, dtype]
    comptime assert conforms_to(Model, IncrementalClassifier)
    comptime assert conforms_to(Model, ProbabilityPredictor)
    comptime assert not conforms_to(Model, DecisionFunction)

    var X = nm.zeros[dtype](nm.Shape(6, 3))
    var y = nm.zeros[DType.int64](nm.Shape(6))
    for i in range(6):
        var k = i % 3
        X[nm.Item(i, k)] = Scalar[dtype](5 + i)
        y[nm.Item(i)] = Int64(-7 + 5 * k)

    var model = Model(Component(alpha=0.5))
    with assert_raises(contains="NotFittedError"):
        _ = model.predict_proba(X)
    with assert_raises(contains="NotFittedError"):
        _ = model.label_binarizer_()
    _ = model.fit(X, y)
    var binarizer = model.label_binarizer_()
    assert_equal(binarizer.classes_.item(0), -7)
    binarizer.classes_[Item(0)] = -99
    assert_equal(model.label_binarizer_().classes_.item(0), -7)
    assert_equal(model.score(X, y), 1.0)
    assert_equal(model.classes_.item(0), -7)
    assert_equal(model.classes_.item(2), 3)
    assert_equal(len(model.estimators_), 3)
    var proba: nm.NDArray[DType.float64] = model.predict_proba(X)
    assert_equal(proba.shape, nm.Shape(6, 3))
    for i in range(len(model.estimators_)):
        ref fitted = model.estimators_[i].estimator()
        assert_equal(fitted.classes_.item(0), 0)
        assert_equal(fitted.classes_.item(1), 1)

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = fresh.label_binarizer_()
    var params = fresh.get_params()
    assert_equal(params.estimator.alpha, 0.5)
    params.estimator.alpha = 2.0
    var softened = fresh.set_params(params).fit(X, y).predict_proba(X)
    assert_true(softened.item(0, 0) < proba.item(0, 0))
    assert_equal(model.predict_proba(X).item(0, 0), proba.item(0, 0))

    var invalid = X.copy()
    invalid[nm.Item(0, 0)] = -1
    var shifted = y.copy()
    for i in range(y.size):
        shifted[Item(i)] = y.item(i) + 20
    with assert_raises(contains="negative"):
        _ = model.fit(invalid, shifted)
    assert_equal(model.score(X, y), 1.0)
    assert_equal(model.label_binarizer_().classes_.item(0), -7)

    var fitted_copy = model.estimators_[0].estimator().copy()
    var before_refit = model.label_binarizer_()
    _ = model.fit(X, shifted)
    assert_equal(model.score(X, shifted), 1.0)
    assert_equal(model.predict(X).item(0), 13)
    assert_equal(model.label_binarizer_().classes_.item(0), 13)
    assert_equal(before_refit.classes_.item(0), -7)
    assert_equal(fitted_copy.predict(X).item(0), 1)


def check_string_binarizer(serialized: Bool) raises:
    comptime Component = MultinomialNB[NumericDomain[DType.int64]]
    var model = OneVsRestClassifier[Component, kind=StringLabels](Component())
    var X = nm.zeros[DType.float64](Shape(3, 3))
    for i in range(3):
        X[Item(i, i)] = 3
    var labels: List[String] = ["pear", "apple", "plum"]
    _ = model.fit(X, StringTarget(labels))
    if serialized:
        var bytes = dumps(StringOvR.encode(model))
        var archive = loads(Span(bytes))
        with assert_raises(contains="label domain mismatch"):
            _ = OvR[DType.float64].decode(archive)
        var restored = StringOvR.decode(archive)
        assert_equal(restored.predict(X).values(), model.predict(X).values())
        model = restored^
    print("string")
    var binarizer = model.label_binarizer_()
    for name in binarizer.classes_:
        print(name, end=" ")
    print()
    var encoded = print_binarized(binarizer, labels)
    for label in binarizer.inverse_transform(encoded):
        print(label, end=" ")
    print()


def main() raises:
    var args = argv()
    var serialized = len(args) > 1 and String(args[1]) == "serialized"
    if len(args) > 1 and not serialized:
        if String(args[1]) == "feature-names":
            check_feature_names[DType.float32]()
            check_feature_names[DType.float64]()
            return
        if String(args[1]) == "incremental-feature-names":
            check_incremental_feature_names[DType.float32]()
            check_incremental_feature_names[DType.float64]()
            return
        check_verbose(String(args[1]), Int(String(args[2])), Int(String(args[3])))
        return
    check_native_target[DType.float32]()
    check_native_target[DType.float64]()
    check_metadata[DType.float32](serialized)
    check_metadata[DType.float64](serialized)
    check_string_binarizer(serialized)
    if serialized:
        check_persistence_state()


def check_feature_names[dtype: DType]() raises:
    comptime Component = MultinomialNB[NumericDomain[DType.int64], dtype]
    comptime Model = OneVsRestClassifier[Component, dtype]
    var X = nm.zeros[dtype](Shape(6, 3))
    var y = nm.zeros[DType.int64](Shape(6))
    for row in range(6):
        var label = row % 3
        X[Item(row, label)] = Scalar[dtype](5 + row)
        X[Item(row, (label + 1) % 3)] = 1
        y[Item(row)] = Int64(-7 + 5 * label)

    var names: List[String] = ["tokens", "counts", "flags"]
    var table = ColumnTable(X, names)
    var reordered = ColumnTable(X, ["counts", "tokens", "flags"])
    var renamed = ColumnTable(X, ["tokens", "counts", "other"])
    var model = Model(Component(alpha=0.5), n_jobs=2)
    assert_false(Bool(model.feature_names_in_))
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(table)
    with assert_raises(contains="NotFittedError"):
        _ = model.predict_proba(table)
    with assert_raises(contains="NotFittedError"):
        _ = model.score(table, y)

    _ = model.estimator.set_fit_request(sample_weight=String("training"))
    var metadata = Dict[String, List[Float64]]()
    metadata["training"] = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]
    var probabilities = model.fit(table, y, metadata=metadata).predict_proba(table)
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.n_features_in_.value(), 3)
    assert_false(Bool(model.estimators_[0].estimator().feature_names_in_))
    var predicted = model.predict(table)
    var raw_prediction = model.predict(X)
    var raw_probability = model.predict_proba(X)
    for row in range(6):
        assert_equal(predicted.item(row), raw_prediction.item(row))
        for column in range(3):
            assert_equal(probabilities.item(row, column), raw_probability.item(row, column))
    assert_equal(model.score(table, y), model.score(X, y))

    with assert_raises(contains="feature names"):
        _ = model.predict(reordered)
    with assert_raises(contains="feature names"):
        _ = model.predict_proba(renamed)
    with assert_raises(contains="feature names"):
        _ = model.score(reordered, y)
    var invalid = X.copy()
    invalid[Item(0, 0)] = -1
    with assert_raises(contains="negative"):
        _ = model.fit(ColumnTable(invalid, ["counts", "tokens", "flags"]), y)
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.predict_proba(table).item(0, 0), probabilities.item(0, 0))

    print(dtype, "weighted")
    print(" ".join(model.feature_names_in_.value()))
    print_result(model, X, y)
    var truth = y.copy()
    truth[Item(0)] = y.item(1)
    var evaluation_weights = nm.ones[DType.float64](Shape(6))
    evaluation_weights[Item(0)] = 3.0
    print(model.score(table, truth, evaluation_weights^))

    var fresh = clone(model)
    assert_false(Bool(fresh.feature_names_in_))
    var single = nm.zeros[DType.int64](Shape(6))
    _ = model.fit(reordered, single)
    assert_true(model.estimators_[0].is_constant())
    with assert_raises(contains="feature names"):
        _ = model.predict(table)
    assert_equal(model.predict(reordered).item(0), 0)
    print(dtype, "constant")
    print(" ".join(model.feature_names_in_.value()))
    print_result(model, X, single)

    _ = model.fit(X, y)
    assert_false(Bool(model.feature_names_in_))
    assert_equal(model.score(renamed, y), model.score(X, y))


def check_incremental_feature_names[dtype: DType]() raises:
    comptime Component = MultinomialNB[NumericDomain[DType.int64], dtype]
    comptime Model = OneVsRestClassifier[Component, dtype]
    var X = nm.zeros[dtype](Shape(6, 3))
    var y = nm.zeros[DType.int64](Shape(6))
    var classes = nm.zeros[DType.int64](Shape(3))
    for row in range(6):
        var label = row % 3
        X[Item(row, label)] = Scalar[dtype](5 + row)
        X[Item(row, (label + 1) % 3)] = 1
        y[Item(row)] = Int64(-7 + 5 * label)
        classes[Item(2 - label)] = y.item(row)

    var names: List[String] = ["tokens", "counts", "flags"]
    var table = ColumnTable(X, names)
    var reordered = ColumnTable(X, ["counts", "tokens", "flags"])
    var renamed = ColumnTable(X, ["tokens", "counts", "other"])
    var model = Model(Component(alpha=0.5), n_jobs=2)
    _ = model.estimator.set_partial_fit_request(sample_weight=String("batch"))
    var metadata = Dict[String, List[Float64]]()
    metadata["batch"] = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]
    var bad = Dict[String, List[Float64]]()
    bad["batch"] = [1.0]

    with assert_raises(contains="classes must be passed"):
        _ = model.partial_fit(table, y)
    with assert_raises(contains="sample_weight"):
        _ = model.partial_fit(table, y, classes.copy(), metadata=bad)
    assert_false(model.__sklearn_is_fitted__())
    assert_false(Bool(model.feature_names_in_))

    var score = model.partial_fit(table, y, classes.copy()).score(table, y)
    assert_equal(score, model.score(X, y))
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.n_features_in_.value(), 3)
    print(dtype, "named-incremental-first")
    print(" ".join(model.feature_names_in_.value()))
    print_result(model, X, y)

    model = round_trip[dtype](model)
    assert_equal(model.feature_names_in_.value(), names)
    var before = model.predict_proba(table).item(0, 0)
    with assert_raises(contains="feature names"):
        _ = model.partial_fit(reordered, y)
    with assert_raises(contains="feature names"):
        _ = model.partial_fit(renamed, y, metadata=metadata)
    with assert_raises(contains="sample_weight"):
        _ = model.partial_fit(table, y, metadata=bad)
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.predict_proba(table).item(0, 0), before)
    _ = model.partial_fit(table, y, metadata=metadata)
    for component in model.estimators_:
        ref child = component.estimator()
        assert_equal(child.classes_.item(0), 0)
        assert_equal(child.classes_.item(1), 1)
        assert_false(Bool(child.feature_names_in_))
    print(dtype, "named-incremental-weighted")
    print(" ".join(model.feature_names_in_.value()))
    print_result(model, X, y)

    _ = model.partial_fit(X, y)
    assert_equal(model.feature_names_in_.value(), names)
    var fresh = clone(model)
    assert_false(Bool(fresh.feature_names_in_))
    _ = fresh.partial_fit(table, y, classes.copy(), metadata=metadata)
    assert_equal(fresh.feature_names_in_.value(), names)
    _ = fresh.fit(X, y)
    _ = fresh.partial_fit(renamed, y)
    assert_false(Bool(fresh.feature_names_in_))
    _ = fresh.fit(table, y)
    _ = fresh.partial_fit(table, y)
    assert_equal(fresh.feature_names_in_.value(), names)


def check_verbose(kind: String, verbose: Int, jobs: Int) raises:
    comptime Component = MultinomialNB[NumericDomain[DType.int64]]
    var X = nm.zeros[DType.float64](Shape(6, 3))
    var labels = nm.zeros[DType.int64](Shape(6))
    var indicators = nm.zeros[DType.int64](Shape(6, 3))
    for row in range(6):
        var label = row % 3
        X[Item(row, label)] = Float64(5 + row)
        labels[Item(row)] = Int64(-7 + 5 * label)
        indicators[Item(row, label)] = 1
        indicators[Item(row, 2)] = 1
        if kind == "single":
            labels[Item(row)] = 3
        elif kind == "binary":
            labels[Item(row)] = Int64(-7 + 10 * (row % 2))

    var model = OneVsRestClassifier(Component(alpha=0.5), n_jobs=jobs, verbose=verbose)
    model = clone(model)
    assert_equal(model.get_params().verbose, verbose)
    if kind == "multilabel":
        _ = model.estimator.set_fit_request(sample_weight=True)
        var metadata = Dict[String, List[Float64]]()
        metadata["sample_weight"] = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]
        _ = model.fit(X, indicators, metadata=metadata)
        print_result(model, X, indicators)
        return
    if kind == "incremental":
        var classes = nm.zeros[DType.int64](Shape(3))
        for i in range(3):
            classes[Item(i)] = labels.item(i)
        _ = model.partial_fit(X, labels, classes^)
    elif kind == "failed":
        _ = model.set_params(verbose=0).fit(X, labels)
        var invalid = X.copy()
        invalid[Item(0, 0)] = -1
        _ = model.set_params(verbose=verbose)
        with assert_raises(contains="negative"):
            _ = model.fit(invalid, labels)
        assert_equal(model.score(X, labels), 1.0)
    else:
        _ = model.fit(X, labels)
    print_result(model, X, labels)


def check_metadata[dtype: DType](serialized: Bool) raises:
    comptime Component = MultinomialNB[NumericDomain[DType.int64], dtype]
    comptime Model = OneVsRestClassifier[Component, dtype]
    var X = nm.zeros[dtype](Shape(6, 3))
    var y = nm.zeros[DType.int64](Shape(6))
    var indicators = nm.zeros[DType.int64](Shape(6, 3))
    for i in range(6):
        var k = i % 3
        X[Item(i, k)] = Scalar[dtype](5 + i)
        X[Item(i, (k + 1) % 3)] = 1
        y[Item(i)] = Int64(-7 + 5 * k)
        indicators[Item(i, k)] = 1
        indicators[Item(i, 2)] = 1

    var model = Model(Component(alpha=0.5), n_jobs=2)
    var weights: List[Float64] = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]
    var standard = Dict[String, List[Float64]]()
    standard["sample_weight"] = weights.copy()
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.fit(X, y, metadata=standard)
    assert_false(model.__sklearn_is_fitted__())

    var empty = Dict[String, List[Float64]]()
    var unweighted = model.fit(X, y, metadata=empty).predict_proba(X)
    _ = model.estimator.set_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = model.fit(X, y, metadata=standard)
    assert_equal(model.predict_proba(X).item(0, 0), unweighted.item(0, 0))

    _ = model.estimator.set_fit_request(sample_weight=True)
    var weighted = model.fit(X, y, metadata=standard).predict_proba(X)
    assert_true(weighted.item(0, 0) != unweighted.item(0, 0))
    var aliased_weights = Dict[String, List[Float64]]()
    aliased_weights["training"] = weights^
    _ = model.estimator.set_fit_request(sample_weight=String("training"))
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    with assert_raises(contains="unexpected metadata"):
        _ = fresh.fit(X, y, metadata=standard)
    var aliased = fresh.fit(X, y, metadata=aliased_weights).predict_proba(X)
    assert_equal(weighted.item(0, 0), aliased.item(0, 0))

    var bad = aliased_weights.copy()
    bad["sample_weight"] = [1.0]
    with assert_raises(contains="unexpected metadata"):
        _ = fresh.fit(X, y, metadata=bad)
    bad = Dict[String, List[Float64]]()
    bad["training"] = [1.0, 2.0]
    with assert_raises(contains="sample_weight"):
        _ = fresh.fit(X, y, metadata=bad)
    assert_equal(fresh.predict_proba(X).item(0, 0), aliased.item(0, 0))

    if serialized:
        fresh = round_trip[dtype](fresh)
    print(dtype, "multiclass")
    print_result(fresh, X, y)
    _ = fresh.fit(X, indicators, metadata=aliased_weights)
    assert_true(fresh.multilabel_())
    assert_true(fresh.estimators_[2].is_constant())
    if serialized:
        fresh = round_trip[dtype](fresh)
    print(dtype, "multilabel")
    print_result(fresh, X, indicators)

    # Incremental routing uses its own request, independent of ordinary fit.
    var online = clone(fresh)
    var classes = nm.zeros[DType.int64](Shape(3))
    for k in range(3):
        classes[Item(k)] = y.item(2 - k)
    var X_first = nm.zeros[dtype](Shape(2, 3))
    var y_first = nm.zeros[DType.int64](Shape(2))
    var X_next = nm.zeros[dtype](Shape(4, 3))
    var y_next = nm.zeros[DType.int64](Shape(4))
    for i in range(6):
        if i < 2:
            y_first[Item(i)] = y.item(i)
            for f in range(3):
                X_first[Item(i, f)] = X.item(i, f)
        else:
            y_next[Item(i - 2)] = y.item(i)
            for f in range(3):
                X_next[Item(i - 2, f)] = X.item(i, f)

    var first_weights = Dict[String, List[Float64]]()
    first_weights["sample_weight"] = [1.0, 2.0]
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = online.partial_fit(X_first, y_first, classes.copy(), metadata=first_weights)
    assert_false(online.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = online.label_binarizer_()
    _ = online.estimator.set_partial_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = online.partial_fit(X_first, y_first, classes.copy(), metadata=first_weights)
    _ = online.estimator.set_partial_fit_request(sample_weight=True)
    online = clone(online)
    _ = online.partial_fit(X_first, y_first, classes.copy(), metadata=first_weights)
    if serialized:
        online = round_trip[dtype](online)
    print(dtype, "incremental-first")
    print_result(online, X, y)

    var before = online.predict_proba(X)
    bad = Dict[String, List[Float64]]()
    bad["sample_weight"] = [1.0]
    with assert_raises(contains="sample_weight"):
        _ = online.partial_fit(X_next, y_next, metadata=bad)
    assert_equal(online.predict_proba(X).item(0, 0), before.item(0, 0))
    assert_equal(online.estimators_[0].estimator().class_count_.item(1), 1.0)
    assert_equal(online.estimators_[2].estimator().class_count_.item(1), 0.0)

    _ = online.estimator.set_partial_fit_request(sample_weight=String("batch"))
    var next_weights = Dict[String, List[Float64]]()
    next_weights["batch"] = [4.0, 3.0, 5.0, 8.0]
    with assert_raises(contains="unexpected metadata"):
        _ = online.partial_fit(X_next, y_next, metadata=first_weights)
    if serialized:
        online = round_trip[dtype](online)
    _ = online.partial_fit(X_next, y_next, metadata=next_weights)
    if serialized:
        online = round_trip[dtype](online)
    print(dtype, "incremental-next")
    print_result(online, X, y)

    _ = online.partial_fit(X_next, y_next, metadata=empty)
    if serialized:
        online = round_trip[dtype](online)
    print(dtype, "incremental-unweighted")
    print_result(online, X, y)

    for i in range(6):
        indicators[Item(i, 2)] = Int64(i % 3 == 2)
    _ = online.fit(X, indicators)
    var indicator_weights = Dict[String, List[Float64]]()
    indicator_weights["batch"] = aliased_weights["training"].copy()
    _ = online.partial_fit(X, indicators, metadata=indicator_weights)
    assert_true(online.multilabel_())
    if serialized:
        online = round_trip[dtype](online)
    print(dtype, "incremental-multilabel")
    print_result(online, X, indicators)

    var binary = nm.zeros[DType.int64](Shape(6))
    for i in range(6):
        binary[Item(i)] = 7 + Int64(i % 2)
    _ = online.fit(X, binary)
    if serialized:
        online = round_trip[dtype](online)
    print(dtype, "binary")
    print_result(online, X, binary)

    var single = nm.zeros[DType.int64](Shape(6))
    _ = online.fit(X, single)
    if serialized:
        online = round_trip[dtype](online)
    print(dtype, "single")
    print_result(online, X, single)


def check_persistence_state() raises:
    comptime Schema = OvR[DType.float64]
    var X = nm.zeros[DType.float64](Shape(2, 2))
    X[Item(0, 0)] = 4
    X[Item(1, 1)] = 4
    var y = nm.zeros[DType.int64](Shape(2))
    y[Item(1)] = 1
    var model = Schema.Model(NB[DType.float64].Model(alpha=0.5), n_jobs=2)
    var fresh = round_trip[DType.float64](model)
    assert_false(fresh.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = fresh.label_binarizer_()

    var table = ColumnTable(X, ["tokens", "counts"])
    _ = model.fit(table, y)
    var params = model.get_params()
    params.estimator.alpha = 2.0
    params.verbose = 9
    _ = model.set_params(params)
    var restored = round_trip[DType.float64](model)
    assert_equal(restored.verbose, 9)
    assert_equal(restored.n_jobs.value(), 2)
    assert_equal(restored.estimator.alpha, 2.0)
    assert_equal(restored.estimators_[0].estimator().alpha, 0.5)
    assert_equal(restored.n_features_in_.value(), 2)
    assert_equal(restored.feature_names_in_.value(), ["tokens", "counts"])
    assert_equal(restored.score(table, y), model.score(table, y))
    with assert_raises(contains="feature names"):
        _ = restored.predict(ColumnTable(X, ["counts", "tokens"]))
    assert_false(clone(restored).__sklearn_is_fitted__())

    var archive = Schema.encode(restored)
    var bytes = dumps(archive)
    with assert_raises(contains="dtype or label domain mismatch"):
        _ = OvR[DType.float32].decode(loads(Span(bytes)))
    archive.manifest.append(0)
    bytes = dumps(archive)
    with assert_raises():
        _ = Schema.decode(loads(Span(bytes)))
    archive = Schema.encode(restored)
    var extra = archive.payloads[0].copy()
    extra.name = "unexpected"
    archive.payloads.append(extra^)
    bytes = dumps(archive)
    with assert_raises(contains="unexpected OvR arrays"):
        _ = Schema.decode(loads(Span(bytes)))

    restored.estimators_[0]._estimator.value().classes_[Item(1)] = 3
    with assert_raises(contains="invalid OvR component classes"):
        _ = Schema.encode(restored)
    restored.estimators_.clear()
    with assert_raises(contains="invalid OvR component count"):
        _ = Schema.encode(restored)

    var indicators = nm.zeros[DType.int64](Shape(2, 2))
    indicators[Item(0, 0)] = 1
    indicators[Item(1, 1)] = 1
    _ = model.set_params(verbose=0)
    _ = model.fit(X, indicators)
    _ = model.partial_fit(X, y)
    restored = round_trip[DType.float64](model)
    assert_true(restored.multilabel_())
    assert_equal(len(restored.estimators_), 1)
    assert_equal(restored.label_binarizer_().y_type_, "multilabel-indicator")
    _ = restored.partial_fit(X, indicators)
    assert_equal(len(restored.estimators_), 1)

    var single = nm.zeros[DType.int64](Shape(2))
    var vector = nm.zeros[DType.float64](Shape(2))
    _ = model.fit(vector, single)
    assert_equal(len(model.fit_warnings), 1)
    restored = round_trip[DType.float64](model)
    assert_equal(len(restored.fit_warnings), 0)
    assert_false(Bool(restored.n_features_in_))
    assert_false(Bool(restored.feature_names_in_))
    assert_equal(restored.score(vector, single), 1.0)
    assert_equal(restored.estimators_[0].constant(), 0)
    archive = Schema.encode(restored)
    # The final manifest word stores the constant output.
    archive.manifest[len(archive.manifest) - 8] = 2
    bytes = dumps(archive)
    with assert_raises(contains="invalid OvR constant component"):
        _ = Schema.decode(loads(Span(bytes)))


def print_result[dtype: DType](
    model: OneVsRestClassifier[MultinomialNB[NumericDomain[DType.int64], dtype], dtype],
    X: NDArray[dtype],
    y: NDArray[DType.int64],
) raises:
    var predictions = model.predict(X)
    var probas = model.predict_proba(X)
    for k in range(model.n_classes_()):
        print(model.classes_.item(k), end=" ")
    print()
    for i in range(predictions.size):
        if predictions.ndim == 1:
            print(predictions.item(i), end=" ")
        else:
            print(predictions.item(i // predictions.shape[1], i % predictions.shape[1]), end=" ")
    print()
    for i in range(probas.shape[0]):
        for k in range(probas.shape[1]):
            print(probas.item(i, k), end=" ")
    print()
    for k in range(len(model.estimators_)):
        if not model.estimators_[k].is_constant():
            ref component = model.estimators_[k].estimator()
            assert_equal(component.classes_.shape, Shape(2))
            assert_equal(component.classes_.item(0), 0)
            assert_equal(component.classes_.item(1), 1)
            print(component.class_count_.item(0), component.class_count_.item(1), end=" ")
    print()
    var binarizer = model.label_binarizer_()
    assert_false(binarizer.sparse_output)
    assert_false(binarizer.sparse_input_)
    for k in range(binarizer.classes_.size):
        print(binarizer.classes_.item(k), end=" ")
    print()
    var encoded = print_binarized(binarizer, y)
    var decoded = binarizer.inverse_transform(encoded)
    if decoded.ndim == 1:
        for i in range(decoded.size):
            print(decoded.item(i), end=" ")
    else:
        for i in range(decoded.shape[0]):
            for k in range(decoded.shape[1]):
                print(decoded.item(i, k), end=" ")
    print()


def print_binarized[K: LabelKind](
    binarizer: LabelBinarizer[K], y: K.Labels,
) raises -> NDArray[DType.int64]:
    var encoded = binarizer.transform(y)
    print(binarizer.y_type_, encoded.shape[0], encoded.shape[1])
    for i in range(encoded.shape[0]):
        for k in range(encoded.shape[1]):
            print(encoded.item(i, k), end=" ")
    print()
    return encoded^
