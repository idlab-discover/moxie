"""File round trips and semantic rejection for OutputCode with MultinomialNB."""

from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.multiclass import BinaryComponent, StringLabels, StringTarget
from moxie.multiclass_serialization import OutputCodeClassifierSchema
from moxie.naive_bayes import NumericDomain
from moxie.naive_bayes_serialization import MultinomialNBSchema
from moxie.serialization import BinaryWriter, dumps, load_model, loads, save_model
from numojo import Item, Shape, full
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from test_output_code_metadata import training_data


comptime Child = MultinomialNBSchema[NumericDomain[DType.int64]]
comptime Schema = OutputCodeClassifierSchema[Child.Model, Child]


def test_file_round_trip() raises:
    comptime path = "builds/ticket12-output-code-model.moxie"
    var data = training_data[DType.float64]()
    ref X = data[0]
    ref y = data[1]
    var table = ColumnTable(X, ["a", "b", "c"])
    var model = Schema.Model(Child.Model(alpha=0.5, alpha_values=full[DType.float64](Shape(3), 0.5)), random_state=42)
    save_model[Schema](model, path)
    var restored = load_model[Schema](path)
    assert_false(restored.__sklearn_is_fitted__())
    assert_equal(restored.estimator.alpha, 0.5)
    assert_equal(restored.estimator.alpha_values.value().item(2), 0.5)
    assert_equal(restored.random_state.value(), 42)
    assert_false(Bool(restored.n_jobs))
    with assert_raises(contains="NotFittedError"):
        _ = restored.predict(X)

    _ = restored.fit(table, y.reshape(Shape(y.size, 1)))
    assert_equal(len(restored.fit_warnings), 1)
    var predicted = restored.predict(table)
    var component_count = len(restored.estimators_)
    var params = restored.get_params()
    params.estimator.alpha = 2.0
    params.estimator.alpha_values = None
    params.code_size = 4.0
    params.random_state = 7
    params.n_jobs = 2
    _ = restored.set_params(params)
    save_model[Schema](restored, path)
    var loaded = load_model[Schema](path)
    assert_equal(len(loaded.fit_warnings), 0)
    assert_true(loaded.__sklearn_is_fitted__())
    assert_equal(loaded.n_features_in_.value(), 3)
    assert_equal(loaded.feature_names_in_.value(), ["a", "b", "c"])
    assert_equal(loaded.estimator.alpha, 2.0)
    assert_false(Bool(loaded.estimator.alpha_values))
    assert_equal(loaded.code_size, 4.0)
    assert_equal(loaded.random_state.value(), 7)
    assert_equal(loaded.n_jobs.value(), 2)
    assert_equal(len(loaded.estimators_), component_count)
    var learned = 0
    var constants = 0
    for component in loaded.estimators_:
        if component.is_constant():
            constants += 1
        else:
            assert_equal(component.estimator().alpha, 0.5)
            assert_equal(component.estimator().alpha_values.value().item(2), 0.5)
            learned += 1
    assert_true(learned > 0)
    assert_true(constants > 0)
    var actual = loaded.predict(table)
    for i in range(y.size):
        assert_equal(actual.item(i), predicted.item(i))
    with assert_raises(contains="feature names"):
        _ = loaded.predict(ColumnTable(X, ["b", "a", "c"]))

    var cloned = clone(loaded)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_equal(cloned.estimator.alpha, 2.0)
    _ = loaded.fit(X, y)
    assert_equal(len(loaded.estimators_), 12)
    assert_false(Bool(loaded.feature_names_in_))
    assert_equal(len(restored.estimators_), component_count)
    assert_true(Bool(restored.feature_names_in_))


def test_label_domains() raises:
    var data = training_data[DType.float64]()
    ref X = data[0]
    comptime Strings = OutputCodeClassifierSchema[Child.Model, Child, kind=StringLabels]
    var strings = Strings.Model(Child.Model(), random_state=42)
    var string_labels: List[String] = ["éd", "猫", "a", "éd", "猫", "a"]
    var y = StringTarget(string_labels, 6, 1)
    _ = strings.fit(X, y)
    assert_equal(len(strings.fit_warnings), 1)
    assert_equal(strings.fit_warnings[0].category, "DataConversionWarning")
    var bytes = dumps(Strings.encode(strings))
    var archive = loads(Span(bytes))
    var restored = Strings.decode(archive)
    assert_equal(len(restored.fit_warnings), 0)
    assert_equal(restored.classes_, ["a", "éd", "猫"])
    assert_equal(restored.predict(X).values(), strings.predict(X).values())
    with assert_raises(contains="label domain mismatch"):
        _ = Schema.decode(archive)

    comptime FloatLabels = OutputCodeClassifierSchema[Child.Model, Child, label=DType.float32]
    var numeric = FloatLabels.Model(Child.Model(), random_state=42)
    var labels = data[1].astype[DType.float32]()
    _ = numeric.fit(X, labels)
    var numeric_restored = FloatLabels.decode(FloatLabels.encode(numeric))
    assert_equal(numeric_restored.classes_.item(0), -3.0)
    var expected = numeric.predict(X)
    var actual = numeric_restored.predict(X)
    for i in range(labels.size):
        assert_equal(actual.item(i), expected.item(i))


def test_invalid_state() raises:
    var data = training_data[DType.float64]()
    var model = Schema.Model(Child.Model(), random_state=42)
    _ = model.fit(data[0], data[1])
    var archive = Schema.encode(model)
    var bad = archive.copy()
    bad.schema_version = 2
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = Schema.decode(bad)

    bad = archive.copy()
    var extra = bad.payloads[0].copy()
    extra.name = "unexpected"
    bad.payloads.append(extra^)
    with assert_raises(contains="unexpected OutputCode arrays"):
        _ = Schema.decode(bad)

    bad = archive.copy()
    for i in range(len(bad.payloads)):
        if bad.payloads[i].name == "code_book_":
            var writer = BinaryWriter()
            writer.scalar[DType.float64](2.0)
            writer.raw(Span(bad.payloads[i].data)[8:])
            bad.payloads[i].data = writer^.finish()
    # Re-encode so the malformed state carries valid wire framing and checksum.
    var bytes = dumps(bad)
    with assert_raises(contains="invalid OutputCode bit"):
        _ = Schema.decode(loads(Span(bytes)))

    bad = archive.copy()
    # The final column in the seed-42 codebook is constant.
    assert_true(model.estimators_[len(model.estimators_) - 1].is_constant())
    bad.manifest[len(bad.manifest) - 8] = 0
    with assert_raises(contains="inconsistent OutputCode component kind"):
        _ = Schema.decode(bad)

    var wrong = Child.Model()
    _ = wrong.fit(data[0], data[1])
    var wrong_model = Schema.decode(archive)
    assert_false(wrong_model.estimators_[0].is_constant())
    wrong_model.estimators_[0] = BinaryComponent[Child.Model](wrong^)
    with assert_raises(contains="invalid OutputCode component classes"):
        _ = Schema.encode(wrong_model)

    model.feature_names_in_ = List[String](["a", "a", "c"])
    with assert_raises(contains="duplicate OutputCode feature name"):
        _ = Schema.encode(model)
    model.feature_names_in_ = None
    model.code_book_[Item(0, 0)] = 2.0
    with assert_raises(contains="invalid OutputCode bit"):
        _ = Schema.encode(model)


def main() raises:
    test_file_round_trip()
    test_label_domains()
    test_invalid_state()
    print("PASS: OutputCode model files, typed labels and invalid state")
