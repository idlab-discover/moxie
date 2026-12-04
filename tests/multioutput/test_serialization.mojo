"""Native multioutput files with real component schemas."""

import numojo as nm
from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.base import ClassifierClasses, ProbabilityPredictor, clone
from moxie.compose import ColumnTable
from moxie.dummy import DummyClassifier, DummyRegressor, Label
from moxie.dummy_serialization import DummyClassifierSchema, DummyRegressorSchema
from moxie.model_selection import KFold, StratifiedKFold
from moxie.multioutput._multioutput import (
    ChainCV, ChainFolds, ChainSplitter, ClassifierChain, MultiOutputClassifier, MultiOutputRegressor, RegressorChain,
    StringTarget, _SplitterResponses,
)
from moxie.multioutput_serialization import (
    ClassifierChainSchema, MultiOutputClassifierSchema, MultiOutputRegressorSchema, RegressorChainSchema,
)
from moxie.serialization import BinaryReader, BinaryWriter, ModelArchive, ModelSchema, load_model, save_model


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


@fieldwise_init
struct ReversedDummy(ClassifierClasses, ProbabilityPredictor, Copyable):
    comptime Component = DummyClassifier[]
    comptime Input = Self.Component.Input
    comptime Target = Self.Component.Target
    comptime Prediction = Self.Target
    comptime Probabilities = Self.Component.Probabilities
    comptime SampleWeight = Self.Component.SampleWeight
    comptime Params = Self.Component.Params

    var model: Self.Component

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.model.get_params(deep)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _ = self.model.set_params(params)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(clone(self.model))

    def __sklearn_is_fitted__(self) -> Bool:
        return self.model.__sklearn_is_fitted__()

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        _ = self.model.fit(X, y)
        return self

    def get_classes(self) raises -> Self.Target:
        var classes = self.model.get_classes()
        var reversed_classes = Self.Target(capacity=len(classes))
        for i in range(len(classes) - 1, -1, -1):
            reversed_classes.append(classes[i].copy())
        return reversed_classes^

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        return self.model.predict(X)

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        var original = self.model.predict_proba(X)
        var values = NDArray[DType.float64](original.shape)
        var columns = values.shape[1]
        for i in range(values.shape[0]):
            for j in range(columns):
                values[Item(i, j)] = original.item(i, columns - j - 1)
        return values^

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return self.model.score(X, y, sample_weight)


struct ReversedDummySchema(ModelSchema):
    comptime Model = ReversedDummy

    @staticmethod
    def encode(model: Self.Model) raises -> ModelArchive:
        return DummyClassifierSchema[].encode(model.model)

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Model:
        return Self.Model(DummyClassifierSchema[].decode(archive))


def component_class_order() raises:
    comptime Schema = MultiOutputClassifierSchema[ReversedDummy, ReversedDummySchema]
    var model = Schema.Model(ReversedDummy(DummyClassifier()), n_jobs=2)
    var x = nm.zeros[DType.float64](Shape(4, 1))
    var y = nm.array[DType.int64]([11, 20, -3, 21, -3, 22, -3, 20], [4, 2])
    _ = model.fit(ColumnTable(x, ["feature"]), y)
    var restored = Schema.decode(Schema.encode(model))
    assert_equal(restored.classes_[0].tolist(), [11, -3])
    assert_equal(restored.classes_[1].tolist(), [22, 21, 20])
    assert_equal(restored.feature_names_in_.value(), ["feature"])
    var probabilities = restored.predict_proba(x)
    assert_equal(probabilities[0].tolist(), model.predict_proba(x)[0].tolist())
    print(
        "PARITY classifier-component-order",
        restored.classes_[0].item(0), restored.classes_[0].item(1),
        restored.classes_[1].item(0), restored.classes_[1].item(1), restored.classes_[1].item(2),
        probabilities[0].item(0, 0), probabilities[0].item(0, 1),
        probabilities[1].item(0, 0), probabilities[1].item(0, 1), probabilities[1].item(0, 2),
    )
    restored.classes_[0] = nm.array[DType.int64]([-3, 11], [2])
    with assert_raises(contains="component's fitted class order"):
        _ = Schema.encode(restored)


def chain_component_class_order() raises:
    comptime Schema = ClassifierChainSchema[ReversedDummy, ReversedDummySchema]
    var model = Schema.Model(
        ReversedDummy(DummyClassifier()), order=List[Int]([1, 0]),
        chain_method="predict_proba", cv=2,
    )
    var x = nm.zeros[DType.float64](Shape(6, 1))
    var y = nm.array[DType.int64]([11, 21, -3, 20, -3, 21, 11, 20, -3, 20, -3, 20], [6, 2])
    _ = model.fit(x, y)
    assert_equal(model.classes_[0].tolist(), [21, 20])
    assert_equal(model.classes_[1].tolist(), [11, -3])
    var archive = Schema.encode(model)
    assert_equal(archive.schema_version, 1)
    var restored = Schema.decode(archive)
    assert_equal(restored.classes_[0].tolist(), model.classes_[0].tolist())
    assert_equal(restored.classes_[1].tolist(), model.classes_[1].tolist())
    var probabilities = restored.predict_proba(x)
    assert_equal(probabilities.tolist(), model.predict_proba(x).tolist())
    print(
        "PARITY chain-component-order",
        restored.classes_[0].item(0), restored.classes_[0].item(1),
        restored.classes_[1].item(0), restored.classes_[1].item(1),
        probabilities.item(0, 0), probabilities.item(0, 1),
    )
    restored.classes_[0] = nm.array[DType.int64]([20, 21], [2])
    with assert_raises(contains="component's fitted class order"):
        _ = Schema.encode(restored)

    comptime Strings = ClassifierChainSchema[ReversedDummy, ReversedDummySchema, string_labels=True]
    var string_model = Strings.Model(ReversedDummy(DummyClassifier()), order=List[Int]([1, 0]))
    var labels = StringTarget(
        ["zzz", "écru", "a\0z", "bleu", "a\0z", "écru",
         "zzz", "bleu", "a\0z", "bleu", "a\0z", "bleu"], 6, 2,
    )
    _ = string_model.fit(x, labels)
    var strings = Strings.decode(Strings.encode(string_model))
    assert_equal(strings.classes_[0], List[String](["écru", "bleu"]))
    assert_equal(strings.classes_[1], List[String](["zzz", "a\0z"]))
    var prediction = strings.predict(x)
    assert_equal(prediction.get(0, 0), "a\0z")
    assert_equal(prediction.get(0, 1), "bleu")
    assert_equal(strings.predict_proba(x).tolist(), probabilities.tolist())


def chain_fold_class_order() raises:
    var model = ReversedDummy(DummyClassifier())
    var x = nm.zeros[DType.float64](Shape(6, 1))
    var cv = _SplitterResponses[ReversedDummy, DType.float64, DType.int64, ChainCV](KFold(2))
    var complete = nm.array[DType.int64]([0, 1, 1, 1, 0, 0], [6])
    var missing = nm.array[DType.int64]([0, 1, 1, 1, 2, 2], [6])
    var complete_response = cv.cross_val_response(model, x, complete, "predict_proba")
    var missing_response = cv.cross_val_response(model, x, missing, "predict_proba")
    assert_equal(complete_response.tolist(), [2.0/3, 2.0/3, 2.0/3, 1.0/3, 1.0/3, 1.0/3])
    assert_equal(missing_response.tolist(), [1.0/3, 1.0/3, 1.0/3, 2.0/3, 2.0/3, 2.0/3])
    print(
        "PARITY chain-fold-class-order", complete_response.item(0), complete_response.item(3),
        missing_response.item(0), missing_response.item(3),
    )


def classifier_round_trip[dtype: DType, label: DType]() raises:
    comptime Component = DummyClassifier[False, dtype]
    comptime Model = MultiOutputClassifier[Component, dtype, label]
    comptime Schema = MultiOutputClassifierSchema[
        Component, DummyClassifierSchema[False, dtype], dtype, label,
    ]
    var path = "builds/tests/multioutput/classifier-" + String(label) + ".moxie"
    var x = nm.zeros[dtype](Shape(4, 1))
    var y = nm.zeros[label](Shape(4, 2))
    var weights = nm.ones[DType.float64](Shape(4))
    weights[Item(2)] = 2.0
    weights[Item(3)] = 4.0
    for row in range(4):
        x[Item(row, 0)] = Scalar[dtype](row)
        y[Item(row, 0)] = Scalar[label](-3 if row < 2 else 11)
        y[Item(row, 1)] = Scalar[label](20 + row % 3)

    var model = Model(Component(), n_jobs=2)
    save_model[Schema](model, path)
    var fresh = load_model[Schema](path)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.n_jobs.or_else(0), 2)
    assert_equal(len(fresh.classes_), 0)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict_proba(x)

    var table = ColumnTable(x, ["time"])
    _ = fresh.fit(table, y, sample_weight=weights)
    fresh.estimator = Component(strategy="most_frequent")
    _ = fresh.set_params(n_jobs=Optional[Int](-1))
    save_model[Schema](fresh, path)
    var restored = load_model[Schema](path)
    assert_true(restored.__sklearn_is_fitted__())
    assert_equal(restored.n_features_in_.or_else(0), 1)
    assert_equal(restored.feature_names_in_.value()[0], "time")
    assert_equal(restored.n_jobs.or_else(0), -1)
    assert_equal(restored.estimator.strategy, "most_frequent")
    assert_equal(restored.estimators_[0].strategy, "prior")
    assert_equal(restored.estimators_[1].strategy, "prior")
    var actual = restored.predict(table)
    var predictions = fresh.predict(table)
    var probabilities = restored.predict_proba(table)
    var expected_probabilities = fresh.predict_proba(table)
    assert_equal(actual.ndim, 2)
    assert_equal(actual.shape[0], 4)
    assert_equal(actual.shape[1], 2)
    assert_equal(len(restored.classes_), 2)
    assert_equal(len(probabilities), 2)
    for output in range(2):
        assert_equal(restored.classes_[output].ndim, 1)
        assert_equal(restored.classes_[output].shape[0], output + 2)
        assert_equal(probabilities[output].shape[0], 4)
        assert_equal(probabilities[output].shape[1], output + 2)
        for col in range(output + 2):
            assert_equal(restored.classes_[output].item(col), fresh.classes_[output].item(col))
        for row in range(4):
            assert_equal(actual.item(row, output), predictions.item(row, output))
            for col in range(output + 2):
                assert_equal(
                    probabilities[output].item(row, col),
                    expected_probabilities[output].item(row, col),
                )
    assert_equal(restored.score(table, y), fresh.score(table, y))
    var renamed = ColumnTable(x, ["other"])
    with assert_raises():
        _ = restored.predict(renamed)
    var cloned = clone(restored)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_equal(cloned.estimator.strategy, "most_frequent")
    assert_equal(cloned.n_jobs.or_else(0), -1)

    print(
        "PARITY", "classifier-" + String(label),
        actual.item(0, 0), actual.item(0, 1), restored.score(table, y),
        restored.classes_[0].item(0), restored.classes_[0].item(1),
        restored.classes_[1].item(0), restored.classes_[1].item(1), restored.classes_[1].item(2),
        probabilities[0].item(0, 0), probabilities[0].item(0, 1),
        probabilities[1].item(0, 0), probabilities[1].item(0, 1), probabilities[1].item(0, 2),
    )

    var archive = Schema.encode(restored)
    var wrong_type = archive.copy()
    wrong_type.type_id = "moxie.multioutput.MultiOutputRegressor"
    with assert_raises():
        _ = Schema.decode(wrong_type)
    var wrong_array = archive.copy()
    wrong_array.payloads[0].name = "9/class_prior_/0"
    with assert_raises(contains="unexpected multioutput component array"):
        _ = Schema.decode(wrong_array)

    var duplicate_classes = archive.copy()
    var first_class = classifier_class_offset(duplicate_classes.manifest)
    for i in range(8):
        duplicate_classes.manifest[first_class + 8 + i] = duplicate_classes.manifest[first_class + i]
    with assert_raises(contains="component's fitted class order"):
        _ = Schema.decode(duplicate_classes)
    var invalid_count = archive.copy()
    invalid_count.manifest[first_class - 1] = 255
    with assert_raises(contains="size limit exceeded"):
        _ = Schema.decode(invalid_count)

    restored.classes_.clear()
    with assert_raises(contains="expected one class vector per output"):
        _ = Schema.encode(restored)
    _ = restored.fit(x, y)
    assert_false(Bool(restored.feature_names_in_))
    assert_equal(restored.estimators_[0].strategy, "most_frequent")


def classifier_class_offset(manifest: List[UInt8]) raises -> Int:
    var reader = BinaryReader(Span(manifest))
    _ = reader.string()  # feature dtype
    _ = reader.string()  # label dtype
    assert_true(reader.boolean())
    _ = reader.integer()  # n_jobs
    assert_equal(reader.integer(), 1)
    assert_true(reader.boolean())
    assert_equal(reader.string(), "time")
    assert_equal(reader.uint(), 2)
    _ = reader.string()  # configured component type
    _ = reader.integer()  # configured component version
    _ = reader.bytes(reader.remaining())
    assert_equal(reader.uint(), 0)  # no arrays in the unfitted component
    assert_equal(reader.uint(), 2)  # class count of first fitted component
    return reader.position


def string_classifier_round_trip() raises:
    comptime Component = DummyClassifier[]
    comptime NumericSchema = MultiOutputClassifierSchema[Component, DummyClassifierSchema[]]
    comptime Schema = MultiOutputClassifierSchema[
        Component, DummyClassifierSchema[], string_labels=True,
    ]
    comptime Model = MultiOutputClassifier[Component, string_labels=True]
    var path = "builds/tests/multioutput/classifier-string.moxie"
    var x = nm.zeros[DType.float64](Shape(4, 1))
    var y = StringTarget(
        ["zzz", "écru", "a\0z", "bleu", "zzz", "vert", "a\0z", "écru"], 4, 2,
    )
    var weights = nm.array[DType.float64](List[Float64]([1.0, 1.0, 2.0, 4.0]), [4])
    var table = ColumnTable(x, ["time"])
    var model = Model(Component(), n_jobs=2)

    save_model[Schema](model, path)
    var fresh = load_model[Schema](path)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.get_params().n_jobs.value(), 2)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict(table)
    with assert_raises(contains="dtype mismatch"):
        _ = NumericSchema.decode(Schema.encode(fresh))
    with assert_raises(contains="dtype mismatch"):
        _ = Schema.decode(NumericSchema.encode(NumericSchema.Model(Component())))

    _ = fresh.fit(table, y, sample_weight=weights)
    fresh.estimator = Component(strategy="most_frequent")
    _ = fresh.set_params(n_jobs=Optional[Int](-1))
    save_model[Schema](fresh, path)
    var restored = load_model[Schema](path)
    assert_true(restored.__sklearn_is_fitted__())
    assert_equal(restored.n_features_in_.value(), 1)
    assert_equal(restored.feature_names_in_.value()[0], "time")
    assert_equal(restored.get_params().n_jobs.value(), -1)
    assert_equal(restored.estimator.strategy, "most_frequent")
    assert_equal(restored.estimators_[0].strategy, "prior")
    assert_equal(restored.estimators_[1].strategy, "prior")
    assert_equal(restored.classes_[0], List[String](["a\0z", "zzz"]))
    assert_equal(restored.classes_[1], List[String](["bleu", "vert", "écru"]))
    var predicted = restored.predict(table)
    assert_equal(predicted.rows(), 4)
    assert_equal(predicted.columns(), 2)
    var probabilities = restored.predict_proba(table)
    assert_equal(probabilities[0].shape, Shape(4, 2))
    assert_equal(probabilities[1].shape, Shape(4, 3))
    var expected = fresh.predict(table)
    var expected_probabilities = fresh.predict_proba(table)
    for row in range(4):
        for output in range(2):
            assert_equal(predicted.get(row, output), expected.get(row, output))
            for column in range(probabilities[output].shape[1]):
                assert_equal(
                    probabilities[output].item(row, column),
                    expected_probabilities[output].item(row, column),
                )
    print(
        "PARITY_TEXT classifier-string-labels",
        predicted.get(0, 0), predicted.get(0, 1),
        restored.classes_[0][0], restored.classes_[0][1],
        restored.classes_[1][0], restored.classes_[1][1], restored.classes_[1][2],
    )
    print(
        "PARITY classifier-string-metrics", restored.score(table, y),
        probabilities[0].item(0, 0), probabilities[0].item(0, 1),
        probabilities[1].item(0, 0), probabilities[1].item(0, 1), probabilities[1].item(0, 2),
    )
    var renamed = ColumnTable(x, ["other"])
    with assert_raises():
        _ = restored.predict(renamed)
    var cloned = clone(restored)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_equal(cloned.estimator.strategy, "most_frequent")

    var archive = Schema.encode(restored)
    var first_class = classifier_class_offset(archive.manifest)
    var invalid_length = archive.copy()
    invalid_length.manifest[first_class + 7] = 255
    with assert_raises(contains="size limit exceeded"):
        _ = Schema.decode(invalid_length)
    var duplicate_classes = archive.copy()
    # Replace the second three-byte label with the first.
    var first_label = first_class + 8
    var second_label = first_label + 3 + 8
    for i in range(3):
        duplicate_classes.manifest[second_label + i] = archive.manifest[first_label + i]
    with assert_raises(contains="component's fitted class order"):
        _ = Schema.decode(duplicate_classes)
    restored.classes_[0].clear()
    with assert_raises(contains="nonempty vector"):
        _ = Schema.encode(restored)
    _ = restored.fit(x, y)
    assert_false(Bool(restored.feature_names_in_))
    assert_equal(restored.estimators_[0].strategy, "most_frequent")


def wide_classifier_labels() raises:
    comptime Schema = MultiOutputClassifierSchema[DummyClassifier[], DummyClassifierSchema[]]
    var model = MultiOutputClassifier(DummyClassifier(
        strategy="constant", constant=Label(9007199254740993),
    ))
    var x = nm.zeros[DType.float64](Shape(2, 1))
    var y = nm.zeros[DType.int64](Shape(2, 1))
    y[Item(0, 0)] = 9007199254740992
    y[Item(1, 0)] = 9007199254740993
    _ = model.fit(x, y)
    var restored = Schema.decode(Schema.encode(model))
    assert_equal(restored.classes_[0].item(0), 9007199254740992)
    assert_equal(restored.classes_[0].item(1), 9007199254740993)
    assert_equal(restored.predict(x).item(0, 0), 9007199254740993)


def regressor_chain_round_trip() raises:
    comptime Component = DummyRegressor[]
    comptime Model = RegressorChain[Component, DType.float32, DType.float64, feature_dtype=DType.float64]
    comptime Schema = RegressorChainSchema[
        Component, DummyRegressorSchema[], DType.float32, DType.float64, DType.float64,
    ]
    var path = "builds/tests/multioutput/regressor-chain.moxie"
    var x = nm.zeros[DType.float32](Shape(4, 1))
    var y = nm.zeros[DType.float64](Shape(4, 2))
    for row in range(4):
        x[Item(row, 0)] = Float32(row)
        y[Item(row, 0)] = Float64(row * 10)
        y[Item(row, 1)] = Float64(3 - row)

    var order: List[Int] = [1, 0]
    var model = Model(
        Component(), order=Optional(order^), random_state=17,
        cv=KFold(2, shuffle=True, random_state=4),
    )
    save_model[Schema](model, path)
    var fresh = load_model[Schema](path)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(len(fresh.order_), 0)
    assert_equal(fresh.random_state.or_else(-1), 17)
    assert_true(fresh.cv.isa[KFold]())
    assert_equal(fresh.cv[KFold].n_splits, 2)
    assert_true(fresh.cv[KFold].shuffle)
    assert_equal(fresh.cv[KFold].random_state.or_else(-1), 4)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict(x)

    var table = ColumnTable(x, ["time"])
    _ = fresh.fit(table, y)
    _ = fresh.estimator.set_params(strategy="median")
    fresh.order = None
    fresh.random_order = True
    fresh.verbose = True
    fresh.cv = ChainCV(2)
    fresh.n_jobs = -1
    save_model[Schema](fresh, path)
    var restored = load_model[Schema](path)
    assert_true(restored.__sklearn_is_fitted__())
    assert_false(Bool(restored.order))
    assert_true(restored.random_order)
    assert_true(restored.verbose)
    assert_equal(restored.n_jobs.or_else(0), -1)
    assert_equal(restored.cv[Int], 2)
    assert_equal(restored.feature_names_in_.value()[0], "time")
    assert_equal(restored.order_[0], 1)
    assert_equal(restored.order_[1], 0)
    assert_equal(restored.estimators_[0].strategy, "mean")
    assert_equal(restored.estimators_[1].n_features_in_.or_else(0), 2)

    var actual = restored.predict(table)
    var expected = fresh.predict(table)
    assert_equal(actual.ndim, 2)
    assert_equal(actual.shape[0], 4)
    assert_equal(actual.shape[1], 2)
    for row in range(4):
        for col in range(2):
            assert_equal(actual.item(row, col), expected.item(row, col))
    assert_equal(restored.score(table, y), fresh.score(table, y))
    with assert_raises():
        _ = restored.predict(ColumnTable(x, ["other"]))
    var cloned = clone(restored)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_equal(cloned.estimator.strategy, "median")
    assert_equal(cloned.cv[Int], 2)
    assert_true(cloned.random_order)

    print(
        "PARITY regressor-chain", restored.order_[0], restored.order_[1],
        actual.item(0, 0), actual.item(0, 1), restored.score(table, y),
    )

    var archive = Schema.encode(restored)
    var bad_array = archive.copy()
    bad_array.payloads[0].name = "9/constant_"
    with assert_raises(contains="unexpected multioutput component array"):
        _ = Schema.decode(bad_array)
    var bad_order = archive.copy()
    var reader = BinaryReader(Span(archive.manifest))
    _ = reader.string()  # input dtype
    _ = reader.string()  # target dtype
    assert_true(reader.boolean())
    _ = reader.integer()  # jobs
    assert_equal(reader.integer(), 1)
    assert_true(reader.boolean())
    _ = reader.string()  # feature name
    assert_equal(reader.uint(), 2)
    _ = reader.string()  # augmentation dtype
    assert_false(reader.boolean())  # configured order is absent
    assert_true(reader.boolean())
    _ = reader.integer()  # random seed
    assert_true(reader.boolean())  # random order
    assert_true(reader.boolean())  # verbose
    _ = reader.string()  # configured method
    var bad_cv = archive.copy()
    bad_cv.manifest[reader.position] = UInt8(99)
    with assert_raises(contains="unknown chain CV kind"):
        _ = Schema.decode(bad_cv)
    assert_equal(reader.uint(), 1)  # integer CV tag
    _ = reader.integer()
    assert_equal(reader.uint(), 2)  # learned order length
    bad_order.manifest[reader.position] = UInt8(0)
    with assert_raises(contains="duplicate order index"):
        _ = Schema.decode(bad_order)
    restored.estimators_[0] = Component()
    with assert_raises(contains="unfitted regressor chain link"):
        _ = Schema.encode(restored)

    var fixed = ChainFolds(KFold(2).split(4))
    cloned.cv = ChainCV(fixed^)
    var fixed_model = Schema.decode(Schema.encode(cloned))
    assert_true(fixed_model.cv.isa[ChainFolds]())
    ref splits = fixed_model.cv[ChainFolds]._splits
    assert_equal(len(splits), 2)
    assert_equal(splits[0].train.item(0), 2)
    assert_equal(splits[0].test.item(1), 1)
    fixed_model.verbose = False
    _ = fixed_model.fit(x, y)
    assert_equal(fixed_model.estimators_[0].strategy, "median")
    assert_false(Bool(fixed_model.feature_names_in_))

    cloned.cv = ChainCV(StratifiedKFold(2, shuffle=True, random_state=8))
    var stratified = Schema.decode(Schema.encode(cloned))
    assert_equal(stratified.cv[StratifiedKFold].n_splits, 2)
    assert_true(stratified.cv[StratifiedKFold].shuffle)
    assert_equal(stratified.cv[StratifiedKFold].random_state.or_else(-1), 8)
    var default_model = Schema.decode(Schema.encode(Model(Component())))
    assert_true(default_model.cv.isa[type_of(None)]())


def classifier_chain_round_trip() raises:
    comptime Component = DummyClassifier[]
    comptime Schema = ClassifierChainSchema[
        Component, DummyClassifierSchema[], DType.float32, DType.int64, DType.float64,
    ]
    var path = "builds/tests/multioutput/classifier-chain.moxie"
    var x = nm.zeros[DType.float32](Shape(6, 1))
    var y = nm.zeros[DType.int64](Shape(6, 2))
    for row in range(6):
        x[Item(row, 0)] = Float32(row)
        y[Item(row, 0)] = 0 if row < 4 else 1
        y[Item(row, 1)] = 0 if row < 2 else 1

    var model = Schema.Model(
        Component(), order=List[Int]([1, 0]), random_state=17, cv=2,
        chain_method=List[String](["decision_function", "predict_proba"]),
    )
    save_model[Schema](model, path)
    var fresh = load_model[Schema](path)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.cv[Int], 2)
    assert_equal(fresh.random_state.or_else(-1), 17)
    assert_equal(fresh.chain_method_, "predict")
    assert_equal(len(fresh.classes_), 0)
    assert_equal(len(fresh.chain_method[List[String]]), 2)
    assert_equal(fresh.chain_method[List[String]][0], "decision_function")
    assert_equal(fresh.chain_method[List[String]][1], "predict_proba")
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict(x)

    var table = ColumnTable(x, ["time"])
    _ = fresh.fit(table, y)
    assert_equal(fresh.chain_method_, "predict_proba")
    fresh.estimator = Component(strategy="most_frequent")
    fresh.chain_method = String("predict")
    fresh.order = None
    fresh.cv = ChainCV(None)
    save_model[Schema](fresh, path)
    var restored = load_model[Schema](path)
    assert_true(restored.__sklearn_is_fitted__())
    assert_equal(restored.n_features_in_.or_else(0), 1)
    assert_equal(restored.feature_names_in_.value()[0], "time")
    assert_false(Bool(restored.order))
    assert_equal(restored.order_[0], 1)
    assert_equal(restored.order_[1], 0)
    assert_equal(restored.chain_method[String], "predict")
    assert_equal(restored.chain_method_, "predict_proba")
    assert_equal(restored.estimator.strategy, "most_frequent")
    assert_true(restored.cv.isa[type_of(None)]())
    assert_equal(len(restored.estimators_), 2)
    assert_equal(len(restored.classes_), 2)
    var actual = restored.predict(table)
    var expected = fresh.predict(table)
    var probabilities = restored.predict_proba(table)
    var expected_probabilities = fresh.predict_proba(table)
    assert_equal(actual.shape[0], 6)
    assert_equal(actual.shape[1], 2)
    for link in range(2):
        assert_equal(restored.estimators_[link].strategy, "prior")
        assert_equal(restored.classes_[link].shape[0], 2)
        for label_idx in range(2):
            assert_equal(restored.classes_[link].item(label_idx), fresh.classes_[link].item(label_idx))
        for row in range(6):
            assert_equal(actual.item(row, link), expected.item(row, link))
            assert_equal(probabilities.item(row, link), expected_probabilities.item(row, link))
    assert_equal(restored.score(table, y), fresh.score(table, y))
    with assert_raises():
        _ = restored.predict(ColumnTable(x, ["other"]))
    var cloned = clone(restored)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_equal(cloned.chain_method[String], "predict")
    assert_equal(cloned.estimator.strategy, "most_frequent")

    print(
        "PARITY classifier-chain", restored.order_[0], restored.order_[1],
        restored.classes_[0].item(0), restored.classes_[0].item(1),
        restored.classes_[1].item(0), restored.classes_[1].item(1),
        actual.item(0, 0), actual.item(0, 1), probabilities.item(0, 0),
        probabilities.item(0, 1), restored.score(table, y),
    )

    var archive = Schema.encode(restored)
    var invalid_method = archive.copy()
    var reader = BinaryReader(Span(archive.manifest))
    _ = reader.string()  # feature dtype
    _ = reader.string()  # label dtype
    assert_false(reader.boolean())  # n_jobs
    assert_equal(reader.integer(), 1)
    assert_true(reader.boolean())
    assert_equal(reader.string(), "time")
    assert_equal(reader.uint(), 2)
    _ = reader.string()  # augmentation dtype
    assert_false(reader.boolean())  # configured order
    assert_true(reader.boolean())
    assert_equal(reader.integer(), 17)
    assert_false(reader.boolean())  # random_order
    assert_false(reader.boolean())  # verbose
    assert_false(reader.boolean())  # configured method is a string
    assert_equal(reader.string(), "predict")
    assert_equal(reader.uint(), 0)  # no CV
    assert_equal(reader.uint(), 2)  # learned order
    assert_equal(reader.integer(), 1)
    assert_equal(reader.integer(), 0)
    var saved_method = reader.string()
    assert_equal(saved_method, "predict_proba")
    invalid_method.manifest[reader.position - saved_method.byte_length()] = 120  # 'x'
    with assert_raises(contains="invalid learned classifier chain method"):
        _ = Schema.decode(invalid_method)
    restored.classes_.clear()
    with assert_raises(contains="expected one class vector per classifier chain link"):
        _ = Schema.encode(restored)
    _ = restored.fit(x, y)
    assert_equal(restored.chain_method_, "predict")
    assert_equal(restored.order_[0], 0)
    assert_equal(restored.estimators_[0].strategy, "most_frequent")
    assert_false(Bool(restored.feature_names_in_))


def string_classifier_chain_round_trip() raises:
    comptime Component = DummyClassifier[]
    comptime NumericSchema = ClassifierChainSchema[Component, DummyClassifierSchema[]]
    comptime Schema = ClassifierChainSchema[
        Component, DummyClassifierSchema[], string_labels=True,
    ]
    var path = "builds/tests/multioutput/classifier-chain-string.moxie"
    var x = nm.zeros[DType.float64](Shape(6, 1))
    for row in range(6):
        x[Item(row, 0)] = Float64(row)
    var y = StringTarget(
        ["a\0z", "bleu", "a\0z", "bleu", "a\0z", "écru",
         "a\0z", "écru", "zzz", "écru", "zzz", "écru"], 6, 2,
    )
    var table = ColumnTable(x, ["time"])
    var model = Schema.Model(
        Component(), order=List[Int]([1, 0]), random_state=17, cv=2,
        chain_method=List[String](["decision_function", "predict_proba"]),
    )

    save_model[Schema](model, path)
    var fresh = load_model[Schema](path)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.cv[Int], 2)
    assert_equal(fresh.order.value(), List[Int]([1, 0]))
    assert_equal(fresh.random_state.value(), 17)
    assert_equal(fresh.chain_method[List[String]], List[String](["decision_function", "predict_proba"]))
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict(x)
    with assert_raises(contains="dtype mismatch"):
        _ = NumericSchema.decode(Schema.encode(fresh))
    with assert_raises(contains="dtype mismatch"):
        _ = Schema.decode(NumericSchema.encode(NumericSchema.Model(Component())))

    _ = fresh.fit(table, y)
    fresh.estimator = Component(strategy="most_frequent")
    fresh.chain_method = String("predict")
    fresh.order = None
    save_model[Schema](fresh, path)
    var restored = load_model[Schema](path)
    assert_true(restored.__sklearn_is_fitted__())
    assert_equal(restored.n_features_in_.value(), 1)
    assert_equal(restored.feature_names_in_.value(), List[String](["time"]))
    assert_false(Bool(restored.order))
    assert_equal(restored.order_, List[Int]([1, 0]))
    assert_equal(restored.cv[Int], 2)
    assert_equal(restored.chain_method[String], "predict")
    assert_equal(restored.chain_method_, "predict_proba")
    assert_equal(restored.estimator.strategy, "most_frequent")
    assert_equal(restored.classes_[0], List[String](["bleu", "écru"]))
    assert_equal(restored.classes_[1], List[String](["a\0z", "zzz"]))
    var actual = restored.predict(table)
    var expected = fresh.predict(table)
    var probabilities = restored.predict_proba(table)
    var expected_probabilities = fresh.predict_proba(table)
    assert_equal(actual.rows(), 6)
    assert_equal(actual.columns(), 2)
    assert_equal(probabilities.shape, Shape(6, 2))
    for link in range(2):
        assert_equal(restored.estimators_[link].strategy, "prior")
        for row in range(6):
            assert_equal(actual.get(row, link), expected.get(row, link))
            assert_equal(probabilities.item(row, link), expected_probabilities.item(row, link))
    assert_equal(restored.score(table, y), fresh.score(table, y))
    with assert_raises():
        _ = restored.predict(ColumnTable(x, ["other"]))
    var cloned = clone(restored)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_equal(cloned.cv[Int], 2)
    assert_equal(cloned.chain_method[String], "predict")
    assert_equal(cloned.estimator.strategy, "most_frequent")

    print(
        "PARITY_TEXT classifier-chain-string-labels", actual.get(0, 0), actual.get(0, 1),
        restored.classes_[0][0], restored.classes_[0][1],
        restored.classes_[1][0], restored.classes_[1][1],
    )
    print(
        "PARITY classifier-chain-string-metrics", restored.order_[0], restored.order_[1],
        probabilities.item(0, 0), probabilities.item(0, 1), restored.score(table, y),
    )

    restored.classes_[0][1] = restored.classes_[0][0].copy()
    with assert_raises(contains="sorted and unique"):
        _ = Schema.encode(restored)
    _ = restored.fit(x, y)
    assert_equal(restored.chain_method_, "predict")
    assert_equal(restored.order_, List[Int]([0, 1]))
    assert_equal(restored.estimators_[0].strategy, "most_frequent")
    assert_false(Bool(restored.feature_names_in_))


def wide_chain_labels() raises:
    comptime Schema = ClassifierChainSchema[DummyClassifier[], DummyClassifierSchema[]]
    var model = ClassifierChain(DummyClassifier(), order=List[Int]([1, 0]))
    var x = nm.zeros[DType.float64](Shape(2, 1))
    var y = nm.zeros[DType.int64](Shape(2, 2))
    y[Item(0, 0)] = 9007199254740992
    y[Item(1, 0)] = 9007199254740993
    y[Item(0, 1)] = -5
    y[Item(1, 1)] = -4
    _ = model.fit(x, y)
    var restored = Schema.decode(Schema.encode(model))
    assert_equal(restored.classes_[0].item(0), -5)
    assert_equal(restored.classes_[0].item(1), -4)
    assert_equal(restored.classes_[1].item(0), 9007199254740992)
    assert_equal(restored.classes_[1].item(1), 9007199254740993)


@fieldwise_init
struct WidthKFold[label: DType](ChainSplitter):
    comptime Input = NDArray[DType.float64]
    comptime Target = NDArray[Self.label]
    comptime Splits = KFold.Splits

    var folds: Int
    var seed: Int

    def split(self, X: Self.Input, y: Self.Target) raises -> Self.Splits:
        return KFold(
            self.folds + X.shape[1] - 1, shuffle=True, random_state=self.seed,
        ).split(X.shape[0])


struct WidthKFoldSchema[label: DType](ModelSchema):
    comptime Model = WidthKFold[Self.label]

    @staticmethod
    def encode(model: Self.Model) raises -> ModelArchive:
        _ = KFold(model.folds, shuffle=True, random_state=model.seed)
        var archive = ModelArchive("test.multioutput.WidthKFold." + String(Self.label), 1)
        var writer = BinaryWriter()
        writer.integer(model.seed)
        archive.manifest = writer^.finish()
        var extent: List[Int] = [1]
        var folds: List[Int64] = [Int64(model.folds)]
        archive.add_array("folds", Span(extent), Span(folds))
        return archive^

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Model:
        archive.expect("test.multioutput.WidthKFold." + String(Self.label), 1)
        var reader = BinaryReader(Span(archive.manifest))
        var seed = reader.integer()
        reader.finish()
        var payload = archive.array("folds")
        if len(archive.payloads) != 1 or len(payload.shape) != 1 or payload.shape[0] != 1:
            raise Error("invalid WidthKFold payload")
        var values = payload.values[DType.int64]()
        var folds = Int(values[0])
        _ = KFold(folds, shuffle=True, random_state=seed)
        return Self.Model(folds, seed)


def custom_chain_round_trip() raises:
    comptime RegressionCV = WidthKFold[DType.float64]
    comptime ClassificationCV = WidthKFold[DType.int64]
    comptime Regression = RegressorChainSchema[
        DummyRegressor[], DummyRegressorSchema[], Splitter=RegressionCV,
        cv_schema=WidthKFoldSchema[DType.float64],
    ]
    comptime Classification = ClassifierChainSchema[
        DummyClassifier[], DummyClassifierSchema[], Splitter=ClassificationCV,
        cv_schema=WidthKFoldSchema[DType.int64],
    ]
    comptime BuiltInRegression = RegressorChainSchema[DummyRegressor[], DummyRegressorSchema[]]

    var x = nm.zeros[DType.float64](Shape(6, 1))
    var y = nm.zeros[DType.float64](Shape(6, 3))
    var labels = nm.zeros[DType.int64](Shape(6, 3))
    for row in range(6):
        x[Item(row, 0)] = Float64(row)
        y[Item(row, 0)] = Float64(row)
        y[Item(row, 1)] = Float64(row * 10)
        y[Item(row, 2)] = Float64(5 - row)
        labels[Item(row, 0)] = Int64(row // 3)
        labels[Item(row, 1)] = Int64(row % 2)
        labels[Item(row, 2)] = Int64(row >= 2)

    var reg = Regression.Model(DummyRegressor(), order=List[Int]([2, 0, 1]), cv=RegressionCV(2, 7))
    var clf = Classification.Model(
        DummyClassifier(), chain_method="predict_proba", cv=ClassificationCV(2, 7),
    )
    var reg_path = "builds/tests/multioutput/regressor-chain-custom.moxie"
    var clf_path = "builds/tests/multioutput/classifier-chain-custom.moxie"
    save_model[Regression](reg, reg_path)
    save_model[Classification](clf, clf_path)
    var fresh_reg = load_model[Regression](reg_path)
    var fresh_clf = load_model[Classification](clf_path)
    with assert_raises(contains="NotFittedError"):
        _ = fresh_reg.predict(x)
    with assert_raises(contains="NotFittedError"):
        _ = fresh_clf.predict(x)
    assert_equal(fresh_reg.get_params().cv.folds, 2)
    assert_equal(fresh_clf.get_params().cv.seed, 7)
    _ = fresh_reg.fit(x, y)
    _ = fresh_clf.fit(x, labels)

    # Valid splitter configuration for a larger dataset, but too many folds here.
    fresh_reg.cv = RegressionCV(6, 9)
    fresh_clf.cv = ClassificationCV(6, 9)
    save_model[Regression](fresh_reg, reg_path)
    save_model[Classification](fresh_clf, clf_path)
    var restored_reg = load_model[Regression](reg_path)
    var restored_clf = load_model[Classification](clf_path)
    assert_equal(restored_reg.cv.seed, 9)
    assert_equal(restored_clf.cv.folds, 6)
    assert_equal(clone(restored_reg).cv.folds, 6)
    assert_equal(clone(restored_clf).cv.seed, 9)
    with assert_raises(contains="n_splits exceeds sample count"):
        _ = restored_reg.fit(x, y)
    with assert_raises(contains="n_splits exceeds sample count"):
        _ = restored_clf.fit(x, labels)

    var pred = restored_reg.predict(x)
    var expected_pred = fresh_reg.predict(x)
    var proba = restored_clf.predict_proba(x)
    var expected_proba = fresh_clf.predict_proba(x)
    var classes = restored_clf.predict(x)
    var expected_classes = fresh_clf.predict(x)
    for row in range(6):
        for col in range(3):
            assert_equal(pred.item(row, col), expected_pred.item(row, col))
            assert_equal(proba.item(row, col), expected_proba.item(row, col))
            assert_equal(classes.item(row, col), expected_classes.item(row, col))
    print(
        "PARITY regressor-chain-custom", restored_reg.order_[0], restored_reg.order_[1],
        restored_reg.order_[2], pred.item(0, 0), pred.item(0, 1), pred.item(0, 2),
        restored_reg.score(x, y),
    )
    print(
        "PARITY classifier-chain-custom", restored_clf.order_[0], restored_clf.order_[1],
        restored_clf.order_[2], classes.item(0, 0), classes.item(0, 1), classes.item(0, 2),
        proba.item(0, 0), proba.item(0, 1), proba.item(0, 2), restored_clf.score(x, labels),
    )

    var archive = Regression.encode(restored_reg)
    assert_equal(archive.payloads[0].name, "cv/folds")
    with assert_raises(contains="unknown chain CV kind"):
        _ = BuiltInRegression.decode(archive)
    with assert_raises(contains="expected custom chain splitter"):
        _ = Regression.decode(BuiltInRegression.encode(BuiltInRegression.Model(DummyRegressor())))
    var wrong_prefix = archive.copy()
    wrong_prefix.payloads[0].name = "0/folds"
    with assert_raises(contains="unexpected multioutput component array"):
        _ = Regression.decode(wrong_prefix)
    # Keep the container well formed while invalidating the custom configuration.
    var invalid_folds = archive.copy()
    invalid_folds.payloads[0].data[0] = 1
    with assert_raises():
        _ = Regression.decode(invalid_folds)


def main() raises:
    round_trip[DType.float64]()
    round_trip[DType.float32]()
    print("PASS: multioutput regressor fitted and unfitted model files")
    classifier_round_trip[DType.float64, DType.int64]()
    classifier_round_trip[DType.float32, DType.float32]()
    component_class_order()
    wide_classifier_labels()
    string_classifier_round_trip()
    print("PASS: multioutput classifier fitted and unfitted model files")
    regressor_chain_round_trip()
    print("PASS: regressor chain fitted and unfitted model files")
    classifier_chain_round_trip()
    chain_component_class_order()
    chain_fold_class_order()
    wide_chain_labels()
    string_classifier_chain_round_trip()
    print("PASS: classifier chain fitted and unfitted model files")
    custom_chain_round_trip()
    print("PASS: custom splitter fitted and unfitted chain model files")
