"""Execute externally generated oracle cases in a native process."""
from std.sys import argv
from std.utils import Variant
from std.math import isfinite, nan
import numojo as nm
from moxie.base import ClassifierClasses, clone
from moxie.utils._classifier_targets import NumericListTarget
from moxie.compose._table import ColumnTable
from moxie.model_selection import KFold, StratifiedKFold
from moxie.calibration import (
    CalibratedClassifierCV,
    CalibratedNumericClassifierCV,
    calibration_curve,
    CalibrationCV,
    CalibrationSplit,
    CalibrationDisplay,
    CalibrationEstimator,
    adapt_classifier,
)
from moxie.calibration._algorithms import (
    Array,
    _SigmoidCalibration,
    _IsotonicCalibration,
    _TemperatureScaling,
)
from moxie.calibration_serialization import (
    CalibratedBernoulliNBClassifierCVSchema,
    CalibratedBernoulliNBFloat32ClassifierCVSchema,
    CalibratedCategoricalNBClassifierCVSchema,
    CalibratedCategoricalNBFloat32ClassifierCVSchema,
    CalibratedClassifierCVSchema,
    CalibratedComplementNBClassifierCVSchema,
    CalibratedComplementNBFloat32ClassifierCVSchema,
    CalibratedFrozenBernoulliNBClassifierCVSchema,
    CalibratedFrozenBernoulliNBFloat32ClassifierCVSchema,
    CalibratedFrozenCategoricalNBClassifierCVSchema,
    CalibratedFrozenCategoricalNBFloat32ClassifierCVSchema,
    CalibratedFrozenComplementNBClassifierCVSchema,
    CalibratedFrozenComplementNBFloat32ClassifierCVSchema,
    CalibratedFrozenGaussianNBClassifierCVSchema,
    CalibratedFrozenGaussianNBFloat32ClassifierCVSchema,
    CalibratedFrozenLDAClassifierCVSchema,
    CalibratedFrozenLinearSVCSchema,
    CalibratedFrozenListGaussianNBSchema,
    CalibratedFrozenMultinomialNBClassifierCVSchema,
    CalibratedFrozenMultinomialNBFloat32ClassifierCVSchema,
    CalibratedFrozenNumericGaussianNBSchema,
    CalibratedFrozenNumericLinearSVCSchema,
    CalibratedFrozenNumericSVCSchema,
    CalibratedFrozenQDAClassifierCVSchema,
    CalibratedFrozenSVCClassifierCVSchema,
    CalibratedGaussianNBClassifierCVSchema,
    CalibratedGaussianNBFloat32ClassifierCVSchema,
    CalibratedLDAClassifierCVSchema,
    CalibratedLinearSVCSchema,
    CalibratedListGaussianNBSchema,
    CalibratedMultinomialNBClassifierCVSchema,
    CalibratedMultinomialNBFloat32ClassifierCVSchema,
    CalibratedNumericGaussianNBSchema,
    CalibratedNumericLinearSVCSchema,
    CalibratedNumericSVCSchema,
    CalibratedQDAClassifierCVSchema,
    CalibratedSVCClassifierCVSchema,
)
from moxie.serialization import ModelSchema, dumps, loads
from moxie.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from moxie.frozen import FrozenEstimator
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.linear_model import LogisticRegression
from moxie.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB, NumericDomain
from moxie.svm import LinearSVC, SVC
from calibration_centroid import Centroid


def compare_typed_labels[dtype: DType, origin: ImmOrigin](
    x: Array, codes: Array, weight: Array, query: Array, expected: Array,
    fields: List[StringSpan[origin]], context: String,
) raises:
    var class_text = fields[9].split(",")
    var classes = nm.NDArray[dtype](nm.Shape(len(class_text)))
    for i in range(classes.size):
        classes[nm.Item(i)] = Scalar[dtype](Int(String(class_text[i])))
    var y = nm.NDArray[dtype](codes.shape)
    for i in range(codes.size):
        y[nm.Item(i)] = classes[nm.Item(Int(codes.item(i)))]
    var split = Int(String(fields[11]))
    var method = String(fields[6])
    var ensemble = fields[7] == "true"
    var expected_predictions = array(String(fields[8]))
    var expected_score = array(String(fields[12])).item(0)

    comptime if dtype == DType.int64:
        compare_int_list_calibration(
            x, rebind[nm.NDArray[DType.int64]](y), weight, query,
            expected, rebind[nm.NDArray[DType.int64]](classes),
            expected_predictions, expected_score, split, method, ensemble, context,
        )

    def check[E: ClassifierClasses & Deinitable](
        model: CalibratedNumericClassifierCV[E, dtype], X: Array,
        y: nm.NDArray[dtype], weights: Array,
    ) raises {imm classes, imm query, imm expected, imm context, imm expected_predictions, imm expected_score}:
        comptime Native = CalibratedNumericClassifierCV[E, dtype]
        var actual_classes = rebind_var[nm.NDArray[dtype]](model.get_classes())
        if actual_classes.size != classes.size:
            raise Error(context + ": unexpected class count")
        for i in range(classes.size):
            if actual_classes[nm.Item(i)] != classes[nm.Item(i)]:
                raise Error(context + ": class order or value changed")
        compare(model.predict_proba(query), expected, 5e-6, context)
        var predicted = rebind_var[nm.NDArray[dtype]](model.predict(query))
        for i in range(predicted.size):
            if predicted[nm.Item(i)] != classes[nm.Item(Int(expected_predictions.item(i)))]:
                raise Error(context + ": label changed")
        if abs(model.score(X, rebind[Native.Target](y), weights.copy()) - expected_score) > 2e-12:
            raise Error(context + ": weighted accuracy differs")

    var estimator = GaussianNB[NumericDomain[dtype]]()
    if split == 0:
        var model = CalibratedNumericClassifierCV[label_dtype=dtype](
            estimator^, cv=3, method=method^, ensemble=ensemble,
        )
        _ = model.fit(x, y, sample_weight=weight)
        check(model, x, y, weight)
        comptime Schema = CalibratedNumericGaussianNBSchema[dtype]
        var restored = Schema.decode(loads(dumps(Schema.encode(model))))
        check(restored, x, y, weight)
        compare(restored.predict_proba(query), model.predict_proba(query), 0, context)
    else:
        _ = estimator.fit(x[:split, :], y[:split])
        var model = CalibratedNumericClassifierCV[label_dtype=dtype](
            FrozenEstimator(estimator^), cv=3, method=method^, ensemble=ensemble,
        )
        var calibration_x = x[split:, :]
        var calibration_y = y[split:]
        var calibration_weight = weight[split:]
        _ = model.fit(calibration_x, calibration_y, sample_weight=calibration_weight)
        check(model, calibration_x, calibration_y, calibration_weight)
        comptime Schema = CalibratedFrozenNumericGaussianNBSchema[dtype]
        var restored = Schema.decode(loads(dumps(Schema.encode(model))))
        check(restored, calibration_x, calibration_y, calibration_weight)
        compare(restored.predict_proba(query), model.predict_proba(query), 0, context)


def compare_int_list_calibration(
    x: Array, y: nm.NDArray[DType.int64], weight: Array, query: Array,
    expected: Array, classes: nm.NDArray[DType.int64], expected_predictions: Array,
    expected_score: Float64, split: Int, method: String, ensemble: Bool, context: String,
) raises:
    var expected_classes = List[Int](capacity=classes.size)
    for i in range(classes.size):
        expected_classes.append(Int(classes.item(i)))
    var train_labels = List[Int](capacity=split)
    var labels = List[Int](capacity=y.size - split)
    for i in range(split):
        train_labels.append(Int(y.item(i)))
    for i in range(split, y.size):
        labels.append(Int(y.item(i)))

    def check[Schema: ModelSchema, E: ClassifierClasses & Deinitable](
        var estimator: E, X: Array, w: Array,
    ) raises {labels, method, ensemble, expected_classes, expected_predictions, expected_score, query, expected, context}:
        var model = CalibratedNumericClassifierCV(
            estimator^, cv=3, method=method.copy(), ensemble=ensemble,
        )
        _ = model.fit(X, rebind[type_of(model).Target](labels), sample_weight=w)
        var restored = rebind_var[type_of(model)](
            Schema.decode(loads(dumps(Schema.encode(rebind[Schema.Model](model)))))
        )
        if rebind_var[List[Int]](restored.get_classes()) != expected_classes:
            raise Error(context + ": List class order or value changed")
        compare(restored.predict_proba(query), expected, 5e-6, context + " List")
        compare(restored.predict_proba(query), model.predict_proba(query), 0, context)
        var predicted = rebind_var[List[Int]](restored.predict(query))
        for i in range(len(predicted)):
            if predicted[i] != expected_classes[Int(expected_predictions.item(i))]:
                raise Error(context + ": List label changed")
        if abs(restored.score(X, rebind[type_of(model).Target](labels), w.copy()) - expected_score) > 2e-12:
            raise Error(context + ": List weighted accuracy differs")

    var estimator = GaussianNB()
    if split == 0:
        check[CalibratedListGaussianNBSchema[], _](estimator^, x, weight)
    else:
        _ = estimator.fit(x[:split, :], train_labels)
        check[CalibratedFrozenListGaussianNBSchema[], _](
            FrozenEstimator(estimator^), x[split:, :], weight[split:],
        )


def array(text: String) raises -> Array:
    var fields = text.split(":")
    var n = Int(String(fields[0]))
    var c = Int(String(fields[1]))
    var values = fields[2].split(",")
    if c == 0:
        var out = nm.zeros[DType.float64](nm.Shape(n))
        for i in range(n):
            out[nm.Item(i)] = Float64(String(values[i]))
        return out^
    var out = nm.zeros[DType.float64](nm.Shape(n, c))
    for i in range(n):
        for j in range(c):
            out[nm.Item(i, j)] = Float64(String(values[i * c + j]))
    return out^


def compare(
    actual: Array, expected: Array, tolerance: Float64, context: String
) raises:
    if actual.ndim != expected.ndim or actual.shape[0] != expected.shape[0]:
        raise Error(context + ": shape mismatch")
    var columns = actual.shape[1] if actual.ndim == 2 else 1
    if actual.ndim == 2 and actual.shape[1] != expected.shape[1]:
        raise Error(context + ": column mismatch")
    for i in range(actual.shape[0]):
        for j in range(columns):
            var a = actual.item(i, j) if actual.ndim == 2 else actual.item(i)
            var b = expected.item(
                i, j
            ) if expected.ndim == 2 else expected.item(i)
            if (
                not isfinite(a)
                or not isfinite(b)
                or abs(a - b) > tolerance * (1 + abs(b))
            ):
                raise Error(
                    context + ": actual=" + String(a) + " expected=" + String(b)
                )


def compare_estimator_result[E: CalibrationEstimator, origin: ImmOrigin](
    model: CalibratedClassifierCV[E],
    q: Array,
    expected: Array,
    fields: List[StringSpan[origin]],
    context: String,
) raises:
    compare(model.classes_, array(String(fields[9])), 0, context)
    compare(model.predict_proba(q), expected, 5e-6, context)
    compare(model.predict(q), array(String(fields[8])), 0, context)


def compare_production[E: CalibrationEstimator, origin: ImmOrigin](
    var estimator: E,
    x: Array,
    y: Array,
    w: Optional[Array],
    q: Array,
    expected: Array,
    fields: List[StringSpan[origin]],
    context: String,
    *,
    n_jobs: Optional[Int] = None,
) raises:
    var use_auto = String(fields[7]) == "auto"
    var ensemble: Variant[Bool, String] = "auto"
    if use_auto:
        estimator = clone(estimator)
        if not estimator.is_frozen() or not estimator.__sklearn_is_fitted__():
            raise Error(context + ": clone must preserve the fitted frozen classifier")
    else:
        ensemble = String(fields[7]) == "true"
    var model = CalibratedClassifierCV(
        estimator^, cv=3, method=String(fields[6]), ensemble=ensemble^, n_jobs=n_jobs
    )
    _ = model.fit(x, y, w)
    compare_estimator_result(model, q, expected, fields, context)
    if n_jobs:
        var parallel = model.predict_proba(q)
        _ = model.set_params(n_jobs=1)
        _ = model.fit(x, y, w)
        compare(model.predict_proba(q), parallel, 0, context + ": serial refit")
    if use_auto and len(model.calibrated_classifiers_) != 1:
        raise Error(context + ": frozen calibration must fit a single calibrator")


def compare_serialized[
    E: CalibrationEstimator, origin: ImmOrigin, //, Schema: ModelSchema
](
    var estimator: E,
    x: Array,
    y: Array,
    w: Optional[Array],
    q: Array,
    expected: Array,
    fields: List[StringSpan[origin]],
    context: String,
) raises where Schema.Model == CalibratedClassifierCV[E]:
    var ensemble: Variant[Bool, String] = "auto"
    if fields[7] == "auto":
        estimator = clone(estimator)
        if not estimator.is_frozen() or not estimator.__sklearn_is_fitted__():
            raise Error(context + ": clone must preserve the fitted frozen classifier")
    else:
        ensemble = fields[7] == "true"
    var model = CalibratedClassifierCV(
        estimator^, cv=3, method=String(fields[6]), ensemble=ensemble^,
    )
    _ = model.fit(x, y, w)
    var archive = Schema.encode(rebind[Schema.Model](model))
    var restored = rebind_var[CalibratedClassifierCV[E]](
        Schema.decode(loads(dumps(archive)))
    )
    compare_estimator_result(restored, q, expected, fields, context)
    compare(restored.predict_proba(q), model.predict_proba(q), 0, context)
    var expected_folds = 3 if fields[7] == "true" else 1
    if len(restored.calibrated_classifiers_) != expected_folds:
        raise Error(context + ": incorrect number of restored classifiers")


def compare_float32[E: CalibrationEstimator, origin: ImmOrigin](
    mut model: CalibratedClassifierCV[E],
    x: Array,
    y: Array,
    w: Optional[Array],
    q: Array,
    expected: Array,
    fields: List[StringSpan[origin]],
    context: String,
) raises:
    var x32 = x.astype[DType.float32]()
    var q32 = q.astype[DType.float32]()
    var probabilities: Array = model.fit(x32, y, w).predict_proba(q32)
    var predictions: Array = model.predict(q32)
    compare(model.classes_, array(String(fields[9])), 0, context)
    compare(probabilities, expected, 5e-6, context)
    compare(predictions, array(String(fields[8])), 0, context)
    var expected_score = array(String(fields[10])).item(0)
    if abs(model.score(x32, y, w) - expected_score) > 2e-12:
        raise Error(context + ": incorrect weighted score")


def compare_list_archive[
    Label: Copyable & Comparable & Deinitable,
    Schema: ModelSchema,
    E: ClassifierClasses & Deinitable,
    origin: ImmOrigin,
](
    var estimator: E, x: Array, y: Array, w: Optional[Array], q: Array, expected: Array,
    fields: List[StringSpan[origin]], context: String,
) raises:
    comptime Domain = NumericListTarget[List[Label]]
    var labels = List[Label](capacity=y.size)
    # Rank-one fixtures may have padding between labels.
    for i in range(y.size):
        labels.append(rebind_var[Label](Domain.from_array_label(y[nm.Item(i)])))
    var ensemble: Variant[Bool, String] = "auto"
    if String(fields[7]) != "auto":
        ensemble = fields[7] == "true"
    var model = CalibratedNumericClassifierCV[E, Domain.dtype](
        estimator^, cv=3, method=String(fields[6]), ensemble=ensemble^,
    )
    ref target = rebind[type_of(model).Target](labels)
    if w:
        _ = model.fit(x, target, sample_weight=w.value())
    else:
        _ = model.fit(x, target)
    var restored = rebind_var[type_of(model)](
        Schema.decode(loads(dumps(Schema.encode(rebind[Schema.Model](model)))))
    )
    compare(restored.predict_proba(q), expected, 5e-6, context + " List")
    compare(restored.predict_proba(q), model.predict_proba(q), 0, context)
    var classes = rebind_var[List[Domain.Label]](restored.get_classes())
    var predicted = rebind_var[List[Domain.Label]](restored.predict(q))
    var expected_classes = array(String(fields[9]))
    var expected_predictions = array(String(fields[8]))
    if len(classes) != expected_classes.size or len(predicted) != expected_predictions.size:
        raise Error(context + ": unexpected List class or prediction count")
    for i in range(len(classes)):
        if classes[i] != Domain.from_array_label(expected_classes.item(i)):
            raise Error(context + ": List class order or value changed")
    for i in range(len(predicted)):
        if predicted[i] != Domain.from_array_label(expected_predictions.item(i)):
            raise Error(context + ": List label changed")


def compare_frozen_linear_svc[
    origin: ImmOrigin, //, Label: Copyable & Comparable & Deinitable,
    native_list: Bool = False,
](
    x: Array,
    y: Array,
    w: Optional[Array],
    q: Array,
    expected: Array,
    fields: List[StringSpan[origin]],
    context: String,
) raises:
    comptime Domain = NumericListTarget[List[Label]]
    var train_x = array(String(fields[10]))
    var train_y = array(String(fields[11]))
    var labels = List[Label](capacity=train_y.size)
    for i in range(train_y.size):
        labels.append(rebind_var[Label](Domain.from_array_label(train_y.item(i))))
    var estimator = LinearSVC[Label](dual=False, random_state=0, tol=1e-10)
    _ = estimator.fit(train_x, labels)
    var frozen = FrozenEstimator(estimator^)
    comptime if native_list:
        compare_list_archive[Label, CalibratedFrozenNumericLinearSVCSchema[Label], _](
            frozen.copy(), x, y, w.copy(), q, expected, fields, context,
        )
    compare_serialized[CalibratedFrozenLinearSVCSchema[Label]](
        adapt_classifier[Label](frozen^),
        x, y, w, q, expected, fields, context,
    )


def compare_svc_archives[origin: ImmOrigin](
    x: Array, y: Array, w: Optional[Array], q: Array, expected: Array,
    fields: List[StringSpan[origin]], context: String,
) raises:
    if fields[0] == "serialized_svc":
        compare_serialized[CalibratedSVCClassifierCVSchema](
            adapt_classifier(SVC(tol=1e-8)), x, y, w, q, expected, fields, context,
        )
        compare_list_archive[Int64, CalibratedNumericSVCSchema[Int64], _](
            SVC[Int64](tol=1e-8), x, y, w, q, expected, fields, context,
        )
    else:
        var train_x = array(String(fields[10]))
        var train_y = array(String(fields[11]))
        var labels = List[Float64](capacity=train_y.size)
        var int_labels = List[Int64](capacity=train_y.size)
        for i in range(train_y.size):
            labels.append(train_y.item(i))
            int_labels.append(Int64(train_y.item(i)))
        var estimator = SVC(tol=1e-8)
        _ = estimator.fit(train_x, labels)
        compare_serialized[CalibratedFrozenSVCClassifierCVSchema](
            adapt_classifier(FrozenEstimator(estimator^)),
            x, y, w, q, expected, fields, context,
        )
        var int_estimator = SVC[Int64](tol=1e-8)
        _ = int_estimator.fit(train_x, int_labels)
        compare_list_archive[Int64, CalibratedFrozenNumericSVCSchema[Int64], _](
            FrozenEstimator(int_estimator^), x, y, w, q, expected, fields, context,
        )


def main() raises:
    var args = argv()
    var data: String
    with open(args[1], "r") as f:
        data = f.read()
    var count = 0
    for line in data.split("\n"):
        if line == "":
            continue
        var fields = line.split("|")
        var kind = String(fields[0])
        var x = array(String(fields[1]))
        var y = array(String(fields[2]))
        var w: Optional[Array] = None
        if String(fields[3]) != "-":
            w = array(String(fields[3]))
        var q = array(String(fields[4]))
        var expected = array(String(fields[5]))
        var context = kind + " case " + String(count)
        if kind == "list_int64" or kind == "list_float32":
            var backing = nm.full[DType.float64](nm.Shape(2 * y.size), nan[DType.float64]())
            var view = backing.view_with_layout(y.shape, nm.NDArrayStrides(2), 1)
            for i in range(y.size):
                view[nm.Item(i)] = y.item(i)
            y = view^
        if kind == "named_gaussian":
            var names = List[String](["mass", "height"])
            var table = ColumnTable(x, names)
            var query = ColumnTable(q, names)
            var model = CalibratedClassifierCV(
                adapt_classifier(GaussianNB()), cv=3,
                ensemble=fields[7] == "true",
            )
            _ = model.fit(table, y, w)
            var expected_text = String(fields[11])
            var expected_names = expected_text.split(",")
            ref actual_names = model.feature_names_in_.value()
            if len(actual_names) != len(expected_names):
                raise Error(context + ": feature names count mismatch")
            for i in range(len(actual_names)):
                if actual_names[i] != String(expected_names[i]):
                    raise Error(context + ": incorrect feature name")
            compare(model.classes_, array(String(fields[9])), 0, context)
            compare(model.predict_proba(query), expected, 5e-6, context)
            compare(model.predict(query), array(String(fields[8])), 0, context)
            if abs(model.score(table, y, w) - array(String(fields[10])).item(0)) > 2e-12:
                raise Error(context + ": incorrect weighted score")
        elif kind == "sigmoid":
            var model = _SigmoidCalibration()
            _ = model.fit(x, y, w)
            compare(model.predict(q), expected, 5e-6, context)
        elif kind == "isotonic":
            var model = _IsotonicCalibration()
            _ = model.fit(x, y, w)
            compare(model.predict(q), expected, 2e-12, context)
        elif kind == "temperature":
            var model = _TemperatureScaling()
            _ = model.fit(x, y, w)
            compare(model.predict(q), expected, 5e-6, context)
        elif kind == "curve" or kind == "curve_cube_root":
            var bins: Variant[Int, String]
            if kind == "curve_cube_root":
                bins = String("cube_root")
            else:
                bins = Int(String(fields[6]))
            var result = calibration_curve(
                y,
                x,
                n_bins=bins,
                strategy=String(fields[7]),
                pos_label=Float64(String(fields[8])),
            )
            compare(result[0], expected, 2e-12, context)
            compare(result[1], q, 2e-12, context)
        elif kind == "curve_float32" or kind == "curve_column_float32":
            var y32 = y.astype[DType.float32]()
            var x32 = x.astype[DType.float32]()
            var result = calibration_curve(
                y32,
                x32,
                n_bins=Int(String(fields[6])),
                strategy=String(fields[7]),
            )
            compare(result[0], expected, 2e-12, context)
            compare(result[1], q, 2e-12, context)
        elif kind == "curve_string":
            var labels = List[String]()
            for i in range(y.size):
                labels.append("cat" if y.item(i) == -3 else "dog")
            var result = calibration_curve(
                labels,
                x,
                n_bins=Int(String(fields[6])),
                strategy=String(fields[7]),
                pos_label=String(fields[8]),
            )
            compare(result[0], expected, 2e-12, context)
            compare(result[1], q, 2e-12, context)
        elif kind == "display" or kind == "display_estimator":
            var pos: Optional[Float64] = None
            if String(fields[8]) != "-":
                pos = Float64(String(fields[8]))
            var display: CalibrationDisplay
            if kind == "display":
                display = CalibrationDisplay.from_predictions(
                    y,
                    x,
                    n_bins=Int(String(fields[6])),
                    strategy=String(fields[7]),
                    pos_label=pos,
                    name=String(fields[9]),
                    alpha=0.8,
                )
            else:
                var estimator = Centroid()
                estimator.fit(x, y)
                display = CalibrationDisplay.from_estimator(
                    estimator,
                    x,
                    y,
                    n_bins=Int(String(fields[6])),
                    strategy=String(fields[7]),
                    pos_label=pos,
                    alpha=0.8,
                )
            compare(display.prob_true, expected, 2e-12, context)
            compare(display.prob_pred, q, 2e-12, context)
            compare(display.y_prob, array(String(fields[10])), 2e-12, context)
            if display.ax_.value().xlabel != String(
                fields[11]
            ) or display.ax_.value().ylabel != String(fields[12]):
                raise Error(context + ": axis labels differ")
            if (
                display.estimator_name.value() != String(fields[9])
                or display.line_.value().alpha != 0.8
            ):
                raise Error(context + ": display metadata differs")
        elif (
            kind == "cv" or kind == "cv_splits" or kind == "cv_default"
            or kind == "cv_kfold" or kind == "cv_kfold_shuffled"
            or kind == "cv_stratified_shuffled"
        ):
            var cv: CalibrationCV = 3
            if kind == "cv_default":
                cv = None
            elif kind == "cv_kfold":
                cv = KFold(3)
            elif kind == "cv_kfold_shuffled":
                cv = KFold(3, shuffle=True, random_state=17)
            elif kind == "cv_stratified_shuffled":
                cv = StratifiedKFold(3, shuffle=True, random_state=17)
            elif kind == "cv_splits":
                var splits = List[CalibrationSplit]()
                for split in fields[11].split(";"):
                    var parts = split.split(":")
                    var train = List[Int]()
                    var test = List[Int]()
                    for index in parts[0].split(","):
                        train.append(Int(String(index)))
                    for index in parts[1].split(","):
                        test.append(Int(String(index)))
                    splits.append(CalibrationSplit(train^, test^))
                cv = splits^
            var estimator = Centroid(String(fields[8]) == "true")
            if String(fields[9]) == "true":
                estimator.fit(x, y, w)
                estimator.frozen = True
            var model = CalibratedClassifierCV(
                estimator^,
                cv=cv^,
                method=String(fields[6]),
                ensemble=String(fields[7]) == "true",
            )
            _ = model.fit(x, y, w)
            compare(model.predict_proba(q), expected, 5e-6, context)
            compare(model.predict(q), array(String(fields[10])), 0, context)
        elif kind == "default_linear_svc":
            var ensemble: Variant[Bool, String] = "auto"
            if String(fields[7]) != "auto":
                ensemble = fields[7] == "true"
            var model = CalibratedClassifierCV(
                method=String(fields[6]), ensemble=ensemble^
            )
            _ = model.fit(x, y, w)
            compare_estimator_result(model, q, expected, fields, context)
            var restored = CalibratedClassifierCVSchema.decode(
                loads(dumps(CalibratedClassifierCVSchema.encode(model)))
            )
            compare_estimator_result(restored, q, expected, fields, context + " restored")
            compare(restored.predict_proba(q), model.predict_proba(q), 0, context)
            var expected_folds = 1 if fields[7] == "false" else 5
            if len(model.calibrated_classifiers_) != expected_folds:
                raise Error(context + ": incorrect number of fitted classifiers")
        elif kind == "float32_default":
            var model = CalibratedClassifierCV(
                cv=3, method=String(fields[6]), ensemble=fields[7] == "true"
            )
            compare_float32(model, x, y, w, q, expected, fields, context)
        elif kind == "serialized_svc" or kind == "production_frozen_svc":
            compare_svc_archives(x, y, w, q, expected, fields, context)
        elif kind == "float32_gaussian":
            var model = CalibratedClassifierCV(
                adapt_classifier(GaussianNB()),
                cv=3, method=String(fields[6]), ensemble=fields[7] == "true",
            )
            compare_float32(model, x, y, w, q, expected, fields, context)
        elif kind == "serialized_gaussian32":
            compare_serialized[CalibratedGaussianNBFloat32ClassifierCVSchema](
                adapt_classifier(GaussianNB[dtype=DType.float32]()),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "production_gaussian":
            compare_serialized[CalibratedGaussianNBClassifierCVSchema](
                adapt_classifier(GaussianNB()),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "parallel_gaussian":
            compare_production(
                adapt_classifier(GaussianNB()), x, y, w, q, expected, fields,
                context, n_jobs=Int(String(fields[10])),
            )
        elif kind == "parallel_linear_svc":
            compare_production(
                adapt_classifier(LinearSVC(dual=False, random_state=0, tol=1e-10)),
                x, y, w, q, expected, fields, context,
                n_jobs=Int(String(fields[10])),
            )
        elif kind == "typed_numeric":
            if fields[10] == "int64":
                compare_typed_labels[DType.int64](x, y, w.value(), q, expected, fields, context)
            elif fields[10] == "float32":
                compare_typed_labels[DType.float32](x, y, w.value(), q, expected, fields, context)
            else:
                compare_typed_labels[DType.float64](x, y, w.value(), q, expected, fields, context)
        elif kind == "routed_gaussian":
            var estimator = GaussianNB()
            var request = String(fields[10])
            if request == "True" or request == "False":
                _ = estimator.set_fit_request(sample_weight=request == "True")
            else:
                _ = estimator.set_fit_request(sample_weight=request)
            var model = CalibratedClassifierCV(
                adapt_classifier(estimator^), cv=3, method=String(fields[6]),
                ensemble=String(fields[7]) == "true", n_jobs=2,
            )
            var metadata = Dict[String, Array]()
            if w:
                metadata["sample_weight"] = w.take()
            if String(fields[11]) != "-":
                metadata[request] = array(String(fields[11]))
            _ = model.fit(x, y, metadata=metadata)
            compare_estimator_result(model, q, expected, fields, context)
        elif kind == "serialized_multinomial32":
            compare_serialized[CalibratedMultinomialNBFloat32ClassifierCVSchema](
                adapt_classifier(MultinomialNB[dtype=DType.float32](alpha=0.25)),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "serialized_multinomial":
            compare_serialized[CalibratedMultinomialNBClassifierCVSchema](
                adapt_classifier(MultinomialNB(alpha=0.25)),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "serialized_complement32":
            compare_serialized[CalibratedComplementNBFloat32ClassifierCVSchema](
                adapt_classifier(ComplementNB[dtype=DType.float32](alpha=0.25, norm=True)),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "serialized_complement":
            compare_serialized[CalibratedComplementNBClassifierCVSchema](
                adapt_classifier(ComplementNB(alpha=0.25, norm=True)),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "serialized_bernoulli32":
            compare_serialized[CalibratedBernoulliNBFloat32ClassifierCVSchema](
                adapt_classifier(BernoulliNB[dtype=DType.float32](alpha=0.25, binarize=1.5)),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "serialized_bernoulli":
            compare_serialized[CalibratedBernoulliNBClassifierCVSchema](
                adapt_classifier(BernoulliNB(alpha=0.25, binarize=1.5)),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "serialized_categorical32":
            compare_serialized[CalibratedCategoricalNBFloat32ClassifierCVSchema](
                adapt_classifier(CategoricalNB[dtype=DType.float32](
                    alpha=0.25, min_categories_values=List[Int]([4, 3, 5]),
                )),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "serialized_categorical":
            compare_serialized[CalibratedCategoricalNBClassifierCVSchema](
                adapt_classifier(CategoricalNB(
                    alpha=0.25, min_categories_values=List[Int]([4, 3, 5]),
                )),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "production_lda":
            compare_serialized[CalibratedLDAClassifierCVSchema](
                adapt_classifier(LinearDiscriminantAnalysis()),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "production_qda":
            compare_serialized[CalibratedQDAClassifierCVSchema](
                adapt_classifier(QuadraticDiscriminantAnalysis()),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "production_logistic":
            compare_production(
                adapt_classifier(LogisticRegression(tol=1e-10, max_iter=500)),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "list_int64":
            compare_list_archive[Int64, CalibratedNumericLinearSVCSchema[Int64], _](
                LinearSVC[Int64](dual=False, random_state=0, tol=1e-10),
                x, y, w.copy(), q, expected, fields, context,
            )
            compare_serialized[CalibratedLinearSVCSchema[Int64]](
                adapt_classifier(LinearSVC[Int64](dual=False, random_state=0, tol=1e-10)),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "list_float32":
            compare_list_archive[Float32, CalibratedNumericLinearSVCSchema[Float32], _](
                LinearSVC[Float32](dual=False, random_state=0, tol=1e-10),
                x, y, w.copy(), q, expected, fields, context,
            )
            compare_serialized[CalibratedLinearSVCSchema[Float32]](
                adapt_classifier(LinearSVC[Float32](dual=False, random_state=0, tol=1e-10)),
                x, y, w, q, expected, fields, context,
            )
        elif kind == "production_frozen_linear_svc":
            compare_frozen_linear_svc[Float64](x, y, w, q, expected, fields, context)
        elif kind == "frozen_list_int64":
            compare_frozen_linear_svc[Int64, native_list=True](x, y, w, q, expected, fields, context)
        elif kind == "frozen_list_float32":
            compare_frozen_linear_svc[Float32, native_list=True](x, y, w, q, expected, fields, context)
        elif kind == "production_frozen_logistic":
            var estimator = LogisticRegression(tol=1e-10, max_iter=500)
            var train_x = array(String(fields[10]))
            var train_y = array(String(fields[11])).astype[DType.int64]()
            _ = estimator.fit(train_x, train_y)
            compare_production(
                adapt_classifier(FrozenEstimator(estimator^)),
                x, y, w, q, expected, fields, context,
            )
        elif kind.startswith("production_frozen_"):
            var train_x = array(String(fields[10]))
            var train_y = array(String(fields[11]))
            var labels = List[Int](capacity=train_y.size)
            for i in range(train_y.size):
                labels.append(Int(train_y.item(i)))
            if kind == "production_frozen_gaussian":
                var estimator = GaussianNB()
                _ = estimator.fit(train_x, labels)
                compare_serialized[CalibratedFrozenGaussianNBClassifierCVSchema](
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_multinomial32":
                var estimator = MultinomialNB[dtype=DType.float32](alpha=0.25)
                _ = estimator.fit(train_x.astype[DType.float32](), labels)
                compare_serialized[CalibratedFrozenMultinomialNBFloat32ClassifierCVSchema](
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_multinomial":
                var estimator = MultinomialNB(alpha=0.25)
                _ = estimator.fit(train_x, labels)
                compare_serialized[CalibratedFrozenMultinomialNBClassifierCVSchema](
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_complement32":
                var estimator = ComplementNB[dtype=DType.float32](alpha=0.25, norm=True)
                _ = estimator.fit(train_x.astype[DType.float32](), labels)
                compare_serialized[CalibratedFrozenComplementNBFloat32ClassifierCVSchema](
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_complement":
                var estimator = ComplementNB(alpha=0.25, norm=True)
                _ = estimator.fit(train_x, labels)
                compare_serialized[CalibratedFrozenComplementNBClassifierCVSchema](
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_bernoulli32":
                var estimator = BernoulliNB[dtype=DType.float32](alpha=0.25, binarize=1.5)
                _ = estimator.fit(train_x.astype[DType.float32](), labels)
                compare_serialized[CalibratedFrozenBernoulliNBFloat32ClassifierCVSchema](
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_bernoulli":
                var estimator = BernoulliNB(alpha=0.25, binarize=1.5)
                _ = estimator.fit(train_x, labels)
                compare_serialized[CalibratedFrozenBernoulliNBClassifierCVSchema](
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_categorical32":
                var estimator = CategoricalNB[dtype=DType.float32](
                    alpha=0.25, min_categories_values=List[Int]([4, 3, 5]),
                )
                _ = estimator.fit(train_x.astype[DType.float32](), labels)
                compare_serialized[CalibratedFrozenCategoricalNBFloat32ClassifierCVSchema](
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_categorical":
                var estimator = CategoricalNB(
                    alpha=0.25, min_categories_values=List[Int]([4, 3, 5]),
                )
                _ = estimator.fit(train_x, labels)
                compare_serialized[CalibratedFrozenCategoricalNBClassifierCVSchema](
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_gaussian32":
                var estimator = GaussianNB[dtype=DType.float32]()
                _ = estimator.fit(train_x.astype[DType.float32](), labels)
                compare_serialized[CalibratedFrozenGaussianNBFloat32ClassifierCVSchema](
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_pipeline32":
                var estimator = make_pipeline(
                    StandardScaler[DType.float32](),
                    LinearDiscriminantAnalysis[DType.float32](),
                )
                _ = estimator.fit(train_x.astype[DType.float32](), labels)
                compare_production(
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_pipeline":
                var estimator = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
                _ = estimator.fit(train_x, labels)
                compare_production(
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_qda_pipeline32":
                var estimator = make_pipeline(
                    StandardScaler[DType.float32](),
                    QuadraticDiscriminantAnalysis[DType.float32](),
                )
                _ = estimator.fit(train_x.astype[DType.float32](), labels)
                compare_production(
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_qda_pipeline":
                var estimator = make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis())
                _ = estimator.fit(train_x, labels)
                compare_production(
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_lda":
                var estimator = LinearDiscriminantAnalysis()
                _ = estimator.fit(train_x, labels)
                compare_serialized[CalibratedFrozenLDAClassifierCVSchema](
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            elif kind == "production_frozen_qda":
                var estimator = QuadraticDiscriminantAnalysis()
                _ = estimator.fit(train_x, labels)
                compare_serialized[CalibratedFrozenQDAClassifierCVSchema](
                    adapt_classifier(FrozenEstimator(estimator^)),
                    x, y, w, q, expected, fields, context,
                )
            else:
                raise Error("unknown frozen production parity case")
        else:
            raise Error("unknown parity case")
        count += 1
    print("PASS:", count, "scikit-learn parity cases")
