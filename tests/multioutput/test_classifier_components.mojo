"""Dense classifier components with list probabilities or list weights."""
import numojo as nm
from numojo import NDArray, Shape
from std.math import nan
from std.testing import assert_equal, assert_raises
from moxie.base import IncrementalClassifier, WeightedIncrementalClassifier, clone
from moxie.compose import ColumnTable
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.dummy import DummyClassifier, Label
from moxie.naive_bayes import GaussianNB, NumericDomain
from moxie.neighbors import KNeighborsClassifier
from moxie.neural_network import MLPClassifier
from moxie.svm import SVC
from moxie.tree import DecisionTreeClassifier
from moxie.multioutput import ClassifierChain, MultiOutputClassifier
from moxie.metadata_routing import PartialFitClassesRequestProvider, PartialFitMetadataRequestProvider
from test_estimators import fit_from_parent


def update_request[E: WeightedIncrementalClassifier & PartialFitMetadataRequestProvider](
    estimator: E,
) -> Optional[String]:
    return estimator.get_partial_fit_request().requested_name()


def classes_from_parent[E: IncrementalClassifier & PartialFitClassesRequestProvider](
    mut estimator: E, X: E.Input, y: E.Target, metadata: Dict[String, E.Classes],
) raises where conforms_to(E.Classes, Copyable & Deinitable):
    var classes = estimator.get_partial_fit_classes_request().route(metadata)
    _ = estimator.partial_fit(X, y, classes)


def features() raises -> NDArray[DType.float64]:
    var X = nm.zeros[DType.float64](Shape(12, 1))
    for i in range(12):
        X.unsafe_set(i, Float64(i * i) + 0.1 * Float64(i))
    return X^


def targets(binary: Bool) raises -> NDArray[DType.float64]:
    var y = nm.zeros[DType.float64](Shape(12, 2))
    for i in range(12):
        y.unsafe_set(2 * i, -3.0 if i < 6 else 4.0)
        y.unsafe_set(2 * i + 1, 8.0 if i < 4 else (11.0 if binary or i < 8 else 19.0))
    return y^


def parity[name: StaticString, dtype: DType](values: NDArray[dtype]) raises:
    var line = "PARITY " + String(name)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            line += " " + String(Float64(values.item(i, j)))
    print(line)


def weighted_update[E: WeightedIncrementalClassifier](
    mut model: E, X: E.Input, y: E.Target, classes: Optional[E.Classes],
    weights: E.PartialFitWeight,
) raises:
    _ = model.partial_fit(X, y, classes, sample_weight=weights)


def check_incremental_fitted_classes() raises:
    var x = nm.array[DType.float64]([0.0, 1.0, 2.0], [3, 1])
    var y = nm.array[DType.int64]([-3, 22, 11, 22, -3, 20], [3, 2])
    var classes = List[NDArray[DType.int64]]()
    classes.append(nm.array[DType.int64]([11, -3], [2]))
    # Label 21 is absent from this batch but has its own probability column.
    classes.append(nm.array[DType.int64]([22, 20, 21], [3]))
    var model = MultiOutputClassifier(MLPClassifier([2], random_state=17))
    _ = model.partial_fit(x, y, classes^)
    var probabilities = model.predict_proba(x)
    assert_equal(probabilities[1].shape, Shape(3, 3))
    assert_equal(model.classes_[0].tolist(), [-3, 11])
    assert_equal(model.classes_[1].tolist(), [20, 21, 22])
    _ = model.partial_fit(x, y)
    for j in range(2):
        assert_equal(model.classes_[j].tolist(), model.estimators_[j].get_classes().tolist())


def main() raises:
    check_incremental_fitted_classes()
    var X = features()
    var table = ColumnTable(X, List[String](["time"]))
    var multiclass = targets(False)
    var binary = targets(True)
    comptime Tree = DecisionTreeClassifier[]
    var tree = MultiOutputClassifier[Tree, DType.float32, DType.float64](
        Tree(max_depth=2, random_state=17),
    )
    var X32 = X.astype[DType.float32]()
    with assert_raises(contains="NotFittedError"):
        _ = tree.predict_proba(X32)
    _ = tree.fit(X32, multiclass)
    var tree_proba = tree.predict_proba(X32)
    assert_equal(len(tree_proba), 2)
    assert_equal(tree_proba[0].shape, Shape(12, 2))
    assert_equal(tree_proba[1].shape, Shape(12, 3))
    assert_equal(tree.classes_[1].item(2), 19.0)
    parity["ComponentsTreeLabels"](tree.predict(X32))
    parity["ComponentsTreeProba"](tree_proba[1])

    var tree_chain = ClassifierChain[Tree, DType.float32, DType.float64](
        Tree(max_depth=2, random_state=17), chain_method="predict_proba", cv=3,
    )
    parity["ComponentsTreeChainCVProba"](tree_chain.fit(X32, binary).predict_proba(X32))
    parity["ComponentsTreeChainCVLabels"](tree_chain.predict(X32))
    var rare = binary.copy()
    for i in range(12):
        rare.unsafe_set(2 * i, 4.0 if i == 11 else -3.0)
    # One fold trains on a single class, so its sole probability column must
    # be aligned to the full vocabulary before selecting the positive class.
    parity["ComponentsTreeChainMissingClassProba"](tree_chain.fit(X32, rare).predict_proba(X32))

    var constant = nm.zeros[DType.float32](Shape(12, 1))
    var log_chain = ClassifierChain[Tree, DType.float32, DType.float64](
        Tree(max_depth=2, random_state=17), chain_method="predict_log_proba", cv=3,
    )
    parity["ComponentsTreeChainLogResponseProba"](
        log_chain.fit(constant, binary).predict_proba(constant),
    )
    var tree_log_proba: NDArray[DType.float64] = log_chain.predict_log_proba(constant)
    assert_equal(tree_log_proba.shape, Shape(12, 2))
    parity["ComponentsTreeChainLogProba"](tree_log_proba)

    comptime KNN = KNeighborsClassifier[]
    var neighbors = MultiOutputClassifier[KNN, DType.float64, DType.float64](
        KNN(n_neighbors=3, algorithm="brute"),
    )
    _ = neighbors.fit(X, multiclass)
    parity["ComponentsKNNLabels"](neighbors.predict(X))
    parity["ComponentsKNNProba"](neighbors.predict_proba(X)[1])

    comptime NB = GaussianNB[NumericDomain[DType.float64]]
    var bayes = MultiOutputClassifier[NB, DType.float64, DType.float64](NB())
    var weights = nm.zeros[DType.float64](Shape(12))
    for i in range(12):
        weights.unsafe_set(i, Float64(i % 3 + 1))
    _ = bayes.fit(table, multiclass, sample_weight=weights)
    parity["ComponentsGaussianNBLabels"](bayes.predict(X))
    parity["ComponentsGaussianNBProba"](bayes.predict_proba(X)[1])
    var bad_weights = nm.zeros[DType.float64](Shape(12, 1))
    with assert_raises(contains="sample weights must be a vector"):
        _ = bayes.fit(X, multiclass, sample_weight=bad_weights)
    assert_equal(bayes.predict(X).item(0, 1), 8.0)

    var bayes_chain = ClassifierChain[NB, DType.float64, DType.float64](
        clone(bayes.estimator), chain_method="predict_proba",
    )
    _ = bayes_chain.fit(table, binary, sample_weight=weights)
    parity["ComponentsGaussianNBChainProba"](bayes_chain.predict_proba(X))

    var integer_targets = multiclass.astype[DType.int64]()
    var list_bayes = MultiOutputClassifier(GaussianNB(), n_jobs=2)
    with assert_raises(contains="first partial_fit requires classes"):
        _ = list_bayes.partial_fit(X, integer_targets)
    _ = list_bayes.fit(X, integer_targets, sample_weight=weights)
    assert_equal(list_bayes.classes_[1].item(2), Int64(19))
    parity["ComponentsGaussianNBListLabels"](list_bayes.predict(X))
    parity["ComponentsGaussianNBListProba"](list_bayes.predict_proba(X)[1])

    var metadata = Dict[String, NDArray[DType.float64]]()
    metadata["sample_weight"] = weights.copy()
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = list_bayes.fit(X, integer_targets, metadata=metadata)
    _ = list_bayes.estimator.set_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected fit metadata"):
        _ = list_bayes.fit(X, integer_targets, metadata=metadata)
    assert_equal(list_bayes.predict(X).item(0, 1), Int64(8))

    _ = list_bayes.estimator.set_fit_request(sample_weight="row_weights")
    var routed = clone(list_bayes)
    metadata["row_weights"] = weights.copy()
    with assert_raises(contains="unexpected fit metadata"):
        _ = routed.fit(X, integer_targets, metadata=metadata)
    assert_equal(len(routed.estimators_), 0)
    metadata = Dict[String, NDArray[DType.float64]]()
    metadata["row_weights"] = weights.copy()
    _ = routed.fit(table, integer_targets, metadata=metadata)
    parity["ComponentsGaussianNBRoutedLabels"](routed.predict(X))
    parity["ComponentsGaussianNBRoutedProba"](routed.predict_proba(X)[1])

    var routed_chain = ClassifierChain(
        clone(list_bayes.estimator), chain_method="predict_proba", cv=3,
    )
    _ = routed_chain.fit(table, binary.astype[DType.int64](), metadata=metadata)
    parity["ComponentsGaussianNBChainRoutedCVProba"](routed_chain.predict_proba(X))
    var nested_classifier = clone(routed)
    fit_from_parent(nested_classifier, X, integer_targets, metadata)
    parity["ComponentsGaussianNBParentProba"](nested_classifier.predict_proba(X)[1])
    var nested_chain = clone(routed_chain)
    fit_from_parent(nested_chain, X, binary.astype[DType.int64](), metadata)
    parity["ComponentsGaussianNBChainParentProba"](nested_chain.predict_proba(X))

    var incremental = clone(list_bayes)
    var first_X = nm.zeros[DType.float64](Shape(6, 1))
    var second_X = first_X.copy()
    var first_y = nm.zeros[DType.int64](Shape(6, 2))
    var second_y = first_y.copy()
    for i in range(6):
        first_X.unsafe_set(i, X.unsafe_get(i))
        second_X.unsafe_set(i, X.unsafe_get(6 + i))
        for j in range(2):
            first_y.unsafe_set(2 * i + j, integer_targets.item(i, j))
            second_y.unsafe_set(2 * i + j, integer_targets.item(6 + i, j))
    var class_metadata = Dict[String, List[NDArray[DType.int64]]]()
    with assert_raises(contains="first partial_fit requires classes"):
        _ = incremental.partial_fit(first_X, first_y, classes_metadata=class_metadata)
    class_metadata["classes"] = list_bayes.classes_.copy()
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = incremental.partial_fit(first_X, first_y, classes_metadata=class_metadata)
    _ = incremental.estimator.set_partial_fit_request(classes=False)
    with assert_raises(contains="unexpected classes metadata keys"):
        _ = incremental.partial_fit(first_X, first_y, classes_metadata=class_metadata)
    _ = incremental.estimator.set_partial_fit_request(classes="batch_classes")
    with assert_raises(contains="unexpected classes metadata keys"):
        _ = incremental.partial_fit(first_X, first_y, classes_metadata=class_metadata)
    class_metadata["batch_classes"] = list_bayes.classes_.copy()
    with assert_raises(contains="unexpected classes metadata keys"):
        _ = incremental.partial_fit(first_X, first_y, classes_metadata=class_metadata)
    _ = class_metadata.pop("classes")
    class_metadata["batch_classes"] = List[NDArray[DType.int64]]()
    with assert_raises(contains="supply one class vector per output"):
        _ = incremental.partial_fit(first_X, first_y, classes_metadata=class_metadata)
    assert_equal(incremental.__sklearn_is_fitted__(), False)
    class_metadata["batch_classes"] = list_bayes.classes_.copy()
    _ = incremental.partial_fit(first_X, first_y, classes_metadata=class_metadata)
    assert_equal(incremental.classes_[0].shape, Shape(2))
    assert_equal(incremental.classes_[1].shape, Shape(3))
    assert_equal(incremental.classes_[0].item(1), 4)
    assert_equal(incremental.classes_[1].item(2), 19)
    var parent_child = clone(incremental)
    assert_equal(parent_child.__sklearn_is_fitted__(), False)
    classes_from_parent(parent_child, first_X, first_y, class_metadata)
    assert_equal(parent_child.classes_[1].item(2), 19)
    var classes_snapshot = incremental.get_partial_fit_classes_request()
    _ = incremental.estimator.set_partial_fit_request(classes=True)
    assert_equal(classes_snapshot.requested_name().value(), "batch_classes")
    assert_equal(incremental.get_partial_fit_classes_request().requested_name().value(), "classes")
    _ = incremental.partial_fit(
        second_X, second_y, classes_metadata=Dict[String, List[NDArray[DType.int64]]](),
    )
    parity["ComponentsGaussianNBListIncrementalLabels"](incremental.predict(X))
    parity["ComponentsGaussianNBListIncrementalProba"](incremental.predict_proba(X)[1])
    parity["ComponentsGaussianNBRoutedClassesFirstLabels"](
        incremental.classes_[0].reshape(Shape(1, 2)),
    )
    parity["ComponentsGaussianNBRoutedClassesSecondLabels"](
        incremental.classes_[1].reshape(Shape(1, 3)),
    )

    var weighted = MultiOutputClassifier(GaussianNB(), n_jobs=2)
    var first_weights = nm.array[DType.float64]([1, 2, 3, 1, 2, 3], [6])
    var second_weights = nm.array[DType.float64]([3, 0, 2, 2, 1, 1], [6])
    var first_table = ColumnTable(first_X, List[String](["time"]))
    var rank_two_weights = first_weights.reshape(Shape(6, 1))
    with assert_raises(contains="one value per sample"):
        _ = weighted.partial_fit(first_table, first_y, sample_weight=rank_two_weights)
    with assert_raises(contains="first partial_fit requires classes"):
        _ = weighted.partial_fit(first_table, first_y, sample_weight=first_weights)
    with assert_raises(contains="sample weights must contain a nonzero value"):
        _ = weighted.partial_fit(
            first_table, first_y, list_bayes.classes_.copy(),
            sample_weight=nm.zeros[DType.float64](Shape(6)),
        )
    assert_equal(weighted.__sklearn_is_fitted__(), False)
    assert_equal(Bool(weighted.feature_names_in_), False)
    _ = weighted.partial_fit(
        first_table, first_y, classes=list_bayes.classes_.copy(), sample_weight=first_weights,
    )
    assert_equal(weighted.feature_names_in_.value()[0], "time")
    assert_equal(weighted.estimators_[0].class_count_.item(0), 12.0)
    var nonfinite = second_weights.copy()
    nonfinite.unsafe_set(0, nan[DType.float64]())
    with assert_raises(contains="sample weights must be finite"):
        _ = weighted.partial_fit(second_X, second_y, sample_weight=nonfinite)
    assert_equal(weighted.estimators_[0].class_count_.item(1), 0.0)
    weighted_update(weighted, second_X, second_y, None, second_weights)
    assert_equal(weighted.estimators_[0].class_count_.item(1), 9.0)
    parity["ComponentsGaussianNBWeightedIncrementalLabels"](weighted.predict(table))
    parity["ComponentsGaussianNBWeightedIncrementalFirstProba"](weighted.predict_proba(table)[0])
    parity["ComponentsGaussianNBWeightedIncrementalSecondProba"](weighted.predict_proba(table)[1])
    with assert_raises(contains="NotFittedError"):
        _ = clone(weighted).predict(X)

    var routed_update = MultiOutputClassifier(GaussianNB(), n_jobs=2)
    var update_metadata = Dict[String, NDArray[DType.float64]]()
    update_metadata["sample_weight"] = first_weights.copy()
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = routed_update.partial_fit(
            first_table, first_y, list_bayes.classes_.copy(), metadata=update_metadata,
        )
    _ = routed_update.estimator.set_partial_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata keys"):
        _ = routed_update.partial_fit(
            first_table, first_y, list_bayes.classes_.copy(), metadata=update_metadata,
        )
    assert_equal(routed_update.__sklearn_is_fitted__(), False)
    assert_equal(Bool(routed_update.feature_names_in_), False)
    _ = routed_update.estimator.set_partial_fit_request(classes=True, sample_weight=True)
    var standard_classes = Dict[String, List[NDArray[DType.int64]]]()
    standard_classes["classes"] = list_bayes.classes_.copy()
    update_metadata["unexpected_weights"] = first_weights.copy()
    with assert_raises(contains="unexpected metadata keys"):
        _ = routed_update.partial_fit(
            first_table, first_y, classes_metadata=standard_classes, metadata=update_metadata,
        )
    assert_equal(routed_update.__sklearn_is_fitted__(), False)
    assert_equal(Bool(routed_update.feature_names_in_), False)
    _ = update_metadata.pop("unexpected_weights")
    _ = routed_update.partial_fit(
        first_table, first_y, classes_metadata=standard_classes, metadata=update_metadata,
    )
    assert_equal(routed_update.feature_names_in_.value()[0], "time")

    assert_equal(update_request(routed_update).value(), "sample_weight")
    var update_snapshot = routed_update.get_partial_fit_request()
    _ = routed_update.estimator.set_partial_fit_request(sample_weight="batch_weights")
    assert_equal(update_snapshot.requested_name().value(), "sample_weight")
    assert_equal(update_request(clone(routed_update)).value(), "batch_weights")
    with assert_raises(contains="unexpected metadata keys"):
        _ = routed_update.partial_fit(second_X, second_y, metadata=update_metadata)
    var signed_weights = nm.array[DType.float64]([3, 0, 2, -1, 2, 2], [6])
    update_metadata["batch_weights"] = signed_weights.copy()
    with assert_raises(contains="unexpected metadata keys"):
        _ = routed_update.partial_fit(second_X, second_y, metadata=update_metadata)
    assert_equal(routed_update.estimators_[0].class_count_.item(1), 0.0)
    update_metadata = Dict[String, NDArray[DType.float64]]()
    update_metadata["batch_weights"] = signed_weights^
    standard_classes["unexpected_classes"] = list_bayes.classes_.copy()
    with assert_raises(contains="unexpected classes metadata keys"):
        _ = routed_update.partial_fit(
            second_X, second_y, classes_metadata=standard_classes, metadata=update_metadata,
        )
    assert_equal(routed_update.estimators_[0].class_count_.item(1), 0.0)
    _ = routed_update.partial_fit(second_X, second_y, metadata=update_metadata)
    assert_equal(routed_update.estimators_[0].class_count_.item(1), 8.0)
    parity["ComponentsGaussianNBRoutedIncrementalLabels"](routed_update.predict(table))
    parity["ComponentsGaussianNBRoutedIncrementalFirstProba"](routed_update.predict_proba(table)[0])
    parity["ComponentsGaussianNBRoutedIncrementalSecondProba"](routed_update.predict_proba(table)[1])

    var list_chain = ClassifierChain(GaussianNB(), chain_method="predict_proba", cv=3)
    var integer_binary = binary.astype[DType.int64]()
    _ = list_chain.fit(table, integer_binary, cv=3)
    parity["ComponentsGaussianNBListChainCVLabels"](list_chain.predict(X))
    parity["ComponentsGaussianNBListChainCVProba"](list_chain.predict_proba(X))

    comptime LDA = LinearDiscriminantAnalysis[DType.float64, Float64]
    var lda = MultiOutputClassifier[LDA, DType.float64, DType.float64](LDA())
    _ = lda.fit(X, multiclass)
    parity["ComponentsLDAListLabels"](lda.predict(X))
    parity["ComponentsLDAListProba"](lda.predict_proba(X)[1])

    var dummy = MultiOutputClassifier(DummyClassifier())
    _ = dummy.fit(X, integer_targets, sample_weight=weights)
    assert_equal(dummy.estimators_[1].classes_[2] == Label(19), True)
    parity["ComponentsDummyWeightedLabels"](dummy.predict(X))
    parity["ComponentsDummyWeightedProba"](dummy.predict_proba(X)[1])
    var unfitted_dummy = clone(dummy)
    with assert_raises(contains="NotFittedError"):
        _ = unfitted_dummy.predict(X)

    # Adjacent integers beyond Float64's exact range must stay distinct.
    var wide_labels = nm.full[DType.int64](Shape(12, 1), Int64(9007199254740992))
    wide_labels.unsafe_set(0, Int64(9007199254740993))
    var constant_dummy = MultiOutputClassifier(
        DummyClassifier(strategy="constant", constant=Label(9007199254740993)),
    )
    _ = constant_dummy.fit(X, wide_labels)
    assert_equal(constant_dummy.classes_[0].size, 2)
    assert_equal(constant_dummy.predict(X).item(0, 0), Int64(9007199254740993))

    var dummy_chain = ClassifierChain[DummyClassifier[], DType.float64, DType.float64](
        DummyClassifier(), order=List[Int]([1, 0]), chain_method="predict_proba", cv=3,
    )
    _ = dummy_chain.fit(X, binary)
    assert_equal(dummy_chain.estimators_[0].classes_[1] == Label(11.0), True)
    parity["ComponentsDummyChainCVLabels"](dummy_chain.predict(X))
    parity["ComponentsDummyChainCVProba"](dummy_chain.predict_proba(X))
    parity["ComponentsDummyChainCVLogProba"](dummy_chain.predict_log_proba(X))

    comptime Dummy32 = DummyClassifier[False, DType.float32]
    var dummy32 = MultiOutputClassifier[Dummy32, DType.float32, DType.float32](Dummy32())
    var targets32 = multiclass.astype[DType.float32]()
    _ = dummy32.fit(X32, targets32, sample_weight=weights)
    parity["ComponentsDummy32WeightedLabels"](dummy32.predict(X32))
    parity["ComponentsDummy32WeightedProba"](dummy32.predict_proba(X32)[1])

    var svc = MultiOutputClassifier(SVC[Int](kernel="linear"))
    _ = svc.fit(X, integer_targets)
    parity["ComponentsSVCLabels"](svc.predict(X))
    var svc_chain = ClassifierChain(
        SVC[Int](kernel="linear"), chain_method="decision_function", cv=3,
    )
    _ = svc_chain.fit(X, integer_binary)
    parity["ComponentsSVCChainCVLabels"](svc_chain.predict(X))
    parity["ComponentsSVCChainCVDecision"](svc_chain.decision_function(table))
