"""Exercise the public scorer registry and its dense cross-validation composition."""
from named_classification_scoring import FixedPrediction

from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import DecisionFunction, Predictor, ProbabilityPredictor
from moxie.linear_model import LogisticRegression
from moxie.metrics import (
    ClassificationScorer, check_scoring, get_scorer, get_scorer_names,
    hamming_loss, zero_one_loss,
)
from moxie.model_selection import (
    DenseSupervisedAdapter,
    ErrorPolicy,
    IndexSplit,
    KFold,
    cross_val_score,
    cross_validate,
)
from numojo import Item, NDArray, Shape, Strides, array

comptime Estimator = LogisticRegression[]
comptime Labels = NDArray[DType.int64]
comptime Scorer = ClassificationScorer[Estimator]
comptime Adapter = DenseSupervisedAdapter[Estimator, Labels, S=Scorer]


def partition_names() -> List[String]:
    return [
        "adjusted_mutual_info_score", "adjusted_rand_score", "completeness_score",
        "fowlkes_mallows_score", "homogeneity_score", "mutual_info_score",
        "normalized_mutual_info_score", "rand_score", "v_measure_score",
    ]


@fieldwise_init
struct FixedProbabilities[Y: Movable, dtype: DType](ProbabilityPredictor):
    comptime Input = Int
    comptime Params = Int
    comptime Prediction = Self.Y
    comptime Probabilities = NDArray[Self.dtype]

    var probabilities: Optional[Self.Probabilities]

    def get_params(self, deep: Bool = True) raises -> Int:
        return 0

    def set_params[origin: MutOrigin, p_origin: ImmOrigin](
        ref[origin] self, ref[p_origin] params: Int,
    ) raises -> ref[self] Self:
        return self

    def __sklearn_clone__(self) -> Self:
        return Self(None)

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self.probabilities)

    def predict(self, X: Int) raises -> Self.Y:
        raise Error("probability scorers must not call predict")

    def predict_proba(self, X: Int) raises -> Self.Probabilities:
        if not self.__sklearn_is_fitted__():
            raise Error("NotFittedError: missing fitted probabilities")
        return self.probabilities.value().copy()


@fieldwise_init
struct FixedDecisions[with_probabilities: Bool, Y: Movable = Labels](
    Predictor, DecisionFunction, ProbabilityPredictor where with_probabilities,
):
    comptime Input = Int
    comptime Params = Int
    comptime Prediction = Self.Y
    comptime Decision = NDArray[DType.float32]
    comptime Probabilities = NDArray[DType.float32]

    var decisions: Optional[Self.Decision]
    var probabilities: Self.Probabilities

    def get_params(self, deep: Bool = True) raises -> Int:
        return 0

    def set_params[origin: MutOrigin, p_origin: ImmOrigin](
        ref[origin] self, ref[p_origin] params: Int,
    ) raises -> ref[self] Self:
        return self

    def __sklearn_clone__(self) -> Self:
        return Self(None, self.probabilities.copy())

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self.decisions)

    def predict(self, X: Int) raises -> Self.Prediction:
        raise Error("ranking scorers must not call predict")

    def decision_function(self, X: Int) raises -> Self.Decision:
        if not self.__sklearn_is_fitted__():
            raise Error("NotFittedError: missing fitted decisions")
        return self.decisions.value().copy()

    def predict_proba(self, X: Int) raises -> Self.Probabilities where Self.with_probabilities:
        return self.probabilities.copy()


def check_predictions() raises:
    comptime Binary = FixedPrediction[List[Int]]
    var binary = Binary(List[Int]([0, 1, 1, 0]))
    var truth: List[Int] = [0, 0, 1, 1]
    var backing = array[DType.float32]([4.0, 3.0, 2.0, 1.0], [4])
    var weights = backing.view_with_layout(Shape(4), Strides(-1), 3)
    var matrix = array[DType.int64]([1, 0, 1, 0, 0, 1, 1, 1], [4, 2])
    comptime Multilabel = FixedPrediction[Labels]
    var multilabel = Multilabel(array[DType.int64]([1, 0, 1, 1, 0, 1, 0, 1], [4, 2]))
    var partitions = partition_names()
    for name in get_scorer_names():
        print("name_" + name)
        if name in partitions or name in (
            "d2_absolute_error_score", "explained_variance", "neg_max_error",
            "neg_mean_absolute_error", "neg_mean_absolute_percentage_error",
            "neg_mean_gamma_deviance", "neg_mean_poisson_deviance", "neg_mean_squared_error",
            "neg_mean_squared_log_error", "neg_median_absolute_error",
            "neg_root_mean_squared_error", "neg_root_mean_squared_log_error", "r2",
        ):
            continue
        if name in ("positive_likelihood_ratio", "neg_negative_likelihood_ratio"):
            var scorer = check_scoring(binary, scoring=name)
            print("binary_" + name, scorer.score(binary, 0, truth, None))
            var perfect = Binary(truth.copy())
            print("perfect_" + name, scorer.score(perfect, 0, truth, None))
            with assert_raises(contains="does not accept sample_weight"):
                _ = get_scorer[Binary, DType.float32](name).score(binary, 0, truth, weights.view())
            with assert_raises(contains="NotFittedError"):
                _ = scorer.score(Binary(None), 0, truth, None)
            continue
        if name in ("neg_log_loss", "d2_log_loss_score", "neg_brier_score", "d2_brier_score") or name.startswith("roc_auc_"):
            with assert_raises(contains="requires predict_proba"):
                _ = get_scorer[Binary](name)
            continue
        if name in ("average_precision", "roc_auc", "top_k_accuracy"):
            with assert_raises(contains="requires decision_function or predict_proba"):
                _ = get_scorer[Binary](name)
            continue
        var binary_scorer = get_scorer[Binary, DType.float32](name)
        var multilabel_scorer = get_scorer[Multilabel](name)
        if name.endswith("_samples"):
            with assert_raises(contains="samples averaging requires multilabel targets"):
                _ = binary_scorer.score(binary, 0, truth, None)
            print("multilabel_" + name, multilabel_scorer.score(multilabel, 0, matrix, None))
        else:
            print("binary_" + name, binary_scorer.score(binary, 0, truth, weights.view()))

    comptime Text = FixedPrediction[List[String]]
    var text = Text(List[String](["cat", "dog", "dog", "cat"]))
    var text_truth: List[String] = ["cat", "cat", "dog", "dog"]
    var macro = get_scorer[Text]("f1_macro")
    print("string_f1_macro", macro.score(text, 0, text_truth, None))
    var matthews = get_scorer[Text]("matthews_corrcoef")
    print("string_matthews_corrcoef", matthews.score(text, 0, text_truth, None))
    with assert_raises(contains="pos_label"):
        _ = get_scorer[Text]("f1").score(text, 0, text_truth, None)
    with assert_raises(contains="binary or multiclass targets"):
        _ = get_scorer[Multilabel]("matthews_corrcoef").score(multilabel, 0, matrix, None)

    var integer_y = array[DType.int64]([2, -1, 3, 0], [4])
    var integer_model = Multilabel(array[DType.int64]([3, -1, 4, 1], [4]))
    var integer_scorer = get_scorer[Multilabel, DType.float32]("neg_mean_squared_error")
    print("int64_neg_mean_squared_error", integer_scorer.score(integer_model, 0, integer_y, weights.view()))
    with assert_raises(contains="dense regression targets"):
        _ = get_scorer[Text]("r2").score(text, 0, text_truth, None)

    print("default_accuracy", ClassificationScorer[Binary]().score(binary, 0, truth, None))
    for invalid in ["", "unknown", "Accuracy", "f1_binary", "precision_macro_extra"]:
        with assert_raises(contains="unknown scorer"):
            _ = get_scorer[Binary](invalid)
    with assert_raises(contains="NotFittedError"):
        _ = get_scorer[Binary]("accuracy").score(Binary(None), 0, truth, None)


def check_boolean_predictions() raises:
    comptime BoolLabels = NDArray[DType.bool]
    comptime Model = FixedPrediction[BoolLabels]
    var backing = array[DType.bool]([True, True, False, False, False, False], [6])
    var truth = backing.view_with_layout(Shape(6), Strides(-1), 5)
    var model = Model(array[DType.bool]([False, True, False, False, False, True], [6, 1]))
    var weights = array[DType.float64]([1.0, 4.0, 2.0, 3.0, 5.0, 2.0], [6])
    for name in [
        "accuracy", "balanced_accuracy", "f1", "precision", "recall", "jaccard",
        "matthews_corrcoef", "positive_likelihood_ratio", "neg_negative_likelihood_ratio",
    ]:
        var scorer = check_scoring(model, scoring=name)
        if name in ("positive_likelihood_ratio", "neg_negative_likelihood_ratio"):
            print("bool_" + name, scorer.score(model, 0, truth, None))
        else:
            print("bool_" + name, scorer.score(model, 0, truth, weights.view()))

    var matrix = array[DType.bool](
        [True, False, False, True, True, True, False, True], [4, 2],
    )
    var predicted = array[DType.bool](
        [True, True, False, True, True, False, False, False], [4, 2],
    )
    var multilabel = Model(predicted.view())
    var sample_weights = weights.view_with_layout(Shape(4), Strides(1), 0)
    for name in ["accuracy", "f1_samples", "precision_micro", "recall_weighted", "jaccard_samples"]:
        var scorer = get_scorer[Model](name)
        print("bool_multilabel_" + name, scorer.score(multilabel, 0, matrix, sample_weights.view()))
    print(
        "bool_multilabel_hamming_loss",
        hamming_loss(matrix, predicted, sample_weight=sample_weights.view()),
    )
    print(
        "bool_multilabel_zero_one_loss",
        zero_one_loss(matrix, predicted, sample_weight=sample_weights.view()),
    )
    with assert_raises(contains="binary averaging"):
        _ = get_scorer[Model]("f1").score(multilabel, 0, matrix, None)
    with assert_raises(contains="inconsistent"):
        _ = get_scorer[Model]("accuracy").score(model, 0, array[DType.bool]([True], [1]), None)


def check_partition_scores() raises:
    comptime Model = FixedPrediction[List[Float64]]
    var truth: List[Float64] = [-4, 7, 13, 7, 7, 7]
    var assignments: List[Float64] = [8, 20, 8, 20, 20, 8]
    var model = Model(assignments^)
    comptime Text = FixedPrediction[List[String]]
    var words: List[String] = ["ant", "elm", "zebra", "elm", "elm", "elm"]
    var text = Text(List[String](["one", "two", "one", "two", "two", "one"]))
    var weights = array[DType.float64]([1, 2, 3, 4, 5, 6], [6])
    var matrix = array[DType.int64]([1, 0, 0, 1], [2, 2])
    comptime Matrix = FixedPrediction[Labels]
    var multilabel = Matrix(matrix.copy())
    for name in partition_names():
        var scorer = check_scoring(model, scoring=name)
        print("partition_" + name, scorer.score(model, 0, truth, None))
        print("partition_strings_" + name, get_scorer[Text](name).score(text, 0, words, None))
        with assert_raises(contains="does not accept sample_weight"):
            _ = scorer.score(model, 0, truth, weights.view())
        with assert_raises(contains="ValueError:"):
            _ = scorer.score(model, 0, [7.0], None)
        with assert_raises(contains="cluster labels must be rank one"):
            _ = get_scorer[Matrix](name).score(multilabel, 0, matrix, None)
        with assert_raises(contains="NotFittedError"):
            _ = scorer.score(Model(None), 0, truth, None)


def check_probabilities() raises:
    comptime Binary = FixedProbabilities[List[String], DType.float32]
    var backing = array[DType.float32]([1, 2, 3, 4], [4])
    var weights = backing.view_with_layout(Shape(4), Strides(-1), 3)
    var response_backing = array[DType.float32](
        [0.625, 0.375, 0.1875, 0.8125, 0.25, 0.75, 0.875, 0.125], [4, 2],
    )
    var binary = Binary(response_backing.view_with_layout(Shape(4, 2), Strides(-2, 1), 6))
    var truth: List[String] = ["ant", "ant", "zebra", "zebra"]
    var names: List[String] = ["neg_log_loss", "d2_log_loss_score"]
    var brier_names: List[String] = ["neg_brier_score", "d2_brier_score"]
    for name in names:
        var scorer = get_scorer[Binary, DType.float32](name)
        print("probability_binary_" + name, scorer.score(binary, 0, truth, weights.view()))
        with assert_raises(contains="at least two class labels"):
            _ = scorer.score(binary, 0, ["ant", "ant", "ant", "ant"], None)
        with assert_raises(contains="NotFittedError"):
            _ = scorer.score(binary.__sklearn_clone__(), 0, truth, None)
        with assert_raises(contains="at least two columns"):
            _ = scorer.score(Binary(NDArray[DType.float32](Shape(4, 1))), 0, truth, None)

    comptime NumericBinary = FixedProbabilities[List[Int], DType.float32]
    var numeric = NumericBinary(binary.probabilities.value().view())
    for name in brier_names:
        var scorer = get_scorer[NumericBinary, DType.float32](name)
        print("probability_binary_" + name, scorer.score(numeric, 0, [0, 0, 1, 1], weights.view()))
        with assert_raises(contains="pos_label"):
            _ = get_scorer[Binary](name).score(binary, 0, truth, None)
        with assert_raises(contains="NotFittedError"):
            _ = scorer.score(numeric.__sklearn_clone__(), 0, [0, 0, 1, 1], None)
        names.append(name.copy())

    comptime Multiclass = FixedProbabilities[Labels, DType.float64]
    var multiclass = Multiclass(array[DType.float64](
        [0.75, 0.125, 0.125, 0.25, 0.25, 0.5, 0.125, 0.125, 0.75, 0.25, 0.5, 0.25],
        [4, 3],
    ))
    var labels = array[DType.int64]([-4, 7, 13, 7], [4])
    var scores = check_scoring(multiclass, scoring=names).score(multiclass, 0, labels, None)
    for name in names:
        print("probability_multiclass_" + name, scores[name])

    var multilabel = Multiclass(array[DType.float64](
        [0.8, 0.2, 0.7, 0.3, 0.4, 0.6, 0.2, 0.8], [4, 2],
    ))
    var indicators = array[DType.int64]([1, 0, 0, 1, 1, 1, 0, 1], [4, 2])
    for name in names:
        print(
            "probability_multilabel_" + name,
            check_scoring(multilabel, scoring=name).score(multilabel, 0, indicators, None),
        )


def check_roc_auc() raises:
    var names: List[String] = [
        "roc_auc_ovo", "roc_auc_ovo_weighted", "roc_auc_ovr", "roc_auc_ovr_weighted",
    ]
    comptime Binary = FixedProbabilities[List[String], DType.float32]
    var binary = Binary(array[DType.float32](
        [0.875, 0.125, 0.25, 0.75, 0.1875, 0.8125, 0.625, 0.375], [4, 2],
    ))
    var binary_truth: List[String] = ["ant", "ant", "zebra", "zebra"]
    var binary_weights = array[DType.float32]([4, 3, 2, 1], [4])

    comptime Multiclass = FixedProbabilities[Labels, DType.float64]
    var multiclass = Multiclass(array[DType.float64](
        [0.5, 0.375, 0.125, 0.25, 0.25, 0.5, 0.75, 0.125, 0.125,
         0.25, 0.5, 0.25, 0.25, 0.125, 0.625], [5, 3],
    ))
    var truths = array[DType.int64]([-4, 7, 13, 7, 7], [5])
    var absent_class = array[DType.int64]([-4, 7, 7, 7, 7], [5])
    var weights = array[DType.float64]([1, 2, 3, 4, 5], [5])
    var scores = check_scoring(multiclass, scoring=names).score(multiclass, 0, truths, None)

    var multilabel = Multiclass(array[DType.float64](
        [0.8, 0.2, 0.7, 0.3, 0.4, 0.6, 0.2, 0.8], [4, 2],
    ))
    var indicators = array[DType.int64]([1, 0, 0, 1, 1, 1, 0, 1], [4, 2])
    for name in names:
        var binary_scorer = get_scorer[Binary, DType.float32](name)
        print("roc_binary_" + name, binary_scorer.score(binary, 0, binary_truth, binary_weights.view()))
        print("roc_multiclass_" + name, scores[name])
        var scorer = get_scorer[Multiclass](name)
        print("roc_multilabel_" + name, scorer.score(multilabel, 0, indicators, None))
        with assert_raises(contains="one column per class"):
            _ = scorer.score(multiclass, 0, absent_class, None)
        if name.startswith("roc_auc_ovo"):
            with assert_raises(contains="sample_weight is unsupported"):
                _ = scorer.score(multiclass, 0, truths, weights.view())
        else:
            print("roc_weighted_" + name, scorer.score(multiclass, 0, truths, weights.view()))


def check_decision_ranking() raises:
    var labels = array[DType.int64]([-4, -4, 7, 7], [4])
    var weights = array[DType.float64]([4, 3, 2, 1], [4])
    var backing = array[DType.float32]([-1, 3, 2, -3], [4])
    var margins = backing.view_with_layout(Shape(4), Strides(-1), 3)
    var probabilities = array[DType.float32](
        [0.9, 0.1, 0.8, 0.2, 0.2, 0.8, 0.1, 0.9], [4, 2],
    )
    comptime DecisionOnly = FixedDecisions[False]
    comptime Both = FixedDecisions[True]
    var both = Both(margins.view(), probabilities.copy())
    var only = DecisionOnly(margins.view(), probabilities.copy())
    var scorer = get_scorer[Both]("roc_auc")
    print("decision_preferred_roc_auc", scorer.score(both, 0, labels, weights.view()))
    print(
        "decision_only_roc_auc",
        check_scoring(only, scoring="roc_auc").score(only, 0, labels, weights.view()),
    )
    with assert_raises(contains="NotFittedError"):
        _ = scorer.score(both.__sklearn_clone__(), 0, labels, None)
    with assert_raises(contains="requires predict_proba"):
        _ = get_scorer[DecisionOnly]("roc_auc_ovr")
    var probability_only = FixedProbabilities[List[String], DType.float32](probabilities^)
    print(
        "probability_fallback_roc_auc",
        get_scorer[type_of(probability_only)]("roc_auc").score(
            probability_only, 0, ["ant", "ant", "zebra", "zebra"], weights.view(),
        ),
    )

    var positives_first = array[DType.int64]([1, 1, 7, 7], [4])
    var positives_second = array[DType.int64]([-4, -4, 1, 1], [4])
    var ap = check_scoring(both, scoring="average_precision")
    print("ap_decision_first_class", ap.score(both, 0, positives_first, weights.view()))
    print("ap_decision_second_class", ap.score(both, 0, positives_second, weights.view()))
    with assert_raises(contains="NotFittedError"):
        _ = ap.score(both.__sklearn_clone__(), 0, positives_first, None)
    with assert_raises(contains="requires positive label 1"):
        _ = ap.score(both, 0, labels, None)
    with assert_raises(contains="requires two fitted or observed binary classes"):
        _ = ap.score(both, 0, array[DType.int64]([7, 7, 7, 7], [4]), None)
    with assert_raises(contains="requires numeric positive label 1"):
        _ = get_scorer[type_of(probability_only)]("average_precision").score(
            probability_only, 0, ["ant", "ant", "zebra", "zebra"], None,
        )

    var numeric_proba = FixedProbabilities[List[Int], DType.float32](both.probabilities.copy())
    print(
        "ap_probability_first_class",
        get_scorer[type_of(numeric_proba)]("average_precision").score(
            numeric_proba, 0, [1, 1, 7, 7], weights.view(),
        ),
    )

    var indicators = array[DType.int64]([1, 0, 0, 1, 1, 1, 0, 1], [4, 2])
    var output_scores = array[DType.float32]([3, -1, 2, 1, 1, 2, -1, 3], [4, 2])
    var multilabel = DecisionOnly(output_scores^, NDArray[DType.float32](Shape(0, 2)))
    print(
        "decision_multilabel_roc_auc",
        get_scorer[DecisionOnly]("roc_auc").score(multilabel, 0, indicators, weights.view()),
    )

    print(
        "ap_multilabel_decision",
        get_scorer[DecisionOnly]("average_precision").score(multilabel, 0, indicators, weights.view()),
    )
    var multilabel_proba = FixedProbabilities[Labels, DType.float32](both.probabilities.copy())
    print(
        "ap_multilabel_probability",
        get_scorer[type_of(multilabel_proba)]("average_precision").score(
            multilabel_proba, 0, indicators, weights.view(),
        ),
    )

    var multiclass = array[DType.int64]([-4, 7, 13, 7], [4])
    var scores = array[DType.float32](
        [3, 3, 3, -4, 2, 1, 2, 0, -1, 0, 0, -4], [4, 3],
    )
    var ranker = DecisionOnly(scores^, NDArray[DType.float32](Shape(0, 2)))
    print(
        "ap_multiclass_decision",
        get_scorer[DecisionOnly]("average_precision").score(ranker, 0, multiclass, weights.view()),
    )
    var top_k = check_scoring(ranker, scoring="top_k_accuracy")
    print("decision_top_k_accuracy", top_k.score(ranker, 0, multiclass, weights.view()))
    with assert_raises(contains="specify multi_class"):
        _ = get_scorer[DecisionOnly]("roc_auc").score(ranker, 0, multiclass, None)
    with assert_raises(contains="a vector or a one-column matrix"):
        _ = top_k.score(ranker, 0, labels, None)
    print("binary_top_k_accuracy", top_k.score(only, 0, labels, weights.view()))

    comptime ProbabilityOnly = FixedProbabilities[Labels, DType.float64]
    var proba_ranker = ProbabilityOnly(array[DType.float64](
        [0.5, 0.25, 0.25, 0.125, 0.5, 0.375, 0.375, 0.5, 0.125, 0.125, 0.25, 0.625],
        [4, 3],
    ))
    print(
        "probability_fallback_top_k_accuracy",
        get_scorer[ProbabilityOnly]("top_k_accuracy").score(proba_ranker, 0, multiclass, weights.view()),
    )
    var strings = FixedProbabilities[List[String], DType.float64](proba_ranker.probabilities.value().copy())
    print(
        "ap_multiclass_strings",
        get_scorer[type_of(strings)]("average_precision").score(
            strings, 0, ["ant", "elm", "zebra", "elm"], weights.view(),
        ),
    )


def check_cv() raises:
    var X = array[DType.float64]([0, 1, 7, 8, 2, 3, 6, 9, 0.5, 2.5, 7.5, 9.5], [12, 1])
    var y = array[DType.int64]([0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1], [12])
    var weights = array[DType.float64]([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [12])
    var names: List[String] = [
        "accuracy", "balanced_accuracy", "f1_weighted", "jaccard_weighted",
        "matthews_corrcoef", "neg_log_loss", "d2_log_loss_score", "roc_auc_ovo", "roc_auc_ovr_weighted",
        "average_precision", "roc_auc", "neg_brier_score", "d2_brier_score",
    ]
    var scorers = List[Scorer]()
    for name in names:
        scorers.append(get_scorer[Estimator](name))
    var estimator = Estimator()
    var adapter = Adapter(scoring=scorers[0].copy())
    var folds = List[IndexSplit]()
    var cursor = KFold(3).split(y.shape[0])
    while True:
        var fold = cursor.next()
        if not fold:
            break
        folds.append(fold.take())
    var result = cross_validate[Adapter](
        estimator, X, y, adapter, scorers, names, folds, None, weights.view(),
        error_score=ErrorPolicy(True, 0.0),
    )
    assert_false(estimator.__sklearn_is_fitted__())
    for metric in range(len(names)):
        ref scores = result.scores.test_scores
        print("cv_" + names[metric], scores[Item(0, 0, metric)],
              scores[Item(0, 1, metric)], scores[Item(0, 2, metric)])
        if names[metric] in ("neg_brier_score", "d2_brier_score"):
            var named = cross_val_score[Adapter](
                estimator, X, y, adapter, scoring=names[metric], cv=KFold(3),
                fit_metadata=None, score_metadata=weights.view(),
                error_score=ErrorPolicy(True, 0.0),
            )
            for fold in range(3):
                assert_equal(named[Item(fold)], scores[Item(0, fold, metric)])


def check_likelihood_cv() raises:
    var X = array[DType.float64](
        [0, 1, 8, 1, 7, 8, 0, 1, 8, 1, 7, 8, 0, 1, 8, 1, 7, 8], [18, 1],
    )
    var y = array[DType.int64]([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1], [18])
    var estimator = Estimator()
    var adapter = Adapter(scoring=Scorer())
    for name in ["positive_likelihood_ratio", "neg_negative_likelihood_ratio"]:
        var scores = cross_val_score[Adapter](
            estimator, X, y, adapter, scoring=name, cv=KFold(3),
            error_score=ErrorPolicy(True, 0.0),
        )
        print("cv_" + name, scores[Item(0)], scores[Item(1)], scores[Item(2)])
    assert_false(estimator.__sklearn_is_fitted__())


def check_multiclass_cv() raises:
    var X = array[DType.float64]([0, 2, 4, 3, 1, 2, 3, 5, 0, 1, 3, 4], [12, 1])
    var y = array[DType.int64]([-4, 7, 13, 7, -4, 7, 13, 13, -4, 7, 13, 7], [12])
    var weights = array[DType.float64]([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [12])
    var estimator = Estimator()
    var names: List[String] = ["average_precision", "roc_auc_ovr", "roc_auc_ovr_weighted", "top_k_accuracy"]
    var scorers = check_scoring(estimator, scoring=names)
    var adapter = Adapter(scoring=get_scorer[Estimator]("roc_auc_ovr"))
    var result = cross_validate[Adapter](
        estimator, X, y, adapter, scorers=scorers.scorers(),
        metric_names=scorers.metric_names(), cv=KFold(3), fit_metadata=None,
        score_metadata=weights^, error_score=ErrorPolicy(True, 0.0),
    )
    ref scores = result.scores.test_scores
    for metric in range(len(result.scores.metric_names)):
        print("cv_multiclass_" + result.scores.metric_names[metric], scores[Item(0, 0, metric)],
              scores[Item(0, 1, metric)], scores[Item(0, 2, metric)])


def check_partition_cv() raises:
    var X = array[DType.float64]([0, 2, 4, 3, 1, 2, 3, 5, 0, 1, 3, 4], [12, 1])
    var y = array[DType.int64]([-4, 7, 13, 7, -4, 7, 13, 13, -4, 7, 13, 7], [12])
    var estimator = Estimator()
    var adapter = Adapter(scoring=Scorer())
    var names = partition_names()
    var result = cross_validate[Adapter](
        estimator, X, y, adapter, cv=KFold(3), scoring=names,
        error_score=ErrorPolicy(True, 0.0),
    )
    assert_equal(result.scores.metric_names, names)
    for metric in range(len(names)):
        var scores = cross_val_score[Adapter](
            estimator, X, y, adapter, scoring=names[metric], cv=KFold(3),
            error_score=ErrorPolicy(True, 0.0),
        )
        for fold in range(3):
            assert_equal(scores[Item(fold)], result.scores.test_scores[Item(0, fold, metric)])
        print("cv_partition_" + names[metric], scores[Item(0)], scores[Item(1)], scores[Item(2)])
    assert_false(estimator.__sklearn_is_fitted__())


def check_average_precision_fitted_classes() raises:
    var X = array[DType.float64]([0, 1, 7, 8], [4, 1])
    var y = array[DType.int64]([1, 1, 2, 2], [4])
    var estimator = Estimator()
    _ = estimator.fit(X, y)
    var ap = check_scoring(estimator, scoring="average_precision")
    print("ap_fitted_first_class", ap.score(estimator, X, y, None))
    var fold = array[DType.int64]([2, 2, 2, 2], [4])
    print("ap_fitted_no_positives", ap.score(estimator, X, fold, None))
    var other = Estimator()
    _ = other.fit(X, array[DType.int64]([2, 2, 3, 3], [4]))
    with assert_raises(contains="requires positive label 1"):
        _ = ap.score(other, X, fold, None)


def check_boolean_responses() raises:
    comptime BooleanLabels = NDArray[DType.bool]
    comptime ProbabilityModel = FixedProbabilities[BooleanLabels, DType.float64]
    comptime DecisionModel = FixedDecisions[False, BooleanLabels]
    var backing = array[DType.bool]([True, False, True, False], [4])
    var truth = backing.view_with_layout(Shape(4, 1), Strides(-1, 1), 3)
    var probabilities = array[DType.float64](
        [0.875, 0.125, 0.625, 0.375, 0.125, 0.875, 0.25, 0.75], [4, 2],
    )
    var weights = array[DType.float64]([4, 3, 2, 1], [4])
    var binary = ProbabilityModel(probabilities.view())
    var names: List[String] = [
        "neg_log_loss", "d2_log_loss_score", "neg_brier_score", "d2_brier_score",
        "roc_auc", "roc_auc_ovo", "roc_auc_ovo_weighted", "roc_auc_ovr",
        "roc_auc_ovr_weighted", "average_precision",
    ]
    for name in names:
        var scorer = get_scorer[ProbabilityModel](name)
        print("bool_probability_" + name, scorer.score(binary, 0, truth, weights.view()))

    var indicators = array[DType.bool](
        [True, False, False, True, True, True, False, True], [4, 2],
    )
    for name in names:
        var scorer = get_scorer[ProbabilityModel](name)
        print("bool_indicator_" + name, scorer.score(binary, 0, indicators, weights.view()))

    var decisions = DecisionModel(
        array[DType.float32]([-3, 2, 3, -1], [4]), NDArray[DType.float32](Shape(0, 2)),
    )
    for name in ["roc_auc", "average_precision", "top_k_accuracy"]:
        var scorer = get_scorer[DecisionModel](name)
        print("bool_decision_" + name, scorer.score(decisions, 0, truth, weights.view()))

    comptime BooleanList = List[Scalar[DType.bool]]
    comptime ListModel = FixedProbabilities[BooleanList, DType.float64]
    var list_model = ListModel(probabilities.view())
    var labels: BooleanList = [False, True, False, True]
    for name in ["neg_log_loss", "average_precision"]:
        var scorer = get_scorer[ListModel](name)
        print("bool_list_response_" + name, scorer.score(list_model, 0, labels, weights.view()))

    with assert_raises(contains="inconsistent numbers of samples"):
        _ = get_scorer[ProbabilityModel]("neg_log_loss").score(
            binary, 0, array[DType.bool]([False, True], [2]), None,
        )
    with assert_raises(contains="expected rank-two multilabel targets and scores"):
        _ = get_scorer[DecisionModel]("roc_auc").score(decisions, 0, indicators, None)


def main() raises:
    check_predictions()
    check_boolean_predictions()
    check_partition_scores()
    check_probabilities()
    check_roc_auc()
    check_decision_ranking()
    check_cv()
    check_likelihood_cv()
    check_multiclass_cv()
    check_partition_cv()
    check_average_precision_fitted_classes()
    check_boolean_responses()
