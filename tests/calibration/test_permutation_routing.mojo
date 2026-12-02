# SPDX-License-Identifier: BSD-3-Clause
"""Route independent calibration, classifier, and scoring weights in permutation tests."""

from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_false, assert_raises
from moxie.utils.multiclass import StringTarget
from moxie.calibration import (
    CalibratedClassifierCV, CalibratedCVAdapter, CalibratedNumericCVAdapter,
    CalibratedStringClassifierCV, CalibratedStringCVAdapter, adapt_classifier,
    make_numeric_calibrator,
)
from moxie.model_selection import (
    IndexArray, IndexSplit, PermutationTestResult, SplitLabels, StratifiedKFold,
    permutation_test_score,
)
from moxie.naive_bayes import GaussianNB, NumericDomain, StringDomain

comptime Array = NDArray[DType.float64]


def print_result(result: PermutationTestResult) raises:
    print(result.score)
    for i in range(result.permutation_scores.size):
        print(result.permutation_scores[Item(i)])
    print(result.pvalue)


def numeric_split_target(y: IndexArray) raises -> IndexArray:
    return SplitLabels(y).class_codes()


def main() raises:
    var n = 60
    var X = Array(Shape(n, 2))
    var y = Array(Shape(n))
    var numeric_y = IndexArray(Shape(n))
    var string_y = List[String](capacity=n)
    var groups = IndexArray(Shape(n))
    var calibration = Array(Shape(n))
    var training = Array(Shape(n))
    var scoring = Array(Shape(n))
    var names: List[String] = ["éland", "ant", "yak"]
    for i in range(n):
        var label = i % 3
        X[Item(i, 0)] = Float64(2 * label + i % 7)
        X[Item(i, 1)] = Float64(i % 5 - label)
        y[Item(i)] = Float64(5 * label - 7)
        numeric_y[Item(i)] = Int64((1 << 54) + label)
        string_y.append(names[label])
        groups[Item(i)] = Int64(i % 4)
        calibration[Item(i)] = Float64(1 + (i * 5) % 11)
        training[Item(i)] = Float64(1 + (i * 2) % 7)
        scoring[Item(i)] = Float64(1 + (i * 7) % 13)
    var fit_weights = {"sample_weight": calibration^, "training_weight": training^}
    var all_weights = fit_weights.copy()
    all_weights["scoring_weight"] = scoring^

    var base = GaussianNB()
    _ = base.set_fit_request(sample_weight="training_weight")
    var model = CalibratedClassifierCV(adapt_classifier(base^), cv=2)
    _ = model.set_fit_request(sample_weight=True).set_score_request(sample_weight="scoring_weight")
    var adapter = CalibratedCVAdapter(model)
    comptime Adapter = type_of(adapter)
    var default_result = permutation_test_score[Adapter](
        model, X, y, adapter, metadata=all_weights, n_permutations=7, random_state=42,
    )
    print_result(default_result)
    assert_false(model.__sklearn_is_fitted__())

    var invalid = all_weights.copy()
    invalid["unknown_weight"] = all_weights["scoring_weight"].copy()
    with assert_raises(contains="unexpected metadata: unknown_weight"):
        _ = permutation_test_score[Adapter](model, X, y, adapter, metadata=invalid)
    invalid = all_weights.copy()
    invalid["scoring_weight"] = Array(Shape(n - 1))
    with assert_raises(contains="inconsistent cross-validation sample weights for scoring_weight"):
        _ = permutation_test_score[Adapter](model, X, y, adapter, metadata=invalid)
    _ = model.set_fit_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = permutation_test_score[Adapter](model, X, y, adapter, metadata=all_weights)

    var X32 = X.astype[DType.float32]()
    var labels = StringTarget(string_y)
    var string_base = GaussianNB[StringDomain]()
    _ = string_base.set_fit_request(sample_weight="training_weight")
    var string_model = CalibratedStringClassifierCV(string_base^, cv=2)
    _ = string_model.set_fit_request(sample_weight=True).set_score_request(sample_weight="unused_weight")
    var string_adapter = CalibratedStringCVAdapter(string_model, X32)
    comptime StringAdapter = type_of(string_adapter)
    var scorer = string_adapter.default_scorer()
    _ = scorer.set_score_request(sample_weight="scoring_weight")
    var folds: Optional[List[IndexSplit]] = string_adapter.default_cv(X32, labels)
    print_result(permutation_test_score[StringAdapter](
        string_model, X32, labels, string_adapter, cv=folds, scoring=scorer.copy(),
        metadata=all_weights, n_permutations=7, random_state=42,
    ))

    var grouped = permutation_test_score[StringAdapter](
        string_model, X32, labels, string_adapter, cv=folds, scoring=scorer.copy(),
        metadata=all_weights, groups=SplitLabels(groups), n_permutations=7, random_state=42,
    )
    var explicit = permutation_test_score[StringAdapter](
        string_model, X32, labels, string_adapter, cv=folds, scoring=scorer^,
        fit_metadata=fit_weights,
        score_metadata={"scoring_weight": all_weights["scoring_weight"].copy()},
        groups=SplitLabels(groups), n_permutations=7, random_state=42,
    )
    assert_equal(grouped.score, explicit.score)
    assert_equal(grouped.pvalue, explicit.pvalue)
    for i in range(grouped.permutation_scores.size):
        assert_equal(grouped.permutation_scores[Item(i)], explicit.permutation_scores[Item(i)])

    var numeric_base = GaussianNB[NumericDomain[DType.int64]]()
    _ = numeric_base.set_fit_request(sample_weight="training_weight")
    var numeric_model = make_numeric_calibrator(numeric_base^, cv=2)
    _ = numeric_model.set_fit_request(sample_weight=True).set_score_request(sample_weight="scoring_weight")
    var numeric_adapter = CalibratedNumericCVAdapter(numeric_model)
    comptime NumericAdapter = type_of(numeric_adapter)
    print_result(permutation_test_score[NumericAdapter](
        numeric_model, X, numeric_y, numeric_adapter,
        cv=StratifiedKFold(3, shuffle=True, random_state=17),
        split_target=numeric_split_target, metadata=all_weights,
        n_permutations=7, random_state=42,
    ))
