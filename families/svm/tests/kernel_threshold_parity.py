"""Compare native fixed thresholds for SVC and NuSVC with pinned sklearn."""

import ast
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from sklearn import config_context
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import _classification, _ranking, _regression, _scorer, get_scorer
from sklearn.model_selection import (
    FixedThresholdClassifier,
    TunedThresholdClassifierCV,
    _classification_threshold,
)
from sklearn.svm import LinearSVC, NuSVC, SVC, _base, _classes

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parents[2] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def main(executable):
    assert subprocess.check_output(
        ["git", "-C", REFERENCE, "rev-parse", "HEAD"], text=True
    ).strip() == REVISION
    for module in (_classification_threshold, _classification, _ranking, _regression, _scorer, _base, _classes):
        source = Path(*module.__name__.split(".")).with_suffix(".py")
        expected = subprocess.check_output(["git", "-C", REFERENCE, "show", f"{REVISION}:{source}"])
        assert Path(module.__file__).read_bytes() == expected, module.__file__

    X = np.array([-4, -3, -2, -0.25, 0.25, 2, 3, 4]).reshape(-1, 1)
    query = np.array([-3, -1, 0, 1, 3]).reshape(-1, 1)
    y = np.repeat([-3, 7], 4)
    truth = np.array([-3, -3, -3, 7, 7])
    weights = np.array([1, 3, 2, 5, 1])
    names = {"svc", "nu-svc", "linear-svc"}
    output = subprocess.check_output([executable], text=True)
    actual = {}
    for line in output.splitlines():
        key, _, value = line.partition(" ")
        if any(key.startswith(name + "-") for name in names):
            actual[key] = ast.literal_eval(value)

    cases = [
        ("svc", FixedThresholdClassifier(
            SVC(kernel="linear", tol=1e-9), threshold=0.6,
            pos_label=-3, response_method="decision_function",
        ), y.astype(np.float64)),
        ("nu-svc", FixedThresholdClassifier(
            NuSVC(kernel="linear", nu=0.5, probability=True, random_state=23, tol=1e-9),
            threshold=0.8,
        ), y),
    ]
    for name, model, labels in cases:
        model.fit(X, labels)
        prediction = model.predict(query)
        assert np.any(prediction != model.estimator_.predict(query)), name
        np.testing.assert_array_equal(actual[f"{name}-classes"], model.classes_)
        assert actual[f"{name}-features"] == model.n_features_in_
        np.testing.assert_array_equal(actual[f"{name}-labels"], prediction)
        np.testing.assert_allclose(
            actual[f"{name}-score"], model.score(query, truth, sample_weight=weights),
            rtol=0, atol=1e-15,
        )

    labels32 = np.repeat(np.array([-2_000_000_000, -1_999_999_999], dtype=np.int32), 4)
    truth32 = labels32[[0, 0, 0, 4, 4]]
    for name, child in (
        ("svc-int32", SVC(kernel="linear", tol=1e-9)),
        ("nu-svc-int32", NuSVC(kernel="linear", tol=1e-9)),
        ("linear-svc-int32", LinearSVC(dual=False, random_state=0, tol=1e-9)),
    ):
        model = FixedThresholdClassifier(
            child, threshold=0.6, pos_label=labels32[0], response_method="decision_function",
        ).fit(X, labels32)
        np.testing.assert_array_equal(actual[f"{name}-classes"], model.classes_)
        np.testing.assert_array_equal(actual[f"{name}-labels"], model.predict(query))
        np.testing.assert_allclose(
            actual[f"{name}-score"], model.score(query, truth32, sample_weight=weights),
            rtol=0, atol=1e-15,
        )

    tuned = TunedThresholdClassifierCV(
        LinearSVC(dual=False, random_state=0, tol=1e-9),
        response_method="decision_function", cv=2, thresholds=np.array([-0.5, 0.0, 0.5]),
    ).fit(X, labels32)
    name = "linear-svc-int32-tuned"
    np.testing.assert_array_equal(actual[f"{name}-classes"], tuned.classes_)
    np.testing.assert_array_equal(actual[f"{name}-labels"], tuned.predict(query))
    np.testing.assert_equal(actual[f"{name}-threshold"], tuned.best_threshold_)
    np.testing.assert_allclose(
        [actual[f"{name}-score"], actual[f"{name}-best-score"]],
        [tuned.score(query, truth32, sample_weight=weights), tuned.best_score_],
        rtol=0, atol=1e-15,
    )

    binary_labels = np.repeat(np.array([0, 1], dtype=np.int32), 4)
    for scoring in ("neg_brier_score", "d2_brier_score", "neg_log_loss", "d2_log_loss_score", "top_k_accuracy"):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"'k' \(2\)", category=UndefinedMetricWarning)
            model = TunedThresholdClassifierCV(
                LinearSVC(dual=False, random_state=0, tol=1e-9), scoring=scoring,
                response_method="decision_function", cv=2, thresholds=np.array([-0.5, 0.0, 0.5]),
                store_cv_results=True,
            ).fit(X, binary_labels)
        prefix = f"linear-svc-int32-{scoring}"
        np.testing.assert_allclose(
            actual[f"{prefix}-scores"], model.cv_results_["scores"], rtol=0, atol=1e-15,
        )
        np.testing.assert_equal(actual[f"{prefix}-threshold"], model.best_threshold_)
        np.testing.assert_array_equal(actual[f"{prefix}-labels"], model.predict(query))

    boolean_labels = binary_labels.astype(bool)
    boolean_truth = truth == 7
    fixed_boolean = FixedThresholdClassifier(
        SVC(kernel="linear", tol=1e-9), threshold=0.6, pos_label=False,
    ).fit(X, boolean_labels)
    np.testing.assert_array_equal(actual["svc-bool-classes"], fixed_boolean.classes_, strict=True)
    np.testing.assert_array_equal(actual["svc-bool-labels"], fixed_boolean.predict(query), strict=True)
    np.testing.assert_allclose(
        actual["svc-bool-score"], fixed_boolean.score(query, boolean_truth, sample_weight=weights),
        rtol=0, atol=1e-15,
    )
    nu_boolean = FixedThresholdClassifier(
        NuSVC(kernel="linear", probability=True, random_state=23, tol=1e-9), threshold=0.8,
    ).fit(X, boolean_labels)
    np.testing.assert_array_equal(actual["nu-svc-bool-labels"], nu_boolean.predict(query), strict=True)

    boolean_grid = np.array([-1.1, -0.5, 0.0, 0.5, 1.1])
    boolean_score_weights = np.array([1, 3, 2, 5, 1, 4, 1, 2])
    for name in (
        "balanced_accuracy", "f1", "roc_auc", "average_precision", "neg_brier_score",
        "d2_log_loss_score", "top_k_accuracy", "neg_mean_squared_error", "adjusted_rand_score",
    ):
        with config_context(enable_metadata_routing=True), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"'k' \(2\)", category=UndefinedMetricWarning)
            scorer = get_scorer(name)
            metadata = {}
            if name != "adjusted_rand_score":
                scorer.set_score_request(sample_weight="score_weights")
                metadata["score_weights"] = boolean_score_weights
            model = TunedThresholdClassifierCV(
                LinearSVC(dual=False, random_state=0, tol=1e-9), scoring=scorer,
                cv=2, thresholds=boolean_grid, store_cv_results=True,
            ).fit(X, boolean_labels, **metadata)
        prefix = f"linear-svc-bool-{name}"
        np.testing.assert_array_equal(actual[f"{prefix}-grid"], model.cv_results_["thresholds"])
        np.testing.assert_allclose(actual[f"{prefix}-curve"], model.cv_results_["scores"], rtol=0, atol=2e-12)
        np.testing.assert_equal(actual[f"{prefix}-threshold"], model.best_threshold_)
        np.testing.assert_allclose(actual[f"{prefix}-score"], model.best_score_, rtol=0, atol=2e-12)
        np.testing.assert_array_equal(actual[f"{prefix}-labels"], model.predict(query), strict=True)

    for name in ("neg_max_error", "neg_median_absolute_error"):
        model = TunedThresholdClassifierCV(
            LinearSVC(dual=False, random_state=0), scoring=name,
            cv=2, thresholds=boolean_grid,
        )
        with np.testing.assert_raises_regex(TypeError, "boolean subtract"):
            model.fit(X, boolean_labels)

    wider = np.column_stack((X, np.zeros(X.shape[0])))
    svc_threshold = cases[0][1].fit(wider, y)
    assert actual["svc-refit-features"] == svc_threshold.n_features_in_
    linear_threshold = FixedThresholdClassifier(LinearSVC(dual=False, random_state=0))
    assert actual["linear-svc-features"] == linear_threshold.fit(wider, y).n_features_in_

    auto = FixedThresholdClassifier(SVC(kernel="linear", tol=1e-9), threshold=0.6, pos_label=-3)
    np.testing.assert_array_equal(actual["svc-auto-decision"], auto.fit(X, y).predict(query))
    fitted = SVC(kernel="linear").fit(X, y)
    np.testing.assert_array_equal(
        actual["svc-frozen-auto"], FixedThresholdClassifier(fitted).predict(query)
    )

    svc = SVC(kernel="linear")
    assert actual["svc-proba-default"] == hasattr(svc, "predict_proba")
    svc.set_params(probability=False)
    assert actual["svc-proba-explicit-false"] == hasattr(svc, "predict_proba")
    svc.fit(X, y).set_params(probability=True)
    assert actual["svc-proba-enabled-after-fit"] == hasattr(svc, "predict_proba")

    nu_svc = NuSVC(kernel="linear", random_state=23)
    assert actual["nu-svc-proba-default"] == hasattr(nu_svc, "predict_proba")
    nu_svc.set_params(probability=True)
    assert actual["nu-svc-proba-enabled-before-fit"] == hasattr(nu_svc, "predict_proba")
    nu_svc.fit(X, y)
    assert actual["nu-svc-proba-enabled-after-fit"] == hasattr(nu_svc, "predict_proba")
    nu_svc.set_params(probability=False)
    assert actual["nu-svc-proba-disabled-after-fit"] == hasattr(nu_svc, "predict_proba")
    print("PASS pinned sklearn fixed, Int32 and Boolean tuned thresholds, named objectives, feature counts and probability availability")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "builds/test_kernel_threshold")
