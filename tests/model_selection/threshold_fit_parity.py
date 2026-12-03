"""Compare native threshold fold fits and refits with pinned scikit-learn."""

from collections import defaultdict
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import sklearn
from sklearn import config_context
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import accuracy_score, get_scorer, make_scorer
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
    TunedThresholdClassifierCV,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


class IndexedPrecomputedSVC(ClassifierMixin, BaseEstimator):
    """Construct the train/train and test/train blocks from row IDs."""

    def __init__(self, gram):
        self.gram = gram

    def fit(self, X, y):
        self.train_ = X[:, 0]
        self.model_ = SVC(kernel="precomputed").fit(
            self.gram[np.ix_(self.train_, self.train_)], y
        )
        self.classes_ = self.model_.classes_
        return self

    def decision_function(self, X):
        return self.model_.decision_function(self.gram[np.ix_(X[:, 0], self.train_)])


def main(executable):
    for module in (
        "sklearn/model_selection/_classification_threshold.py",
        "sklearn/metrics/_scorer.py",
        "sklearn/metrics/_classification.py",
        "sklearn/metrics/_ranking.py",
        "sklearn/metrics/_regression.py",
        "sklearn/model_selection/_split.py",
        "sklearn/naive_bayes.py",
        "sklearn/svm/_base.py",
        "sklearn/utils/validation.py",
    ):
        reference = subprocess.check_output(
            ["git", "-C", ROOT.parent / "scikit-learn", "show", f"{REVISION}:{module}"]
        )
        assert (Path(sklearn.__file__).parent.parent / module).read_bytes() == reference

    actual = defaultdict(list)
    run = subprocess.run([executable], text=True, capture_output=True)
    assert run.returncode == 0, run.stderr
    assert "'k' (2) greater than or equal to 'n_classes' (2)" in run.stderr
    for line in run.stdout.splitlines():
        name, *values = line.split()
        actual[name].append([float(value) for value in values])

    X = np.array([-2.9, -1.5, -0.4, 0.3, 0.8, 2.2, -2.1, -0.7, 0.1, 0.9, 1.7, 3.2])[:, None]
    y = np.array(["ant", "ant", "zebra", "ant", "zebra", "zebra",
                  "ant", "zebra", "ant", "zebra", "ant", "zebra"])
    train = np.array([11, 0, 10, 7, 5, 3])
    test = np.array([2, 1, 8, 6, 4, 9])
    folds = [(train, test), (test, train)]
    fit_weights = np.array([1, 1, 2, 4, 1, 3, 1, 2, 3, 1, 5, 2])
    score_weights = np.array([2, 1, 3, 1, 4, 1, 4, 1, 3, 1, 2, 5])
    grid = np.array([0, 0.27, 0.5, 0.5, 0.72, 1], dtype=np.float32)

    cases = {}
    boolean_labels = y == "zebra"
    for scoring in ("f1", "adjusted_rand_score", "neg_mean_squared_error"):
        model = TunedThresholdClassifierCV(
            GaussianNB(), cv=3, thresholds=np.array([0, 0.25, 0.5, 0.75, 1]),
            scoring=scoring, store_cv_results=True,
        ).fit(X, boolean_labels)
        prediction = model.predict(X)
        assert prediction.dtype == np.bool_
        cases["boolean_array_" + scoring] = model, model.predict_proba(X)[:, 1], prediction
    with config_context(enable_metadata_routing=True):
        gaussian = GaussianNB().set_fit_request(sample_weight="fit_weights")
        for name, cv, refit, thresholds in (
            ("automatic", folds, True, 13),
            ("routed", folds, True, 13),
            ("column", folds, True, 13),
            ("explicit", folds[:1], False, grid),
        ):
            pos_label = "ant" if name == "explicit" else "zebra"
            # Accuracy expects no pos_label. The threshold selector inspects
            # the scorer's arguments to select the response column.
            def oriented_accuracy(y_true, y_pred, *, pos_label, sample_weight=None):
                return accuracy_score(y_true, y_pred, sample_weight=sample_weight)

            scorer = make_scorer(oriented_accuracy, pos_label=pos_label)
            scorer.set_score_request(sample_weight="score_weights")
            model = TunedThresholdClassifierCV(
                gaussian, scoring=scorer, cv=cv, refit=refit, thresholds=thresholds,
                store_cv_results=True,
            ).fit(X, y[:, None] if name == "column" else y,
                  fit_weights=fit_weights, score_weights=score_weights)
            column = 0 if pos_label == "ant" else 1
            cases[name] = (
                model, model.estimator_.predict_proba(X)[:, column], model.predict(X) == "zebra"
            )

        defaults = TunedThresholdClassifierCV(
            gaussian, store_cv_results=True
        ).fit(X, y, fit_weights=fit_weights)
        cases["default"] = defaults, None, None
        np.testing.assert_allclose(actual.pop("default_accuracy"), [[defaults.score(X, y)]])

        names = ["accuracy", "balanced_accuracy", "matthews_corrcoef"]
        names.extend(
            f"{metric}_{average}"
            for metric in ("precision", "recall", "f1", "jaccard")
            for average in ("macro", "micro", "weighted")
        )
        for name in names:
            named = get_scorer(name).set_score_request(sample_weight="score_weights")
            with warnings.catch_warnings():
                # Extreme cutoffs can leave one class without predicted samples.
                warnings.simplefilter("ignore", UndefinedMetricWarning)
                model = TunedThresholdClassifierCV(
                    GaussianNB(), scoring=named, cv=StratifiedKFold(3), thresholds=grid,
                    store_cv_results=True,
                ).fit(X, y, score_weights=score_weights)
            cases["named_" + name] = (
                model, model.predict_proba(X)[:, 1], model.predict(X) == "zebra"
            )

        binary_y = np.where(y == "ant", 1, 7)
        for name in ("precision", "recall", "f1", "jaccard"):
            scorer = get_scorer(name).set_score_request(sample_weight="score_weights")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UndefinedMetricWarning)
                model = TunedThresholdClassifierCV(
                    GaussianNB(), scoring=scorer, cv=StratifiedKFold(3), thresholds=grid,
                    store_cv_results=True,
                ).fit(X, binary_y, score_weights=score_weights)
            cases["named_" + name] = (
                model, model.predict_proba(X)[:, 0], model.predict(X) == 1
            )

        for name in (
            "roc_auc", "roc_auc_ovr", "roc_auc_ovo", "roc_auc_ovr_weighted",
            "roc_auc_ovo_weighted", "average_precision",
        ):
            scorer = get_scorer(name).set_score_request(sample_weight="score_weights")
            model = TunedThresholdClassifierCV(
                GaussianNB(), scoring=scorer, cv=StratifiedKFold(3), thresholds=grid,
                store_cv_results=True,
            ).fit(X, binary_y, score_weights=score_weights)
            column = 0 if name == "average_precision" else 1
            cases["named_" + name] = (
                model, model.predict_proba(X)[:, column], model.predict(X) == 1
            )

        with np.testing.assert_raises_regex(ValueError, "dtype='numeric'"):
            TunedThresholdClassifierCV(
                GaussianNB(), scoring="roc_auc", cv=3, thresholds=grid,
            ).fit(X, y)
        for invalid_y in (y, np.where(y == "ant", 2, 7)):
            with np.testing.assert_raises_regex(ValueError, "pos_label"):
                TunedThresholdClassifierCV(
                    GaussianNB(), scoring="average_precision", cv=3, thresholds=grid,
                ).fit(X, invalid_y)

        zero_one = (y == "zebra").astype(np.int64)
        regression_names = (
            "d2_absolute_error_score", "explained_variance", "neg_max_error",
            "neg_mean_absolute_error", "neg_mean_absolute_percentage_error",
            "neg_mean_gamma_deviance", "neg_mean_poisson_deviance",
            "neg_mean_squared_error", "neg_mean_squared_log_error", "neg_median_absolute_error",
            "neg_root_mean_squared_error", "neg_root_mean_squared_log_error", "r2",
        )
        positive_labels = np.where(y == "ant", 1, 7)
        for name in regression_names:
            scorer = get_scorer(name)
            metadata = {}
            if name != "neg_max_error":
                scorer.set_score_request(sample_weight="score_weights")
                metadata = {"score_weights": score_weights}
            model = TunedThresholdClassifierCV(
                GaussianNB(), scoring=scorer, cv=3, thresholds=grid, store_cv_results=True,
            ).fit(X, positive_labels, **metadata)
            cases["named_" + name] = model, model.predict_proba(X)[:, 1], model.predict(X)
            if name in ("neg_mean_gamma_deviance", "neg_mean_poisson_deviance"):
                with np.testing.assert_raises_regex(ValueError, "strictly positive"):
                    TunedThresholdClassifierCV(
                        GaussianNB(), scoring=scorer, cv=3, thresholds=grid,
                    ).fit(X, zero_one, **metadata)
        with np.testing.assert_raises_regex(TypeError, "sample_weight"):
            TunedThresholdClassifierCV(
                GaussianNB(), scoring=get_scorer("neg_max_error").set_score_request(
                    sample_weight="score_weights"
                ), cv=3, thresholds=grid,
            ).fit(X, positive_labels, score_weights=score_weights)

        for name in ("neg_max_error", "neg_median_absolute_error"):
            with np.testing.assert_raises_regex(ValueError, "dtype='numeric'"):
                TunedThresholdClassifierCV(
                    GaussianNB(), scoring=name, cv=3, thresholds=grid,
                ).fit(X, zero_one.astype(str))
        for name in ("precision_samples", "recall_samples", "f1_samples", "jaccard_samples"):
            with np.testing.assert_raises_regex(ValueError, "Samplewise metrics are not available"):
                TunedThresholdClassifierCV(
                    GaussianNB(), scoring=name, cv=3, thresholds=grid,
                ).fit(X, y)

        scorer = get_scorer("neg_mean_squared_error").set_score_request(sample_weight="score_weights")
        string_model = TunedThresholdClassifierCV(
            GaussianNB(), scoring=scorer, cv=3, thresholds=grid, store_cv_results=True,
        ).fit(X, zero_one.astype(str), score_weights=score_weights)
        cases["named_string_neg_mean_squared_error"] = (
            string_model, string_model.predict_proba(X)[:, 1], string_model.predict(X).astype(np.int64)
        )

        for name in ("neg_brier_score", "d2_brier_score", "neg_log_loss", "d2_log_loss_score"):
            scorer = get_scorer(name).set_score_request(sample_weight="score_weights")
            model = TunedThresholdClassifierCV(
                GaussianNB(), scoring=scorer, cv=StratifiedKFold(3), thresholds=grid,
                store_cv_results=True,
            ).fit(X, zero_one, score_weights=score_weights)
            cases["named_" + name] = (
                model, model.predict_proba(X)[:, 1], model.predict(X)
            )
            with np.testing.assert_raises_regex(ValueError, "greater than 1"):
                TunedThresholdClassifierCV(
                    GaussianNB(), scoring=scorer, cv=3, thresholds=grid,
                ).fit(X, binary_y, score_weights=score_weights)
            with np.testing.assert_raises_regex(ValueError, "could not convert string"):
                TunedThresholdClassifierCV(
                    GaussianNB(), scoring=scorer, cv=3, thresholds=grid,
                ).fit(X, y, score_weights=score_weights)

        for name in ("neg_log_loss", "d2_log_loss_score"):
            scorer = get_scorer(name).set_score_request(sample_weight="score_weights")
            for tag, labels in (("string", zero_one.astype(str)), ("float32", zero_one.astype(np.float32))):
                model = TunedThresholdClassifierCV(
                    GaussianNB(), scoring=scorer, cv=StratifiedKFold(3), thresholds=grid,
                    store_cv_results=True,
                ).fit(X, labels, score_weights=score_weights)
                cases[f"named_{tag}_{name}"] = (
                    model, model.predict_proba(X)[:, 1], model.predict(X).astype(np.int64)
                )

        scorer = get_scorer("top_k_accuracy").set_score_request(sample_weight="score_weights")
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            model = TunedThresholdClassifierCV(
                GaussianNB(), scoring=scorer, cv=StratifiedKFold(3), thresholds=grid,
                store_cv_results=True,
            ).fit(X, zero_one, score_weights=score_weights)
        assert any(issubclass(w.category, UndefinedMetricWarning) and "k' (2)" in str(w.message)
                   for w in seen)
        cases["named_top_k_accuracy"] = model, model.predict_proba(X)[:, 1], model.predict(X)
        with np.testing.assert_raises_regex(ValueError, "dtype='numeric'"):
            TunedThresholdClassifierCV(GaussianNB(), scoring="top_k_accuracy", cv=3, thresholds=grid).fit(X, y)

        for invalid_y in (y, np.where(y == "ant", 2, 7)):
            with np.testing.assert_raises_regex(ValueError, "pos_label"):
                TunedThresholdClassifierCV(
                    GaussianNB(), scoring="f1", cv=StratifiedKFold(3), thresholds=grid,
                ).fit(X, invalid_y)

        unweighted_names = (
            "positive_likelihood_ratio", "neg_negative_likelihood_ratio",
            "adjusted_mutual_info_score", "adjusted_rand_score", "completeness_score",
            "fowlkes_mallows_score", "homogeneity_score", "mutual_info_score",
            "normalized_mutual_info_score", "rand_score", "v_measure_score",
        )
        for name in unweighted_names:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UndefinedMetricWarning)
                model = TunedThresholdClassifierCV(
                    GaussianNB(), scoring=name, cv=StratifiedKFold(3), thresholds=grid,
                    store_cv_results=True,
                ).fit(X, y)
            cases["named_" + name] = (
                model, model.predict_proba(X)[:, 1], model.predict(X) == "zebra"
            )
            weighted = get_scorer(name).set_score_request(sample_weight="score_weights")
            with np.testing.assert_raises_regex(TypeError, "sample_weight"):
                TunedThresholdClassifierCV(
                    GaussianNB(), scoring=weighted, cv=StratifiedKFold(3), thresholds=grid,
                ).fit(X, y, score_weights=score_weights)

        scorer = make_scorer(accuracy_score).set_score_request(sample_weight="score_weights")
        for name, cv, refit, split_metadata in (
            ("splitter_stratified", StratifiedKFold(3, shuffle=True, random_state=17), True, {}),
            ("splitter_grouped", GroupShuffleSplit(1, test_size=2, random_state=17), False,
             {"groups": np.repeat(np.arange(4), 3)}),
        ):
            model = TunedThresholdClassifierCV(
                gaussian, scoring=scorer, cv=cv, refit=refit, thresholds=9,
                store_cv_results=True,
            ).fit(X, y, fit_weights=fit_weights, score_weights=score_weights, **split_metadata)
            cases[name] = model, model.predict_proba(X)[:, 1], model.predict(X) == "zebra"

        stream = np.random.RandomState(42)
        # The native borrowed-stream fit uses a single split for both
        # scoring and refit=False, matching a seeded fit on that same split.
        next(StratifiedShuffleSplit(n_splits=1, test_size=0.4, random_state=stream).split(X, y))
        for name, refit, random_state in (
            ("fractional_train", False, 42),
            ("fractional_full", True, 42),
            ("fractional_stream_first", False, 42),
            ("fractional_stream_second", True, stream),
        ):
            model = TunedThresholdClassifierCV(
                gaussian, scoring=scorer, cv=0.4, refit=refit, thresholds=9,
                random_state=random_state, store_cv_results=True,
            ).fit(X, y, fit_weights=fit_weights, score_weights=score_weights)
            cases[name] = model, model.predict_proba(X)[:, 1], model.predict(X) == "zebra"

        fitted = GaussianNB().fit(X[train], y[train])
        for name, thresholds in (
            ("prefit_automatic", 9),
            ("prefit_explicit", np.array([0, 0.25, 0.5, 0.75, 1], dtype=np.float32)),
        ):
            model = TunedThresholdClassifierCV(
                fitted, scoring=scorer, cv="prefit", refit=False,
                thresholds=thresholds, store_cv_results=True,
            ).fit(X[test], y[test], score_weights=score_weights[test])
            assert model.estimator_ is fitted
            cases[name] = model, fitted.predict_proba(X)[:, 1], model.predict(X) == "zebra"

    indices = np.arange(len(X))[:, None]
    for name, scoring, response_method in (
        ("pairwise", "accuracy", "auto"),
        ("pairwise_f1", "f1_macro", "decision_function"),
        ("pairwise_auc", "roc_auc", "decision_function"),
    ):
        model = TunedThresholdClassifierCV(
            IndexedPrecomputedSVC(X @ X.T), scoring=scoring, cv=folds,
            response_method=response_method, thresholds=11, store_cv_results=True,
        ).fit(indices, np.where(y == "ant", -3, 7))
        cases[name] = model, model.decision_function(indices), model.predict(indices) == 7

    calibrated = TunedThresholdClassifierCV(
        SVC(kernel="linear", probability=True, random_state=23), scoring="accuracy",
        cv=folds, thresholds=11, store_cv_results=True,
    ).fit(X, np.where(y == "ant", -3, 7))
    cases["svc_probability"] = calibrated, calibrated.predict_proba(X)[:, 1], calibrated.predict(X) == 7

    for name, (model, response, predicted) in cases.items():
        thresholds = model.cv_results_["thresholds"]
        scores = model.cv_results_["scores"]
        got_grid, got_scores = np.asarray(actual.pop(name)).T
        if name in {"explicit", "prefit_explicit"} or name.startswith(("named_", "boolean_array_")):
            np.testing.assert_array_equal(got_grid, thresholds.astype(np.float64))
        else:
            np.testing.assert_allclose(got_grid, thresholds, rtol=0, atol=2e-12, err_msg=name)
        # sklearn rounds log terms to Float32 when the hard predictions are Float32.
        score_atol = 2e-6 if name.startswith("named_float32_") else 2e-12
        np.testing.assert_allclose(got_scores, scores, rtol=0, atol=score_atol, err_msg=name)
        cutoff, score = actual.pop(name + "_best")[0]
        np.testing.assert_allclose(cutoff, model.best_threshold_, rtol=0, atol=2e-12, err_msg=name)
        np.testing.assert_allclose(score, model.best_score_, rtol=0, atol=score_atol, err_msg=name)
        if response is not None:
            np.testing.assert_allclose(
                np.ravel(actual.pop(name + "_refit")), response, rtol=0, atol=2e-12, err_msg=name
            )
            np.testing.assert_array_equal(np.ravel(actual.pop(name + "_predict")), predicted)
    assert not actual
    print(f"Matched public cutoff, score, refit and prediction results against sklearn {REVISION}")


if __name__ == "__main__":
    main(sys.argv[1])
