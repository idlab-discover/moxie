"""Compare the public dense histogram classifier with the pinned sklearn build."""

from dataclasses import dataclass, replace
from pathlib import Path
import subprocess
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import UndefinedMetricWarning
from threadpoolctl import threadpool_limits

from hgb_splitting_parity import bits64

BUILDS = Path(__file__).resolve().parents[1] / "builds"
CLUSTERING_NAMES = (
    "adjusted_rand_score", "rand_score", "fowlkes_mallows_score",
    "homogeneity_score", "completeness_score", "v_measure_score",
    "mutual_info_score", "adjusted_mutual_info_score", "normalized_mutual_info_score",
)
SCORERS = (
    "loss", None, "accuracy", "balanced_accuracy", "neg_log_loss", "neg_brier_score",
    "f1", "f1_macro", "f1_micro", "f1_weighted", "precision", "precision_macro",
    "precision_micro", "precision_weighted", "recall", "recall_macro",
    "recall_micro", "recall_weighted",
    "roc_auc", "roc_auc_ovr", "roc_auc_ovr_weighted", "roc_auc_ovo",
    "roc_auc_ovo_weighted", "average_precision", "top_k_accuracy",
    "jaccard", "jaccard_macro", "jaccard_micro", "jaccard_weighted",
    "matthews_corrcoef", "d2_log_loss_score", "d2_brier_score",
    "positive_likelihood_ratio", "neg_negative_likelihood_ratio",
    *CLUSTERING_NAMES,
)
JACCARD, JACCARD_MACRO, JACCARD_MICRO, JACCARD_WEIGHTED = range(25, 29)
MATTHEWS = SCORERS.index("matthews_corrcoef")
D2_LOG_LOSS = SCORERS.index("d2_log_loss_score")
D2_BRIER = SCORERS.index("d2_brier_score")
LIKELIHOOD_RATIOS = tuple(SCORERS.index(name) for name in (
    "positive_likelihood_ratio", "neg_negative_likelihood_ratio",
))
CLUSTERING_SCORERS = tuple(SCORERS.index(name) for name in CLUSTERING_NAMES)
BINARY_LABEL_SCORERS = (6, 10, 14, JACCARD)
AVERAGED_LABEL_SCORERS = (
    *range(7, 10), *range(11, 14), *range(15, 18),
    JACCARD_MACRO, JACCARD_MICRO, JACCARD_WEIGHTED,
)
ROC_AUC, ROC_OVR, ROC_OVR_WEIGHTED, ROC_OVO, ROC_OVO_WEIGHTED, AP, TOP_K = range(18, 25)


@dataclass
class Case:
    X: np.ndarray
    query: np.ndarray
    y: np.ndarray
    classes: int
    weights: np.ndarray | None
    class_weight: int
    mode: int
    constraints: int
    sampled: bool
    seed: int
    initial: int = 0
    categories: int = 0
    scoring: int = 0
    validation_class: int | None = None
    validation_weighted: bool = True

    def explicit_validation(self):
        labels = np.unique(self.y)
        y_val = labels[np.arange(len(self.query)) % self.classes]
        if self.validation_class is not None:
            y_val.fill(labels[self.validation_class])
        weights = np.linspace(0.5, 2, len(self.query)) if self.validation_weighted else None
        return y_val, weights

    def fixture(self):
        fields = [
            *self.X.shape, len(self.query), self.classes, int(self.weights is not None),
            self.class_weight, self.mode, self.constraints, int(self.sampled), self.seed, self.initial, self.categories,
            self.scoring,
            *bits64(self.X.ravel()), *bits64(self.query.ravel()), *bits64(self.y),
        ]
        if self.weights is not None:
            fields.extend(bits64(self.weights))
        if self.mode == 3:
            for values in self.explicit_validation():
                if values is not None:
                    fields.extend(bits64(values))
        return " ".join(map(str, fields))

    def reference(self):
        validation_size = {1: None, 4: 12}.get(self.mode, 0.1)
        validation = {}
        if self.mode == 3:
            y_val, w_val = self.explicit_validation()
            validation = dict(X_val=self.query, y_val=y_val, sample_weight_val=w_val)
        mapping = {0: 2.0, 1: 0.5} if self.classes > 1 else {0: 2.0}
        model = HistGradientBoostingClassifier(
            learning_rate=0.125, max_iter=self.initial or 9, warm_start=bool(self.initial),
            max_leaf_nodes=5, max_depth=2 if self.initial else 3,
            min_samples_leaf=3, l2_regularization=0.25, max_bins=16,
            random_state=self.seed, max_features=0.65 if self.sampled else 1.0,
            early_stopping="auto" if self.mode == 5 else self.mode != 0,
            validation_fraction=validation_size, n_iter_no_change=3, tol=0.02,
            scoring=SCORERS[self.scoring],
            categorical_features=[
                bool(self.categories & (1 << i)) for i in range(self.X.shape[1])
            ],
            monotonic_cst=[1, 0, 0, 0] if self.constraints == 1 else None,
            interaction_cst="pairwise" if self.constraints == 2 else None,
            class_weight={0: None, 1: "balanced", 2: mapping}[self.class_weight],
        ).fit(self.X, self.y, sample_weight=self.weights, **validation)
        if self.initial:
            model.set_params(max_iter=9, max_depth=3, random_state=self.seed + 1)
            model.fit(self.X, self.y, sample_weight=self.weights, **validation)
        attrs = [
            model.n_iter_, model.n_features_in_, model.n_trees_per_iteration_,
            model.do_early_stopping_, model.is_categorical_ is not None, len(model.classes_),
            len(model.train_score_), len(model.validation_score_),
        ]
        if model.is_categorical_ is not None:
            attrs.extend(model.is_categorical_)
        accuracy = model.score(self.X, self.y, sample_weight=self.weights)
        return attrs, [
            (False, [accuracy]), (True, model.classes_), (False, model.train_score_),
            (False, model.validation_score_),
            *((True, p) for p in model.staged_predict(self.query)),
            *((False, p) for p in model.staged_predict_proba(self.query)),
            *((False, p) for p in model.staged_decision_function(self.query)),
            (True, model.predict(self.query)), (False, model.predict_proba(self.query)),
            (False, model.decision_function(self.query)),
        ]


def cases():
    for seed in (0, 41, 421):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(183, 4))
        X[::17, 1] = np.nan
        signal = X[:, 0] + np.nan_to_num(X[:, 1]) + 0.4 * X[:, 2] + rng.normal(size=len(X))
        query = rng.normal(size=(31, 4))
        query[::4, 1] = np.nan
        weights = rng.integers(1, 8, len(X)) / 4
        weights[::29] = 0
        for classes in (2, 3, 5):
            edges = np.linspace(-0.4, 1.2, classes - 1)
            y = np.searchsorted(edges, signal) * 11 - 7
            for mode in range(5):
                for class_weight, w in ((0, None), (1, weights), (2, weights)):
                    yield Case(X, query, y, classes, w, class_weight, mode, 0, True, seed)
                yield Case(X, query, y, classes, weights, 1, mode, 0, True, seed, initial=5)
            constraints = 1 if classes == 2 else 2
            yield Case(X, query, y, classes, weights, 1, 0, constraints, False, seed)

    for seed in (5, 81):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(540, 4))
        X[:, 1] = rng.choice([-400.25, -0.0, 12.5, 1000.0], size=len(X))
        X[::9, 1] = np.nan
        X[:, 3] = rng.choice([0.0, 1.0, 2.0], size=len(X))
        signal = X[:, 0] + X[:, 2] + np.select(
            [X[:, 1] == -400.25, X[:, 1] == 12.5, np.isnan(X[:, 1])], [4, -4, 2]
        ) - X[:, 3]
        query = X[:32].copy()
        query[::4, 1] = 7000.25
        query[1::4, 3] = np.nan
        weights = rng.integers(1, 8, len(X)) / 4
        weights[::29] = 0
        for classes in (2, 3):
            y = np.searchsorted(np.linspace(-1.5, 0.5, classes - 1), signal) * 11 - 7
            constraints = 1 if classes == 2 else 2
            for mode, sampled, initial in ((0, False, 0), (2, True, 0), (3, True, 5), (0, True, 5)):
                yield Case(X, query, y, classes, weights, 1, mode, constraints, sampled,
                           seed, initial=initial, categories=10)

    X = np.arange(25, dtype=np.float64).reshape(-1, 1)
    yield Case(X, X, np.full(len(X), -7), 1, None, 0, 0, 0, False, 7)
    for scoring in (1, 2, 3, 5, MATTHEWS):
        yield Case(X, X, np.full(len(X), -7), 1, None, 0, 1, 0, False, 7, scoring=scoring)
    yield Case(X, X, np.zeros(len(X)), 1, None, 0, 1, 0, False, 7, scoring=5)
    X = np.zeros((10_001, 1))
    y = np.arange(len(X)) % 2 * 11 - 7
    yield Case(X, X[:5], y, 2, None, 0, 5, 0, False, 8)

    rng = np.random.default_rng(73)
    X = rng.normal(size=(331, 4))
    X[::17, 1] = np.nan
    weights = rng.integers(1, 9, len(X)) / 4
    weights[::29] = 0
    for classes in (2, 3):
        signal = X[:, 0] + 0.5 * X[:, 2] + rng.normal(size=len(X))
        y = np.searchsorted(np.linspace(-0.4, 1.2, classes - 1), signal) * 11 - 7
        for scoring in (1, 2, 3, 4, 5, D2_LOG_LOSS, D2_BRIER):
            for mode, class_weight, initial in ((0, 0, 0), (1, 0, 0), (2, 1, 0), (3, 2, 3)):
                yield Case(X, X[:25], y, classes, weights, class_weight, mode, 0, True,
                           17, initial=initial, scoring=scoring)
        for scoring in (D2_LOG_LOSS, D2_BRIER):
            yield Case(X, X[:1], y, classes, None, 0, 3, 0, False, 17, scoring=scoring)

    y = (X[:, 0] > 0) * 11 - 7
    for scoring in LIKELIHOOD_RATIOS:
        for mode, initial in ((1, 0), (2, 3), (4, 0)):
            yield Case(X, X[:25], y, 2, None, 0, mode, 0, True, 17,
                       initial=initial, scoring=scoring)
    multiclass = np.searchsorted([-0.4, 0.8], X[:, 0] + X[:, 2]) * 11 - 7
    for scoring in CLUSTERING_SCORERS:
        yield Case(X, X[:25], y, 2, None, 0, 1, 0, True, 17, scoring=scoring)
        yield Case(X, X[:25], multiclass, 3, None, 0, 2, 0, True, 17,
                   initial=2, scoring=scoring)
        yield Case(X, X[:25], multiclass, 3, None, 0, 3, 0, True, 17,
                   scoring=scoring, validation_weighted=False)
        yield Case(X, X[:1], multiclass, 3, None, 0, 3, 0, False, 17,
                   scoring=scoring, validation_weighted=False)
    for validation_class in (0, 1):
        for scoring in (5, D2_BRIER):
            yield Case(X, X[:25], y, 2, weights, 0, 3, 0, False, 17,
                       scoring=scoring, validation_class=validation_class)
    y = np.full(len(X), -7)
    for w in (None, np.random.default_rng(91).random(len(X))):
        yield Case(X, X[:25], y, 1, w, 0, 1, 0, False, 17, scoring=D2_BRIER)

    # Label 1 can be either the lower or higher sorted class.
    for low, high in ((0, 1), (1, 4)):
        y = np.where(X[:, 0] > 0, high, low)
        for scoring in BINARY_LABEL_SCORERS:
            for mode in (1, 2, 3):
                yield Case(X, X[:25], y, 2, weights, 0, mode, 0, False, 17,
                           scoring=scoring)
    y = np.searchsorted([-0.6, 0.9], X[:, 0] + X[:, 2]) * 11 - 7
    for scoring in AVERAGED_LABEL_SCORERS:
        for mode, class_weight, initial in ((1, 0, 0), (2, 1, 0), (3, 2, 2)):
            yield Case(X, X[:25], y, 3, weights, class_weight, mode, 0, True, 17,
                       initial=initial, scoring=scoring)
    for scoring in BINARY_LABEL_SCORERS:
        yield Case(X, X[:25], np.ones(len(X)), 1, weights, 0, 1, 0,
                   False, 17, scoring=scoring)

    for low, high in ((0, 1), (1, 4)):
        y = np.where(X[:, 0] + 0.5 * X[:, 2] > 0.7, high, low)
        for scoring in (ROC_AUC, ROC_OVR, ROC_OVR_WEIGHTED, ROC_OVO, ROC_OVO_WEIGHTED, AP):
            for mode, class_weight, initial in ((1, 0, 0), (2, 1, 0), (3, 2, 2)):
                yield Case(X, X[:25], y, 2, weights, class_weight, mode, 0, True, 17,
                           initial=initial, scoring=scoring)
        for scoring in (ROC_AUC, ROC_OVR, AP):
            for validation_class in (0, 1):
                yield Case(X, X[:25], y, 2, weights, 0, 3, 0, False, 17,
                           scoring=scoring, validation_class=validation_class)
    for scoring in (ROC_AUC, ROC_OVR, AP):
        yield Case(X, X[:25], np.ones(len(X)), 1, weights, 0, 1, 0,
                   False, 17, scoring=scoring)

    y = np.searchsorted([-0.6, 0.9], X[:, 0] + X[:, 2]) * 11 - 7
    for scoring in (ROC_OVR, ROC_OVR_WEIGHTED, AP):
        for mode, class_weight, initial in ((1, 0, 0), (2, 1, 0), (3, 2, 2)):
            yield Case(X, X[:25], y, 3, weights, class_weight, mode, 0, True, 17,
                       initial=initial, scoring=scoring)
    for scoring in (ROC_OVO, ROC_OVO_WEIGHTED):
        for mode in (1, 2):
            yield Case(X, X[:25], y, 3, None, 0, mode, 0, True, 17, scoring=scoring)

    for classes in (2, 3, 5):
        y = np.searchsorted(np.linspace(-0.6, 0.9, classes - 1), X[:, 0] + X[:, 2]) * 11 - 7
        for mode, class_weight, initial in ((1, 0, 0), (2, 1, 0), (3, 2, 2), (4, 0, 0)):
            yield Case(X, X[:25], y, classes, weights, class_weight, mode, 0, True, 17,
                       initial=initial, scoring=TOP_K)
            yield Case(X, X[:25], y, classes, weights, class_weight, mode, 0, True, 17,
                       initial=initial, scoring=MATTHEWS)
        yield Case(X, X[:25], y, classes, None, 0, 3, 0, False, 17,
                   scoring=MATTHEWS, validation_class=0)
    tied = np.zeros((40, 1))
    y = np.tile([-7, 4, 15, 26], 10)
    yield Case(tied, tied[:8], y, 4, None, 0, 3, 0, False, 17, scoring=TOP_K)

    # Equal class counts exercise random tie-breaking in the subset allocation.
    for classes, rows, mode in ((2, 10_002, 1), (3, 11_400, 5)):
        X = rng.normal(size=(rows, 2))
        order = np.argsort(X[:, 0] + rng.normal(size=rows))
        y = np.empty(rows)
        y[order] = np.repeat(np.arange(classes) * 11 - 7, rows // classes)
        weights = rng.integers(1, 17, rows) / 8
        for scoring in (
            1, 2, 3, 4, 5, 7, ROC_OVR_WEIGHTED, JACCARD_WEIGHTED, MATTHEWS, D2_LOG_LOSS,
            D2_BRIER,
        ):
            yield Case(X, X[:17], y, classes, weights, 0, mode, 0, False,
                       21, initial=2, scoring=scoring)
        if classes == 3:
            yield Case(X, X[:17], y, classes, weights, 0, mode, 0, False,
                       21, initial=2, scoring=TOP_K)
            yield Case(X, X[:17], y, classes, None, 0, mode, 0, False,
                       21, initial=2, scoring=SCORERS.index("adjusted_rand_score"))
        else:
            for scoring in LIKELIHOOD_RATIOS:
                yield Case(X, X[:17], y, classes, None, 0, mode, 0, False,
                           21, initial=2, scoring=scoring)


def check_scorer_rejections():
    X = np.arange(36, dtype=np.float64).reshape(-1, 1)
    base = Case(X, X[:12], np.arange(len(X)) % 2, 2, None, 0, 1, 0, False, 17)
    fixture = BUILDS / "hgb_classifier_rejection.txt"
    count = 0
    for scoring in (*LIKELIHOOD_RATIOS, *CLUSTERING_SCORERS):
        case = replace(base, scoring=scoring)
        rejections = [
            (replace(case, weights=np.ones(len(X))), TypeError, "sample_weight"),
            (replace(case, class_weight=1), TypeError, "sample_weight"),
            (replace(case, mode=3), TypeError, "sample_weight"),
        ]
        if scoring in LIKELIHOOD_RATIOS:
            rejections.extend([
                (replace(case, y=np.zeros(len(X)), classes=1), ValueError, None),
                (replace(case, y=np.arange(len(X)) % 3, classes=3), ValueError, "binary"),
            ])
        for rejected, exception, needle in rejections:
            try:
                rejected.reference()
            except exception as error:
                if needle is not None:
                    assert needle in str(error), error
            else:
                raise AssertionError(f"scikit-learn accepted invalid inputs for {SCORERS[scoring]}")
            fixture.write_text(rejected.fixture() + "\n")
            completed = subprocess.run(
                [BUILDS / "hgb_classifier_driver", fixture], capture_output=True, text=True,
            )
            diagnostic = completed.stdout + completed.stderr
            assert completed.returncode != 0, rejected
            assert f"{exception.__name__}:" in diagnostic, diagnostic
            if needle is not None:
                assert needle in diagnostic, diagnostic
            count += 1
    print(f"PASS: {count} scorer rejection cases")


def main():
    assert Path(sklearn.__file__).resolve().is_relative_to(BUILDS / "oracle-env")
    all_cases = list(cases())
    fixtures = BUILDS / "hgb_classifier_fixtures.txt"
    fixtures.write_text("".join(f"{case.fixture()}\n" for case in all_cases))
    completed = subprocess.run(
        [BUILDS / "hgb_classifier_driver", fixtures], check=True, capture_output=True, text=True,
    )
    assert "UserWarning: a single label was found in y_true and y_pred" in completed.stderr
    assert "UndefinedMetricWarning: D^2 score is not well-defined" in completed.stderr
    assert "RuntimeWarning: divide by zero encountered in divide" in completed.stderr
    assert "UndefinedMetricWarning: No samples were predicted for the positive class." in completed.stderr
    records = iter(completed.stdout.splitlines())
    exact_count = float_count = 0
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"'k' \(2\) greater", category=UndefinedMetricWarning)
        warnings.filterwarnings("ignore", message="Jaccard is ill-defined", category=UndefinedMetricWarning)
        warnings.filterwarnings("ignore", message="A single label was found", category=UserWarning)
        warnings.filterwarnings(
            "ignore",
            message=r"No samples were predicted for the positive class|`(?:positive|negative)_likelihood_ratio`",
            category=UndefinedMetricWarning,
        )
        warnings.filterwarnings(
            "ignore", message=r"D\^2 score is not well-defined", category=UndefinedMetricWarning,
        )
        warnings.filterwarnings(
            "ignore", message="divide by zero encountered in divide", category=RuntimeWarning,
        )
        for index, case in enumerate(all_cases):
            attrs, expected = case.reference()
            context = (
                f"case {index}, classes={case.classes}, mode={case.mode}, "
                f"seed={case.seed}, initial={case.initial}, scoring={case.scoring}"
            )
            actual_attrs = list(map(int, next(records).split()))
            if actual_attrs[4]:
                actual_attrs.extend(int(next(records)) for _ in range(actual_attrs[1]))
            assert_array_equal(actual_attrs, attrs, err_msg=context)
            for exact, values in expected:
                values = np.asarray(values, dtype=np.float64).ravel()
                actual = np.array([next(records) for _ in values], dtype=np.int64).view(np.float64)
                if exact:
                    assert_array_equal(actual, values, err_msg=context)
                    exact_count += len(values)
                else:
                    assert_allclose(actual, values, atol=1e-12, rtol=1e-12, err_msg=context)
                    float_count += len(values)
        check_scorer_rejections()
    assert next(records, None) is None
    print(f"PASS: {len(all_cases)} classifier cases, {exact_count} exact class values, "
          f"{float_count} decisions, probabilities and scores")


if __name__ == "__main__":
    main()
