"""Differential coverage for dense logistic CV paths."""
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import warnings

import numpy as np
from sklearn import __version__ as support_version
from sklearn.linear_model import _cd_fast
from sklearn.svm import _liblinear
from sklearn.utils import _array_api, _encode, fixes

FAMILY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(FAMILY / "tools"))
from parity_io import case_line, load_pinned, parse_results, pinned_code, verify_reference
from pinned_coordinate import load as load_pinned_coordinate
from pinned_liblinear import SOURCES as LIBLINEAR_SOURCES, SVM_BASE, load as load_pinned_liblinear
from pinned_sag import SOURCES as SAG_SOURCES, load as load_pinned_sag

LOGISTIC = "sklearn/linear_model/_logistic.py"
LOSS = "sklearn/linear_model/_linear_loss.py"
NEWTON = "sklearn/linear_model/_glm/_newton_solver.py"
OPTIMIZE = "sklearn/utils/optimize.py"
EXTMATH = "sklearn/utils/extmath.py"
SPLIT = "sklearn/model_selection/_split.py"
CLASSIFICATION = "sklearn/metrics/_classification.py"
REGRESSION = "sklearn/metrics/_regression.py"
PARTITION = "sklearn/metrics/cluster/_supervised.py"
EXPECTED_MI = "sklearn/metrics/cluster/_expected_mutual_info_fast.pyx"
RANKING = "sklearn/metrics/_ranking.py"
METRICS_BASE = "sklearn/metrics/_base.py"
ENCODE = "sklearn/utils/_encode.py"
SCORER = "sklearn/metrics/_scorer.py"
RESPONSE = "sklearn/utils/_response.py"
ROC_SCORERS = ("roc_auc", "roc_auc_ovr", "roc_auc_ovr_weighted",
               "roc_auc_ovo", "roc_auc_ovo_weighted")
LABEL_METRICS = ("precision", "recall", "f1", "jaccard")
LABEL_AVERAGES = ("macro", "micro", "weighted")
QUALIFIED_LABEL_SCORERS = {f"{metric}_{average}" for metric in LABEL_METRICS for average in LABEL_AVERAGES}
PROBABILITY_SCORERS = ("neg_log_loss", "neg_brier_score", "d2_log_loss_score", "d2_brier_score")

LIKELIHOOD_SCORERS = ("positive_likelihood_ratio", "neg_negative_likelihood_ratio")
PARTITION_SCORERS = (
    "adjusted_rand_score", "rand_score", "fowlkes_mallows_score",
    "homogeneity_score", "completeness_score", "v_measure_score",
    "mutual_info_score", "adjusted_mutual_info_score", "normalized_mutual_info_score",
)

REGRESSION_SCORERS = {
    "d2_absolute_error_score": "d2_absolute_error_score",
    "explained_variance": "explained_variance_score",
    "r2": "r2_score",
    **{f"neg_{name}": name for name in (
        "max_error", "mean_absolute_error", "mean_absolute_percentage_error",
        "mean_gamma_deviance", "mean_poisson_deviance", "mean_squared_error",
        "mean_squared_log_error", "median_absolute_error", "root_mean_squared_error",
        "root_mean_squared_log_error",
    )},
}
DEVIANCE_SCORERS = ("neg_mean_poisson_deviance", "neg_mean_gamma_deviance")
LOG_ERROR_SCORERS = ("neg_mean_squared_log_error", "neg_root_mean_squared_log_error")
UNWEIGHTED_SCORERS = (*LIKELIHOOD_SCORERS, *PARTITION_SCORERS, "neg_max_error")


def oracle(sag_folder):
    hashes = verify_reference([
        LOGISTIC, LOSS, NEWTON, OPTIMIZE, EXTMATH, SPLIT, CLASSIFICATION, SCORER, RESPONSE,
        RANKING, METRICS_BASE, ENCODE, PARTITION, EXPECTED_MI, REGRESSION,
        *LIBLINEAR_SOURCES, *SAG_SOURCES,
        "sklearn/linear_model/_base.py", "sklearn/utils/_random.pxd",
        "sklearn/utils/_typedefs.pxd", "sklearn/_loss/_loss.pxd",
    ])
    print(f"Pinned scikit-learn source hashes {hashes}")
    print(f"Support wheel {support_version}")
    # The locked support wheel predates these namespace and Cython spellings.
    if not hasattr(_cd_fast, "enet_coordinate_descent_sparse"):
        _cd_fast.enet_coordinate_descent_sparse = _cd_fast.sparse_enet_coordinate_descent
    if not hasattr(_array_api, "_swapaxes"):
        _array_api._swapaxes = lambda array, a, b, xp=None: np.swapaxes(array, a, b)
    if not hasattr(_array_api, "_unravel_index"):
        _array_api._unravel_index = lambda indices, shape, xp=None: np.unravel_index(indices, shape)
    if not hasattr(fixes, "_is_gil_enabled"):
        fixes._is_gil_enabled = sys._is_gil_enabled
    loss = load_pinned(LOSS, register=True)
    newton = load_pinned(NEWTON, register=True)
    optimize = load_pinned(OPTIMIZE, register=True)
    coordinate, hashes = load_pinned_coordinate(FAMILY / "algorithms/logistic_cv")
    print(f"Pinned coordinate source hashes {hashes}")
    newton.enet_coordinate_descent = coordinate.cd_fast.enet_coordinate_descent
    newton.enet_coordinate_descent_gram = coordinate.cd_fast.enet_coordinate_descent_gram
    newton._pre_fit = coordinate._pre_fit
    split = load_pinned(SPLIT)
    logistic = load_pinned(LOGISTIC)
    metrics = load_pinned(CLASSIFICATION)
    encode = load_pinned(ENCODE)
    with patch.multiple(_encode, _encode_labels=encode._encode_labels, _unique=encode._unique, create=True):
        ranking = load_pinned(RANKING)
    base = load_pinned(METRICS_BASE)
    ranking._average_binary_score = base._average_binary_score
    ranking._average_multiclass_ovo_score = base._average_multiclass_ovo_score
    scorer = load_pinned(SCORER)
    regression = load_pinned(REGRESSION)
    for name, function in REGRESSION_SCORERS.items():
        metric = getattr(regression, function)
        pinned_code(metric, REGRESSION)
        scorer._SCORERS[name]._score_func = metric
    partition = load_pinned(PARTITION)
    for name in PARTITION_SCORERS:
        metric = getattr(partition, name)
        pinned_code(metric, PARTITION)
        scorer._SCORERS[name]._score_func = metric
    scorer.class_likelihood_ratios = metrics.class_likelihood_ratios
    pinned_code(metrics.class_likelihood_ratios, CLASSIFICATION)
    for name in LIKELIHOOD_SCORERS:
        pinned_code(scorer._SCORERS[name]._score_func, SCORER)
    scorer._get_response_values = load_pinned(RESPONSE)._get_response_values
    for name, metric in (
        ("accuracy", metrics.accuracy_score),
        ("balanced_accuracy", metrics.balanced_accuracy_score),
        ("matthews_corrcoef", metrics.matthews_corrcoef),
        ("neg_log_loss", metrics.log_loss),
        ("neg_brier_score", metrics.brier_score_loss),
        ("d2_log_loss_score", metrics.d2_log_loss_score),
        ("d2_brier_score", metrics.d2_brier_score),
    ):
        scorer._SCORERS[name]._score_func = metric
        pinned_code(metric, CLASSIFICATION)
    for name in ROC_SCORERS:
        scorer._SCORERS[name]._score_func = ranking.roc_auc_score
    scorer._SCORERS["average_precision"]._score_func = ranking.average_precision_score
    scorer._SCORERS["top_k_accuracy"]._score_func = ranking.top_k_accuracy_score
    pinned_code(ranking.average_precision_score, RANKING)
    pinned_code(ranking.precision_recall_curve, RANKING)
    pinned_code(ranking.top_k_accuracy_score, RANKING)
    for name in LABEL_METRICS:
        metric = getattr(metrics, f"{name}_score")
        pinned_code(metric, CLASSIFICATION)
        scorer._SCORERS[name]._score_func = metric
        for average in (*LABEL_AVERAGES, "samples"):
            scorer._SCORERS[f"{name}_{average}"]._score_func = metric
    pinned_code(ranking.roc_auc_score, RANKING)
    pinned_code(ranking._binary_roc_auc_score, RANKING)
    pinned_code(ranking._average_multiclass_ovo_score, METRICS_BASE)
    logistic.get_scorer = scorer.get_scorer
    logistic.make_scorer = scorer.make_scorer
    pinned_code(logistic.get_scorer, SCORER)
    logistic.check_cv = split.check_cv
    logistic.sag_solver = load_pinned_sag(sag_folder)
    logistic.row_norms = load_pinned(EXTMATH).row_norms
    pinned_code(logistic.row_norms, EXTMATH)
    logistic._fit_liblinear = load_pinned(SVM_BASE)._fit_liblinear
    pinned_code(logistic._fit_liblinear, SVM_BASE)
    assert logistic.LinearModelLoss is loss.LinearModelLoss
    assert logistic.NewtonCholeskySolver is newton.NewtonCholeskySolver
    assert logistic._newton_cg is optimize._newton_cg
    pinned_code(loss.LinearModelLoss.loss_gradient, LOSS)
    pinned_code(loss.LinearModelLoss.gradient_hessian, LOSS)
    pinned_code(loss.LinearModelLoss.gradient_hessian_product, LOSS)
    pinned_code(newton.NewtonCholeskySolver.inner_solve, NEWTON)
    for solver in ("NewtonCDSolver", "NewtonCDGramSolver"):
        assert getattr(logistic, solver) is getattr(newton, solver)
        pinned_code(getattr(newton, solver).inner_solve, NEWTON)
    pinned_code(optimize._newton_cg, OPTIMIZE)
    pinned_code(split.StratifiedKFold._make_test_folds, SPLIT)
    pinned_code(logistic._log_reg_scoring_path, LOGISTIC)
    pinned_code(logistic._logistic_regression_path, LOGISTIC)
    pinned_code(logistic.LogisticRegressionCV.fit, LOGISTIC)

    # The pinned binary fold wrapper passes pos_label=1 and also expands
    # the qualified scorer's pos_label=None. Verify the duplicate argument,
    # then drop the redundant keyword. Nonbinary averages ignore pos_label.
    X = np.arange(24.0).reshape(12, 2)
    y = np.arange(12) % 2
    try:
        logistic.LogisticRegressionCV(
            Cs=[1.0], cv=3, scoring="f1_macro", use_legacy_attributes=False,
        ).fit(X, y)
    except TypeError as error:
        assert "multiple values for keyword argument 'pos_label'" in str(error), error
    else:
        raise AssertionError("Expected the pinned binary fold scorer to pass pos_label twice")
    return logistic.LogisticRegressionCV, split.StratifiedKFold, scorer.get_scorer


def class_probability(estimator, X, y, *, sample_weight=None):
    """Mean probability assigned to the observed class, plus routing probes."""
    labels = estimator.classes_
    targets = np.asarray(y).ravel()
    probabilities = estimator.predict_proba(X).astype(np.float64)
    correct = probabilities[np.arange(targets.size), np.searchsorted(labels, targets)]
    return (np.average(correct, weights=sample_weight) + 0.01 * float(labels[0])
            + (0.02 if sample_weight is None else 0.0))


def fixtures():
    rng = np.random.default_rng(812)
    for bits in (32, 64):
        dtype = np.float32 if bits == 32 else np.float64
        scoring_grid = dict(
            Cs=[.1, 1., 10.], cv=3, refit=True, fit_intercept=True,
            max_iter=120, tol=1e-5 if bits == 32 else 1e-8, solver="newton-cholesky",
        )
        for classes in (2, 3, 5):
            labels = np.array([-3, 8, 12, 40, 90])[:classes]
            indices = rng.permutation(np.arange(73) % classes)
            y = labels[indices]
            X = (rng.normal(size=(y.size, 4)) + .35 * indices[:, None]).astype(dtype)
            Z = rng.normal(size=(22, X.shape[1])).astype(dtype)
            sw = rng.choice([0, .2, 1, 1.3, 2.5], y.size).astype(dtype)
            if classes == 2:
                defaults = dict(Cs=[.1, 1., 10.], cv=3, refit=True, fit_intercept=True,
                                max_iter=100, tol=1e-4)
                yield (f"{bits}-2-bool-defaults", bits, defaults, X, indices == 1, Z, None)
                yield (f"{bits}-2-bool-scoring-neg_log_loss", bits,
                       scoring_grid | {"scoring": "neg_log_loss", "refit": False,
                                       "class_weight": "balanced"},
                       X, (indices == 1)[:, None], Z, sw)
            for scoring in ("accuracy", "warn", "balanced_accuracy", "matthews_corrcoef",
                            *PROBABILITY_SCORERS):
                yield (f"{bits}-{classes}-scoring-{scoring}", bits,
                       scoring_grid | {"scoring": scoring}, X, y, Z, None)
            for scoring in REGRESSION_SCORERS:
                if scoring in DEVIANCE_SCORERS:
                    continue
                target = y + 4 if scoring in LOG_ERROR_SCORERS else y
                yield (f"{bits}-{classes}-scoring-{scoring}", bits,
                       scoring_grid | {"scoring": scoring}, X, target, Z, None)
                if scoring not in UNWEIGHTED_SCORERS:
                    yield (f"{bits}-{classes}-scoring-weighted-{scoring}", bits,
                           scoring_grid | {"scoring": scoring, "refit": False,
                                           "class_weight": "balanced"},
                           X, target[:, None], Z, sw)
            for scoring in (LIKELIHOOD_SCORERS if classes == 2 else ()):
                yield (f"{bits}-{classes}-scoring-{scoring}", bits,
                       scoring_grid | {"scoring": scoring}, X, y, Z, None)
                yield (f"{bits}-{classes}-scoring-nonrefit-{scoring}", bits,
                       scoring_grid | {"scoring": scoring, "refit": False},
                       X, y, Z, None)
            # One test fold contains a single class. Negative log loss must
            # still use the global class order and the effective fit weights.
            one_class_test = np.flatnonzero(indices == classes - 1)[::2]
            splits = [
                (np.setdiff1d(np.arange(y.size), one_class_test), one_class_test),
                (np.arange(37, y.size), np.arange(37)),
            ]
            yield (f"{bits}-{classes}-scoring-weighted", bits,
                   scoring_grid | {"scoring": "neg_log_loss", "refit": False, "cv": splits,
                                   "class_weight": {-3: 1.7}, "fit_intercept": False},
                   X, y[:, None], Z, sw)
            for scenario, options, weights in (
                ("unweighted", {}, None),
                ("sample-weight", {"refit": False}, sw),
                ("class-weight", {"class_weight": {-3: 1.7}}, None),
                ("both-weights", {"refit": False, "cv": splits, "class_weight": "balanced"}, sw),
            ):
                yield (f"{bits}-{classes}-scoring-custom-{scenario}", bits,
                       scoring_grid | {"scoring": class_probability} | options,
                       X, y[:, None], Z, weights)
            for scoring in PARTITION_SCORERS:
                yield (f"{bits}-{classes}-scoring-{scoring}", bits,
                       scoring_grid | {"scoring": scoring}, X, y, Z, None)
                if classes == 3:
                    yield (f"{bits}-{classes}-scoring-missing-class-{scoring}", bits,
                           scoring_grid | {"scoring": scoring, "cv": splits, "refit": False},
                           X, y, Z, None)
            for scoring in ("balanced_accuracy", "matthews_corrcoef"):
                yield (f"{bits}-{classes}-scoring-weighted-{scoring}", bits,
                       scoring_grid | {"scoring": scoring, "refit": False, "cv": splits},
                       X, y[:, None], Z, sw)
            for scoring in PROBABILITY_SCORERS[1:]:
                # Keep the D² comparison folds away from a degenerate baseline.
                if scoring == "neg_brier_score":
                    probability_splits = splits
                elif classes > 2:
                    partial_test = np.flatnonzero(indices != classes - 1)[::2]
                    probability_splits = [
                        (np.setdiff1d(np.arange(y.size), partial_test), partial_test),
                        splits[1],
                    ]
                else:
                    probability_splits = 3
                yield (f"{bits}-{classes}-scoring-weighted-{scoring}", bits,
                       scoring_grid | {"scoring": scoring, "cv": probability_splits, "refit": False,
                                       "class_weight": {-3: 1.7}},
                       X, y, Z, sw)
            # Exercise public binary scoring with label 1 at either end of
            # the sorted class list. Folds always use the higher label.
            binary_y = np.where(indices == 1, 1, -3) if bits == 32 else np.where(indices == 1, 8, 1)
            for scoring in ("average_precision", "top_k_accuracy"):
                ranking_y = binary_y if classes == 2 and scoring == "average_precision" else y
                yield (f"{bits}-{classes}-scoring-{scoring}", bits,
                       scoring_grid | {"scoring": scoring}, X, ranking_y, Z, None)
                # Multiclass average precision infers its score columns from the
                # observed targets. Top-k can use the full fitted class ordering.
                ranking_splits = 3 if classes > 2 and scoring == "average_precision" else splits
                yield (f"{bits}-{classes}-scoring-weighted-{scoring}", bits,
                       scoring_grid | {"scoring": scoring, "refit": False, "cv": ranking_splits,
                                       "class_weight": "balanced"},
                       X, ranking_y[:, None], Z, sw)
            for name in LABEL_METRICS:
                for average in LABEL_AVERAGES:
                    scoring = f"{name}_{average}"
                    yield (f"{bits}-{classes}-scoring-{scoring}", bits,
                           scoring_grid | {"scoring": scoring}, X, y, Z, None)
                    yield (f"{bits}-{classes}-scoring-weighted-{scoring}", bits,
                           scoring_grid | {"scoring": scoring, "refit": False, "cv": splits},
                           X, y[:, None], Z, sw)
                if classes == 2:
                    yield (f"{bits}-{classes}-scoring-{name}", bits,
                           scoring_grid | {"scoring": name}, X, binary_y, Z, None)
                    yield (f"{bits}-{classes}-scoring-weighted-{name}", bits,
                           scoring_grid | {"scoring": name, "refit": False, "cv": splits},
                           X, binary_y[:, None], Z, sw)
            for scoring in ROC_SCORERS if classes == 2 else ROC_SCORERS[1:]:
                yield (f"{bits}-{classes}-scoring-{scoring}", bits,
                       scoring_grid | {"scoring": scoring}, X, y, Z, None)
                if classes == 2 or scoring.startswith("roc_auc_ovr"):
                    yield (f"{bits}-{classes}-scoring-weighted-{scoring}", bits,
                           scoring_grid | {"scoring": scoring, "refit": False}, X, y, Z, sw)
                if classes > 2 and scoring in ("roc_auc_ovr_weighted", "roc_auc_ovo", "roc_auc_ovo_weighted"):
                    partial_test = np.flatnonzero(indices < classes - 1)[::2]
                    partial_splits = [
                        (np.setdiff1d(np.arange(y.size), partial_test), partial_test), splits[1],
                    ]
                    yield (f"{bits}-{classes}-scoring-missing-class-{scoring}", bits,
                           scoring_grid | {"scoring": scoring, "cv": partial_splits, "refit": False},
                           X, y, Z, None)
            for scenario in (
                "defaults", "ordered", "nonrefit", "weighted", "balanced", "explicit",
                "unpenalized", "no-intercept", "short-budget", "tie", "explicit-splits",
            ):
                params = dict(Cs=10, refit=scenario != "nonrefit",
                              fit_intercept=scenario != "no-intercept",
                              max_iter=1 if scenario == "short-budget" else 100,
                              tol=1e-4 if scenario == "defaults" else 1e-7)
                weights = sw if scenario in ("weighted", "balanced", "explicit") else None
                sample_matrix, probe = X, Z
                if scenario != "defaults":
                    params["cv"] = 3
                    params["Cs"] = [1., .04, .4]
                if scenario == "unpenalized":
                    params["Cs"] = [.1, np.inf]
                if scenario == "explicit-splits":
                    # One training fold omits the last class. Its columns still use
                    # the global class domain, in sorted order.
                    params["fit_intercept"] = False
                    params["cv"] = [
                        (np.flatnonzero(indices != classes - 1),
                         np.flatnonzero(indices == classes - 1)),
                        (np.arange(37, y.size), np.arange(37)),
                    ]
                if scenario == "balanced":
                    params["class_weight"] = "balanced"
                if scenario == "explicit":
                    params["class_weight"] = {-3: 1.7}
                if scenario == "tie":
                    sample_matrix, probe = np.zeros_like(X), np.zeros_like(Z)
                    params["fit_intercept"] = False
                target = y[:, None] if scenario == "weighted" else y
                yield f"{bits}-{classes}-{scenario}", bits, params, sample_matrix, target, probe, weights
                if scenario in ("defaults", "nonrefit", "balanced", "unpenalized",
                                "no-intercept", "tie"):
                    for solver in ("newton-cg", "newton-cholesky"):
                        yield (f"{bits}-{classes}-{solver}-{scenario}", bits,
                               params | {"solver": solver}, sample_matrix, target, probe, weights)

                if scenario in ("nonrefit", "weighted", "unpenalized", "no-intercept", "tie"):
                    solvers = ("newton-cd", "newton-cd-gram") if classes == 2 else ("newton-cd-gram",)
                    for solver in solvers:
                        ratios = np.array([0.] if scenario == "unpenalized" else [0.45, 1., 0.])
                        options = params | {
                            "solver": solver, "l1_ratios": ratios,
                            "tol": 1e-5 if bits == 32 else 1e-6,
                        }
                        if scenario == "nonrefit":
                            # Keep the default accuracy scorer away from numerical
                            # ties between intercept-only models on balanced folds.
                            options["Cs"] = [1., .25, .4]
                        yield (f"{bits}-{classes}-{solver}-{scenario}", bits,
                               options, sample_matrix, target, probe, weights)
                        if scenario == "nonrefit":
                            yield (f"{bits}-{classes}-{solver}-l1-nonrefit", bits,
                                   options | {"l1_ratios": np.array([1.])},
                                   sample_matrix, target, probe, weights)
            for solver, penalty, grid_name, ratios in (
                ("lbfgs", "l2", "mixed", [0.45, 1.0]),
                ("newton-cd-gram", "l2", "mixed", [1.0, 0.45]),
                ("newton-cd-gram", "l1", "omitted", None),
                ("newton-cd-gram", "l1", "mixed", [0.45, 0.0]),
                ("newton-cd-gram", "elasticnet", "mixed", [0.45, 1.0, 0.0]),
                ("newton-cd-gram", "elasticnet", "all-l1", [1.0]),
            ):
                for refit in (False, True):
                    params = dict(
                        Cs=[1., .25, .4], cv=3, refit=refit, fit_intercept=False,
                        max_iter=100, tol=1e-5 if bits == 32 else 1e-6,
                        solver=solver, penalty=penalty,
                        l1_ratios=None if ratios is None else np.array(ratios),
                    )
                    ident = f"{bits}-{classes}-{solver}-penalty-{penalty}-{grid_name}-{int(refit)}"
                    yield ident, bits, params, X, y, Z, sw

        # Deviance requires positive encoded predictions. Hold out only
        # upper-class rows and keep the classes well separated in training.
        coordinates = np.tile(np.array([-5., 0., 5.]), 8)
        groups = np.arange(coordinates.size) % 3
        deviance_X = coordinates[:, None].astype(dtype)
        deviance_y = np.array([2, 7, 13])[groups]
        deviance_y[4], deviance_y[5] = deviance_y[5], deviance_y[4]
        full_rows = np.arange(groups.size)
        deviance_splits = [
            (np.setdiff1d(full_rows, test), test)
            for test in (np.array([4, 5, 7, 8]), np.array([13, 14, 16, 17]))
        ]
        for scoring in DEVIANCE_SCORERS:
            for weighted in (False, True):
                yield (f"{bits}-3-scoring-{scoring}-{int(weighted)}", bits,
                       scoring_grid | {"Cs": [1., 10., 100.], "cv": deviance_splits,
                                       "scoring": scoring},
                       deviance_X, deviance_y, deviance_X,
                       (1 + full_rows % 4).astype(dtype) if weighted else None)

        rng_liblinear = np.random.default_rng(64)
        indices = rng_liblinear.permutation(np.arange(63) % 2)
        y = np.array([-3, 8])[indices]
        X = (rng_liblinear.normal(size=(len(y), 5)) + 0.9 * indices[:, None]).astype(dtype)
        Z = rng_liblinear.normal(size=(20, 5)).astype(dtype)
        sw = rng_liblinear.choice([0, .3, 1, 2], len(y)).astype(dtype)
        base = dict(solver="liblinear", Cs=[0.8, 0.06, 2.5], cv=3, refit=True,
                    fit_intercept=True, random_state=392, tol=1e-8, max_iter=200)
        for mode, options in (
            ("primal-l2", {}),
            ("primal-l1", {"l1_ratios": [1.0, 1.0]}),
            ("dual-l2", {"dual": True}),
            ("explicit-l1", {"penalty": "l1", "l1_ratios": [0.25, 0.0]}),
        ):
            for scenario, updates, weights in (
                ("refit", {"intercept_scaling": 2.3, "class_weight": "balanced"}, sw),
                ("nonrefit", {"refit": False, "fit_intercept": False}, None),
                ("short-budget", {"max_iter": 2, "intercept_scaling": 0.6}, None),
            ):
                yield (f"{bits}-liblinear-{mode}-{scenario}", bits,
                       base | options | updates, X, y, Z, weights)

        for classes in (2, 3):
            rng_sag = np.random.default_rng(316)
            codes = rng_sag.permutation(np.arange(57) % classes)
            y = np.array([-3, 8, 12])[codes]
            X = (rng_sag.normal(size=(len(y), 4)) + .8 * codes[:, None]).astype(dtype)
            # With stratified CV this row is absent from at least one fold's
            # training set. All candidates still use its contribution to L.
            X[0] *= 4
            Z = rng_sag.normal(size=(17, X.shape[1])).astype(dtype)
            sw = rng_sag.choice([0., .3, 1., 2.], len(y)).astype(dtype)
            base = dict(Cs=[.75, .06, 2.5], cv=3, refit=True, fit_intercept=True,
                        max_iter=2, tol=0, random_state=937)
            for solver, options in (
                ("sag", {}),
                ("saga", {"l1_ratios": np.array([0., .35, 1.])}),
                ("saga", {"penalty": "l1"}),
                ("saga", {"penalty": "elasticnet", "l1_ratios": np.array([.35, .85])}),
            ):
                mode = options.get("penalty", "default")
                for scenario, updates in (
                    ("short-budget", {}),
                    ("averaged-short-budget", {"refit": False, "fit_intercept": False}),
                    ("converged", {"max_iter": 1600, "tol": 2e-5}),
                ):
                    yield (f"{bits}-{classes}-{solver}-{mode}-{scenario}", bits,
                           base | options | updates | {"solver": solver}, X, y, Z, sw)
            yield (f"{bits}-{classes}-sag-unpenalized-short-budget", bits,
                   base | {"solver": "sag", "Cs": [np.inf, 2.5]}, X, y, Z, None)
            if classes == 3:
                # A fold missing a class below the highest encoded label still
                # uses all three outputs in the pinned solver.
                splits = [
                    (np.flatnonzero(codes > 0), np.flatnonzero(codes == 0)),
                    (np.arange(30), np.arange(30, len(y))),
                ]
                yield (f"{bits}-3-saga-missing-first-class-short-budget", bits,
                       base | {"cv": splits, "solver": "saga", "refit": False},
                       X, y, Z, sw)


def add_solver_options(params, native):
    for key in ("solver", "penalty", "intercept_scaling", "random_state", "scoring"):
        if key in params and (key != "scoring" or params[key] is not class_probability):
            native[key] = params[key]
    if "dual" in params:
        native["dual"] = int(params["dual"])


def rejections(estimator, lines):
    """Verify invalid input is rejected by both implementations."""
    X = np.arange(24.0).reshape(12, 2)
    y = np.arange(12) % 2
    base = dict(Cs=3, cv=3, tol=1e-4, max_iter=100)
    rejected = {}
    for ident, updates, arrays in (
        ("Cs-count", {"Cs": 0}, {}),
        ("negative-tol", {"tol": -1.0}, {}),
        ("one-class", {}, {"y": np.zeros_like(y)}),
        ("fold-count", {"cv": 13}, {}),
        ("weight-length", {}, {"sw": np.ones(11)}),
        ("nonfinite-X", {}, {"X": np.full_like(X, np.inf)}),
        ("lbfgs-l1", {"l1_ratios": [.5]}, {}),
        ("negative-ratio", {"solver": "newton-cd", "l1_ratios": [-.1]}, {}),
        ("newton-cd-multiclass", {"solver": "newton-cd"}, {"y": np.arange(12) % 3}),
        ("liblinear-multiclass", {"solver": "liblinear"}, {"y": np.arange(12) % 3}),
        ("liblinear-mixed", {"solver": "liblinear", "l1_ratios": [0., 1.]}, {}),
        ("liblinear-elasticnet", {"solver": "liblinear", "penalty": "elasticnet", "l1_ratios": [.5]}, {}),
        ("liblinear-dual-l1", {"solver": "liblinear", "dual": True, "l1_ratios": [1.]}, {}),
        ("lbfgs-dual", {"dual": True}, {}),
        ("liblinear-invalid-seed", {"solver": "liblinear", "random_state": -1}, {}),
        ("liblinear-one-class-fold", {"solver": "liblinear", "cv": [
            (np.flatnonzero(y == 0), np.flatnonzero(y == 1))
        ]}, {}),
        ("sag-l1", {"solver": "sag", "l1_ratios": [1.]}, {}),
        ("sag-elasticnet", {"solver": "sag", "penalty": "elasticnet", "l1_ratios": [.5]}, {}),
        ("saga-dual", {"solver": "saga", "dual": True}, {}),
        ("unknown-penalty", {"penalty": "none"}, {}),
        ("unknown-scorer", {"scoring": "not_a_scorer"}, {}),
        ("nonstandard-f1-suffix", {"scoring": "f1_binary"}, {}),
        ("multiclass-binary-precision", {"scoring": "precision"}, {"y": np.arange(12) % 3}),
        ("single-label-jaccard-samples", {"scoring": "jaccard_samples"}, {"y": np.arange(12) % 3}),
        ("multiclass-positive-likelihood-ratio", {"scoring": "positive_likelihood_ratio"},
         {"y": np.arange(12) % 3}),
        ("weighted-negative-likelihood-ratio", {"scoring": "neg_negative_likelihood_ratio"},
         {"sw": np.ones(12)}),
        ("class-weighted-positive-likelihood-ratio",
         {"scoring": "positive_likelihood_ratio", "class_weight": "balanced"}, {}),
        ("class-weighted-adjusted-rand-score",
         {"scoring": "adjusted_rand_score", "class_weight": "balanced"}, {}),
        ("weighted-adjusted-rand-score", {"scoring": "adjusted_rand_score"}, {"sw": np.ones(12)}),
        ("weighted-max-error", {"scoring": "neg_max_error"}, {"sw": np.ones(12)}),
        ("class-weighted-max-error", {"scoring": "neg_max_error", "class_weight": "balanced"}, {}),
        ("gamma-zero-encoded-target", {"scoring": "neg_mean_gamma_deviance"}, {}),
        ("multiclass-roc-auc", {"scoring": "roc_auc"}, {"y": np.arange(12) % 3}),
        ("average-precision-missing-fold-class", {"scoring": "average_precision", "cv": [
            (np.arange(3, 12), np.array([0, 1])),
        ]}, {"y": np.arange(12) % 3}),
        ("weighted-multiclass-ovo", {"scoring": "roc_auc_ovo"},
         {"y": np.arange(12) % 3, "sw": np.ones(12)}),
        ("class-weighted-multiclass-ovo", {"scoring": "roc_auc_ovo_weighted", "class_weight": "balanced"},
         {"y": np.arange(12) % 3}),
        ("explicit-lbfgs-l1", {"penalty": "l1"}, {}),
        ("explicit-lbfgs-elasticnet", {"penalty": "elasticnet", "l1_ratios": [0.]}, {}),
        ("elasticnet-missing-ratios", {"solver": "newton-cd", "penalty": "elasticnet"}, {}),
        ("elasticnet-empty-ratios", {"solver": "newton-cd", "penalty": "elasticnet", "l1_ratios": []}, {}),
        ("elasticnet-invalid-ratio", {"solver": "newton-cd", "penalty": "elasticnet", "l1_ratios": [1.1]}, {}),
    ):
        params = base | updates
        data = dict(X=X, y=y, Z=X) | arrays
        try:
            estimator(**params, use_legacy_attributes=False).fit(
                data["X"], data["y"], sample_weight=data.get("sw"),
            )
        except (ValueError, TypeError) as error:
            weighted = "sw" in arrays or params.get("class_weight") is not None
            if weighted and params.get("scoring") in UNWEIGHTED_SCORERS:
                assert isinstance(error, TypeError) and "sample_weight" in str(error), error
                rejected[ident] = "TypeError"
            else:
                assert isinstance(error, ValueError), error
                rejected[ident] = "ValueError"
        else:
            raise AssertionError(f"Reference accepted invalid case {ident}")
        if "l1_ratios" in params:
            data["l1_ratios"] = params["l1_ratios"]
        native = dict(count=params["Cs"], tol=params["tol"], max_iter=params["max_iter"],
                      class_weight=params.get("class_weight", "none"), refit=1, intercept=1)
        add_solver_options(params, native)
        if isinstance(params["cv"], int):
            native["folds"] = params["cv"]
        else:
            for suffix, (train, test) in zip(("a", "b"), params["cv"]):
                data[f"train_{suffix}"], data[f"test_{suffix}"] = train, test
        lines.append(case_line(ident, 64, native, data))
    return rejected


def check_boundary_score(actual, reference, X, y, test):
    """Check the one sign flip near zero without relaxing any other fold score."""
    fold, candidate, n_cs = 2, 1, 10
    paths = [result["path"].reshape(5, 1, n_cs, 1, -1) for result in (actual, reference)]
    scores = [result["scores"].reshape(5, n_cs).copy() for result in (actual, reference)]
    decisions = []
    for path, score in zip(paths, scores, strict=True):
        coef = path[fold, 0, candidate, 0]
        decision = X[test].astype(np.float64) @ coef[:-1] + coef[-1]
        labels = np.where(decision > 0, reference["classes"][1], reference["classes"][0])
        np.testing.assert_allclose(score[fold, candidate], np.mean(labels == y[test]), atol=3e-7)
        decisions.append(decision)
        score[fold, candidate] = 0
    changed = (decisions[0] > 0) != (decisions[1] > 0)
    assert np.count_nonzero(changed) <= 1
    for decision in decisions:
        assert np.all(np.abs(decision[changed]) < 1e-3)
    np.testing.assert_allclose(*scores, rtol=0, atol=3e-7)


def main(binaries):
    build = binaries[0].parent
    sag_folder = build / "sag_reference"
    sag_folder.mkdir(exist_ok=True)
    estimator, stratified_folds, get_scorer = oracle(sag_folder)
    lines = {32: [], 64: []}
    custom_lines = {32: [], 64: []}
    boolean_lines = {32: [], 64: []}
    expected = {}
    solver_options, widened, legacy_cases = {}, {}, {}
    with warnings.catch_warnings(), patch.object(_liblinear, "train_wrap", load_pinned_liblinear(build)):
        warnings.simplefilter("ignore")
        for ident, bits, params, X, y, Z, sw in fixtures():
            arrays = dict(X=X, y=y, Z=Z)
            if sw is not None:
                arrays["sw"] = sw
            native_params = dict(refit=int(params["refit"]), intercept=int(params["fit_intercept"]),
                                 max_iter=params["max_iter"], tol=params["tol"],
                                 class_weight="explicit" if isinstance(params.get("class_weight"), dict)
                                 else params.get("class_weight", "none"),
                                 count=params["Cs"] if isinstance(params["Cs"], int) else 10)
            add_solver_options(params, native_params)
            solver_options[ident] = params
            check_legacy = ident.split("-", 2)[2] in {
                "ordered", "short-budget", "nonrefit", "scoring-accuracy",
                "newton-cd-gram-penalty-elasticnet-mixed-0",
                "newton-cd-gram-penalty-l1-omitted-1",
                "newton-cd-gram-penalty-l1-mixed-1",
            }
            if check_legacy:
                native_params["legacy"] = 1
            if params.get("l1_ratios") is not None:
                arrays["l1_ratios"] = params["l1_ratios"]
            if not isinstance(params["Cs"], int):
                arrays["Cs"] = params["Cs"]
            if isinstance(params.get("cv"), int):
                native_params["folds"] = params["cv"]
            elif "cv" in params:
                for suffix, (train, test) in zip(("a", "b"), params["cv"], strict=True):
                    arrays[f"train_{suffix}"] = train
                    arrays[f"test_{suffix}"] = test
            destination = custom_lines if params.get("scoring") is class_probability else lines
            if y.dtype == np.bool_:
                destination = boolean_lines
            destination[bits].append(case_line(ident, bits, native_params, arrays))
            fit_params = params
            if params.get("scoring") in QUALIFIED_LABEL_SCORERS and np.unique(y).size == 2:
                fold_scorer = get_scorer(params["scoring"])
                assert fold_scorer._kwargs["pos_label"] is None
                del fold_scorer._kwargs["pos_label"]
                fit_params = params | {"scoring": fold_scorer}
            try:
                model = estimator(**fit_params, use_legacy_attributes=False).fit(X, y, sample_weight=sw)
            except ValueError as error:
                # The pinned Gram solver promotes the unpenalized multinomial
                # step internally, then sends mixed dtypes to the Float64 loss.
                if not (bits == 32 and params.get("solver") == "newton-cd-gram"
                        and ident.endswith("-unpenalized") and np.unique(y).size > 2
                        and "Buffer dtype mismatch" in str(error)):
                    raise
                X, Z = X.astype(np.float64), Z.astype(np.float64)
                model = estimator(**params, use_legacy_attributes=False).fit(X, y, sample_weight=sw)
            if fit_params is not params:
                model.scoring = params["scoring"]
            if ident == "32-2-defaults":
                _, test = list(stratified_folds(5).split(X, y))[2]
                boundary = (X, y, test)
            ratios = model.l1_ratios_
            if y.dtype == np.bool_:
                assert model.classes_.dtype == model.predict(Z).dtype == y.dtype
            if ratios[0] is None:
                ratios = np.array([float(params.get("penalty") == "l1")])
            expected[ident] = dict(
                Cs=model.Cs_, C=model.C_, l1_ratio=model.l1_ratio_,
                l1_ratios=ratios, classes=model.classes_, coef=model.coef_,
                intercept=model.intercept_, path=model.coefs_paths_.ravel(),
                scores=model.scores_.ravel(), iterations=model.n_iter_.ravel(),
                decision=model.decision_function(Z), predictions=model.predict(Z),
                probability=model.predict_proba(Z), score=model.score(X, y, sample_weight=sw),
            )
            if check_legacy:
                legacy = estimator(**params, use_legacy_attributes=True).fit(X, y, sample_weight=sw)
                legacy_cases[ident] = legacy_result(legacy)
            if (bits == 32 and params.get("solver") in ("sag", "saga")
                    and ident.endswith("-converged")):
                wide = estimator(**params, use_legacy_attributes=False).fit(
                    X.astype(np.float64), y, sample_weight=sw.astype(np.float64),
                )
                widened[ident] = {
                    "path": wide.coefs_paths_.ravel(),
                    "iterations": wide.n_iter_.ravel(),
                    "probability": wide.predict_proba(Z.astype(np.float64)),
                }
        rejected = rejections(estimator, lines[64])

    actual = {}
    for program, cases in zip(
        binaries, (*lines.values(), *custom_lines.values(), *boolean_lines.values()), strict=True,
    ):
        fixtures_file = program.with_suffix(".txt")
        fixtures_file.write_text("\n".join(cases) + "\n")
        results = parse_results(subprocess.check_output([program, fixtures_file], text=True))
        assert not actual.keys() & results.keys()
        actual.update(results)
    assert actual.keys() == expected.keys() | rejected.keys()
    for ident, error_type in rejected.items():
        assert actual[ident]["error"].startswith(f"{error_type}:"), (ident, actual[ident])
    assert any(
        actual[f"{bits}-{classes}-scoring-accuracy"]["C"]
        != actual[f"{bits}-{classes}-scoring-neg_log_loss"]["C"]
        for bits in (32, 64) for classes in (2, 3, 5)
    )
    assert any(
        actual[f"{bits}-{classes}-scoring-accuracy"]["C"]
        != actual[f"{bits}-{classes}-scoring-balanced_accuracy"]["C"]
        for bits in (32, 64) for classes in (2, 3, 5)
    )
    maximum = {}
    for ident, oracle_result in expected.items():
        result = actual[ident]
        legacy = legacy_cases.get(ident, {})
        assert result.keys() == oracle_result.keys() | legacy.keys(), (ident, result.keys())
        if legacy:
            _, folds, cs, *ratios = map(int, legacy["legacy_iterations_shape"])
            iterations = result["iterations"].reshape(folds, ratios[0] if ratios else 1, cs)
            np.testing.assert_array_equal(
                result["legacy_iterations"], iterations.transpose(0, 2, 1).ravel(),
                err_msg=ident,
            )
        bits = int(ident.split("-")[0])
        params = solver_options[ident]
        solver = params.get("solver", "lbfgs")
        custom = params.get("scoring") is class_probability
        if custom:
            candidates = len(params["Cs"])
            np.testing.assert_array_equal(
                result["scores"].reshape(-1, candidates).argmax(axis=1),
                oracle_result["scores"].reshape(-1, candidates).argmax(axis=1),
                err_msg=f"{ident} fold winners",
            )
        errors = maximum.setdefault(solver, {})
        for field, value in widened.get(ident, {}).items():
            atol = 0 if field == "iterations" else 2e-7
            np.testing.assert_allclose(result[field], value, rtol=0, atol=atol,
                                       err_msg=f"{ident} {field} (widened oracle)")
        for name, value in (oracle_result | legacy).items():
            field = name.removeprefix("legacy_")
            if field.startswith(("path_", "scores_")) and not field.endswith("_shape"):
                field = field.rsplit("_", 1)[0]
            if field in ("l1_ratio", "l1_ratios"):
                np.testing.assert_allclose(result[name], value, rtol=0, atol=1e-15, err_msg=ident)
                continue
            if ident == "32-2-defaults" and field == "scores":
                check_boundary_score(result, oracle_result, *boundary)
                continue
            if field == "iterations" and not ident.endswith(("-short-budget", "-tie")):
                assert result[name].shape == value.shape, ident
                assert np.all((result[name] >= 0) & (result[name] <= params["max_iter"])), ident
                if solver not in ("sag", "saga"):
                    continue
                if bits == 32:
                    atol = 16
                    np.testing.assert_allclose(result[field], value, rtol=0, atol=atol, err_msg=ident)
                    errors[field] = max(errors.get(field, 0), int(np.max(np.abs(result[field] - value))))
                    continue
            atol = 0
            if field in ("Cs", "C", "scores", "score"):
                atol = 3e-7 if bits == 32 else 3e-12
            if field in ("scores", "score") and (
                params.get("scoring") in PROBABILITY_SCORERS
                or custom
            ):
                atol = 2e-6 if bits == 32 else 2e-8
            if solver == "liblinear" and field in ("coef", "intercept", "path", "decision", "probability"):
                atol = 5e-6 if field == "decision" else 2e-6
            elif solver in ("sag", "saga") and field in ("coef", "intercept", "path", "decision", "probability"):
                atol = 2e-12 if bits == 64 else 3e-6
                if ident in widened:
                    atol = {"coef": 2e-4, "intercept": 2e-4, "path": 1.5e-3,
                            "decision": 5e-4, "probability": 5e-5}[field]
            elif (solver in ("newton-cd", "newton-cd-gram")
                    and field in ("coef", "intercept", "path", "decision", "probability")):
                atol = {"coef": 2e-6, "intercept": 2e-6, "path": 1e-5,
                        "decision": 5e-6, "probability": 5e-7}[field]
            elif field in ("coef", "intercept", "path", "decision", "probability"):
                atol = {"coef": 1e-3, "intercept": 1e-3, "path": 3e-3, "decision": 2e-3,
                        "probability": 4e-4}[field] if bits == 32 else 2e-5
                if ident.endswith("-short-budget"):
                    atol = 4e-5
                if field == "path" and ident.endswith("-defaults"):
                    atol = 8e-3 if bits == 32 else 3e-3
                if solver in ("newton-cg", "newton-cholesky"):
                    if field == "path" and ident.endswith("-defaults") and bits == 32:
                        atol = 5e-3
                    elif field != "path":
                        atol = 5e-7 if field == "probability" else 3e-6
                if bits == 32 and "-scoring-" in ident and field != "path":
                    atol = {"coef": 6e-6, "intercept": 6e-6,
                            "decision": 2e-5, "probability": 3e-6}[field]
            rtol = 1e-12
            regression_scoring = params.get("scoring") in REGRESSION_SCORERS
            if bits == 32 and regression_scoring and field in ("scores", "score"):
                rtol = 2e-6
            if bits == 32 and (regression_scoring or custom) and field == "C" and not params["refit"]:
                # Averaging fold strengths can differ by a Float32 rounding step.
                rtol = 1e-7
            np.testing.assert_allclose(result[name], value, rtol=rtol, atol=atol,
                                       err_msg=f"{ident} {name}")
            finite = np.isfinite(value)
            if np.any(finite):
                difference = np.abs(np.asarray(result[name])[finite] - np.asarray(value)[finite])
                errors[field] = max(errors.get(field, 0), float(difference.max()))
    print(f"PASS: {len(expected)} dense LogisticRegressionCV fits and {len(rejected)} rejections")
    custom_count = sum(map(len, custom_lines.values()))
    print(f"PASS: {len(legacy_cases)} legacy fitted snapshots and {custom_count} custom scorer comparisons")
    for solver, errors in maximum.items():
        print(f"{solver} maximum absolute errors {errors}")


def legacy_result(model):
    result = {
        "legacy_C": model.C_,
        "legacy_l1_ratio": np.asarray(model.l1_ratio_, dtype=np.float64),
        "legacy_l1_ratios": np.asarray(model.l1_ratios_, dtype=np.float64),
    }
    arrays = {"legacy_iterations": model.n_iter_}
    for label, path in model.coefs_paths_.items():
        arrays[f"legacy_path_{label}"] = path
    for label, scores in model.scores_.items():
        arrays[f"legacy_scores_{label}"] = scores
    for name, array in arrays.items():
        result[name] = array.ravel()
        result[f"{name}_shape"] = np.asarray(array.shape)
    return result


if __name__ == "__main__":
    main(tuple(map(Path, sys.argv[1:])))
