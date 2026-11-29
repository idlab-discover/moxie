"""Compare targetless dense CV and search with pinned scikit-learn."""
import ast
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from sklearn.utils import _array_api, _metadata_requests, metadata_routing

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from oracle import ROOT, REVISION, assert_close, compile_pinned_extension, load_pinned, run_native, verify_source


def pinned_helpers(relative, support, *names):
    path = verify_source(relative)
    functions = [
        node for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    namespace = vars(support).copy()
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return {name: namespace[name] for name in names}


# Bridge the pinned modules to the NumPy-only support wheel as in the
# validation and PCA owners' parity checks.
routing = pinned_helpers("sklearn/utils/_metadata_requests.py", _metadata_requests, "_manual_routing")
array_helpers = pinned_helpers("sklearn/utils/_array_api.py", _array_api, "_cov", "_add_to_diagonal")
with (
    patch.multiple(metadata_routing, create=True, **routing),
    patch.multiple(_array_api, create=True, array_device=lambda x: None,
                   move_to=lambda x, **kwargs: np.asarray(x), **array_helpers),
):
    validation = load_pinned("sklearn/model_selection/_validation.py")
    split = load_pinned("sklearn/model_selection/_split.py")
    with patch.dict(sys.modules, {
        "sklearn.model_selection._split": split,
        "sklearn.model_selection._validation": validation,
    }):
        search = load_pinned("sklearn/model_selection/_search.py")
    base_pca = load_pinned("sklearn/decomposition/_base.py")
    with patch.dict(sys.modules, {"sklearn.decomposition._base": base_pca}):
        pca = load_pinned("sklearn/decomposition/_pca.py")
    pipeline = load_pinned("sklearn/pipeline.py")
    scalers = load_pinned("sklearn/preprocessing/_data.py")

# Match the pinned validator's split interpretation as well as its fold execution.
validation.check_cv = split.check_cv
fa = load_pinned("sklearn/decomposition/_factor_analysis.py")
lda_extension = compile_pinned_extension("sklearn/decomposition/_online_lda_fast.pyx")
lda = load_pinned("sklearn/decomposition/_lda.py", extensions={"_online_lda_fast": lda_extension})
kde = load_pinned("sklearn/neighbors/_kde.py")
driver = Path(os.environ.get("MOXIE_UNSUPERVISED_CV_DRIVER", ROOT / "builds/unsupervised_cv_driver"))
rng = np.random.RandomState(2718)
samples = rng.poisson(5, size=(23, 5))


def compare_grid(x, got, tol, estimator, parameter, candidates, prefix):
    reference = search.GridSearchCV(
        estimator, {parameter: candidates}, error_score="raise",
    ).fit(x)
    results = reference.cv_results_
    expected_folds = np.stack([results[f"split{i}_test_score"] for i in range(5)], axis=1)
    for name, expected in {
        "candidates": [params[parameter] for params in results["params"]],
        "ranks": results["rank_test_score"],
        "best_index": [reference.best_index_],
        "best_count": [reference.best_params_[parameter]],
    }.items():
        key = prefix + name
        np.testing.assert_array_equal(got[key], expected, err_msg=f"{x.dtype} {key}")
    for name, expected in {
        "fold_scores": expected_folds,
        "mean_scores": results["mean_test_score"],
        "refit_score": reference.score(x),
        "transform": reference.transform(x),
    }.items():
        key = prefix + name
        assert_close(got[key], expected, tol, f"{x.dtype} {key}")


def negative_perplexity(estimator, x):
    return -estimator.perplexity(x)


for dtype in (np.float32, np.float64):
    x = samples.astype(dtype)
    got = run_native(driver, dtype, [x])
    folds = list(split.KFold(4).split(x))
    groups = np.arange(len(x)) % 6
    reducer = pipeline.make_pipeline(
        scalers.StandardScaler(with_std=False), scalers.StandardScaler(with_mean=False),
        pca.PCA(2, svd_solver="full"),
    )
    cases = [
        ("pca_default", pca.PCA(2, svd_solver="full"), None),
        ("pca_three", pca.PCA(2, svd_solver="full"), 3),
        ("pca_explicit", pca.PCA(2, svd_solver="full"), [folds[3], folds[0]]),
        ("fa", fa.FactorAnalysis(2, svd_method="lapack"), None),
        ("lda", lda.LatentDirichletAllocation(n_components=2, random_state=0, max_iter=3), 3),
        ("kde", kde.KernelDensity(bandwidth=1.3), None),
        ("pipeline_cv", reducer, None),
        ("pipeline_shuffled_cv", reducer, split.KFold(4, shuffle=True, random_state=42)),
        ("pca_stratified", pca.PCA(2, svd_solver="full"), list(split.StratifiedKFold(3).split(x, groups))),
    ]
    # Native decomposition and sklearn use different SVD/reduction kernels.
    tol = 3e-4 if dtype == np.float32 else 2e-8
    for name, estimator, cv in cases:
        expected = validation.cross_val_score(estimator, x, cv=cv, error_score="raise")
        assert_close(got[name], expected, tol, f"{dtype} {name}")
    explicit_validation = validation.cross_validate(
        pca.PCA(2, svd_solver="full"), x, cv=[folds[3], folds[0]], error_score="raise",
    )
    assert_close(got["pca_validate_explicit"], explicit_validation["test_score"], tol,
                 f"{dtype} reordered PCA validation")
    grouped_scores = validation.cross_val_score(
        fa.FactorAnalysis(2, svd_method="lapack"), x, cv=split.GroupKFold(3),
        groups=groups, error_score="raise",
    )
    assert_close(got["fa_grouped"], grouped_scores, tol, f"{dtype} fa_grouped")
    for name, cv in (
        ("lda_perplexity_default", None),
        ("lda_perplexity_explicit", [folds[3], folds[0]]),
        ("lda_perplexity_shuffled", split.KFold(4, shuffle=True, random_state=42)),
    ):
        expected = validation.cross_val_score(
            lda.LatentDirichletAllocation(n_components=2, random_state=0, max_iter=3),
            x, cv=cv, scoring=negative_perplexity, error_score="raise",
        )
        assert_close(got[name], expected, tol, f"{dtype} {name}")
    perplexity = validation.cross_validate(
        lda.LatentDirichletAllocation(n_components=2, random_state=0, max_iter=3),
        x, cv=split.GroupKFold(3), groups=groups, scoring=negative_perplexity,
        return_train_score=True, return_estimator=True, return_indices=True,
        error_score="raise",
    )
    assert_close(got["lda_validate_train"], perplexity["train_score"], tol, f"{dtype} train perplexity")
    assert_close(got["lda_validate_test"], perplexity["test_score"], tol, f"{dtype} test perplexity")
    assert_close(got["lda_validate_components"], [model.components_ for model in perplexity["estimator"]],
                 tol, f"{dtype} returned LDA fold components")
    for side in ("train", "test"):
        for fold, indices in enumerate(perplexity["indices"][side]):
            np.testing.assert_array_equal(got[f"lda_validate_{side}_{fold}"], indices)
    compare_grid(x, got, tol, pca.PCA(svd_solver="full"), "n_components", [2, 1, 3], "grid_")
    compare_grid(x, got, tol, reducer, "pca__n_components", [3, 1, 2], "pipeline_grid_")
print(f"PASS: 26 targetless score cases, 4 detailed validations, and 4 grid searches against sklearn {REVISION}")
