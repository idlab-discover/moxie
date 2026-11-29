"""Compare three-step pipeline composition and PCR search to pinned scikit-learn."""
import ast
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from sklearn.utils import _array_api, _metadata_requests, metadata_routing

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io

io.verify_reference((
    "sklearn/pipeline.py",
    "sklearn/preprocessing/_data.py",
    "sklearn/linear_model/_base.py",
    "sklearn/utils/_array_api.py",
    "sklearn/decomposition/_base.py",
    "sklearn/decomposition/_pca.py",
    "sklearn/model_selection/_search.py",
    "sklearn/model_selection/_split.py",
    "sklearn/model_selection/_validation.py",
    "sklearn/utils/_metadata_requests.py",
))
pipeline = io.load_pinned("sklearn/pipeline.py")
scalers = io.load_pinned("sklearn/preprocessing/_data.py")
linear = io.load_pinned("sklearn/linear_model/_base.py")
array_api = io.load_pinned("sklearn/utils/_array_api.py")
with patch.multiple(_array_api, create=True, _cov=array_api._cov,
                    _add_to_diagonal=array_api._add_to_diagonal):
    io.load_pinned("sklearn/decomposition/_base.py", register=True)
    pca = io.load_pinned("sklearn/decomposition/_pca.py")
io.pinned_code(pipeline.make_pipeline, "sklearn/pipeline.py")
io.pinned_code(pipeline.Pipeline.__getitem__, "sklearn/pipeline.py")
io.pinned_code(scalers.StandardScaler.fit, "sklearn/preprocessing/_data.py")
io.pinned_code(pca.PCA.fit_transform, "sklearn/decomposition/_pca.py")
io.pinned_code(linear.LinearRegression.fit, "sklearn/linear_model/_base.py")

# Supply the pinned routing helper to the NumPy-only support wheel.
routing_source = io.REFERENCE / "sklearn/utils/_metadata_requests.py"
routing_function = next(
    node for node in ast.parse(routing_source.read_text()).body
    if isinstance(node, ast.FunctionDef) and node.name == "_manual_routing"
)
routing = vars(_metadata_requests).copy()
exec(compile(ast.Module(body=[routing_function], type_ignores=[]), str(routing_source), "exec"), routing)
with (
    patch.multiple(metadata_routing, create=True, _manual_routing=routing["_manual_routing"]),
    patch.multiple(_array_api, create=True, array_device=lambda x: None,
                   move_to=lambda x, **kwargs: np.asarray(x)),
):
    validation = io.load_pinned("sklearn/model_selection/_validation.py")
    split = io.load_pinned("sklearn/model_selection/_split.py")
    with patch.dict(sys.modules, {
        "sklearn.model_selection._split": split,
        "sklearn.model_selection._validation": validation,
    }):
        search = io.load_pinned("sklearn/model_selection/_search.py")
validation.check_cv = split.check_cv
io.pinned_code(validation.cross_val_score, "sklearn/model_selection/_validation.py")
io.pinned_code(search.GridSearchCV.fit, "sklearn/model_selection/_search.py")

binary = (
    Path(sys.argv[1]).resolve() if len(sys.argv) > 1
    else ROOT / "builds/tests/pipeline/three_step_parity_driver"
)
fixture = binary.with_suffix(".txt")
rng = np.random.RandomState(2718)
samples = rng.normal(size=(30, 5)) * [1, 2, 3, 4, 5]
targets = samples @ [0.4, -0.2, 0.5, 0.1, -0.3]
cases = {}
for dtype in (np.float32, np.float64):
    X = samples[:24].astype(dtype)
    y = targets[:24].astype(dtype)
    query = samples[24:].astype(dtype)
    cases[str(X.dtype)] = {"X": X, "y": y, "query": query}
fixture.write_text("\n".join(
    io.case_line(name, arrays["X"].dtype.itemsize * 8, {}, arrays)
    for name, arrays in cases.items()
) + "\n")

output = io.run(ROOT, binary, fixture, capture=True).stdout
actual = io.parse_results(output)
assert actual.keys() == cases.keys()
name_lines = ("names ", "duplicates ", "reducer_names ", "reducer_features ", "prefix_features ")
names = {
    (kind, case): step_names
    for kind, case, *step_names in (
        line.split() for line in output.splitlines() if line.startswith(name_lines)
    )
}
for case, arrays in cases.items():
    X, y, query = (arrays[key] for key in ("X", "y", "query"))
    reference = pipeline.make_pipeline(
        scalers.StandardScaler(), pca.PCA(n_components=2, svd_solver="full"), linear.LinearRegression(),
    ).fit(X, y)
    fresh = pipeline.clone(reference).set_params(pca__n_components=1).fit(X, y)
    duplicate = pipeline.make_pipeline(
        scalers.StandardScaler(), scalers.StandardScaler(), linear.LinearRegression(),
    )
    assert names["names", case] == list(reference.named_steps)
    assert names["duplicates", case] == list(duplicate.named_steps)
    assert actual[case]["width"] == reference.n_features_in_
    assert names["prefix_features", case] == list(reference[:-1].get_feature_names_out())
    reducer = pipeline.make_pipeline(
        scalers.StandardScaler(with_std=False), scalers.StandardScaler(with_mean=False),
        pca.PCA(n_components=2, svd_solver="full"),
    )
    training = reducer.fit_transform(X)
    projected = reducer.transform(query)
    reducer_clone = pipeline.clone(reducer).set_params(pca__n_components=1).fit(X)
    assert names["reducer_names", case] == list(reducer.named_steps)
    assert names["reducer_features", case] == list(reducer.get_feature_names_out())
    assert actual[case]["reducer_width"] == reducer.n_features_in_
    prediction = reference.predict(query)
    assert prediction.dtype == X.dtype
    # PCA and least squares use different factorization kernels.
    tol = 3e-4 if X.dtype == np.float32 else 2e-8
    rank_key = "pca__n_components"
    cv_scores = validation.cross_val_score(reference, X, y, error_score="raise")
    grid = search.GridSearchCV(reference, {rank_key: [3, 1, 2]}, error_score="raise").fit(X, y)
    grid_results = grid.cv_results_
    for i, params in enumerate(grid_results["params"]):
        assert actual[case][f"pcr_candidate_{i}"] == params[rank_key]
    np.testing.assert_array_equal(actual[case]["pcr_grid_ranks"][:, 0], grid_results["rank_test_score"])
    assert actual[case]["pcr_grid_best_index"] == grid.best_index_
    assert actual[case]["pcr_grid_best_rank"] == grid.best_params_[rank_key]
    for key, expected in {
        "predict": prediction, "refit_predict": fresh.predict(query), "score": reference.score(X, y),
        "pcr_prefix": reference[:-1].transform(query),
        "pcr_tail": reference[1:].predict(reference[:1].transform(query)),
        "pcr_last": reference[-1:].predict(reference[:-1].transform(query)),
        "pcr_full": reference[:].predict(query),
        "pcr_cv": cv_scores,
        "pcr_grid_folds": np.column_stack([grid_results[f"split{i}_test_score"] for i in range(5)]),
        "pcr_grid_means": grid_results["mean_test_score"][:, None],
        "pcr_grid_predict": grid.predict(query),
        "pcr_grid_refit_score": grid.score(X, y),
        "reducer_training": training,
        "reducer_transform": projected,
        "reducer_inverse": reducer.inverse_transform(projected),
        "reducer_score": reducer.score(query),
        "reducer_refit": reducer_clone.transform(query),
        "reducer_middle": reducer[1:2].transform(query),
        "reducer_prefix": reducer[:-1].transform(query),
        "reducer_full": reducer[:].transform(query),
    }.items():
        io.close(actual[case][key], expected, tol, tol, f"{case} {key}")

print(f"PASS: three-step pipelines, slices, PCR CV and PCR grid search in both dtypes against sklearn {io.REVISION}")
