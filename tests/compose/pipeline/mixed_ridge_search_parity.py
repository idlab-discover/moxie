"""Compare dense and mixed-table pipeline search against pinned scikit-learn."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "columns"))
from mixed_parity import ROOT, compose, data, encoders, impute, io, pipeline


def main(*, include_scaled=True, include_mixed=True):
    ridge_base = "sklearn/linear_model/_base.py"
    ridge_source = "sklearn/linear_model/_ridge.py"
    split_source = "sklearn/model_selection/_split.py"
    validation_source = "sklearn/model_selection/_validation.py"
    search_source = "sklearn/model_selection/_search.py"
    indexing_source = "sklearn/utils/metaestimators.py"
    io.verify_reference([
        ridge_base, ridge_source, split_source, validation_source, search_source, indexing_source,
    ])
    io.load_pinned(ridge_base, register=True)
    ridge = io.load_pinned(ridge_source)
    indexing = io.load_pinned(indexing_source)
    split = io.load_pinned(split_source, register=True)
    validation = io.load_pinned(validation_source, register=True)
    # Use the pinned row-indexing implementation in each fold.
    validation._safe_split = indexing._safe_split
    search = io.load_pinned(search_source)
    for method, source in [
        (pipeline.Pipeline.fit, "sklearn/pipeline.py"),
        (ridge.Ridge.fit, ridge_source),
        (split.KFold._iter_test_indices, split_source),
        (validation.cross_val_score, validation_source),
        (validation._fit_and_score, validation_source),
        (validation._safe_split, indexing_source),
        (search.GridSearchCV.fit, search_source),
    ]:
        io.pinned_code(method, source)
    assert search._fit_and_score is validation._fit_and_score

    def check(case, model, train, y, test):
        cv = split.KFold(n_splits=3)
        scores = validation.cross_val_score(model, train, y, cv=cv, error_score="raise")
        grid = search.GridSearchCV(
            model, {"ridge__alpha": [25.0, 1.0, 0.1]}, cv=cv, error_score="raise",
        ).fit(train, y)
        expected = {
            "cv": scores,
            "candidate_scores": np.column_stack([
                grid.cv_results_[f"split{i}_test_score"] for i in range(3)
            ]),
            "best_index": grid.best_index_,
            "best_alpha": grid.best_params_["ridge__alpha"],
            "best_score": grid.best_score_,
            "predict": grid.predict(test),
        }
        binary = ROOT / "builds/tests/compose/pipeline" / case
        output = io.run(ROOT, binary, capture=True).stdout
        actual = io.parse_results(output)[case]
        assert set(actual) == set(expected)
        for name in ("best_index", "best_alpha"):
            np.testing.assert_array_equal(actual[name], expected[name])
        # Float64 reductions, the Cholesky solve, and fold averaging can round differently.
        errors = {name: io.close(actual[name], value, 1e-12, 1e-12, name)
                  for name, value in expected.items()}
        print(f"{case}: best index and alpha exact, max numeric error {max(errors.values()):.3g}")

    if include_scaled:
        scaled_train = np.array([
            [10, 0], [20, 1], [30, 0], [40, 3], [50, 2], [60, 1], [70, 0], [80, 4], [90, 2],
        ], dtype=np.float64)
        scaled_test = np.array([[15, 2], [95, 1]], dtype=np.float64)
        scaled_y = np.array([1, 5, 4, 12, 11, 9, 10, 20, 17], dtype=np.float64)
        scaled = pipeline.Pipeline([("scale", data.StandardScaler()), ("ridge", ridge.Ridge())])
        check("scaled_ridge_search", scaled, scaled_train, scaled_y, scaled_test)

    if not include_mixed:
        return

    train = pd.DataFrame({
        "age": [10.0, np.nan, 30.0, 40.0, 20.0, np.nan, 65.0, 52.0, 79.0],
        "count": np.array([-4, 0, 7, 0, 13, 3, -1, 8, 2], dtype=np.int64),
        "color": ["red", "blue", "green", "red", "amber", "blue", "red", "amber", "red"],
    })
    test = pd.DataFrame({
        "color": ["green", "blue", "new"],
        "age": [35.0, np.nan, 15.0],
        "count": np.array([0, -4, 11], dtype=np.int64),
    })
    y = np.array([2, -1, 5, 7, 0, -2, 12, 8, 14], dtype=np.float64)
    columns = compose.ColumnTransformer([
        ("num", pipeline.make_pipeline(impute.SimpleImputer(strategy="median"), data.StandardScaler()), ["age", "count"]),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["color"]),
    ])
    model = pipeline.make_pipeline(columns, ridge.Ridge())
    check("mixed_ridge_search", model, train, y, test)


if __name__ == "__main__":
    main()
