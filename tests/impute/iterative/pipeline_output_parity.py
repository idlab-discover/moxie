"""Compare Pipeline output configuration and imputation with the pinned reference."""

import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone

from parity import FAMILY, oracle

sys.path.insert(0, str(FAMILY.parents[1] / "tools"))
from compose_parity_io import load_pinned, pinned_code, verify_reference


def check_table(lines, expected):
    assert isinstance(expected, pd.DataFrame)
    assert all(dtype == np.float64 for dtype in expected.dtypes)
    rows, columns = map(int, next(lines).split())
    assert (rows, columns) == expected.shape
    assert [next(lines) for _ in range(columns)] == expected.columns.tolist()
    values = np.array([float(next(lines)) for _ in range(rows * columns)])
    np.testing.assert_array_equal(values, expected.to_numpy().ravel())


def main(binary):
    pipeline_path = "sklearn/pipeline.py"
    output_path = "sklearn/utils/_set_output.py"
    dummy_path = "sklearn/dummy.py"
    simple_path = "sklearn/impute/_base.py"
    verify_reference((pipeline_path, output_path, dummy_path, simple_path))
    load_pinned(output_path, register=True)
    pipeline = load_pinned(pipeline_path)
    for method in (pipeline.Pipeline.set_output, pipeline.Pipeline.fit_transform, pipeline.Pipeline.fit):
        pinned_code(method, pipeline_path)
    pinned_code(pipeline._safe_set_output, output_path)
    IterativeImputer, _ = oracle()
    SimpleImputer = load_pinned(simple_path).SimpleImputer
    DummyRegressor = load_pinned(dummy_path).DummyRegressor

    X = np.array([[2., 1.], [4., np.nan], [6., 5.]])
    y = np.array([1., 2., 3.])
    lines = iter(subprocess.check_output([binary], text=True).splitlines())

    model = pipeline.make_pipeline(IterativeImputer(max_iter=0), SimpleImputer())
    fresh = clone(model.set_output(transform="pandas"))
    check_table(lines, fresh.fit_transform(X))
    check_table(lines, fresh[0].transform(X))
    check_table(lines, fresh.set_output(transform=None).transform(X))
    fresh.set_output(transform="default")
    assert isinstance(fresh[0].transform(X), np.ndarray)
    fresh.fit(X)
    assert isinstance(fresh.transform(X), np.ndarray)

    predictive = pipeline.make_pipeline(
        IterativeImputer(max_iter=0), SimpleImputer(), DummyRegressor(),
    )
    predictive.set_output(transform="pandas").fit(X, y)
    first = predictive[0].transform(X)
    check_table(lines, first)
    check_table(lines, predictive[1].transform(first))
    predictions = predictive.predict(X)
    np.testing.assert_array_equal([float(next(lines)) for _ in predictions], predictions)
    assert next(lines, None) is None
    print("PASS: exact imputer table names, Float64 values, and predictions with propagated Pipeline output configuration")


if __name__ == "__main__":
    main(sys.argv[1])
