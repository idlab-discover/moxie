"""Compare owned labeled IterativeImputer output with pinned pandas output."""

import subprocess
import sys
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd

from parity import SOURCE, load, oracle


def compare(records, expected, dtype, names=None):
    rows, columns, storage = next(records).split()
    shape = (int(rows), int(columns))
    assert shape == expected.shape
    assert storage == dtype.__name__
    if names is None:
        names = expected.columns.tolist()
        assert all(kind == dtype for kind in expected.dtypes)
    else:
        assert expected.dtype == dtype
    assert [next(records) for _ in range(shape[1])] == names
    values = [float(next(records)) for _ in range(shape[0] * shape[1])]
    native = np.asarray(values, dtype=dtype).reshape(shape)
    indicators = [i for i, name in enumerate(names) if name.startswith("missingindicator_")]
    np.testing.assert_array_equal(native[:, indicators], np.asarray(expected)[:, indicators])
    tolerance = 3e-4 if dtype == np.float32 else 5e-8
    np.testing.assert_allclose(native, expected, rtol=tolerance, atol=tolerance)


def main(binary):
    output_source = "sklearn/utils/_set_output.py"
    assert not subprocess.check_output(
        ["git", "-C", SOURCE, "status", "--porcelain", "--", output_source], text=True,
    )
    output = load(output_source)
    with patch("sklearn.utils._set_output._wrap_method_output", output._wrap_method_output):
        iterative, bayesian = oracle()
    records = iter(subprocess.check_output([binary], text=True).splitlines())
    names = ["age", "empty", "count"]
    settings = dict(random_state=17, max_iter=2, sample_posterior=True, add_indicator=True)
    for dtype in (np.float32, np.float64):
        X = np.array([[1, np.nan, 2], [2, np.nan, np.nan], [3, np.nan, 6],
                      [4, np.nan, 7], [5, np.nan, 11]], dtype=dtype)
        query = np.array([[2, 3, np.nan], [4, np.nan, np.nan]], dtype=dtype)
        named_query = pd.DataFrame(query, columns=names, index=[41, 12])
        model = iterative(estimator=bayesian(), **settings).set_output(transform="pandas")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Skipping features without any observed values")
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            warnings.filterwarnings("ignore", message="X has feature names")
            training = pd.DataFrame(X, columns=names, index=[19, 2, 36, 11, 5])
            compare(records, model.fit_transform(training), dtype)
            compare(records, model.transform(named_query), dtype)
            compare(records, model.transform(query), dtype)

            fresh = iterative(estimator=bayesian(), **settings).set_output(transform="pandas")
            compare(records, fresh.fit_transform(X), dtype)
            compare(records, fresh.transform(named_query), dtype)
            empty = iterative(max_iter=0).set_output(transform="pandas")
            compare(records, empty.fit_transform(np.full((2, 1), np.nan, dtype=dtype)), dtype)

            named = iterative(estimator=bayesian(), **settings).set_output(transform="default")
            fitted = named.fit_transform(training)
            output_names = named.get_feature_names_out().tolist()
            compare(records, fitted, dtype, output_names)
            compare(records, named.transform(named_query), dtype, output_names)
            fitted_only = iterative(estimator=bayesian(), **settings).set_output(transform="default")
            replay = fitted_only.fit(training).transform(named_query)
            compare(records, replay, dtype, fitted_only.get_feature_names_out().tolist())

    for dtype in (np.float32, np.float64):
        X = np.array([[1, 3], [2, np.nan], [3, 7]], dtype=dtype)
        training = pd.DataFrame(X, columns=["age", "count"])
        model = iterative(max_iter=0, add_indicator=True)
        fitted = model.fit_transform(X)
        compare(records, fitted, dtype, model.get_feature_names_out().tolist())
        assert model.set_output(transform="pandas").set_output() is model
        compare(records, model.transform(X), dtype)
        compare(records, model.fit_transform(training), dtype)
        replay = model.set_output(transform="default").transform(training)
        compare(records, replay, dtype, model.get_feature_names_out().tolist())

    for dtype in (np.float32, np.float64):
        training = pd.DataFrame({
            "age": np.arange(1, 6, dtype=np.int64),
            "empty": np.full(5, np.nan, dtype=np.float64),
            "count": np.array([2, np.nan, 6, 7, 11], dtype=dtype),
            "flag": [True, False, True, False, True],
        })
        query = pd.DataFrame({
            "age": np.array([2, 4], dtype=np.int64),
            "empty": np.array([3, np.nan], dtype=np.float32),
            "count": [np.nan, np.nan],
            "flag": [False, True],
        })
        if dtype == np.float32:
            training = training.astype(dtype)
            query = query.astype(dtype)
        model = iterative(estimator=bayesian(), **settings).set_output(transform="pandas")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Skipping features without any observed values")
            compare(records, model.fit_transform(training), dtype)
            compare(records, model.transform(query), dtype)

    X = np.array([[1, 2], [2, 0], [3, 6], [4, 7], [5, 11]], dtype=np.int32)
    query = np.array([[4, 0], [2, 0]], dtype=np.uint16)[::-1]
    model = iterative(
        estimator=bayesian(), missing_values=0, random_state=17,
        max_iter=2, sample_posterior=True, add_indicator=True,
    ).set_output(transform="pandas")
    compare(records, model.fit_transform(X), np.float64)
    compare(records, model.transform(query), np.float64)
    names = ["age", "count"]
    model.fit(pd.DataFrame(X, columns=names))
    compare(records, model.transform(pd.DataFrame(query, columns=names)), np.float64)
    assert next(records, None) is None
    print("PASS: 33 labeled and dense comparisons, including runtime output switching")


if __name__ == "__main__":
    main(sys.argv[1])
