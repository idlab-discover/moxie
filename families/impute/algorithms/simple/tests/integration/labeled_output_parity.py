"""Compare native labeled and runtime output with the pinned SimpleImputer."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle import REVISION, SOURCE, load


def compare(records, expected, dtype):
    rows, columns, storage = next(records).split()
    shape = (int(rows), int(columns))
    assert shape == expected.shape
    assert storage == dtype.__name__
    assert [next(records) for _ in range(shape[1])] == expected.columns.tolist()
    assert all(kind == dtype for kind in expected.dtypes)
    values = [float(next(records)) for _ in range(shape[0] * shape[1])]
    np.testing.assert_array_equal(np.asarray(values, dtype=dtype).reshape(shape), expected)


def compare_driver(binary, reference):
    records = iter(subprocess.check_output([binary], text=True).splitlines())
    names = ["age", "empty", "count"]
    for dtype in (np.float32, np.float64):
        X = np.array([[1, np.nan, np.nan], [3, np.nan, 4], [5, np.nan, 6]], dtype=dtype)
        query = np.array([[np.nan, 9, 2], [7, np.nan, np.nan]], dtype=dtype)
        model = reference(add_indicator=True, copy=False).set_output(transform="pandas")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            compare(records, model.fit_transform(pd.DataFrame(X.copy(), columns=names)), dtype)
            compare(records, model.transform(pd.DataFrame(query.copy(), columns=names)), dtype)
            compare(records, model.transform(query.copy()), dtype)
            compare(records, model.fit_transform(X.copy()), dtype)
            empty = reference().set_output(transform="pandas")
            compare(records, empty.fit_transform(np.full((2, 1), np.nan, dtype=dtype)), dtype)
    for dtype in (np.float32, np.float64):
        X = np.array([[1, np.nan, np.nan], [3, np.nan, 4], [5, np.nan, 6]], dtype=dtype)
        query = np.array([[np.nan, 9, 2], [7, np.nan, np.nan]], dtype=dtype)
        model = reference(add_indicator=True, copy=False).set_output(transform="pandas")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            compare(records, model.fit_transform(pd.DataFrame(X.copy(), columns=names)), dtype)
            model.set_output()
            compare(records, model.transform(pd.DataFrame(query.copy(), columns=names)), dtype)
            compare(records, clone(model).fit_transform(X.copy()), dtype)
            model.set_params(add_indicator=False)
            compare(records, model.fit_transform(X.copy()), dtype)
            empty = reference().set_output(transform="pandas")
            compare(records, empty.fit_transform(np.full((2, 1), np.nan, dtype=dtype)), dtype)
            expected = model.set_output(transform="default").transform(query.copy())
            actual = np.asarray([float(next(records)) for _ in range(expected.size)], dtype=dtype)
            np.testing.assert_array_equal(actual.reshape(expected.shape), expected)
    for dtype in (np.float32, np.float64):
        # Moxie converts numeric table columns to the selected floating dtype.
        train = pd.DataFrame(
            {"count": [2, -99, 6], "age": [1, 3, 5],
             "mass": [-99.0, 4.0, 8.0], "active": [True, False, True]}
        ).astype(dtype)
        query = pd.DataFrame(
            {"count": [-99, 10], "age": [7, -99],
             "mass": [12.0, -99.0], "active": [False, True]}
        ).astype(dtype)
        model = reference(missing_values=-99, add_indicator=True).set_output(transform="pandas")
        compare(records, model.fit_transform(train), dtype)
        compare(records, model.fit_transform(train), dtype)
        compare(records, model.fit(train).transform(query), dtype)
        expected = model.set_output(transform="default").transform(query)
        rows, columns, storage = next(records).split()
        assert (int(rows), int(columns), storage) == (*expected.shape, dtype.__name__)
        actual = np.asarray([float(next(records)) for _ in range(expected.size)], dtype=dtype)
        np.testing.assert_array_equal(actual.reshape(expected.shape), expected)
    assert next(records, None) is None
    print("PASS: 30 labeled and runtime Float32/Float64 comparisons, including 8 numeric table cases")


if __name__ == "__main__":
    wrapper = "sklearn/utils/_set_output.py"
    pinned_source = subprocess.check_output(["git", "-C", SOURCE, "show", f"{REVISION}:{wrapper}"])
    assert (SOURCE / wrapper).read_bytes() == pinned_source
    spec = importlib.util.spec_from_file_location("sklearn.utils._pinned_set_output", SOURCE / wrapper)
    pinned = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pinned)
    with patch("sklearn.utils._set_output._wrap_data_with_container", pinned._wrap_data_with_container):
        compare_driver(sys.argv[1], load().SimpleImputer)
