"""Compare native labeled and runtime output with the pinned SimpleImputer."""

from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle import load


def compare(records, expected, dtype):
    rows, columns, storage = next(records).split()
    shape = (int(rows), int(columns))
    assert shape == expected.shape
    assert storage == dtype.__name__
    assert [next(records) for _ in range(shape[1])] == expected.columns.tolist()
    assert all(kind == dtype for kind in expected.dtypes)
    values = [float(next(records)) for _ in range(shape[0] * shape[1])]
    np.testing.assert_array_equal(np.asarray(values, dtype=dtype).reshape(shape), expected)


def main(binary):
    reference = load().SimpleImputer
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
    assert next(records, None) is None
    print("PASS: 22 labeled and runtime Float32/Float64 comparisons with exact values, names and shapes")


if __name__ == "__main__":
    main(sys.argv[1])
