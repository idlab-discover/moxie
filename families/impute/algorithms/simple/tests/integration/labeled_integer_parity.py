"""Check integer SimpleImputer output against the pinned array and pandas paths."""

import importlib.util
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle import SOURCE, load


def compare(records, expected):
    rows, columns, storage, labels = next(records).split()
    shape = (int(rows), int(columns))
    assert shape == expected.shape
    values = np.asarray(expected)
    assert storage == values.dtype.name
    if isinstance(expected, pd.DataFrame):
        assert int(labels) == shape[1]
        assert [next(records) for _ in range(int(labels))] == expected.columns.tolist()
        assert all(kind == np.dtype(storage) for kind in expected.dtypes)
    else:
        assert int(labels) == 0
    parse = int if np.dtype(storage).kind in "iu" else float
    actual = np.array([parse(next(records)) for _ in range(values.size)], dtype=storage)
    np.testing.assert_array_equal(actual.reshape(shape), values)


def check(reference, records, dtype):
    X = np.array([[1, 0, 0], [4, 2, 0], [0, 7, 0]], dtype=dtype)
    query = np.array([[0, 5, 3], [9, 0, 0]], dtype=dtype)
    names = ["first", "second", "empty"]
    model = reference(strategy="most_frequent", missing_values=0, add_indicator=True, copy=False)
    compare(records, model.fit_transform(X.copy()))
    model.fit(pd.DataFrame(X.copy(), columns=names))
    model.set_output(transform="pandas")
    model.set_output()
    compare(records, model.transform(pd.DataFrame(query.copy(), columns=names)))
    compare(records, clone(model).fit_transform(X.copy()))
    model.set_params(strategy="mean", add_indicator=False)
    compare(records, model.fit_transform(X.copy()))
    compare(records, model.set_output(transform="default").transform(query.copy()))
    model.set_output(transform="pandas")
    compare(records, model.fit_transform(query.copy()))
    compare(records, model.fit_transform(np.zeros((2, 1), dtype=dtype)))


def main(binary):
    reference = load().SimpleImputer
    wrapper = "sklearn/utils/_set_output.py"
    subprocess.run(["git", "-C", SOURCE, "diff", "HEAD", "--exit-code", "--", wrapper], check=True)
    spec = importlib.util.spec_from_file_location("sklearn.utils._pinned_set_output", SOURCE / wrapper)
    pinned = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pinned)
    records = iter(subprocess.check_output([binary], text=True).splitlines())
    with patch("sklearn.utils._set_output._wrap_data_with_container", pinned._wrap_data_with_container):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for dtype in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64):
                check(reference, records, dtype)
        max_value = np.uint64(np.iinfo(np.uint64).max)
        model = reference(strategy="constant", fill_value=max_value, missing_values=0)
        compare(records, model.set_output(transform="pandas").fit_transform(
            np.array([[max_value], [0]], dtype=np.uint64)
        ))
    assert next(records, None) is None
    print("PASS: 57 exact labeled and runtime output comparisons across eight integer dtypes")


if __name__ == "__main__":
    main(sys.argv[1])
