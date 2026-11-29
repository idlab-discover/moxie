"""Compare native Boolean tables with pinned MissingIndicator pandas output."""

from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle import load


def numeric_frame(*, query):
    return pd.DataFrame(
        {
            "count": np.array([1, 1, 0] if query else [1, 0, 1], dtype=np.int64),
            "rate": np.array([1, 0, 1] if query else [0, 1, 1], dtype=np.float32),
            "active": [True, True, False] if query else [True, False, True],
            "price": np.array([0, 1, 1] if query else [1, 1, 1], dtype=np.float64),
        },
        index=[8, 3, 5] if query else [6, 2, 9],
    )


def heterogeneous_frame(*, query):
    def category(value, missing_row):
        cells = [value] * 3
        cells[missing_row] = np.nan
        return pd.Categorical(cells)

    return pd.DataFrame(
        {
            "label": ["nan", "", "None"],
            "rate": [1., 1., np.nan] if query else [1., np.nan, 1.],
            "color": pd.Categorical([np.nan, "green", "red"] if query else ["blue", np.nan, "red"]),
            "price": [np.nan, 1., 1.] if query else [1., 1., 1.],
            "count": category(1, 0 if query else 2),
            "active": category(True, 1 if query else 0),
            "fraction": category(1., 2 if query else 1),
            "amount": category(1., 0 if query else 2),
        },
        index=[8, 3, 5] if query else [6, 2, 9],
    )


def compare(records, expected, *, labeled=True):
    rows, columns = map(int, next(records).split())
    assert (rows, columns) == expected.shape
    if labeled:
        for name, dtype in expected.dtypes.items():
            assert next(records) == name
            assert next(records) == "bool"
            assert dtype == np.dtype("bool")
    else:
        assert expected.dtype == np.dtype("bool")
    values = [int(next(records)) for _ in range(rows * columns)]
    np.testing.assert_array_equal(
        np.asarray(values, dtype=np.bool_).reshape(rows, columns), expected
    )


def main(binary):
    reference = load().MissingIndicator
    records = iter(subprocess.check_output([binary], text=True).splitlines())
    names = ["left", "middle", "right"]
    for dtype in (np.float32, np.float64):
        X = np.array([[0, np.nan, 0], [0, 0, 0], [np.nan, 0, 0]], dtype=dtype)
        query = np.array([[np.nan, 0, 0], [0, np.nan, np.nan]], dtype=dtype)
        train_frame = pd.DataFrame(X, columns=names, index=[7, 2, 9])
        query_frame = pd.DataFrame(query, columns=names, index=[4, 6])
        model = reference(error_on_new=False)
        compare(records, model.fit_transform(train_frame), labeled=False)
        model.set_output(transform="pandas")
        compare(records, model.fit_transform(train_frame))
        compare(records, model.transform(query_frame))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            compare(records, model.transform(query))
        compare(records, model.set_output(transform="default").transform(query_frame), labeled=False)
        model.set_output(transform="pandas")
        compare(records, model.fit_transform(X))
        compare(records, model.fit_transform(np.zeros_like(X)))

    train = numeric_frame(query=False)
    query = numeric_frame(query=True)
    for _ in (np.float32, np.float64):
        model = reference(missing_values=0, error_on_new=False)
        compare(records, model.fit(train).transform(query), labeled=False)
        compare(records, model.fit_transform(train), labeled=False)
        model.set_output(transform="pandas")
        compare(records, model.fit_transform(train))
        compare(records, model.transform(query))
        model.set_output(transform="default")
        compare(records, model.fit_transform(train), labeled=False)
        model.set_output(transform="pandas")
        compare(records, model.fit_transform(train))
        compare(records, model.transform(query))

    train = heterogeneous_frame(query=False)
    query = heterogeneous_frame(query=True)
    for _ in (np.float32, np.float64):
        model = reference(error_on_new=False)
        compare(records, model.fit_transform(train), labeled=False)
        compare(records, model.fit(train).transform(query), labeled=False)
        model.set_output(transform="pandas")
        compare(records, model.fit_transform(train))
        compare(records, model.transform(query))
        compare(records, model.fit_transform(train))
        compare(records, model.transform(query))
        all_features = reference(features="all").set_output(transform="pandas")
        compare(records, all_features.fit_transform(train))
        compare(records, all_features.transform(query))
        finite = reference(missing_values=0, features="all").set_output(transform="pandas")
        compare(records, finite.fit_transform(pd.DataFrame({"label": ["0", "", "nan"], "n": [0., 0., 0.]})))

    integer = np.array([[2**53, 2**53 + 1], [0, 0]], dtype=np.int64)
    model = reference(missing_values=2**53 + 1, features="all").set_output(transform="pandas")
    compare(records, model.fit_transform(integer))
    compare(records, model.set_output(transform="default").fit_transform(integer), labeled=False)
    compare(records, model.set_output(transform="pandas").transform(integer))

    text = np.array([["a", np.nan], ["b", "c"], [np.nan, "d"]], dtype=object)
    for features in ("missing-only", "all"):
        model = reference(features=features)
        compare(records, model.fit_transform(text), labeled=False)
        compare(records, model.set_output(transform="pandas").fit_transform(text))
        frame = pd.DataFrame(text, columns=["color", "letter"])
        model.fit(frame)
        compare(records, model.transform(frame))
        compare(records, model.set_output(transform="default").transform(frame), labeled=False)

    model = reference(features="all")
    compare(records, model.fit_transform(text), labeled=False)
    compare(records, model.set_output(transform="pandas").fit_transform(text))
    frame = pd.DataFrame(text, columns=["color", "letter"])
    model.fit(frame)
    compare(records, model.transform(frame))

    assert next(records, None) is None
    print("PASS: 60 indicator output comparisons with exact Boolean values, names and shapes")


if __name__ == "__main__":
    main(sys.argv[1])
