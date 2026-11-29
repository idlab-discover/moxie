"""Compare native Boolean tables with pinned MissingIndicator pandas output."""

from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle import load


def compare(records, expected):
    rows, columns = map(int, next(records).split())
    assert (rows, columns) == expected.shape
    for name, dtype in expected.dtypes.items():
        assert next(records) == name
        assert next(records) == "bool"
        assert dtype == np.dtype("bool")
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
        model = reference(error_on_new=False).set_output(transform="pandas")
        compare(records, model.fit_transform(pd.DataFrame(X, columns=names, index=[7, 2, 9])))
        compare(records, model.transform(pd.DataFrame(query, columns=names, index=[4, 6])))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            compare(records, model.transform(query))
        compare(records, model.fit_transform(X))
        compare(records, model.fit_transform(np.zeros_like(X)))

    integer = np.array([[2**53, 2**53 + 1], [0, 0]], dtype=np.int64)
    model = reference(missing_values=2**53 + 1, features="all").set_output(transform="pandas")
    compare(records, model.fit_transform(integer))

    text = np.array([["a", np.nan], ["b", "c"], [np.nan, "d"]], dtype=object)
    for features in ("missing-only", "all"):
        model = reference(features=features).set_output(transform="pandas")
        compare(records, model.fit_transform(text))
        frame = pd.DataFrame(text, columns=["color", "letter"])
        model.fit(frame)
        compare(records, model.transform(frame))

    assert next(records, None) is None
    print("PASS: 15 labeled indicator comparisons with exact Boolean values, names and shapes")


if __name__ == "__main__":
    main(sys.argv[1])
