"""Compare labeled string imputation with the pinned SimpleImputer."""

from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle import load


def compare(records, expected):
    rows, columns = map(int, next(records).split())
    assert (rows, columns) == expected.shape
    for name, column in expected.items():
        assert next(records) == name
        values = column.tolist()
        if all(isinstance(value, str) for value in values):
            assert next(records) == "string"
            assert [next(records) for _ in values] == values
        else:
            assert all(isinstance(value, (bool, np.bool_)) for value in values)
            assert next(records) == "bool"
            assert [int(next(records)) for _ in values] == values


def compare_default(records, expected):
    assert tuple(map(int, next(records).split())) == expected.shape
    for value in expected.flat:
        if isinstance(value, (bool, np.bool_)):
            assert int(next(records)) == value
        else:
            assert isinstance(value, str)
            assert next(records) == value


def main(binary):
    reference = load().SimpleImputer
    records = iter(subprocess.check_output([binary], text=True).splitlines())
    X = np.array([["blue", np.nan, "x"], [np.nan, np.nan, "y"], ["amber", np.nan, "x"]], dtype=object)
    query = [[np.nan, "new", np.nan], ["", np.nan, "z"]]
    names = ["color", "empty", "label"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = reference(strategy="most_frequent", add_indicator=True, copy=False)
        compare_default(records, model.fit_transform(X.copy()))
        model.set_output(transform="pandas")
        compare(records, model.fit_transform(X.copy()))
        compare(records, model.fit_transform(X.copy()))
        model.fit(pd.DataFrame(X, columns=names))
        named_query = pd.DataFrame(query, columns=names)
        compare(records, model.transform(named_query))
        compare(records, model.set_output().transform(named_query))
        compare(records, clone(model).set_params(copy=True).fit_transform(X.copy()))
        compare_default(records, model.set_output(transform="default").transform(named_query))

        constant = reference(
            strategy="constant", fill_value="?", missing_values="NA", keep_empty_features=True,
        ).set_output(transform="pandas")
        compare(records, constant.fit_transform(np.array([["NA", "NA"], ["猫", "NA"]], dtype=object)))

        missing = np.full((2, 1), np.nan, dtype=object)
        for add_indicator in (False, True):
            empty = reference(strategy="most_frequent", add_indicator=add_indicator)
            compare(records, empty.set_output(transform="pandas").fit_transform(missing))
    assert next(records, None) is None
    print("PASS: 8 table and 2 default string imputer comparisons with exact values, shapes and table names")


if __name__ == "__main__":
    main(sys.argv[1])
