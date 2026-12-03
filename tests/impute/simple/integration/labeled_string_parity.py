"""Compare labeled string imputation with the pinned SimpleImputer."""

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


def compare(records, expected, *, string_kind="string"):
    rows, columns = map(int, next(records).split())
    assert (rows, columns) == expected.shape
    for name, column in expected.items():
        assert next(records) == name
        values = column.tolist()
        if all(isinstance(value, str) for value in values):
            assert next(records) == string_kind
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


def compare_mixed(records, expected):
    if isinstance(expected, pd.DataFrame):
        assert [next(records) for _ in expected.columns] == expected.columns.tolist()
    assert tuple(map(int, next(records).split())) == expected.shape
    for value in np.asarray(expected).flat:
        kind, payload = next(records).split(" ", 1)
        if isinstance(value, (bool, np.bool_)):
            assert kind == "bool" and int(payload) == int(value)
        elif isinstance(value, str):
            assert kind == "string" and payload == value
        else:
            assert isinstance(value, (int, np.integer))
            assert kind == "int" and int(payload) == value


def check_mixed(reference, records):
    X = np.array([["red", np.nan], ["blue", np.nan], [np.nan, np.nan]], dtype=object)
    query = np.array([[np.nan, "0"], ["", np.nan]], dtype=object)
    names = ["color", "empty"]
    model = reference(
        strategy="most_frequent", keep_empty_features=True, add_indicator=True, copy=False,
    )
    compare_mixed(records, model.fit_transform(X.copy()))
    model.set_output(transform="pandas")
    compare_mixed(records, model.fit_transform(X.copy()))
    compare_mixed(records, model.fit_transform(X.copy()))
    model.fit(pd.DataFrame(X.copy(), columns=names))
    named_query = pd.DataFrame(query.copy(), columns=names)
    compare_mixed(records, model.set_output().transform(named_query.copy()))
    compare_mixed(records, model.transform(named_query.copy()))
    compare_mixed(records, clone(model).set_params(copy=True).fit_transform(X.copy()))
    compare_mixed(records, model.set_output(transform="default").transform(named_query.copy()))

    dropped = reference(strategy="most_frequent").set_output(transform="pandas")
    compare_mixed(records, dropped.fit_transform(np.full((2, 1), np.nan, dtype=object)))


def check_named_table_input(oracle, records):
    train = pd.DataFrame({
        "color": pd.Categorical(["blue", None, "amber"]),
        "label": np.array(["x", "y", ""], dtype=object),
    })
    query = pd.DataFrame({
        "color": pd.Categorical([None, "violet"]),
        "label": np.array(["", "z"], dtype=object),
    })
    model = oracle.SimpleImputer(strategy="most_frequent", add_indicator=True)
    model.set_output(transform="pandas")
    compare(records, model.fit_transform(train))
    compare(records, model.transform(query))

    mixed = oracle.SimpleImputer(strategy="most_frequent", keep_empty_features=True)
    mixed.set_output(transform="pandas")
    compare_mixed(records, mixed.fit_transform(train.assign(empty=np.nan)))

    indicator = oracle.MissingIndicator().set_output(transform="pandas")
    compare(records, indicator.fit_transform(train))
    compare(records, indicator.transform(query))

    sentinel = oracle.SimpleImputer(strategy="constant", missing_values="NA", fill_value="?")
    sentinel.set_output(transform="pandas")
    compare(records, sentinel.fit_transform(pd.DataFrame({"marker": ["NA", ""]}, dtype=object)))

    categorical = oracle.SimpleImputer(strategy="most_frequent").set_output(transform="pandas")
    compare(records, categorical.fit_transform(train.assign(empty=np.nan)), string_kind="category")
    compare(records, categorical.transform(query.assign(empty=["new", np.nan])), string_kind="category")
    compare(records, categorical.fit_transform(pd.DataFrame({"empty": [np.nan] * 3})),
            string_kind="category")
    compare(records, sentinel.fit_transform(pd.DataFrame({"marker": ["NA", ""]}, dtype=object)),
            string_kind="category")


def main(binary):
    oracle = load()
    reference = oracle.SimpleImputer
    wrapper = "sklearn/utils/_set_output.py"
    subprocess.run(["git", "-C", SOURCE, "diff", "HEAD", "--exit-code", "--", wrapper], check=True)
    spec = importlib.util.spec_from_file_location("sklearn.utils._pinned_set_output", SOURCE / wrapper)
    pinned = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pinned)
    records = iter(subprocess.check_output([binary], text=True).splitlines())
    X = np.array([["blue", np.nan, "x"], [np.nan, np.nan, "y"], ["amber", np.nan, "x"]], dtype=object)
    query = [[np.nan, "new", np.nan], ["", np.nan, "z"]]
    names = ["color", "empty", "label"]
    with (
        patch("sklearn.utils._set_output._wrap_data_with_container", pinned._wrap_data_with_container),
        warnings.catch_warnings(),
    ):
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
        check_mixed(reference, records)
        check_named_table_input(oracle, records)
    assert next(records, None) is None
    print("PASS: 8 table and 2 default string imputer comparisons with exact values, shapes and table names")
    print("PASS: 6 named and 2 default mixed-string comparisons with exact cell types, values, shapes and names")
    print("PASS: 6 named table input comparisons with exact values, shapes, names and cell types")
    print("PASS: 4 categorical adapter table comparisons with exact values, shapes and names")


if __name__ == "__main__":
    main(sys.argv[1])
