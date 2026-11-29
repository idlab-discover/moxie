"""Compare named X-only training projections with pinned scikit-learn."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io
from named_input_parity import load_reference_with_output, verify_reference


def main(runner):
    verify_reference()
    reference = load_reference_with_output()
    validation_path = "sklearn/utils/validation.py"
    io.verify_reference([validation_path])
    validation = io.load_pinned(validation_path)
    records = iter(subprocess.check_output([runner.resolve()], text=True).splitlines())
    for name, dtype in (
        ("PLSRegression", np.float32),
        ("PLSCanonical", np.float64),
        ("CCA", np.float64),
        ("PLSSVD", np.float32),
    ):
        estimator, names, scores = next(records).split("|")
        assert estimator == name
        i = np.arange(18)
        x = ((i * i + 3 * i) % 19 - 9).reshape(6, 3)
        table = pd.DataFrame({
            "mass": x[:, 0], "âge": x[:, 1].astype(dtype), "taux": x[:, 2].astype(np.float64),
        })
        i = np.arange(6 if name == "PLSRegression" else 12)
        y = ((i * i + 2 * i) % 13 - 6).astype(dtype)
        if name != "PLSRegression":
            y = y.reshape(6, 2)
        options = {"algorithm": "svd"} if name == "PLSCanonical" else {}
        model = getattr(reference, name)(n_components=2, **options).set_output(transform="pandas")
        expected, _ = model.fit_transform(table, y)
        assert names.split(",") == expected.columns.tolist()
        actual = np.fromstring(scores, sep=",").reshape(expected.shape)
        # Pandas can promote mixed columns before standardization.
        tolerance = 1e-7 if dtype == np.float32 else 1e-10
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance, err_msg=name)
        with patch.object(reference, "validate_data", validation.validate_data):
            check_schema_errors(model, records)
        print(f"PASS: {name} named X-only training output")
    check_column_transformer(reference, records)
    check_plssvd_pipeline(reference, records)
    assert next(records, None) is None


def check_schema_errors(model, records):
    for columns in (
        ["taux", "mass", "âge"],
        ["taux", "mass"],
        ["mass", "âge", "taux", "extra"],
        ["zz", "Ω", "abc", "à", "rate", "foo", "bar"],
    ):
        query = pd.DataFrame(np.zeros((1, len(columns))), columns=columns)
        try:
            model.transform(query)
        except ValueError as error:
            actual = next(records).replace(r"\n", "\n")
            expected = f"ValueError: {error}"
            assert actual == expected, (type(model).__name__, columns, actual, expected)
        else:
            raise AssertionError(f"Pinned {type(model).__name__} accepted {columns}")
    print(f"PASS: {type(model).__name__} named schema diagnostics")


def check_column_transformer(reference, records):
    i = np.arange(18)
    x = ((i * i + 3 * i) % 19 - 9).reshape(6, 3).astype(np.float64)
    i = np.arange(6)
    y = ((i * i + 2 * i) % 13 - 6).astype(np.float64)
    model = reference.PLSRegression(n_components=1, copy=False)
    # ColumnTransformer's branch owns its selected storage. Moxie's ordinary
    # fit_transform borrows X and y, so fit the oracle on disposable copies.
    selected = x[:, [2, 0]]
    model.fit(selected.copy(), y.copy())
    training = np.column_stack((model.transform(selected), x[:, 1]))
    tag, names, values = next(records).split("|")
    assert tag == "column_training"
    assert names.split(",") == [
        f"plsregression__{model.get_feature_names_out()[0]}", "remainder__âge",
    ]
    np.testing.assert_allclose(
        np.fromstring(values, sep=",").reshape(training.shape), training, atol=1e-10, rtol=1e-10,
    )
    selected[:, 0] += 1
    for copy in (True, False):
        expected = np.column_stack((model.transform(selected.copy(), copy=copy), x[:, 1]))
        tag, values = next(records).split("|")
        assert tag == "column_query"
        np.testing.assert_allclose(
            np.fromstring(values, sep=",").reshape(expected.shape), expected, atol=1e-10, rtol=1e-10,
        )
    print("PASS: ColumnTransformer PLS training, reordered inference and copy routing")


def check_plssvd_pipeline(reference, records):
    pipeline_path = "sklearn/pipeline.py"
    scaler_path = "sklearn/preprocessing/_data.py"
    io.verify_reference([pipeline_path, scaler_path])
    pipeline = io.load_pinned(pipeline_path)
    scaler = io.load_pinned(scaler_path).StandardScaler

    i = np.arange(18)
    x = ((i * i + 3 * i) % 19 - 9).reshape(6, 3).astype(np.float64)
    i = np.arange(12)
    y = ((i * i + 2 * i) % 13 - 6).reshape(6, 2).astype(np.float64)
    model = reference.PLSSVD(n_components=2).set_output(transform="pandas")
    pipe = pipeline.make_pipeline(scaler(), model)
    expected, _ = pipe.fit_transform(x, y)
    np.testing.assert_array_equal(pipe.transform(x), expected)
    tag, names, values = next(records).split("|")
    assert tag == "plssvd_pipeline"
    assert names.split(",") == expected.columns.tolist()
    np.testing.assert_allclose(
        np.fromstring(values, sep=",").reshape(expected.shape), expected, atol=1e-10, rtol=1e-10,
    )
    print("PASS: direct PLSSVD Pipeline training, inference and component names")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
