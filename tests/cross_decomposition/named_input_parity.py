"""Compare native named inputs, projections and reconstructions with pinned sklearn."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
from pls.parity import REFERENCE, load_reference, verify_reference


def load_reference_with_output():
    source = "sklearn/utils/_set_output.py"
    assert not subprocess.check_output(
        ["git", "-C", REFERENCE, "status", "--porcelain", "--", source], text=True
    ).strip()
    spec = importlib.util.spec_from_file_location("pinned_set_output", REFERENCE / source)
    output = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(output)
    # The installed wheel supplies sklearn.base; use the pinned wrapping code
    # when its subclass hook decorates the pinned estimator methods.
    with patch("sklearn.utils._set_output._wrap_method_output", output._wrap_method_output):
        return load_reference()


def check_copy_false(reference, name, record, x, y, kwargs, tol):
    model = getattr(reference, name)(n_components=2, **kwargs)
    model.fit(x, y)
    # A native single-block table owns writable storage. Exercise the pinned
    # no-copy path on writable arrays, since pandas can expose read-only views.
    x_projected = x.copy()
    y_projected = y.copy()
    x_scores, y_scores = model.transform(x_projected, y_projected, copy=False)
    x_predicted = x.copy()
    predictions = model.predict(x_predicted, copy=False)
    expected = x_scores, y_scores, predictions, x_projected, y_projected, x_predicted
    for values, array in zip(record, expected, strict=True):
        np.testing.assert_allclose(
            np.fromstring(values, sep=",").reshape(array.shape),
            array, atol=tol, rtol=tol, err_msg=f"{name} copy=False",
        )


def check_named_fits(reference, lines):
    cases = set()
    for line in lines:
        if not line.startswith("named_fit|"):
            continue
        _, name, dtype, mixed, copy, components, *record = line.split("|")
        mixed, copy = mixed == "True", copy == "True"
        case = name, dtype, mixed, copy
        assert case not in cases, case
        cases.add(case)

        i = np.arange(18)
        x = ((i * i + 3 * i) % 19 - 9).reshape(6, 3).astype(dtype)
        columns = ["mass", "âge", "taux"]
        if mixed:
            x = pd.DataFrame({
                columns[0]: x[:, 0].astype(np.int64),
                columns[1]: x[:, 1],
                columns[2]: x[:, 2].astype(np.float64),
            })
        i = np.arange(6 if name == "PLSRegression" else 12)
        y = ((i * i + 2 * i) % 13 - 6).astype(dtype)
        if name != "PLSRegression":
            y = y.reshape(6, 2)
        kwargs = {"algorithm": "svd"} if name == "PLSCanonical" else {}
        model = getattr(reference, name)(n_components=2, copy=copy, **kwargs)
        x_scores, y_scores = model.fit_transform(x, y)
        assert components.split(",") == model.get_feature_names_out().tolist(), case
        if mixed:
            assert model.feature_names_in_.tolist() == columns, case

        # Mixed pandas input may promote Float32 columns before inference.
        tol = 1e-7 if mixed and dtype == "float32" else 1e-10
        for values, expected in zip(record, (x_scores, y_scores, np.asarray(x), y), strict=True):
            np.testing.assert_allclose(
                np.fromstring(values, sep=",").reshape(expected.shape), expected,
                atol=tol, rtol=tol, err_msg=str(case),
            )
    assert cases == {
        (name, dtype, mixed, copy)
        for name, dtypes in {
            "PLSRegression": ("float32", "float64"),
            "PLSCanonical": ("float64",),
            "CCA": ("float64",),
            "PLSSVD": ("float32", "float64"),
        }.items()
        for dtype in dtypes
        for mixed in (False, True)
        for copy in (False, True)
    }, cases
    print(f"PASS: {len(cases)} named mutable fit cases against pinned scikit-learn")


def main(runner):
    verify_reference()
    reference = load_reference_with_output()
    completed = subprocess.run([runner], stdout=subprocess.PIPE, text=True, check=True)
    check_named_fits(reference, completed.stdout.splitlines())
    inverses = {}
    copy_records = {}
    for line in completed.stdout.splitlines():
        if line.startswith("inverse|"):
            _, name, rows, x_back, y_back = line.split("|")
            case = name, int(rows)
            assert case not in inverses, case
            inverses[case] = (x_back, y_back)
        if line.startswith("named_copy|"):
            _, name, *record = line.split("|")
            assert name not in copy_records, name
            copy_records[name] = record
    assert set(copy_records) == {"PLSRegression", "PLSCanonical", "CCA"}
    seen = set()
    for line in completed.stdout.splitlines():
        if not line.startswith("named|"):
            continue
        _, name, target_rows, names, components, x_scores, y_scores = line.split("|")
        target_rows = int(target_rows)
        case = name, target_rows
        assert case not in seen, case
        seen.add(case)
        dtype = np.float32 if name in {"PLSRegression", "PLSSVD"} else np.float64
        i = np.arange(18)
        columns = ["mass", "âge", "taux"]
        values = ((i * i + 3 * i) % 19 - 9).reshape(6, 3)
        x = pd.DataFrame({
            columns[0]: values[:, 0],
            columns[1]: values[:, 1].astype(dtype),
            columns[2]: values[:, 2].astype(np.float64),
        })
        i = np.arange(6 if name == "PLSRegression" else 12)
        y = ((i * i + 2 * i) % 13 - 6).astype(dtype)
        if name != "PLSRegression":
            y = y.reshape(6, 2)
        kwargs = {"algorithm": "svd"} if name == "PLSCanonical" else {}
        model = getattr(reference, name)(n_components=2, **kwargs)
        model.set_output(transform="pandas")
        fit_x_scores, fit_y_scores = model.fit_transform(x, y)
        assert names.split(",") == model.feature_names_in_.tolist(), name
        assert components.split(",") == model.get_feature_names_out(columns).tolist(), name
        projected_x, projected_y = model.transform(x, y)
        assert isinstance(projected_x, pd.DataFrame), name
        assert isinstance(projected_y, np.ndarray), name
        pd.testing.assert_frame_equal(fit_x_scores, projected_x)
        np.testing.assert_array_equal(fit_y_scores, projected_y)
        assert projected_x.columns.tolist() == components.split(","), name
        assert all(projected_x.dtypes == np.float64), name
        if target_rows != len(y):
            projected_x, projected_y = model.transform(x, y[:target_rows])
        assert projected_x.shape == (6, 2), case
        assert projected_y.shape == (target_rows, 2), case
        # The Float32 native table materializes in its configured dtype. Pandas
        # promotes these mixed columns to Float64, so PLS inference may round
        # standardization differently before multiplication.
        tol = 1e-7 if dtype == np.float32 else 1e-10
        if target_rows == len(y) and name in copy_records:
            record = copy_records.pop(name)
            check_copy_false(reference, name, record, values.astype(dtype), y, kwargs, tol)
            mixed = x.copy(deep=True)
            mutable_y = y.copy()
            mixed_scores, mixed_targets = model.transform(mixed, mutable_y, copy=False)
            pd.testing.assert_frame_equal(mixed_scores, projected_x)
            np.testing.assert_array_equal(mixed_targets, projected_y)
            np.testing.assert_array_equal(model.predict(mixed, copy=False), model.predict(x))
            pd.testing.assert_frame_equal(mixed, x)
            np.testing.assert_allclose(
                mutable_y, np.fromstring(record[4], sep=",").reshape(y.shape),
                atol=tol, rtol=tol, err_msg=f"{name} mixed table target copy=False",
            )
        for values, expected in zip((x_scores, y_scores), (projected_x, projected_y), strict=True):
            np.testing.assert_allclose(
                np.fromstring(values, sep=",").reshape(expected.shape),
                expected, atol=tol, rtol=tol, err_msg=str(case),
            )
        if name != "PLSSVD":
            reconstructed = model.inverse_transform(projected_x, projected_y)
            for values, expected in zip(inverses.pop(case), reconstructed, strict=True):
                np.testing.assert_allclose(
                    np.fromstring(values, sep=",").reshape(expected.shape),
                    expected, atol=tol, rtol=tol, err_msg=f"inverse {case}",
                )
        try:
            model.transform(x[columns[::-1]])
        except ValueError as error:
            assert str(error).splitlines()[0] == (
                "The feature names should match those that were passed during fit."
            )
        else:
            raise AssertionError(f"{name} accepted reordered columns")
        try:
            model.get_feature_names_out(columns[::-1])
        except ValueError as error:
            assert str(error) == "input_features is not equal to feature_names_in_"
        else:
            raise AssertionError(f"{name} accepted reordered input_features")
        model.fit(x.to_numpy(), y)
        assert not hasattr(model, "feature_names_in_"), name
    assert seen == {
        (name, rows)
        for name in ("PLSRegression", "PLSCanonical", "CCA", "PLSSVD")
        for rows in (3, 6)
    }, seen
    assert not inverses, inverses
    assert not copy_records, copy_records
    print(
        "PASS: named input and paired table output parity for all four estimators "
        "with equal and unequal block lengths"
    )
    print("PASS: labeled inverse transform parity for PLSRegression, PLSCanonical and CCA")
    print("PASS: named copy=False scores, predictions and writable input updates for PLS and CCA")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
