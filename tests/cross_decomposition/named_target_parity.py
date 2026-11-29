"""Check named target fits, projections, scores, and workspaces against sklearn."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
from pls.parity import load_reference, verify_reference


def check_values(encoded, expected, tolerance=1e-10, case=""):
    np.testing.assert_allclose(
        np.fromstring(encoded, sep=",").reshape(expected.shape),
        expected, rtol=tolerance, atol=tolerance, err_msg=case,
    )


def check_inplace(records, reference, x, y):
    comparisons = 0
    for name in ("PLSRegression", "PLSCanonical", "CCA", "PLSSVD"):
        dtypes = ("float64", "float32") if name in {"PLSRegression", "PLSSVD"} else ("float64",)
        for dtype in dtypes:
            for copy in (False, True):
                for layout in ("matrix", "mixed"):
                    case = f"inplace,{dtype},{copy},{layout}"
                    visible_x = x.astype(dtype)
                    visible_y = y.astype(dtype)
                    # A matrix-backed table exposes a writable array. Mixed
                    # columns are materialized for fit and retain their values.
                    workspace_y = visible_y.copy() if layout == "mixed" else visible_y
                    model = getattr(reference, name)(n_components=2, copy=copy)
                    model.fit(visible_x, workspace_y)
                    scores = model.transform(visible_x, visible_y)
                    # Float32 PLS projection normalizes in the input dtype.
                    tolerance = 1e-7 if dtype == "float32" else 1e-10
                    expected = (*scores, visible_x, visible_y)
                    components, *values = records.pop((name, case))
                    assert components.split(",") == model.get_feature_names_out().tolist()
                    for encoded, block in zip(values, expected, strict=True):
                        check_values(encoded, block, tolerance, f"{name},{case}")
                    comparisons += 1
    return comparisons


def check_x_only(records, reference, x, y):
    comparisons = 0
    for name in ("PLSRegression", "PLSCanonical", "CCA", "PLSSVD"):
        dtypes = ("float64", "float32") if name in {"PLSRegression", "PLSSVD"} else ("float64",)
        for dtype in dtypes:
            # Use the gathered input dtype. Mixed pandas columns can promote Float32.
            features = pd.DataFrame(x.astype(dtype), columns=["x0", "x1", "x2"])
            targets = pd.DataFrame(y.astype(dtype), columns=["zeta", "alpha"])
            # Borrowing native training preserves input even when configured copy=False.
            model = getattr(reference, name)(n_components=2, copy=True)
            scores, _ = model.fit_transform(features, targets)
            tolerance = 1e-7 if dtype == "float32" else 1e-10
            for copy in (False, True):
                case = f"x_only,{dtype},{copy}"
                components, encoded = records.pop((name, case))
                assert components.split(",") == model.get_feature_names_out().tolist()
                check_values(encoded, scores, tolerance, f"{name},{case}")
                comparisons += 1
    return comparisons


def check_mutable_inference(records, reference, x, y):
    comparisons = 0
    for name in ("PLSRegression", "PLSCanonical", "CCA"):
        dtypes = ("float64", "float32") if name == "PLSRegression" else ("float64",)
        for dtype in dtypes:
            model = getattr(reference, name)(n_components=2).fit(x.astype(dtype), y.astype(dtype))
            # Float32 normalization rounds after subtraction and division.
            tolerance = 1e-7 if dtype == "float32" else 1e-10
            for layout in ("matrix", "mixed"):
                visible_x = x.astype(dtype)
                visible_y = y[:4].astype(dtype)
                # A mixed table supplies a gathered buffer for sklearn's no-copy transform.
                workspace_y = visible_y.copy() if layout == "mixed" else visible_y
                scores = model.transform(visible_x, workspace_y, copy=False)
                case = f"mutable_transform,{dtype},{layout}"
                for encoded, block in zip(
                    records.pop((name, case)), (*scores, visible_x, visible_y), strict=True,
                ):
                    check_values(encoded, block, tolerance, f"{name},{case}")
                comparisons += 1
            visible_x = x.astype(dtype)
            text_target = pd.DataFrame({"label": ["a", "b", "c", "d"]})
            with np.testing.assert_raises_regex(ValueError, "could not convert string"):
                model.transform(visible_x, text_target, copy=False)
            case = f"invalid_target_after_x,{dtype}"
            encoded, = records.pop((name, case))
            check_values(encoded, visible_x, tolerance, f"{name},{case}")
            comparisons += 1
    return comparisons


def check_fit_validation(records, reference, x, y):
    comparisons = 0
    for name in ("PLSRegression", "PLSCanonical", "CCA", "PLSSVD"):
        assert not records.pop((name, "named_fit_validation"))
        features = pd.DataFrame(x.copy(), columns=["x0", "x1", "x2"])
        targets = pd.DataFrame(y.copy(), columns=["zeta", "alpha"])
        model = getattr(reference, name)(n_components=2, copy=False).fit(
            features.copy(), targets.copy()
        )
        expected = model.transform(features, targets)
        short_text = pd.DataFrame({"label": list("abcd")})
        text = pd.DataFrame({"label": list("abcdef")})
        nonfinite = features.copy()
        nonfinite.iloc[0, 0] = np.nan
        model.set_params(n_components=0)
        with np.testing.assert_raises_regex(ValueError, "'n_components' parameter"):
            model.fit(features, short_text)
        model.set_params(n_components=2)
        with np.testing.assert_raises_regex(
            ValueError, r"inconsistent numbers of samples: \[6, 4\]"
        ):
            model.fit_transform(features, short_text)
        with np.testing.assert_raises_regex(ValueError, "Input X contains NaN"):
            model.fit_transform(nonfinite, text)
        with np.testing.assert_raises_regex(ValueError, "could not convert string"):
            model.fit(features, text)
        np.testing.assert_array_equal(features, x)
        np.testing.assert_array_equal(text["label"], list("abcdef"))
        for actual, original in zip(model.transform(features, targets), expected, strict=True):
            np.testing.assert_array_equal(actual, original)
        comparisons += 4
    return comparisons


def main(runner):
    verify_reference()
    reference = load_reference()
    records = {}
    for line in subprocess.check_output([runner.resolve()], text=True).splitlines():
        name, operation, *values = line.split("|")
        key = name, operation
        assert key not in records, key
        records[key] = values

    i = np.arange(18)
    x = ((i * i + 3 * i) % 19 - 9).reshape(6, 3).astype(np.float64)
    features = pd.DataFrame(x, columns=["x0", "x1", "x2"])
    i = np.arange(12)
    y = ((i * i + 2 * i) % 13 - 6).reshape(6, 2).astype(np.float64)
    targets = pd.DataFrame(y, columns=["zeta", "alpha"])
    query = pd.DataFrame({"zeta": y[:4, 0].astype(np.int64), "alpha": y[:4, 1]})

    comparisons = 0
    for name in ("PLSRegression", "PLSCanonical", "CCA", "PLSSVD"):
        options = {"algorithm": "svd"} if name == "PLSCanonical" else {}
        # The native borrowing methods preserve their inputs even with copy=False.
        model = getattr(reference, name)(n_components=2, **options)
        training = model.fit_transform(features, targets)
        for operation, expected in (
            ("fit_transform", training),
            ("fit_transform_output", training),
            ("transform", model.transform(features, query)),
        ):
            for encoded, block in zip(records.pop((name, operation)), expected, strict=True):
                check_values(encoded, block)
            comparisons += 1
        if name != "PLSSVD":
            weights = np.ones(6)
            weights[0] = 2.0
            encoded, = records.pop((name, "score"))
            np.testing.assert_allclose(
                float(encoded), model.score(features, targets, sample_weight=weights),
                rtol=1e-10, atol=1e-10,
            )
            comparisons += 1

    comparisons += check_inplace(records, reference, x, y)
    comparisons += check_x_only(records, reference, x, y)
    comparisons += check_mutable_inference(records, reference, x, y)
    comparisons += check_fit_validation(records, reference, x, y)

    i = np.arange(6)
    single = pd.DataFrame({"single": ((i * i + 2 * i) % 13 - 6).astype(np.float32)})
    x = x.astype(np.float32)
    reference_prediction = reference.PLSRegression(n_components=1).fit(x, single).predict(x)
    assert reference_prediction.shape == (6, 1)
    encoded, = records.pop(("PLSRegression", "single_target"))
    check_values(encoded, reference_prediction)
    comparisons += 1
    assert not records, records
    print(f"PASS: {comparisons} pinned sklearn comparisons and native named-target contracts")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
