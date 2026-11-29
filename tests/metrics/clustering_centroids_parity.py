"""Compare the native dense centroid-based clustering scores with pinned sklearn."""

import argparse
from pathlib import Path
import subprocess
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import DataConversionWarning
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score

from parity import REVISION, ROOT, native_output

METRICS = (calinski_harabasz_score, davies_bouldin_score)


def verify_oracle():
    installed = Path(sklearn.__file__).resolve().parent
    checkout = ROOT.parent / "scikit-learn"
    for path in (
        "metrics/cluster/_unsupervised.py",
        "metrics/pairwise.py",
        "preprocessing/_label.py",
        "utils/validation.py",
    ):
        committed = subprocess.check_output(
            ["git", "-C", checkout, "show", f"{REVISION}:sklearn/{path}"]
        )
        if (installed / path).read_bytes() != committed:
            raise RuntimeError(f"Oracle {path} differs from local sklearn {REVISION}")


def cases():
    pairs = [0, 0, 1, 1]
    rows = np.arange(6, dtype=np.float32)
    backing = np.zeros((12, 4), dtype=np.float32)
    backing[1::2, 2] = rows * np.float32(0.7) - np.float32(2)
    backing[1::2, 0] = ((rows * rows) % 5) / np.float32(3)
    labels = np.zeros(12)
    labels[::2] = np.arange(6) // 2 - 0.5
    return {
        "singletons": (np.array([[0, 0], [2, 2], [3, 3], [5, 5]]), [0, 0, 1, 2]),
        "four_groups": (
            np.array([[0, 0], [1, 1], [3, 3], [4, 4], [0, 4], [1, 3], [3, 1], [4, 0]]),
            [0, 0, 1, 1, 2, 2, 3, 3],
        ),
        "constant": (np.ones((4, 2)), pairs),
        "overlapping": (np.array([[-1., -1.], [1., 1.]] * 2), pairs),
        "duplicate_centroids": (
            np.array([[-1., 0.], [1., 0.], [-2., 0.], [2., 0.], [8., 0.], [10., 0.]]),
            ["red", "red", "blue", "blue", "é", "é"],
        ),
        "near_centroids": (
            np.array([[-1., 0.], [1., 0.], [-1., 5e-9], [1., 5e-9]]),
            pairs,
        ),
        "near_zero_scatter": (
            np.array([[-1e-9, 0.], [1e-9, 0.], [-1e-9, 1.], [1e-9, 1.]]),
            pairs,
        ),
        "float32_strided": (backing[11::-2, 2::-2], labels[10::-2]),
    }


def check_errors():
    X, labels = cases()["singletons"]
    missing = X.astype(float)
    missing[1, 1] = np.nan
    infinite = X.astype(float)
    infinite[0, 0] = np.inf
    invalid = (
        (X, [0, 0, 0, 0]),
        (X, [0, 1, 2, 3]),
        (X, [0, 1, 2]),
        (X[:, 0], labels),
        (np.empty((0, 2)), []),
        (np.empty((4, 0)), labels),
        (missing, labels),
        (infinite, labels),
        (X, [np.nan, 0, 1, 2]),
    )
    for metric in METRICS:
        for args in invalid:
            try:
                metric(*args)
            except ValueError:
                continue
            raise AssertionError(f"Oracle accepted invalid input for {metric.__name__}")
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            assert metric(X, np.asarray(labels)[:, None]) == metric(X, labels)
        assert len(recorded) == 1 and isinstance(recorded[0].message, DataConversionWarning)
    return len(invalid) * len(METRICS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    verify_oracle()
    actual = native_output(args.executable, expected_warnings=[])
    errors = check_errors()
    np.testing.assert_equal(actual.pop("error_checks"), [errors + len(METRICS)])
    fixtures = cases()
    assert actual.keys() == fixtures.keys()
    for name, inputs in fixtures.items():
        expected = [metric(*inputs) for metric in METRICS]
        # Native Float32 centroid and distance arithmetic is widened throughout.
        rtol = 2e-6 if name == "float32_strided" else 1e-13
        np.testing.assert_allclose(actual[name], expected, atol=1e-14, rtol=rtol, err_msg=name)
        if name in {"constant", "overlapping", "near_centroids", "near_zero_scatter"}:
            assert actual[name][1] == 0.0
    print(
        f"Centroid clustering parity: {len(fixtures) * len(METRICS)} scores, "
        f"{errors} shared error cases, {len(METRICS)} native rank checks ({REVISION})"
    )


if __name__ == "__main__":
    main()
