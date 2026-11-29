"""Compare mixed-dtype and named score reconstruction with pinned scikit-learn."""

import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

from parity import dec, load_reference, verify_reference


def main(runner):
    verify_reference()
    reference = load_reference()
    records = subprocess.check_output([runner], text=True).splitlines()
    x_index = np.arange(18)
    x = ((x_index * x_index + 3 * x_index) % 19 - 9).reshape(6, 3)
    y_index = np.arange(12)
    y = ((y_index * y_index + 2 * y_index) % 13 - 6).reshape(6, 2)
    x_scores = np.array([[1.0, -0.75], [0.25, 2.5]], dtype=np.float32)
    y_scores = (np.arange(6, dtype=np.float64).reshape(3, 2) - 2) / 3.0
    for name, record in zip(("PLSRegression", "PLSCanonical", "CCA"), records, strict=True):
        actual_name, x_back, y_back, rounded_y_back = record.split("|")
        assert actual_name == name
        params = {"algorithm": "svd"} if name == "PLSCanonical" else {}
        model = getattr(reference, name)(n_components=2, **params)
        named_x = pd.DataFrame(x_scores, columns=["second", "first"])
        named_y = pd.DataFrame(y_scores, columns=["target_b", "target_a"])
        with np.testing.assert_raises(NotFittedError):
            model.inverse_transform(named_x, named_y.iloc[:, :1])
        model.fit(x, y)
        expected_x, expected_y = model.inverse_transform(named_x, named_y)
        _, expected_rounded_y = model.inverse_transform(
            x_scores.astype(np.float64), y_scores.astype(np.float32)
        )
        for stored, expected in (
            (x_back, expected_x),
            (y_back, expected_y),
            (rounded_y_back, expected_rounded_y),
        ):
            actual = dec(stored)
            assert actual.dtype == expected.dtype == np.float64
            assert actual.shape == expected.shape
            # Both engines widen the already-rounded Float32 scores before
            # multiplication. Fit and reconstruction reduction order may vary.
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10, err_msg=name)
        with np.testing.assert_raises(ValueError):
            model.inverse_transform(named_x, named_y.iloc[:, :1])
        nonfinite_y = named_y.copy()
        nonfinite_y.iloc[0, 0] = np.nan
        with np.testing.assert_raises(ValueError):
            model.inverse_transform(x_scores, nonfinite_y)
        print(f"PASS: {name} mixed-dtype and named inverse score blocks")


if __name__ == "__main__":
    main(sys.argv[1])
