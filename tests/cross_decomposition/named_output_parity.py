"""Compare named X-only training projections with pinned scikit-learn."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
from named_input_parity import load_reference_with_output, verify_reference


def main(runner):
    verify_reference()
    reference = load_reference_with_output()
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
        print(f"PASS: {name} named X-only training output")
    assert next(records, None) is None


if __name__ == "__main__":
    main(Path(sys.argv[1]))
