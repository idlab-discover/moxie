"""Compare X-only in-place training projections and workspaces with pinned scikit-learn."""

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
    cases = set()
    for line in subprocess.check_output([runner.resolve()], text=True).splitlines():
        name, dtype, copy, layout, components, *values = line.split("|")
        copy = copy == "True"
        case = name, dtype, copy, layout
        assert case not in cases, case
        cases.add(case)

        i = np.arange(18)
        x = ((i * i + 3 * i) % 19 - 9).reshape(6, 3).astype(dtype)
        if layout == "mixed":
            x = pd.DataFrame({
                "mass": x[:, 0].astype(np.int64),
                "âge": x[:, 1],
                "taux": x[:, 2].astype(np.float64),
            })
        i = np.arange(6 if name == "PLSRegression" else 12)
        y = ((i * i + 2 * i) % 13 - 6).astype(dtype)
        if name != "PLSRegression":
            y = y.reshape(6, 2)
        model = getattr(reference, name)(n_components=2, copy=copy)
        scores, _ = model.set_output(transform="pandas").fit_transform(x, y)
        assert components.split(",") == scores.columns.tolist(), case
        # Pandas promotes mixed Float32 columns before standardization.
        tolerance = 1e-7 if layout == "mixed" and dtype == "float32" else 1e-10
        for record, expected in zip(values, (scores, np.asarray(x), y), strict=True):
            np.testing.assert_allclose(
                np.fromstring(record, sep=",").reshape(expected.shape),
                expected, atol=tolerance, rtol=tolerance, err_msg=str(case),
            )

    assert cases == {
        (name, dtype, copy, layout)
        for name in ("PLSRegression", "PLSCanonical", "CCA", "PLSSVD")
        for dtype in (("float32", "float64") if name in {"PLSRegression", "PLSSVD"} else ("float64",))
        for copy in (False, True)
        for layout in ("array", "mixed")
    }
    print(f"PASS: {len(cases)} X-only in-place projections and input workspaces")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
