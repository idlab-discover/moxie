"""Check dense named target fits, paired projections and scores against sklearn."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
from pls.parity import load_reference, verify_reference


def check_values(encoded, expected):
    assert expected.dtype == np.float64
    np.testing.assert_allclose(
        np.fromstring(encoded, sep=",").reshape(expected.shape),
        expected, rtol=1e-10, atol=1e-10,
    )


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
        for operation, expected in (
            ("fit_transform", model.fit_transform(features, targets)),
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

    i = np.arange(6)
    single = pd.DataFrame({"single": ((i * i + 2 * i) % 13 - 6).astype(np.float32)})
    x = x.astype(np.float32)
    reference_prediction = reference.PLSRegression(n_components=1).fit(x, single).predict(x)
    assert reference_prediction.shape == (6, 1)
    encoded, = records.pop(("PLSRegression", "single_target"))
    check_values(encoded, reference_prediction)
    assert not records, records
    print(f"PASS: {comparisons + 1} pinned sklearn comparisons and native named-target contracts")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
