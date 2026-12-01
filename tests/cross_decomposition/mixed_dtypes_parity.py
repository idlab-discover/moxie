"""Check mixed feature and target dtypes against the pinned estimators."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from pls.parity import load_reference, verify_reference


def references(estimators):
    for x_dtype, y_dtype in ((np.float32, np.float64), (np.float64, np.float32)):
        X = np.array([[1, 2], [4, 2], [7, 0], [9, 4], [12, 8]], dtype=x_dtype)
        y_matrix = np.array([[2, 7], [4, 3], [3, 1], [11, 0], [8, 9]], dtype=y_dtype)
        for y in (y_matrix[:, 0].copy(), y_matrix):
            for name in ("PLSRegression", "PLSCanonical", "CCA", "PLSSVD"):
                estimator = getattr(estimators, name)
                for mode in ("borrowed", "inplace", "inplace_copy", "projection"):
                    x_work, y_work = X.copy(), y.copy()
                    model = estimator(n_components=1, copy=mode != "inplace")
                    if mode == "projection":
                        model.fit(X, y)
                        kwargs = {} if name == "PLSSVD" else {"copy": False}
                        xs, ys = model.transform(x_work, y_work, **kwargs)
                    else:
                        xs, ys = model.fit_transform(x_work, y_work)
                    key = (name.lower(), X.dtype.name, str(y.ndim), mode)
                    blocks = {"X": x_work, "y": y_work, "xs": xs, "ys": ys}
                    if mode != "projection" and name != "PLSSVD":
                        blocks["prediction"] = model.predict(X)
                    yield key, blocks
                    if y.ndim == 2 and mode != "inplace_copy":
                        if mode == "borrowed":
                            features = pd.DataFrame(X, columns=["first", "second"])
                            targets = pd.DataFrame(y, columns=["target_b", "target_a"])
                            model = estimator(n_components=1, copy=True)
                            xs, ys = model.fit_transform(features, targets)
                            blocks = {"X": X, "y": y, "xs": xs, "ys": ys}
                            assert model.feature_names_in_.tolist() == ["first", "second"]
                            if name != "PLSSVD":
                                blocks["prediction"] = model.predict(features)
                        # The writable table modes use the same matrix
                        # buffers as the corresponding dense reference calls.
                        yield (*key[:-1], f"named_{mode}"), blocks


def main(runner):
    verify_reference()
    results = {}
    for line in subprocess.check_output([runner.resolve()], text=True).splitlines():
        name, x_dtype, y_rank, mode, block, dtype, shape, *values = line.split("|")
        key = (name.lower(), x_dtype, y_rank, mode, block)
        assert key not in results, key
        results[key] = (dtype, tuple(map(int, shape.split(','))), np.array(values, dtype=float))

    count = 0
    for key, blocks in references(load_reference()):
        for block, expected in blocks.items():
            record = (*key, block)
            dtype, shape, values = results.pop(record)
            assert dtype == expected.dtype.name, (record, dtype, expected.dtype)
            assert shape == expected.shape, (record, shape, expected.shape)
            name, x_dtype, _, mode = key
            mode = mode.removeprefix("named_")
            y_dtype = "float64" if x_dtype == "float32" else "float32"
            # Allow Float32 rounding only for the block that was normalized
            # at Float32 precision and for its derived Float64 scores.
            block_dtype = x_dtype if block in {"X", "xs", "prediction"} else y_dtype
            rounded = (
                name != "plssvd"
                and block_dtype == "float32"
                and (block in {"xs", "ys", "prediction"} or mode == "projection")
            )
            tolerance = 2e-7 if rounded else 1e-10
            np.testing.assert_allclose(
                values, expected.ravel(), rtol=tolerance, atol=tolerance, err_msg=str(record)
            )
        count += 1

    assert not results, results.keys()
    print(f"{count} mixed-dtype fit and projection cases matched pinned scikit-learn")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
