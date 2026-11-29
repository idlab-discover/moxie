"""Compare input mutation on failed paired transforms against pinned sklearn."""

from pathlib import Path
import subprocess
import sys

import numpy as np

from parity import load_reference, verify_reference


def main(runner):
    verify_reference()
    estimators = load_reference()
    records = {}
    for line in subprocess.check_output([runner.resolve()], text=True).splitlines():
        name, dtype, case, block, *values = line.split("|")
        key = (name, dtype, case, block)
        assert key not in records, key
        records[key] = np.array(values, dtype=float)
    count = len(records)

    for dtype in (np.float32, np.float64):
        X = np.array([[1], [3], [5]], dtype=dtype)
        single = np.array([[3], [7], [11]], dtype=dtype)
        wide = np.array([[1, 2], [2, 12], [3, 22]], dtype=dtype)
        for name in ("PLSRegression", "PLSCanonical", "CCA"):
            for case in ("dense", "table", "borrowed", "too_narrow"):
                x_query = X.copy()
                targets = single.copy() if case == "too_narrow" else wide.copy()
                y_fit = wide if case == "too_narrow" else single
                # A native matrix-backed table exposes writable array storage.
                # The reference uses a writable ndarray for that case too.
                model = getattr(estimators, name)(n_components=1).fit(X, y_fit)
                try:
                    model.transform(x_query, targets, copy=case == "borrowed")
                except ValueError as error:
                    expected = "non-broadcastable" if case == "too_narrow" else "not aligned"
                    assert expected in str(error), (name, dtype, case, error)
                else:
                    raise AssertionError((name, dtype, case, "expected ValueError"))

                for block, expected in (("X", x_query), ("y", targets)):
                    key = (name, np.dtype(dtype).name, case, block)
                    # Integer statistics and binary fractions give exact results here.
                    np.testing.assert_array_equal(
                        records.pop(key), np.asarray(expected).ravel(), err_msg=str(key)
                    )

    assert not records, records.keys()
    print(f"{count // 2} paired transform failures matched pinned scikit-learn")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
