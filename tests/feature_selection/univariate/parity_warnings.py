"""Compare native univariate fit warnings with the pinned scikit-learn estimators."""

import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np

from parity import ORACLE, REV


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contracts", type=Path, help="compiled test_univariate.mojo")
    args = parser.parse_args()
    source = ORACLE / "sklearn/feature_selection/_univariate_selection.py"
    assert subprocess.check_output(
        ["git", "-C", ORACLE, "rev-parse", "HEAD"], text=True,
    ).strip() == REV
    assert not subprocess.check_output(
        ["git", "-C", ORACLE, "diff", "HEAD", "--", source], text=True,
    )
    spec = importlib.util.spec_from_file_location(
        "sklearn.feature_selection._moxie_reference_univariate", source,
    )
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)

    expected = []
    for dtype in ("float32", "float64"):
        X = np.array([[0, 1, 0], [0, 2, 0], [0, 4, 1], [0, 6, 1]], dtype=dtype)
        y = [0, 0, 1, 1]
        selectors = {
            "warning": reference.SelectKBest(k=4),
            "generic": reference.GenericUnivariateSelect(mode="k_best", param=4),
            "warning-max": reference.SelectKBest(k=sys.maxsize),
            "generic-max": reference.GenericUnivariateSelect(mode="k_best", param=sys.maxsize),
        }
        for name, selector in selectors.items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                transformed = selector.fit_transform(X, y)
            np.testing.assert_array_equal(transformed, X)
            np.testing.assert_array_equal(selector.get_support(), [True, True, True])
            expected.extend(
                f"{name} {dtype} {warning.category.__name__} {warning.message}"
                for warning in caught if warning.category is UserWarning
            )

    output = subprocess.check_output([args.contracts.resolve()], text=True)
    actual = [
        line for line in output.splitlines()
        if line.startswith(("warning ", "generic ", "warning-max ", "generic-max "))
    ]
    assert actual == expected, (actual, expected)
    print(f"PASS {len(expected)} exact warning comparisons against {REV}")


if __name__ == "__main__":
    main()
