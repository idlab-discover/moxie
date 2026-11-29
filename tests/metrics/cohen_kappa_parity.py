"""Compare dense Cohen's kappa and validation to pinned scikit-learn."""

import argparse
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import cohen_kappa_score

from parity import REVISION, compare, native_output, verify_oracle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    verify_oracle()

    y1 = [0, 1, 2, 0, 1, 2]
    y2 = [0, 0, 1, 2, 1, 2]
    weight = np.array([4, 0, 1.5, 2, -1, 3])
    string1 = ["é", "a", "β", "é", "a", "β"]
    string2 = ["é", "é", "a", "β", "a", "β"]
    float1 = np.array([0, 1, 2, -0.0, 1, 2], np.float32)[:, None]
    float2 = np.array([2, 1, 2, 1, -0.0, 0], np.float32)[::-1]
    large = np.array([2**63 - 2, 2**63 - 1], dtype=np.int64)
    first = [1, 1, 2, 2]
    cases = {
        "nominal": (y1, y2, {}),
        "symmetric": (y2, y1, {}),
        "linear": (y1, y2, {"weights": "linear"}),
        "quadratic": (y1, y2, {"weights": "quadratic"}),
        "perfect": (y1, y1, {}),
        "signed": (y1, y2, {"sample_weight": weight}),
        "strided_weight": (y1, y2, {"weights": "quadratic", "sample_weight": weight[::-1]}),
        "reordered": (y1, y2, {"weights": "linear", "labels": [2, 7, 0, 1]}),
        "subset": (y1, y2, {"weights": "quadratic", "labels": [2, 0]}),
        "duplicate": (y1, y2, {"weights": "linear", "labels": [0, 1, 1, 2]}),
        "string_list": (string1, string2, {"weights": "linear"}),
        "string_target": (np.array(string1)[:, None], string2, {"sample_weight": weight}),
        "float_column": (float1, float2, {"weights": "quadratic", "labels": [-0.0, 2, 1]}),
        "int64": (large, large[::-1], {}),
        "empty_selection": (first, [3] * 4, {"labels": [1, 2], "replace_undefined_by": -1}),
        "one_selected_class": (
            first, [1, 1, 3, 3], {"labels": [1, 2], "weights": "linear", "replace_undefined_by": 1},
        ),
        "singleton": ([3, 3], [3, 3], {}),
        "cancelled_weight": (large, large[::-1], {"sample_weight": [1, -1]}),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        expected = {
            name: [cohen_kappa_score(first_labels, second_labels, **options)]
            for name, (first_labels, second_labels, options) in cases.items()
        }
    zero_total = "UndefinedMetricWarning: Cohen's kappa has zero total weight after label selection."
    zero_expected = "UndefinedMetricWarning: Cohen's kappa has zero expected disagreement."
    native_warnings = [
        zero_total,
        zero_expected,
        "UserWarning: a single label was found in y_true and y_pred",
        zero_expected,
        zero_total,
    ]
    assert [w.category.__name__ for w in caught] == [
        line.split(":")[0] for line in native_warnings
    ]
    assert caught[0].category is UndefinedMetricWarning
    assert "contains no labels" in str(caught[0].message)
    assert "have only one label" in str(caught[1].message)

    indicators = [[0, 1], [1, 0]]
    invalid = [
        ([], [], {}),
        (y1, first, {}),
        (y1, y2, {"labels": []}),
        (y1, y2, {"labels": [3]}),
        (y1, y2, {"weights": "cubic"}),
        (y1, y2, {"replace_undefined_by": np.inf}),
        (y1, y2, {"sample_weight": np.zeros(6)}),
        (y1, y2, {"sample_weight": np.zeros((6, 1))}),
        (y1, y2, {"sample_weight": [4, 0]}),
        (large, large[::-1], {"sample_weight": [np.nan, 1]}),
        (indicators, indicators, {}),
        ([0.5, 1.5], [0.5, 1.5], {}),
    ]
    for first_labels, second_labels, options in invalid:
        with np.testing.assert_raises(ValueError):
            cohen_kappa_score(first_labels, second_labels, **options)
    compare(native_output(args.native, native_warnings), expected)
    print(
        f"Matched {len(expected)} kappa values, {len(invalid)} rejection cases, "
        f"and {len(native_warnings)} warning categories against sklearn {REVISION}."
    )


if __name__ == "__main__":
    main()
