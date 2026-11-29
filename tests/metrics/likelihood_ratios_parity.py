"""Compare the dense likelihood-ratio metric to pinned scikit-learn."""
import argparse
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import class_likelihood_ratios

from parity import REVISION, compare, native_output, verify_oracle


def reference_scores():
    truth = [0, 1, 0, 1, 0]
    predicted = [1, 1, 0, 0, 0]
    text = ["dog", "cat", "dog", "cat", "dog"]
    estimates = ["cat", "cat", "dog", "dog", "dog"]
    cases = {
        "binary": (truth, predicted, {}),
        "weighted": (truth, predicted, {"sample_weight": np.array([0.5, 2, 1.5, 2.5, 1])[::-1]}),
        "signed": (truth, predicted, {"sample_weight": [1, 2, -0.5, 3, 2]}),
        "string_list": (text, estimates, {}),
        "string_column": (np.array(text)[:, None], estimates, {"labels": ["dog", "cat"]}),
        "float32_strided": (
            np.array([-0.0, 3, 0, 3, -0.0], np.float32)[:, None],
            np.array([0, 0, 0, 3, 3], np.float32)[::-1], {},
        ),
        "perfect": (truth, truth, {}),
        "constant_negative": (truth, [0] * 5, {"replace_undefined_by": 1.0}),
        "constant_positive": (
            truth, [1] * 5, {"replace_undefined_by": {"LR+": np.inf, "LR-": 0.25}},
        ),
        "absent_positive": ([0] * 5, predicted, {}),
        "explicit_absent_class": (
            [0] * 5, [0] * 5, {"labels": [0, 1], "replace_undefined_by": {"LR+": 2, "LR-": 0.25}},
        ),
    }
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        scores = {name: class_likelihood_ratios(y, pred, **kw) for name, (y, pred, kw) in cases.items()}

    fragments = {
        "No samples of the positive class": "No samples of the positive class are present in y_true.",
        "No samples were predicted": "No samples were predicted for the positive class.",
        "`positive_likelihood_ratio` is ill-defined": "positive_likelihood_ratio is ill-defined.",
        "`negative_likelihood_ratio` is ill-defined": "negative_likelihood_ratio is ill-defined.",
    }
    messages = []
    runtime_warnings = 0
    for warning in recorded:
        if warning.category is RuntimeWarning:
            runtime_warnings += 1
            continue
        assert warning.category is UndefinedMetricWarning
        text = str(warning.message)
        fragment = next(native for prefix, native in fragments.items() if text.startswith(prefix))
        messages.append(f"UndefinedMetricWarning: {fragment}")
    assert runtime_warnings == 3
    return scores, messages


def check_errors():
    truth, predicted = [0, 1, 0, 1, 0], [1, 1, 0, 0, 0]
    indicator = [[0, 1], [1, 1]]
    cases = [
        (truth, [2, 1, 0, 0, 0], {"labels": [0, 1]}),
        (truth, predicted, {"labels": [1]}),
        (truth, predicted, {"labels": [2, 3]}),
        (truth, predicted, {"replace_undefined_by": {"LR+": 1, "LR-": 2}}),
        (truth, predicted, {"sample_weight": [1, 2]}),
        (truth, predicted, {"sample_weight": [0] * 5}),
        (indicator, indicator, {}),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for y, pred, kw in cases:
            with np.testing.assert_raises(ValueError):
                class_likelihood_ratios(y, pred, **kw)
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    verify_oracle()
    expected, warnings_expected = reference_scores()
    compare(native_output(args.executable, expected_warnings=warnings_expected), expected)
    print(
        f"Matched {len(expected)} likelihood-ratio pairs, {check_errors()} error cases, "
        f"and {len(warnings_expected)} undefined metric warnings against sklearn {REVISION}."
    )


if __name__ == "__main__":
    main()
