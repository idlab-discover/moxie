"""Check direct and cross-validated multimetric scoring against pinned sklearn."""

import argparse
from pathlib import Path

import numpy as np
from sklearn import config_context
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import check_scoring, fbeta_score, get_scorer, make_scorer
from sklearn.model_selection import KFold, cross_validate

from parity import REVISION, compare, native_output, verify_oracle


def expected_scores():
    X = np.array([0, 1, 7, 8, 2, 3, 6, 9, 0.5, 2.5, 7.5, 9.5])[:, None]
    y = np.array([0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1])
    weights = np.arange(1, len(y) + 1, dtype=float)
    names = ["f1_macro", "accuracy"]
    model = LogisticRegression()

    for invalid in ([], ["accuracy", "accuracy"], ["accuracy", "missing"], {}):
        with np.testing.assert_raises(ValueError):
            check_scoring(model, scoring=invalid)
    checked = check_scoring(model, scoring=names)
    with np.testing.assert_raises(AttributeError):
        checked(model, X, y)
    with config_context(enable_metadata_routing=True):
        model.set_fit_request(sample_weight=False)
        result = cross_validate(
            model,
            X,
            y,
            cv=KFold(3),
            error_score="raise",
            scoring={
                name: get_scorer(name).set_score_request(sample_weight=True)
                for name in names
            },
            params={"sample_weight": weights},
        )
    assert not hasattr(model, "classes_")
    model.fit(X, y)
    named = checked(model, X, y, sample_weight=weights)
    assert list(named) == names
    aliased = check_scoring(
        model, scoring={"second": "accuracy", "first": "f1_macro"}
    )(model, X, y, sample_weight=weights)
    assert aliased == {"second": named["accuracy"], "first": named["f1_macro"]}
    custom = check_scoring(
        model,
        scoring={
            "f2": make_scorer(fbeta_score, beta=2),
            "f_half": make_scorer(fbeta_score, beta=0.5),
        },
    )(model, X, y, sample_weight=weights)
    return {
        "cv_f1_macro": result["test_f1_macro"],
        "cv_accuracy": result["test_accuracy"],
        "direct_named": list(named.values()),
        "direct_custom": list(custom.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    verify_oracle(scoring=True)
    compare(native_output(args.native, expected_warnings=[]), expected_scores())
    print(f"Matched 4 direct and 6 weighted CV scores against sklearn {REVISION}.")
    print("Native validation, ordering, alias, copy and error contracts passed.")


if __name__ == "__main__":
    main()
