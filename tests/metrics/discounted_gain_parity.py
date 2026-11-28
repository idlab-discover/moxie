"""Compare dense DCG and NDCG with the pinned sklearn implementation."""

import argparse
from pathlib import Path
import warnings

import numpy as np
from sklearn.metrics import dcg_score, ndcg_score

from parity import REVISION, compare, native_output, verify_oracle


def scores(y, predicted, weights=None, *, ignore_ties=False):
    kwargs = {"sample_weight": weights, "ignore_ties": ignore_ties}
    return [
        dcg_score(y, predicted, **kwargs),
        dcg_score(y, predicted, k=1, **kwargs),
        dcg_score(y, predicted, k=2, log_base=10, **kwargs),
        ndcg_score(y, predicted, **kwargs),
        ndcg_score(y, predicted, k=1, **kwargs),
        ndcg_score(y, predicted, k=20, **kwargs),
    ]


def cases():
    row, column = np.indices((5, 6))
    y = np.where(row != 0, (row * column + 3 * column) % 7 / 2, 0)
    predicted = ((row + column**2) % 5).astype(np.float32)
    weights = np.arange(5, dtype=np.float64) - 1
    tied = np.zeros((5, 6))
    tied[0, 2] = -0.0
    example = np.array([[10, 0, 0, 1, 5]], dtype=np.float64)
    example_score = np.array([[1, 0, 0, 0, 1]], dtype=np.float64)
    signed = y.copy()
    signed[0, 0] = -3
    expected = {
        "tied": scores(y, predicted),
        "weighted": scores(y, predicted, weights),
        "strided": scores(y[::-1, ::-1], predicted[::-1, ::-1], weights[::-1]),
        "unique": scores(y.astype(np.float32), (column + row) % 6, ignore_ties=True),
        "integer_relevance": scores(y.astype(np.int64), predicted),
        "ideal": scores(y, y),
        "all_tied": scores(y, tied),
        "zero_relevance": scores(tied, predicted),
        "documented_ties": scores(example, example_score),
        "assume_unique": [
            metric(example, example_score, k=1, ignore_ties=True)
            for metric in (dcg_score, ndcg_score)
        ],
    }
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        expected["signed_relevance"] = [
            dcg_score(signed, predicted, log_base=base) for base in (2, 0.5, 1)
        ]
        expected["nonfinite_weights"] = [
            metric(y, predicted, sample_weight=[np.inf, 0, 0, 0, 0])
            for metric in (dcg_score, ndcg_score)
        ]
    assert seen and all(item.category is RuntimeWarning for item in seen)

    bad_score = predicted.copy()
    bad_score[0, 0] = np.nan
    bad_target = y.copy()
    bad_target[0, 0] = np.inf
    errors = 0
    for metric in (dcg_score, ndcg_score):
        for truth, score, weight in (
            (y, predicted, np.zeros(4)),
            (y, predicted, np.zeros((5, 1))),
            (y, np.zeros((4, 6)), None),
            (y, np.zeros((5, 7)), None),
            (np.zeros((5, 1)), np.zeros((5, 1)), None),
            (np.zeros((0, 6)), np.zeros((0, 6)), None),
            (y, bad_score, None),
            (bad_target, predicted, None),
        ):
            with np.testing.assert_raises((ValueError, TypeError)):
                metric(truth, score, sample_weight=weight)
            errors += 1
        with np.testing.assert_raises(ZeroDivisionError):
            metric(y, predicted, sample_weight=np.zeros(5))
        with np.testing.assert_raises(ValueError):
            metric(y, predicted, k=0)
        errors += 2
    with np.testing.assert_raises(ValueError):
        ndcg_score(signed, predicted)
    for base in (-1, np.inf):
        with np.testing.assert_raises(ValueError):
            dcg_score(y, predicted, log_base=base)
    return expected, errors + 3, len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    args = parser.parse_args()
    verify_oracle(ranking=True)
    expected, errors, warnings_count = cases()
    compare(native_output(args.driver, []), expected)
    print(
        f"Matched {sum(map(len, expected.values()))} DCG/NDCG values and "
        f"{errors} shared error cases against sklearn {REVISION}. "
        f"Passed 2 native rank checks and checked {warnings_count} oracle-only IEEE warnings."
    )


if __name__ == "__main__":
    main()
