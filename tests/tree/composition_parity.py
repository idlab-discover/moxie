"""Search over native dense trees against the pinned scikit-learn build."""

from collections import defaultdict
import subprocess

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from parity import ROOT, check_reference


def dataset():
    # Match the Float32 fixture before widening it for the Float64 pipeline.
    row = np.arange(60)
    label = row % 3
    X = np.column_stack((
        label.astype(np.float32) * 1.5 + ((row * 7) % 5).astype(np.float32) / 3,
        ((row * 5) % 11).astype(np.float32) / 4 - label.astype(np.float32),
        (100 + (row * 3) % 7 * 10).astype(np.float32),
    )).astype(np.float64)
    y = ((label + (row % 11 == 0)) % 3) * 2 - 1
    return X, y


def main():
    check_reference()
    output = subprocess.check_output([ROOT / "builds/tree/test_composition"], text=True)
    result = defaultdict(list)
    for line in output.splitlines():
        tag, *values = line.split()
        if tag == "nested" or tag.startswith("search_pipeline_"):
            result[tag].append([float(value) for value in values])

    X, y = dataset()
    search = GridSearchCV(DecisionTreeClassifier(random_state=0), {"max_depth": [1, 2, 4]})
    nested = cross_validate(search, X, y, cv=StratifiedKFold(3), return_estimator=True)
    expected_folds = [
        [fold, fitted.best_params_["max_depth"], score]
        for fold, (fitted, score) in enumerate(zip(nested["estimator"], nested["test_score"]))
    ]
    np.testing.assert_array_equal(result["nested"], expected_folds)

    pipeline = make_pipeline(StandardScaler(), search).fit(X, y)
    np.testing.assert_array_equal(result["search_pipeline_prediction"], pipeline.predict(X)[:, None])
    np.testing.assert_array_equal(result["search_pipeline_probability"], pipeline.predict_proba(X))
    np.testing.assert_array_equal(result["search_pipeline_score"], [[pipeline.score(X, y)]])
    print("PASS tree search composition: 250 exact comparisons across nested CV and pipeline refit")


if __name__ == "__main__":
    main()
