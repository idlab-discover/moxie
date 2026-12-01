"""Verify current public shared APIs against the pinned scikit-learn checkout."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
import sklearn
from sklearn.base import (
    clone,
    is_classifier,
    is_clusterer,
    is_outlier_detector,
    is_regressor,
)
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.frozen import FrozenEstimator
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.svm import OneClassSVM
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted


REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def verify_oracle():
    checkout = Path(__file__).resolve().parents[3] / "scikit-learn"
    installed = Path(sklearn.__file__).parent
    for path in (
        "base.py",
        "utils/__init__.py",
        "utils/_tags.py",
        "utils/validation.py",
        "pipeline.py",
        "frozen/_frozen.py",
        "semi_supervised/_self_training.py",
        "dummy.py",
    ):
        expected = subprocess.check_output(
            ["git", "-C", checkout, "show", f"{REVISION}:sklearn/{path}"]
        )
        if (installed / path).read_bytes() != expected:
            raise RuntimeError(f"Oracle {path} differs from local sklearn {REVISION}")


def kind_result(name, model):
    predicates = (is_classifier, is_regressor, is_clusterer, is_outlier_detector)
    return " ".join((name, *(str(int(predicate(model))) for predicate in predicates)))


def fitted_result(name, model, msg=None):
    try:
        check_is_fitted(model, msg=msg)
    except NotFittedError as error:
        return f"{name} NotFittedError: {error}"
    return f"{name} ok"


def expected_lines():
    cases = {
        "classifier": DummyClassifier(),
        "regressor": DummyRegressor(),
        "transformer": StandardScaler(),
        "clusterer": KMeans(),
        "outlier": OneClassSVM(),
        "frozen_outlier": FrozenEstimator(OneClassSVM()),
        "frozen_clusterer": FrozenEstimator(KMeans()),
        "classifier_pipeline": make_pipeline(StandardScaler(), DummyClassifier()),
        "regressor_pipeline": make_pipeline(StandardScaler(), DummyRegressor()),
        "cluster_pipeline": make_pipeline(StandardScaler(), KMeans()),
        "nested_classifier_pipeline": make_pipeline(
            StandardScaler(), make_pipeline(StandardScaler(), DummyClassifier())
        ),
        "self_training": SelfTrainingClassifier(GaussianNB()),
    }
    for name, model in cases.items():
        yield kind_result(name, model)

    model = DummyRegressor()
    yield fitted_result("unfitted", model)
    yield fitted_result("custom", model, "Fit %(name)s before using %(name)s.")
    yield fitted_result("empty_custom", model, "")
    model.fit([[0.0], [1.0]], [1.0, 2.0])
    yield kind_result("fitted_regressor", model)
    yield fitted_result("fitted", model, "Fit %(name)s first.")
    yield fitted_result("cloned", clone(model))

    for name in ("seed", "seed", "optional_seed"):
        rng = check_random_state(42)
        yield f"{name} {rng.randint(1000)} {rng.randint(1000)}"

    rng = np.random.RandomState(42)
    yield f"borrowed_first {rng.randint(1000)}"
    yield f"borrowed_draw {check_random_state(rng).randint(1000)}"
    yield f"borrowed_after {rng.randint(1000)}"

    saved = np.random.get_state()
    try:
        np.random.seed(42)
        for name in ("default_draw", "none_draw", "optional_none"):
            yield f"{name} {check_random_state(None).randint(1000)}"
    finally:
        np.random.set_state(saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    verify_oracle()
    actual = subprocess.check_output([args.executable.resolve()], text=True).splitlines()
    expected = list(expected_lines())
    np.testing.assert_array_equal(actual, expected)
    print(f"Matched {len(expected)} API records exactly against sklearn {REVISION}.")


if __name__ == "__main__":
    main()
