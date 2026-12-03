"""Compare dense gradient boosting classification against the pinned sklearn build."""

from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.ensemble import GradientBoostingClassifier
from scipy.special import logit
from scipy.stats import gmean
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


BUILDS = Path(__file__).resolve().parents[1] / "builds"


@dataclass
class Case:
    loss: str
    X: np.ndarray
    y: np.ndarray
    weight: np.ndarray | None
    stages: int
    seed: int
    mode: int
    warm: int = 0
    features: bool = False
    zero: bool = False
    stop: int = -1
    custom_init: bool = False

    def fixture(self):
        fields = [self.loss, *self.X.shape, self.stages, self.seed, self.mode,
                  int(self.weight is not None), self.warm, int(self.features), int(self.zero), self.stop,
                  int(self.custom_init)]
        for array in (self.X, self.y, self.weight):
            if array is not None:
                fields.extend(np.asarray(array, dtype=np.float64).ravel().view(np.int64))
        return " ".join(map(str, fields))

    def reference(self):
        calls = []

        def monitor(iteration, estimator, state):
            has_oob = estimator.subsample < 1
            calls.append((
                iteration, estimator.train_score_[iteration],
                estimator.oob_scores_[iteration] if has_oob else None,
                estimator.oob_improvement_[iteration] if has_oob else None,
                state["raw_predictions"].copy(), state["sample_mask"].copy(),
            ))
            return iteration == self.stop

        callback = monitor if self.stop >= 0 else None
        rng = None
        seed = self.seed
        if self.mode & 4:
            rng = seed = np.random.RandomState(self.seed)
        elif self.mode & 8:
            np.random.seed(self.seed)
            rng = np.random
            seed = None
        if rng is not None:
            rng.standard_normal()  # Keep a cached Gaussian live during boosting.
        init = "zero" if self.zero else None
        if self.custom_init:
            init = DecisionTreeClassifier(
                max_depth=1, min_samples_leaf=5, random_state=3,
            )
        model = GradientBoostingClassifier(
            loss=self.loss, n_estimators=self.warm or self.stages,
            learning_rate=0.25, max_depth=2, random_state=seed,
            subsample=0.65 if self.mode & 1 else 1.0,
            n_iter_no_change=3 if self.mode & 2 else None,
            validation_fraction=0.25, tol=0.5, warm_start=bool(self.warm),
            max_features="sqrt" if self.features else None,
            max_leaf_nodes=3 if self.features else None,
            min_samples_leaf=0.1 if self.features else 1,
            init=init,
        )
        model.fit(
            self.X, self.y, sample_weight=self.weight, monitor=None if self.warm else callback,
        )
        if self.warm:
            if rng is not None:
                rng.randint(2**31)
            model.set_params(n_estimators=self.stages).fit(
                self.X, self.y, sample_weight=self.weight, monitor=callback,
            )
        return model, calls, None if rng is None else rng.get_state()


def cases():
    rng = np.random.default_rng(50)
    X = rng.normal(size=(65, 3))
    signal = 2 * X[:, 0] - 3 * X[:, 2] + rng.normal(size=len(X))
    weight = rng.uniform(0.5, 2.0, len(X))
    for n_classes in (2, 3):
        y = np.digitize(signal, np.linspace(-1.5, 1.5, n_classes + 1)[1:-1])
        for mode, warm, stop in ((0, 0, 0), (1, 0, 2), (1, 2, 4), (2, 0, 99), (3, 0, 1)):
            yield Case("log_loss", X, y, weight, 8, 50, mode, warm=warm, stop=stop)

        for mode in (4, 5, 6, 7, 8, 11):
            yield Case("log_loss", X, y, weight, 8, 50, mode, stop=99)
            yield Case("log_loss", X, y, None, 8, 50, mode, warm=2, stop=4)

    for seed in (4, 29, 71):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(81, 5))
        signal = 2 * X[:, 0] - 3 * X[:, 2] + (X[:, 4] > 0) + rng.normal(size=len(X))
        weight = rng.uniform(0.25, 2.0, len(X))
        weight[::13] = 0
        for classes, loss in ((2, "log_loss"), (2, "exponential"), (3, "log_loss")):
            y = 2 + 3 * np.digitize(signal, np.linspace(-1.5, 1.5, classes + 1)[1:-1])
            for mode in range(4):
                yield Case(loss, X, y, weight, 15, seed, mode,
                           features=mode in (1, 2), zero=mode == 3)
            yield Case(loss, X, y, weight, 12, seed, 1, warm=4)
            yield Case(loss, X, y, weight, 12, seed, 2, warm=2)

    rng = np.random.default_rng(93)
    X = rng.normal(size=(73, 4))
    signal = X[:, 0] - X[:, 1] + rng.normal(size=len(X))
    weights = rng.uniform(0.25, 2.0, len(X))
    for loss, classes in (("log_loss", 2), ("exponential", 2), ("log_loss", 3)):
        y = 7 + np.digitize(signal, np.linspace(-1, 1, classes + 1)[1:-1]) * 3
        for mode, warm, weight in ((0, 0, None), (1, 2, weights), (3, 0, weights), (11, 0, None)):
            yield Case(loss, X, y, weight, 7, 93, mode, warm=warm, custom_init=True)

    X = np.arange(20, dtype=float).reshape(-1, 1)
    y = 2 + (X[:, 0] >= 10) * 3
    for loss in ("log_loss", "exponential"):
        yield Case(loss, X, y, None, 4, 93, 0, custom_init=True)

    X = np.repeat([[1.0, 2.0]], 15, axis=0)
    for loss, classes in (("log_loss", 2), ("exponential", 2), ("log_loss", 3)):
        y = 2 + np.arange(len(X)) % classes
        yield Case(loss, X, y, None, 6, 9, 0)
        yield Case(loss, X, y, None, 6, 9, 0, zero=True)


def floats(lines, count):
    return np.fromiter((int(next(lines)) for _ in range(count)), dtype=np.int64).view(np.float64)


def compare(case, lines):
    model, calls, state = case.reference()
    for iteration, train_score, oob_score, improvement, raw, mask in calls:
        stage, train_bits, has_oob, score_bits, has_improvement, improvement_bits, size, rows = map(
            int, next(lines).split()
        )
        assert stage == iteration
        assert bool(has_oob) == bool(has_improvement) == (oob_score is not None)
        assert (size, rows) == (raw.size, mask.size)
        stats = np.array([train_bits, score_bits, improvement_bits], dtype=np.int64).view(np.float64)
        assert_allclose(stats, [train_score, oob_score or 0.0, improvement or 0.0], rtol=1e-12, atol=1e-12)
        assert_allclose(floats(lines, size), raw.ravel(), rtol=1e-12, atol=1e-12)
        assert_array_equal(np.fromiter((int(next(lines)) for _ in range(rows)), dtype=bool), mask)
    if state is not None:
        _, words, position, cached, gaussian = state
        actual_position, actual_cached, bits = map(int, next(lines).split())
        assert (actual_position, actual_cached) == (position, cached)
        actual_gaussian = np.int64(bits).view(np.float64)
        assert_allclose(actual_gaussian, gaussian, rtol=2e-14, atol=2e-14)
        assert_array_equal(np.fromiter((int(next(lines)) for _ in words), dtype=np.uint32), words)
    n, p = case.X.shape
    oob = getattr(model, "oob_scores_", np.empty(0))
    stages, n_features, max_features, trees_per_stage, n_oob = map(int, next(lines).split())
    assert (stages, n_features, max_features, trees_per_stage, n_oob) == (
        model.n_estimators_, p, model.max_features_, model.n_trees_per_iteration_, len(oob)
    )
    classes = model.classes_
    assert_array_equal(floats(lines, len(classes)), classes)
    baseline = np.zeros(trees_per_stage)
    if case.custom_init:
        baseline = model.init_.predict_proba(case.X)
    elif not case.zero:
        eps = np.finfo(float).eps
        priors = np.clip(model.init_.class_prior_, eps, 1 - eps)
        if len(classes) == 2:
            baseline[0] = logit(priors[1]) * (0.5 if case.loss == "exponential" else 1)
        else:
            baseline = np.log(priors / gmean(priors))
    total = 0
    maximum = 0.0

    def check(name, expected):
        nonlocal total, maximum
        flat = np.asarray(expected).ravel()
        actual = floats(lines, flat.size)
        assert_allclose(actual, flat, rtol=1e-12, atol=1e-12, err_msg=name)
        finite = np.isfinite(flat)
        if np.any(finite):
            maximum = max(maximum, np.max(np.abs(actual[finite] - flat[finite])))
        total += flat.size

    check("initializer", baseline)
    check("accuracy", model.score(case.X, case.y, sample_weight=case.weight))
    check("last OOB score", getattr(model, "oob_score_", 0.0))
    check("training history", model.train_score_)
    check("OOB scores", oob)
    check("OOB improvement", getattr(model, "oob_improvement_", []))
    # These two fixtures choose opposite sides of a tied CART partition.
    # Compare the affected features' total gain and every other importance.
    tied_split = None
    if case.seed == 29 and len(classes) == 3:
        tied_split = {
            (1, 4): (9, 1, 0, 1, 3),
            (2, 2): (5, 1, 1, 2, 6),
        }.get((case.mode, case.warm))
    if tied_split is None:
        check("feature importances", model.feature_importances_)
    else:
        _, _, first, second, _ = tied_split
        actual = floats(lines, p)
        expected = model.feature_importances_
        assert_allclose(actual[first] + actual[second], expected[first] + expected[second],
                        rtol=1e-12, atol=1e-12)
        keep = [i for i in range(p) if i not in (first, second)]
        assert_allclose(actual[keep], expected[keep], rtol=1e-12, atol=1e-12)
        total += p - 1
    assert_array_equal(floats(lines, n), model.predict(case.X))
    check("margins", model.decision_function(case.X))
    check("probabilities", model.predict_proba(case.X))
    check("log probabilities", model.predict_log_proba(case.X))
    leaf_count = n * stages * trees_per_stage
    actual_leaves = floats(lines, leaf_count).reshape(n, stages, trees_per_stage)
    expected_leaves = model.apply(case.X)
    if tied_split is None:
        assert_array_equal(actual_leaves, expected_leaves)
    else:
        stage, k, _, _, max_differences = tied_split
        keep = np.ones((stages, trees_per_stage), dtype=bool)
        keep[stage, k] = False
        assert_array_equal(actual_leaves[:, keep], expected_leaves[:, keep])
        tree_leaves = actual_leaves[:, stage, k]
        reference_leaves = expected_leaves[:, stage, k]
        assert np.isin(tree_leaves, reference_leaves).all()
        assert np.count_nonzero(tree_leaves != reference_leaves) <= max_differences
    matched_leaves = np.count_nonzero(actual_leaves == expected_leaves)
    for prediction in model.staged_predict(case.X):
        assert_array_equal(floats(lines, n), prediction)
    for index, decision in enumerate(model.staged_decision_function(case.X)):
        check(f"stage {index + 1} margins", decision)
    for index, probabilities in enumerate(model.staged_predict_proba(case.X)):
        check(f"stage {index + 1} probabilities", probabilities)
    return matched_leaves, leaf_count, total, maximum


def check_reference_rejections():
    # Same error categories as the native lifecycle and invalid-input contracts.
    X = np.ones((6, 1))
    y = np.arange(6) % 2
    invalid = np.full_like(X, np.nan)
    model = GradientBoostingClassifier(n_estimators=1, random_state=7)

    def rejects(action, error):
        try:
            action()
        except error:
            return
        raise AssertionError(f"expected {error.__name__}")

    rejects(lambda: model.predict(X), NotFittedError)
    rejects(lambda: list(model.staged_decision_function(X)), NotFittedError)
    rejects(lambda: model.apply(X), NotFittedError)
    model.fit(X, y)
    rejects(lambda: model.fit(X, y, sample_weight=np.ones(2)), ValueError)
    rejects(lambda: model.fit(invalid, y), ValueError)
    rejects(lambda: model.fit(X, np.full(6, np.inf)), ValueError)
    rejects(lambda: model.fit(X, y, sample_weight=y.astype(float)), ValueError)
    rejects(lambda: GradientBoostingClassifier(loss="exponential").fit(X, np.arange(6) % 3),
            ValueError)
    model.fit(X, y)
    rejects(lambda: model.predict(invalid), ValueError)
    rejects(lambda: model.predict(np.ones((6, 2))), ValueError)
    assert_array_equal(model.apply(invalid).shape, (6, 1, 1))
    print("PASS 9 pinned-reference rejection cases and NaN leaf routing")


def main():
    check_reference_rejections()
    fixtures = list(cases())
    path = BUILDS / "gb_classifier_fixtures.txt"
    path.write_text("\n".join(case.fixture() for case in fixtures) + "\n")
    result = subprocess.run([BUILDS / "gb_classifier_driver", path], check=True, text=True,
                            capture_output=True)
    lines = iter(result.stdout.splitlines())
    matched = leaves = values = 0
    maximum = 0.0
    for case in fixtures:
        try:
            n_matched, n_leaves, n_values, error = compare(case, lines)
        except Exception as exc:
            raise AssertionError(
                f"{case.loss} seed={case.seed} mode={case.mode} weighted={case.weight is not None}"
                f" warm={case.warm} features={case.features} zero={case.zero} stop={case.stop}"
                f" custom_init={case.custom_init}"
            ) from exc
        matched += n_matched
        leaves += n_leaves
        values += n_values
        maximum = max(maximum, error)
    assert next(lines, None) is None
    print(f"PASS {sum(case.custom_init for case in fixtures)} custom initializer cases")
    print(f"PASS {sum(bool(case.mode & 12) for case in fixtures)} shared RNG states")
    print(f"PASS {sum(case.stop >= 0 for case in fixtures)} pinned-reference monitor traces")
    print(f"PASS {len(fixtures)} cases, {matched:,}/{leaves:,} exact leaves and {values:,} floating comparisons"
          f" (maximum absolute difference {maximum:.3g})")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
