"""Compare dense gradient boosting regression against the pinned sklearn build."""

from dataclasses import dataclass
from pathlib import Path
import subprocess
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeRegressor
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
        fields = [
            self.loss, *self.X.shape, self.stages, self.seed, self.mode,
            int(self.weight is not None), self.warm, int(self.features),
            int(self.zero), self.stop, int(self.custom_init),
        ]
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
            init = DecisionTreeRegressor(max_depth=1, random_state=17)
        model = GradientBoostingRegressor(
            loss=self.loss, n_estimators=self.warm or self.stages,
            learning_rate=0.25, alpha=0.75, max_depth=2, random_state=seed,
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
    for mode, warm, stop in ((0, 0, 0), (1, 0, 2), (1, 2, 4), (2, 0, 99), (3, 0, 1)):
        yield Case("squared_error", X, signal, weight, 8, 50, mode, warm=warm, stop=stop)

    for loss in ("squared_error", "absolute_error", "huber", "quantile"):
        for mode, warm in ((0, 0), (1, 3), (2, 0), (3, 2)):
            yield Case(loss, X, signal, weight if mode else None, 8, 50, mode,
                       warm=warm, custom_init=True)

    for mode in (4, 5, 6, 7, 8, 11):
        yield Case("squared_error", X, signal, weight, 8, 50, mode, stop=99)
        yield Case("squared_error", X, signal, None, 8, 50, mode, warm=2, stop=4)

    for seed in (4, 29, 71):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(81, 5))
        y = 2 * X[:, 0] - 3 * X[:, 2] + (X[:, 4] > 0) + rng.normal(size=len(X))
        weight = rng.integers(1, 9, len(X)).astype(np.float64) / 4
        weight[::13] = 0
        for loss in ("squared_error", "absolute_error", "quantile", "huber"):
            for mode in range(4):
                yield Case(loss, X, y, weight if (seed + mode) % 2 else None, 15,
                           seed, mode, features=mode in (1, 2), zero=mode == 3)
            yield Case(loss, X, y, weight, 12, seed, 1, warm=4)
            yield Case(loss, X, y, None, 12, seed, 2, warm=2)
        signed = weight.copy()
        signed[0] = -0.0625
        yield Case("squared_error", X, y, signed, 12, seed, 1)

    X = np.repeat([[1.0, 2.0]], 14, axis=0)
    y = np.arange(len(X), dtype=np.float64)
    for loss in ("squared_error", "absolute_error", "quantile", "huber"):
        yield Case(loss, X, y, None, 6, 9, 0)
    yield Case("squared_error", X[:1], y[:1], None, 2, 13, 0)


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
    if case.custom_init:
        baseline = model.init_.predict(case.X)
    else:
        baseline = 0.0 if case.zero else model.init_.constant_.item()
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
    if n == 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            check("R²", model.score(case.X, case.y, sample_weight=case.weight))
    else:
        check("R²", model.score(case.X, case.y, sample_weight=case.weight))
    check("last OOB score", getattr(model, "oob_score_", 0.0))
    check("training history", model.train_score_)
    check("OOB scores", oob)
    check("OOB improvement", getattr(model, "oob_improvement_", []))
    check("feature importances", model.feature_importances_)
    check("predictions", model.predict(case.X))
    assert_array_equal(floats(lines, n * stages).reshape(n, stages), model.apply(case.X))
    for index, prediction in enumerate(model.staged_predict(case.X)):
        check(f"stage {index + 1}", prediction)
    return n * stages, total, maximum


def check_reference_rejections():
    # Same error categories as the native lifecycle and invalid-input contracts.
    X = np.ones((6, 1))
    y = np.full(6, 3.0)
    invalid = np.full_like(X, np.nan)
    model = GradientBoostingRegressor(n_estimators=1, random_state=7)

    def rejects(action, error):
        try:
            action()
        except error:
            return
        raise AssertionError(f"expected {error.__name__}")

    rejects(lambda: model.predict(X), NotFittedError)
    rejects(lambda: list(model.staged_predict(X)), NotFittedError)
    rejects(lambda: model.apply(X), NotFittedError)
    model.fit(X, y)
    rejects(lambda: model.fit(X, y, sample_weight=np.ones(2)), ValueError)
    rejects(lambda: model.fit(invalid, y), ValueError)
    rejects(lambda: model.fit(X, np.full(6, np.inf)), ValueError)
    model.fit(X, y)
    rejects(lambda: model.predict(invalid), ValueError)
    rejects(lambda: model.predict(np.ones((6, 2))), ValueError)
    assert_array_equal(model.apply(invalid), np.zeros((6, 1)))
    print("PASS 8 pinned-reference rejection cases and NaN leaf routing")


def main():
    check_reference_rejections()
    fixtures = list(cases())
    path = BUILDS / "gb_regressor_fixtures.txt"
    path.write_text("\n".join(case.fixture() for case in fixtures) + "\n")
    result = subprocess.run([BUILDS / "gb_regressor_driver", path], check=True, text=True,
                            capture_output=True)
    lines = iter(result.stdout.splitlines())
    leaves = values = 0
    maximum = 0.0
    for case in fixtures:
        try:
            n_leaves, n_values, error = compare(case, lines)
        except Exception as exc:
            raise AssertionError(
                f"{case.loss} seed={case.seed} mode={case.mode} weighted={case.weight is not None}"
                f" warm={case.warm} features={case.features} zero={case.zero} stop={case.stop}"
                f" custom_init={case.custom_init}"
            ) from exc
        leaves += n_leaves
        values += n_values
        maximum = max(maximum, error)
    assert next(lines, None) is None
    print(f"PASS {sum(case.custom_init for case in fixtures)} custom initial estimator cases")
    print(f"PASS {sum(bool(case.mode & 12) for case in fixtures)} shared RNG states")
    print(f"PASS {sum(case.stop >= 0 for case in fixtures)} pinned-reference monitor traces")
    print(f"PASS {len(fixtures)} cases, {leaves:,} exact leaves and {values:,} floating comparisons"
          f" (maximum absolute difference {maximum:.3g})")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
