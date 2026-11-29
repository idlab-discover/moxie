"""Compare complete public MLP incremental sequences with pinned scikit-learn."""

import argparse
from pathlib import Path
import runpy
import subprocess
import warnings

import numpy as np

from mlp_parity import FAMILY, ORACLE, compare, indicators, load_reference


def snapshots(reference):
    for dtype in (np.float32, np.float64):
        for solver in ("sgd", "adam"):
            for explicit in (False, True):
                for kind in ("multilabel", 2, 3, "squared_error", "poisson"):
                    classifier = kind == "multilabel" or isinstance(kind, int)
                    start_with_fit = explicit if classifier else not explicit
                    rng = np.random.RandomState(42)
                    params = dict(
                        hidden_layer_sizes=(4, 3), activation="tanh", solver=solver,
                        alpha=0.03, batch_size=3, max_iter=2, random_state=rng if explicit else 42,
                        learning_rate="adaptive" if explicit else "invscaling",
                        learning_rate_init=0.03, tol=10.0, n_iter_no_change=1,
                    )
                    if classifier:
                        model = reference.MLPClassifier(**params)
                    else:
                        model = reference.MLPRegressor(loss=kind, **params)
                    for step in range(5):
                        rows = np.arange(2 if step == 2 else 6)
                        X = np.column_stack(
                            [(rows + step - 3) / 4, ((rows**2 + step) % 7 - 3) / 4],
                        ).astype(dtype)
                        weights = ((rows % 3 + 1) / 2).astype(dtype)
                        kwargs = {}
                        if kind == "multilabel":
                            y = indicators(rows, step)
                            weighted = explicit
                            if step == 0 and not explicit:
                                kwargs["classes"] = np.arange(2, -1, -1)
                        elif classifier:
                            present = kind - 1 if step == 0 and not explicit else kind
                            y = 3 * ((rows + step) % present) - 4
                            weighted = explicit
                            if step == 0 and not explicit:
                                kwargs["classes"] = 3 * np.arange(kind - 1, -1, -1) - 4
                        else:
                            diff = X[:, 0] - X[:, 1]
                            y = 2 + diff
                            if kind == "squared_error":
                                y = np.column_stack([y, 2 + diff / 2])
                            weighted = not explicit or step != 0
                        operation = model.fit if step == 0 and start_with_fit else model.partial_fit
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            operation(X, y, sample_weight=weights if weighted else None, **kwargs)
                        rng_draw = None
                        if explicit:
                            probe = np.random.RandomState()
                            probe.set_state(rng.get_state())
                            rng_draw = probe.randint(2**32, dtype=np.uint32)
                        yield model, X, y, weights, weighted, classifier, caught, rng_draw


def routed_snapshots(reference):
    from sklearn import config_context
    from sklearn.base import clone
    from sklearn.utils.metadata_routing import process_routing

    assert not subprocess.check_output(
        ["git", "-C", ORACLE, "status", "--porcelain", "--", "sklearn/multioutput.py"],
        text=True,
    ).strip()
    multioutput = runpy.run_path(str(ORACLE / "sklearn/multioutput.py"))["MultiOutputClassifier"]
    with config_context(enable_metadata_routing=True):
        for dtype, label_dtype in (
            (np.float32, np.int64), (np.float64, np.int64),
            (np.float32, np.float64), (np.float64, np.float32),
        ):
            child = reference.MLPClassifier(
                hidden_layer_sizes=(3,), solver="sgd", batch_size=3, random_state=42,
            ).set_partial_fit_request(classes="batch_classes", sample_weight="batch_weights")
            model = multioutput(clone(child))
            domains = [(3 * np.arange(count - 1, -1, -1) - 4).astype(label_dtype) for count in (2, 3)]
            for step in range(2):
                rows = np.arange(6)
                X = np.column_stack([(rows + step - 3) / 4, ((rows**2 + step) % 7 - 3) / 4]).astype(dtype)
                weights = ((rows % 3 + 1) / 2).astype(dtype)
                y = (3 * ((rows[:, None] + step) % (np.array([1, 2]) + step)) - 4).astype(label_dtype)
                kwargs = {}
                if step == 0:
                    routed = process_routing(model, "partial_fit", batch_classes=domains)
                    # Pass the resolved domains to the parent's per-output argument.
                    kwargs["classes"] = routed.estimator.partial_fit["classes"]
                model.partial_fit(X, y, batch_weights=weights, **kwargs)
                for column, fitted in enumerate(model.estimators_):
                    yield fitted, X, y[:, column], weights, True, True, [], None


def boolean_snapshots(reference):
    from sklearn.base import clone

    for solver in ("lbfgs", "sgd", "adam"):
        for dtype in (np.float32, np.float64):
            model = reference.MLPClassifier(
                hidden_layer_sizes=(3,), solver=solver, batch_size=3, max_iter=2, random_state=42,
            )
            for step in range(3 if solver == "lbfgs" else 5):
                rows = np.arange(2 if step == 2 else 6)
                X = np.column_stack([(rows + step - 3) / 4, ((rows**2 + step) % 7 - 3) / 4]).astype(dtype)
                weights = ((rows % 3 + 1) / 2).astype(dtype)
                y = (step in (0, 3)) | (rows % 2 == 0)
                if step == 2:
                    y = np.column_stack([rows == 0, rows == 1])
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    if step < 3:
                        model.fit(X, y, sample_weight=weights)
                    elif step == 3:
                        model = clone(model)
                        model.partial_fit(X, y, classes=[True, False], sample_weight=weights)
                    else:
                        model.partial_fit(X, y, sample_weight=weights)
                if y.ndim == 1:
                    assert model.classes_.dtype == model.predict(X).dtype == np.bool_
                else:
                    assert np.issubdtype(model.classes_.dtype, np.integer)
                    assert np.issubdtype(model.predict(X).dtype, np.integer)
                yield model, X, y, weights, True, True, caught, None


def floating_snapshots(reference):
    from sklearn.base import clone

    for solver in ("lbfgs", "sgd", "adam"):
        for dtype, label_dtype in ((np.float32, np.float64), (np.float64, np.float32)):
            model = reference.MLPClassifier(
                hidden_layer_sizes=(3,), solver=solver, batch_size=3, max_iter=2, random_state=42,
            )
            domain = np.array([16777216, -7, 16777217 if label_dtype == np.float64 else 2], dtype=label_dtype)
            for step in range(3 if solver == "lbfgs" else 5):
                rows = np.arange(2 if step == 2 else 6)
                X = np.column_stack([(rows + step - 3) / 4, ((rows**2 + step) % 7 - 3) / 4]).astype(dtype)
                weights = ((rows % 3 + 1) / 2).astype(dtype)
                y = domain[(rows + step) % (2 if step == 3 else 3)]
                if step == 0:
                    y = y[:, None]
                elif step == 2:
                    y = np.eye(3, dtype=label_dtype)[:len(rows)]
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    if step < 3:
                        model.set_params(warm_start=step == 1).fit(X, y, sample_weight=weights)
                    elif step == 3:
                        model = clone(model)
                        model.partial_fit(X, y, classes=domain, sample_weight=weights)
                    else:
                        model.partial_fit(X, y, sample_weight=weights)
                if step == 2:
                    assert np.issubdtype(model.classes_.dtype, np.integer)
                    assert np.issubdtype(model.predict(X).dtype, np.integer)
                else:
                    assert model.classes_.dtype == model.predict(X).dtype == label_dtype
                yield model, X, y, weights, True, True, caught, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=FAMILY / "builds/mlp_incremental_dump")
    args = parser.parse_args()
    actual = iter(subprocess.check_output([args.binary], text=True).splitlines())
    reference = load_reference()
    count, worst = compare(actual, snapshots(reference), expect_end=False)
    print(f"PASS {count} public MLP incremental sequence snapshots against pinned sklearn")
    print("Maximum absolute differences", {str(dtype): float(error) for dtype, error in worst.items()})
    count, worst = compare(actual, routed_snapshots(reference), expect_end=False)
    print(f"PASS {count} routed MultiOutputClassifier MLP snapshots against pinned sklearn")
    print("Maximum absolute differences", {str(dtype): float(error) for dtype, error in worst.items()})
    count, worst = compare(actual, boolean_snapshots(reference), expect_end=False)
    print(f"PASS {count} MLP Boolean target snapshots against pinned sklearn")
    print("Maximum absolute differences", {str(dtype): float(error) for dtype, error in worst.items()})

    count, worst = compare(actual, floating_snapshots(reference))
    print(f"PASS {count} MLP floating target snapshots against pinned sklearn")
    print("Maximum absolute differences", {str(dtype): float(error) for dtype, error in worst.items()})


if __name__ == "__main__":
    main()
