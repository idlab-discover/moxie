"""Compare dense random tree embeddings with the source-built pinned oracle."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import warnings

import numpy as np
import sklearn
from sklearn.ensemble import RandomTreesEmbedding

DRIVER = Path(__file__).resolve().parents[1] / "builds/random_trees_embedding_driver"


def check(mode):
    n = 1 if mode == "single" else 32
    i, j = np.arange(n)[:, None], np.arange(3)[None, :]
    storage = np.empty((n, 6), dtype=np.float32 if mode == "float32" else np.float64)
    X = storage[:, 1::2]
    X[:] = (((i + 1) * (j + 2) * (i + j + 7) + j) % 107) / 8
    if mode == "missing":
        X[(i + 3 * j) % 8 == 0] = np.nan
    if mode == "constant":
        X[:] = 1
    borrowed = mode in ("borrowed", "warm-borrowed")
    rng = np.random.RandomState(31)
    model = RandomTreesEmbedding(
        4, sparse_output=False, random_state=rng if borrowed else 31, n_jobs=1,
        verbose=2 if mode == "verbose" else 0,
        warm_start=mode in ("warm", "warm-borrowed", "warm-renew-vocab"),
    )
    if mode == "bounded":
        model.set_params(
            max_depth=None, max_leaf_nodes=7, min_samples_leaf=0.1,
            min_samples_split=0.25, min_weight_fraction_leaf=0.1,
            min_impurity_decrease=0.005,
        )
    weights = i[:, 0] % 5 if mode in ("weighted", "bounded") else None
    if mode == "named":
        import pandas as pd

        X = pd.DataFrame(X, columns=["first", "second", "third"])
    messages = StringIO()
    with warnings.catch_warnings(), redirect_stdout(messages):
        warnings.filterwarnings("ignore", message="Warm-start fitting")
        embedded = model.fit_transform(X, sample_weight=weights)
        if mode in ("warm", "warm-borrowed"):
            embedded = model.set_params(n_estimators=7).fit_transform(X)
        if mode == "warm-renew-vocab":
            X = X[:1]
            embedded = model.fit_transform(X)

    leaves = model.apply(X)
    expected = {
        "shape": [embedded.shape],
        "apply-shape": [leaves.shape],
        "embedding": [embedded.ravel()],
        "transform": [model.transform(X).ravel()],
        "apply": [leaves.ravel()],
        "importances": [model.feature_importances_],
        "names": [model.get_feature_names_out()],
        "outputs": [[model.n_outputs_]],
        "features": [[model.n_features_in_]],
        "seed": [[tree.random_state] for tree in model.estimators_],
        "rows": model.estimators_samples_,
    }
    if borrowed:
        expected["next"] = [[rng.randint(0, 2147483647)]]
    if mode == "named":
        expected["inputs"] = [model.feature_names_in_]
    assert embedded.dtype == np.float64
    assert leaves.dtype == np.int64

    actual = {}
    output = subprocess.check_output([DRIVER, mode], text=True)
    progress = []
    for line in output.splitlines():
        if line.startswith("building tree "):
            progress.append(line)
            continue
        name, _, value = line.partition(" ")
        parse = str if name in ("inputs", "names") else float if name in (
            "embedding", "transform", "importances",
        ) else int
        actual.setdefault(name, []).append([parse(word) for word in value.split()])
    assert progress == messages.getvalue().splitlines()
    assert actual.keys() == expected.keys(), (mode, actual.keys(), expected.keys())
    for key, wanted in expected.items():
        if key == "importances":
            np.testing.assert_allclose(actual[key], wanted, atol=1e-14, rtol=0, err_msg=mode)
        else:
            np.testing.assert_array_equal(actual[key], wanted, err_msg=f"{mode}/{key}")
    return np.max(np.abs(np.subtract(actual["importances"], expected["importances"])))


if __name__ == "__main__":
    assert "builds/oracle-env" in sklearn.__file__
    modes = (
        "float32", "weighted", "bounded", "single", "missing", "constant", "warm",
        "borrowed", "warm-borrowed", "warm-renew-vocab", "named", "verbose",
    )
    maximum = max(check(mode) for mode in modes)
    print(
        f"PASS: RandomTreesEmbedding {len(modes)} fixtures, exact leaves and one-hot "
        f"output, maximum absolute feature-importance error {maximum:.3g}"
    )
