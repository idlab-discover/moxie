"""FastICA versus the pinned local sklearn/decomposition/_fastica.py.

Both implementations draw w_init from the same NumPy-compatible RandomState and
use sign-normalized whitening (u *= sign(u[0])), and symmetric decorrelation is
basis invariant, so estimated sources, unmixing and mixing matrices are
compared directly, without permutation or sign alignment.
"""
import os
import sys
import warnings
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from oracle import ROOT, REVISION, load_pinned, run_native, assert_close

module = load_pinned("sklearn/decomposition/_fastica.py")
Reference = module.FastICA
DRIVER = Path(os.environ.get("MOXIE_FASTICA_DRIVER", ROOT / "builds/fastica_driver"))
count = 0


def same_iterations(got, expected, dtype, label):
    # Float32 stopping tests compare a rounding-level change against tol, so the
    # final sweep may land one or two iterations apart; Float64 must be exact.
    slack = 0 if dtype == np.float64 else 2
    assert abs(int(got) - int(expected)) <= slack, (label, got, expected)


def tol_for(dtype, iterative):
    # Fixed-point iterations amplify rounding of different factorization
    # kernels; Float32 additionally follows float32 NumPy arithmetic.
    base = 1e-7 if dtype == np.float64 else 2e-3
    return base * (10 if iterative else 1)


def compare(x, k=None, algorithm="parallel", whiten="unit-variance", fun="logcosh", alpha=1.0,
            max_iter=200, tol=1e-4, solver="svd", seed=0, w_init=None, mode="fit_transform",
            held_out_rows=3, *, named=False):
    global count
    kwargs = dict(n_components=k, algorithm=algorithm, whiten=whiten, fun=fun,
                  fun_args=None if alpha == 1.0 else {"alpha": alpha}, max_iter=max_iter, tol=tol,
                  w_init=w_init, whiten_solver=solver, random_state=seed)
    held_out = (x[:held_out_rows] * 0.75 + 0.5).astype(x.dtype)
    training, test = x, held_out
    if named:
        import pandas as pd

        columns = [f"feature{i}" for i in range(x.shape[1])]
        training = pd.DataFrame(x, columns=columns)
        test = pd.DataFrame(held_out, columns=columns)
    with warnings.catch_warnings(record=True) as diagnostics:
        warnings.simplefilter("always")
        if mode == "function":
            expected = module.fastica(x, return_X_mean=True, return_n_iter=True, **kwargs)
        else:
            reference = Reference(**kwargs)
            sources = reference.fit_transform(training) if mode == "fit_transform" else None
            if mode == "fit": reference.fit(training)
            transform = reference.transform(training)
            inverse = reference.inverse_transform(transform)
            held_projection = reference.transform(test)
            held_after = held_out.copy()
            with warnings.catch_warnings():
                if named:
                    # The native mutable entry point takes an array.
                    warnings.filterwarnings("ignore", message="X does not have valid feature names")
                held_inplace = reference.transform(held_after, copy=False)
    w0 = np.eye(1) if w_init is None else w_init
    got = run_native(DRIVER, x.dtype, [x, w0, held_out], -1 if k is None else k, algorithm,
                     "false" if whiten is False else whiten, fun, alpha, max_iter, tol, solver, seed,
                     int(w_init is not None), mode, *(["named"] if named else []))
    label = f"{x.dtype} {x.shape} {k=} {algorithm} {whiten} {fun} {alpha=} {solver} {mode} {held_out_rows=} {named=}"
    observed_warnings = [
        tuple(bytes(got[f"warning_{field}_{i}"].astype(np.uint8)).decode()
              for field in ("category", "message"))
        for i in range(int(got["warning_count"][0]))
    ]
    expected_warnings = [(item.category.__name__, str(item.message)) for item in diagnostics]
    assert observed_warnings == expected_warnings, (label, observed_warnings, expected_warnings)
    t = tol_for(x.dtype, True)
    if mode == "function":
        K, W, S, mean, n_iter = expected
        same_iterations(got["n_iter"][0], n_iter, x.dtype, label)
        if K is not None:
            assert_close(got["K"], K, t, label + ": K")
            assert_close(got["mean"], mean, t, label + ": mean")
        assert_close(got["W"], W, t, label + ": W")
        assert_close(got["sources"], S, t, label + ": S")
    else:
        if named:
            assert [got[f"input_name_{i}"] for i in range(x.shape[1])] == reference.feature_names_in_.tolist()
            assert [got[f"output_name_{i}"] for i in range(reference.components_.shape[0])] == reference.get_feature_names_out().tolist()
        same_iterations(got["n_iter"][0], reference.n_iter_, x.dtype, label)
        pairs = [("components", reference.components_), ("mixing", reference.mixing_),
                 ("transform", transform), ("inverse", inverse),
                 ("held_out", held_projection), ("held_inverse", reference.inverse_transform(held_projection)),
                 ("held_inplace", held_inplace)]
        if sources is not None: pairs.append(("sources", sources))
        if whiten is not False:
            pairs += [("mean", reference.mean_), ("whitening", reference.whitening_)]
        scale = max(1.0, float(np.abs(x).max()))
        for key, value in pairs:
            assert_close(got[key], value, t, f"{label}: {key}", atol=t * scale)
        # The caller buffer is affected only by the learned mean, independently
        # of the iterative unmixing tolerances.
        mean_tol = 8 * np.finfo(x.dtype).eps * scale if whiten is not False else 0
        np.testing.assert_allclose(
            got["held_after"].reshape(held_after.shape), held_after,
            rtol=0, atol=mean_tol, err_msg=f"{label}: held_after",
        )
    count += 1


rng = np.random.RandomState(515)
for dtype in (np.float64, np.float32):
    for n in (200, 60):
        t = np.linspace(0, 8, n)
        # Four non-Gaussian sources: a Gaussian noise channel would make the
        # k=None solution ill-posed (ICA cannot identify Gaussian directions).
        sources = np.column_stack([np.sin(2 * t), np.sign(np.sin(3 * t)), rng.laplace(size=n),
                                   (t * 1.7) % 1.0 - 0.5])
        mixing = rng.normal(size=(4, 4))
        x = (sources @ mixing).astype(dtype)
        for algorithm in ("parallel", "deflation"):
            for fun in ("logcosh", "exp", "cube"):
                for whiten in ("unit-variance", "arbitrary-variance"):
                    for k in (None, 3):
                        compare(x, k, algorithm, whiten, fun, seed=int(rng.randint(1000)))
                compare(x, 2, algorithm, fun=fun, solver="eigh")
            compare(x, 3, algorithm, alpha=1.5)
            compare(x, 3, algorithm, max_iter=3)
            # tol=1e-8 is below Float32 rounding: its stopping step is noise-driven.
            if dtype == np.float64: compare(x, 3, algorithm, tol=1e-8, max_iter=400)
            compare(x, 3, algorithm, w_init=rng.normal(size=(3, 3)))
            compare(x, 3, algorithm, mode="fit")
            compare(x, 3, algorithm, mode="function")
            compare(x, 10, algorithm)  # clipped to min(n, p)
        # whiten=False works on the raw features (square unmixing).
        z = (sources[:, :3] @ rng.normal(size=(3, 3))).astype(dtype)
        compare(z, None, "parallel", whiten=False, max_iter=500)
        compare(z, None, "deflation", whiten=False, max_iter=500)
    # More features than samples, with a distinct leading spectrum and k < n - 1.
    wide = np.random.RandomState(102).normal(size=(7, 11)).astype(dtype)
    compare(wide, 3, mode="fit")
    compare(wide, 3, algorithm="deflation", solver="eigh")
    compare(wide, 3, mode="fit", held_out_rows=1)
    compare(wide, 1, whiten="arbitrary-variance", held_out_rows=1)
    one = np.array([[-2], [-1], [1], [2]], dtype=dtype)
    compare(one, whiten=False, held_out_rows=1)
    for mode in ("fit", "fit_transform", "function"):
        # One iteration can converge, even when it is the last one allowed.
        compare(one, max_iter=1, mode=mode)
        # Clipping, small eigenvalues, and exhaustion are reported in that order.
        compare(one * dtype(np.finfo(dtype).eps), 2, whiten="arbitrary-variance",
                max_iter=1, tol=0, solver="eigh", mode=mode)
    compare(one, 2, whiten=False, algorithm="deflation", max_iter=1, tol=0)
    if "--named" in sys.argv:
        compare(wide, 3, mode="fit", named=True)
        compare(wide, 2, algorithm="deflation", solver="eigh", named=True)
        compare(wide, 1, whiten="arbitrary-variance", held_out_rows=1, named=True)
        compare(one, 2, whiten=False, algorithm="deflation", max_iter=1, tol=0, named=True)
print(f"PASS: {count} dense FastICA cases against local sklearn {REVISION}")
