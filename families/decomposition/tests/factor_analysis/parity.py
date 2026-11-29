"""FactorAnalysis versus the pinned local sklearn/decomposition/_factor_analysis.py.

The reference keeps LAPACK's unflipped singular-vector signs for
svd_method='lapack', so component rows and the matching latent columns are
compared up to one sign per factor. Randomized fits (U-based svd_flip) and
rotated fits are compared the same way because a rotation of sign-flipped
loadings is the sign-flipped rotation. Noise variances, the log-likelihood
trace, covariance, precision and scores are sign-invariant and compared directly.
Both implementations run EM in Float64 (the reference casts Float32 input).
"""
import os
import sys
import warnings
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from oracle import ROOT, REVISION, load_pinned, run_native, assert_close, align_signs

module = load_pinned("sklearn/decomposition/_factor_analysis.py")
Reference = module.FactorAnalysis
base = load_pinned("sklearn/base.py")
Reference.fit_transform = base.TransformerMixin.fit_transform
Reference.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
DRIVER = Path(os.environ.get("MOXIE_FA_DRIVER", ROOT / "builds/factor_analysis_driver"))
# EM compounds the rounding of two different SVD kernels over many sweeps; the
# fixed point is well conditioned, so a 1e-7 relative/absolute bound (scaled by
# the data magnitude for data-unit quantities) still detects any formula change.
TOL = 1e-7
count = 0


def compare(x, k, method="randomized", rotation=None, max_iter=1000, tol=1e-2, power=3, seed=0, psi=None,
            *, copy=True, inplace=False, named=False):
    global count
    reference = Reference(k, copy=copy, svd_method=method, rotation=rotation, max_iter=max_iter, tol=tol,
                          iterated_power=power, random_state=seed, noise_variance_init=psi)
    work = x.copy()
    held_out = (x[:3] * 0.75 + 0.5).astype(x.dtype)
    training, test = x, held_out
    fit_input = work
    if named:
        import pandas as pd

        columns = [f"feature{i}" for i in range(x.shape[1])]
        fit_input = pd.DataFrame(work, columns=columns)
        training = pd.DataFrame(x, columns=columns)
        test = pd.DataFrame(held_out, columns=columns)
    with warnings.catch_warnings(record=True) as fit_warnings:
        warnings.simplefilter("always")
        expected_z = reference.fit_transform(fit_input)
    psi_matrix = np.ones((1, x.shape[1])) if psi is None else np.asarray(psi, dtype=np.float64)[None, :]
    options = ["named"] if named else []
    got = run_native(DRIVER, x.dtype, [x, psi_matrix, held_out], -1 if k is None else k, method, rotation or "none",
                     max_iter, tol, power, seed, int(psi is not None), int(copy), int(inplace), *options)
    label = f"{x.dtype} {x.shape} {k=} {method} {rotation} {max_iter=} {tol=} {power=} {copy=} {inplace=} {named=}"
    # Float64 copy=False leaves the caller's buffer centered. The two mean
    # reductions can round differently, so compare at the rounding scale.
    if inplace and not copy and x.dtype == np.float64:
        assert not np.array_equal(work, x)
        assert not np.allclose(expected_z, reference.transform(x))
        np.testing.assert_allclose(got["input"].reshape(x.shape), work, rtol=0, atol=2e-14, err_msg=label)
    else:
        np.testing.assert_array_equal(work, x, err_msg=label)
        np.testing.assert_array_equal(got["input"].reshape(x.shape), work, err_msg=label)
    assert int(got["n_iter"][0]) == reference.n_iter_, (label, got["n_iter"], reference.n_iter_)
    expected_warning_count = sum(w.category.__name__ == "ConvergenceWarning" for w in fit_warnings)
    assert int(got["fit_warning_count"][0]) == expected_warning_count, (label, got["fit_warning_count"], fit_warnings)
    scale = max(1.0, float(np.abs(x).max()))
    assert_close(got["loglike"], reference.loglike_, TOL, label + ": loglike", atol=TOL * x.size * scale)
    for key, value in [("noise", reference.noise_variance_), ("mean", reference.mean_),
                       ("covariance", reference.get_covariance())]:
        assert_close(got[key], value, TOL, f"{label}: {key}", atol=TOL * scale ** 2)
    assert_close(got["precision"], reference.get_precision(), TOL * 10, label + ": precision", atol=TOL * 10 / min(1.0, reference.noise_variance_.min()))
    assert_close(got["score_samples"], reference.score_samples(training), TOL, label + ": score_samples", atol=TOL * 10 * x.shape[1])
    assert_close(got.get("score"), reference.score(training), TOL, label + ": score", atol=TOL * 10 * x.shape[1])
    kk = reference.components_.shape[0]
    if named:
        assert [got[f"input_name_{i}"] for i in range(x.shape[1])] == reference.feature_names_in_.tolist()
        assert [got[f"output_name_{i}"] for i in range(kk)] == reference.get_feature_names_out().tolist()
    if kk:
        components, signs = align_signs(got["components"].reshape(kk, x.shape[1]), reference.components_, 0)
        assert_close(components, reference.components_, TOL, label + ": components", atol=TOL * scale)
        latent = got["transform"].reshape(x.shape[0], kk) * signs[None, :]
        assert_close(latent, expected_z, TOL * 10, label + ": transform", atol=TOL * 10)
        held = got["held_out"].reshape(held_out.shape[0], kk) * signs[None, :]
        assert_close(held, reference.transform(test), TOL * 10,
                     label + ": held-out transform", atol=TOL * 10)
    else:
        assert reference.transform(test).shape == (held_out.shape[0], 0)
        assert not {"components", "transform", "held_out"}.intersection(got)
    count += 1


rng = np.random.RandomState(4242)
for dtype in (np.float64, np.float32):
    for n, p in [(40, 6), (25, 3), (10, 12), (60, 10)]:
        latent = rng.normal(size=(n, 2))
        loadings = rng.normal(size=(2, p)) * 2
        x = (latent @ loadings + rng.normal(size=(n, p)) * rng.uniform(0.2, 1.5, size=p)).astype(dtype)
        for method in ("lapack", "randomized"):
            # Centered data has rank <= n - 1: with n <= p, k=None retains a zero
            # singular value whose log dominates the likelihood with pure rounding
            # noise in both implementations, so it is not a meaningful comparison.
            for k in ((None,) if n > p else ()) + (0, 1, 2, min(3, p)):
                compare(x, k, method)
            for rotation in ("varimax", "quartimax"):
                compare(x, 2, method, rotation)
            compare(x, 2, method, tol=1e-6)
            compare(x, 2, method, max_iter=3)
            compare(x, 2, method, psi=rng.uniform(0.5, 2, size=p))
        for power in (0, 1, 5):
            compare(x, 2, "randomized", power=power, seed=int(rng.randint(1000)))
    # Constant feature (zero variance hits the SMALL floor) and a scaled problem.
    x = rng.normal(size=(30, 4)).astype(dtype)
    x[:, 2] = 3.0
    compare(x, 2, "lapack")
    compare(x, 2, "randomized")
    compare((rng.normal(size=(30, 5)) * 1e3).astype(dtype), 2, "lapack")
    compare(x, 2, "lapack", max_iter=1)
    compare(x, 2, "lapack", max_iter=2, tol=1e6)
    # Nonzero means make projecting the centered vs original input observable.
    shifted = x + np.array([2, 3, 4, 5], dtype=dtype)
    compare(shifted, 1, "lapack", copy=False, inplace=True)
    compare(shifted, 2, "randomized", copy=False, inplace=True)
    compare(shifted, 2, "randomized", copy=True, inplace=True)
    if "--named" in sys.argv:
        compare(shifted, 0, "lapack", named=True)
        compare(shifted, 1, "lapack", rotation="varimax", named=True)
        compare(shifted, 2, "randomized", named=True)
        compare(shifted, 2, "randomized", max_iter=1, named=True)
print(f"PASS: {count} dense FactorAnalysis cases against local sklearn {REVISION}")
