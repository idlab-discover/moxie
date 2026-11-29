"""Compare terminal KernelDensity fit weights with pinned scikit-learn."""
from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from sklearn import config_context
from sklearn.base import clone
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.neighbors import KernelDensity
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import _metadata_requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def main():
    sources = {
        KernelDensity: "sklearn/neighbors/_kde.py",
        Pipeline: "sklearn/pipeline.py",
        StandardScaler: "sklearn/preprocessing/_data.py",
        _metadata_requests: "sklearn/utils/_metadata_requests.py",
    }
    io.verify_reference([*sources.values(), "sklearn/neighbors/_binary_tree.pxi.tp"])
    for obj, relative in sources.items():
        assert Path(getfile(obj)).read_bytes() == (io.REFERENCE / relative).read_bytes(), (
            f"Install scikit-learn built from {io.REVISION} to compare {relative}"
        )
    binary = ROOT / "builds/tests/pipeline/test_pipeline_density_weights"
    actual = io.parse_results(io.run(ROOT, binary, capture=True).stdout)
    assert set(actual) == {"kde_f32", "kde_f64"}
    with config_context(enable_metadata_routing=True):
        for dtype, suffix, atol in [(np.float32, "f32", 5e-6), (np.float64, "f64", 1e-12)]:
            X = np.array(
                [[-6, -3], [-5, -2], [-4, -3], [-3, -2], [3, 3], [4, 2], [5, 3], [6, 2], [0, 9]],
                dtype=dtype,
            )
            query = np.array([[-4, -2], [5, 2], [0, 18]], dtype=dtype)
            weights = np.full(2 * len(X), -1, dtype=dtype)[1::2]
            weights[:] = np.arange(1, len(X) + 1, dtype=dtype)
            direct = make_pipeline(
                StandardScaler().set_fit_request(sample_weight=False),
                KernelDensity(bandwidth=0.45),
            )
            with np.testing.assert_raises(UnsetMetadataPassedError):
                direct.fit(X, sample_weight=weights)
            direct[-1].set_fit_request(sample_weight=True)
            with np.testing.assert_raises(ValueError):
                direct.fit(X, sample_weight=np.zeros(1, dtype=dtype))
            direct.fit(X, sample_weight=weights)
            fresh = clone(direct).fit(X, sample_weight=weights)
            expected = direct.score_samples(query)
            # sklearn Pipeline.score injects sample_weight=None when routing is enabled.
            with config_context(enable_metadata_routing=False):
                total = direct.score(query)
            refit = direct.fit(X).score_samples(query)
            assert np.max(np.abs(expected - refit)) > 0.01
            nested = make_pipeline(
                StandardScaler().set_fit_request(sample_weight="scale_weight"),
                make_pipeline(
                    StandardScaler(with_mean=False),
                    KernelDensity(bandwidth=0.45).set_fit_request(sample_weight="density_weight"),
                ),
            )
            scale_weights = np.ones(len(X), dtype=dtype)
            scale_weights[8] = 5
            nested.fit(X, scale_weight=scale_weights, density_weight=weights)
            native = actual[f"kde_{suffix}"]
            error = max(
                io.close(native["direct"], expected, 0, atol, "weighted KDE log densities"),
                io.close(native["score"], total, 0, atol, "weighted KDE total"),
                io.close(native["clone"], fresh.score_samples(query), 0, atol, "weighted KDE clone"),
                io.close(native["refit"], refit, 0, atol, "unweighted KDE refit"),
                io.close(native["nested"], nested.score_samples(query), 0, atol, "nested weighted KDE"),
            )
            print(f"PASS: KernelDensity pipeline {suffix}, maximum log-density or score error {error:.3g}")


if __name__ == "__main__":
    main()
