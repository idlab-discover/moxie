"""Compare optional-target log-probability routing with pinned scikit-learn."""
from pathlib import Path
import sys

import numpy as np
from sklearn import config_context
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import NotFittedError, UnsetMetadataPassedError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


class CopyTransform(TransformerMixin, BaseEstimator):
    def __init__(self, mutable=False):
        self.mutable = mutable

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X, *, copy=None):
        if X < 0:
            raise ValueError("negative transform input")
        if copy is None:
            return 2 * X
        if self.mutable:
            return 2 * X + (10 if copy else 200)
        return 2 * X + (100 if copy else 200)


class LogProbabilityProbe(BaseEstimator):
    def fit(self, X, y=None):
        self.seen_ = X
        return self

    def predict_log_proba(self, X):
        return -10 * X - self.seen_


def main(binary):
    pipeline_path = "sklearn/pipeline.py"
    io.verify_reference([pipeline_path, "sklearn/utils/_metadata_requests.py"])
    pipeline = io.load_pinned(pipeline_path)
    io.pinned_code(pipeline.Pipeline.predict_log_proba, pipeline_path)
    actual = io.parse_results(io.run(ROOT, binary, capture=True).stdout)

    with config_context(enable_metadata_routing=True):
        first = CopyTransform().set_transform_request(copy="first_copy")
        direct = pipeline.make_pipeline(first, LogProbabilityProbe())
        with np.testing.assert_raises(NotFittedError):
            direct.predict_log_proba(1, first_copy=False)
        direct.fit(5)
        second = CopyTransform(mutable=True).set_transform_request(copy="second_copy")
        inner = pipeline.make_pipeline(second, LogProbabilityProbe())
        middle = pipeline.make_pipeline(CopyTransform().set_transform_request(copy="first_copy"), inner)
        nested = pipeline.Pipeline([("identity", "passthrough"), ("middle", middle)]).fit(5)
        expected = {
            "plain": direct.predict_log_proba(1),
            "direct_false": direct.predict_log_proba(1, first_copy=False),
            "direct_true": direct.predict_log_proba(1, first_copy=True),
            "nested": nested.predict_log_proba(1, first_copy=True, second_copy=False),
            "nested_inner_only": nested.predict_log_proba(1, second_copy=True),
        }
        with np.testing.assert_raises(TypeError):
            nested.predict_log_proba(-1, unknown=False)
        with np.testing.assert_raises(ValueError):
            nested.predict_log_proba(-1, second_copy=False)
        middle[0].set_transform_request(copy=False)
        with np.testing.assert_raises(TypeError):
            nested.predict_log_proba(-1, copy=False)
        middle[0].set_transform_request(copy=None)
        with np.testing.assert_raises(UnsetMetadataPassedError):
            nested.predict_log_proba(-1, copy=False)

    assert actual == {"optional_log_probability": expected}, (actual, expected)
    print("PASS: exact direct and nested optional-target log-probability routing")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
