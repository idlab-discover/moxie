"""Check frozen metadata routing against pinned sklearn."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
from sklearn import config_context
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.metadata_routing import process_routing

from compare_reference import REVISION, ROOT, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sklearn-root", type=Path, default=ROOT.parent / "scikit-learn")
    args = parser.parse_args()
    source = args.sklearn_root.resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        raise RuntimeError(f"Expected sklearn {REVISION}, got {revision}")
    files = ("sklearn/frozen/_frozen.py", "sklearn/isotonic.py",
             "sklearn/base.py", "sklearn/utils/_metadata_requests.py",
             "sklearn/pipeline.py", "sklearn/preprocessing/_data.py",
             "sklearn/discriminant_analysis.py", "sklearn/naive_bayes.py")
    subprocess.run(["git", "-C", str(source), "diff", "--exit-code", "HEAD",
                    "--", *files], check=True)
    Frozen = load("sklearn._moxie_metadata_frozen", source / files[0]).FrozenEstimator
    Isotonic = load("sklearn._moxie_metadata_isotonic", source / files[1]).IsotonicRegression
    GaussianNB = load(
        "sklearn._moxie_metadata_naive_bayes", source / "sklearn/naive_bayes.py"
    ).GaussianNB

    with config_context(enable_metadata_routing=True):
        model = Isotonic()
        assert not Frozen(model).get_metadata_routing().fit.requests
        model.set_fit_request(sample_weight="train_weights")
        model.set_score_request(sample_weight="score_weights")
        frozen = Frozen(model)
        X = [0.0, 1.0, 2.0]
        changed = [0.0, 9.0, 2.0]
        weights = [1.0, 0.0, 1.0]
        try:
            frozen.fit(X, X, sample_weight=weights)
        except NotFittedError:
            pass
        else:
            raise AssertionError("Unfitted frozen estimator accepted weighted fit")
        model.fit(X, X)
        nested = Frozen(clone(frozen))
        snapshot = frozen.get_metadata_routing()
        snapshot.score.add_request(param="sample_weight", alias=False)
        pipeline = make_pipeline(nested)
        pipeline.fit(X, changed, train_weights=[1.0, 1.0, 1.0])
        assert nested.score(X, changed) < 1
        # Pipeline.score also passes its sample_weight keyword to the router.
        # Resolve the alias directly, mirroring the native typed caller.
        routed = process_routing(pipeline, "score", score_weights=weights)
        request = nested.get_metadata_routing()
        expected = {
            "fit_alias": request.fit.requests["sample_weight"],
            "score_alias": request.score.requests["sample_weight"],
            "prediction": str(nested.predict(X)[1]),
            "weighted_score": str(nested.score(X, changed, **routed.frozenestimator.score)),
        }

        features = np.array([[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]])
        labels = [0, 0, 0, 1, 1, 1]
        scaler = StandardScaler().set_transform_request(copy="scaler_copy").fit(features)
        prefix = Frozen(clone(Frozen(scaler)))
        pipe = make_pipeline(prefix, LinearDiscriminantAnalysis()).fit(features, labels)
        expected["transform_alias"] = prefix.get_metadata_routing().transform.requests["copy"]
        predictions = pipe.predict(np.array([[-2.0], [2.0]]), scaler_copy=False)
        expected["routed_predictions"] = " ".join(map(str, predictions))

        model = GaussianNB().set_partial_fit_request(
            classes="batch_classes", sample_weight="batch_weights"
        )
        frozen = Frozen(model)
        nested = Frozen(clone(frozen))
        requests = nested.get_metadata_routing()
        classes_alias = requests.partial_fit.requests["classes"]
        weight_alias = requests.partial_fit.requests["sample_weight"]
        expected["partial_fit_classes_alias"] = classes_alias
        expected["partial_fit_weight_alias"] = weight_alias

        update_metadata = {classes_alias: [9, 3], weight_alias: [1.0, 2.0, 3.0, 4.0]}
        X = [[-4.0], [-2.0], [2.0], [4.0]]
        y = [3, 3, 9, 9]
        nested.partial_fit(
            X, y, classes=update_metadata[classes_alias],
            sample_weight=update_metadata[weight_alias],
        )
        expected["partial_fit_classes"] = " ".join(map(str, model.classes_))
        expected["partial_fit_first_counts"] = " ".join(map(str, model.class_count_))
        batch = [[-3.0], [3.0]]
        nested.partial_fit(batch, [3, 9], sample_weight=[4.0, 1.0])
        frozen.fit(X, y)
        expected["partial_fit_second_counts"] = " ".join(map(str, model.class_count_))
        expected["partial_fit_predictions"] = " ".join(map(str, frozen.predict(batch)))

    output = subprocess.check_output(
        [str(ROOT / "builds/tests/frozen/test_frozen_metadata")], cwd=ROOT, text=True
    )
    observations = [line.split(maxsplit=1) for line in output.splitlines()]
    actual = dict(observations)
    assert len(actual) == len(observations)
    for key in ("prediction", "weighted_score"):
        actual[key] = str(float(actual[key]))
    for key in ("partial_fit_first_counts", "partial_fit_second_counts"):
        actual[key] = " ".join(str(float(value)) for value in actual[key].split())
    assert actual == expected, (actual, expected)
    print(f"Passed {len(expected)} exact frozen routing comparisons at sklearn {revision}")


if __name__ == "__main__":
    main()
