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
from sklearn.preprocessing import FunctionTransformer, StandardScaler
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
             "sklearn/discriminant_analysis.py", "sklearn/naive_bayes.py",
             "sklearn/cross_decomposition/_pls.py")
    subprocess.run(["git", "-C", str(source), "diff", "--exit-code", "HEAD",
                    "--", *files], check=True)
    Frozen = load("sklearn._moxie_metadata_frozen", source / files[0]).FrozenEstimator
    Isotonic = load("sklearn._moxie_metadata_isotonic", source / files[1]).IsotonicRegression
    FitOnlyScaler = load(
        "sklearn.preprocessing._moxie_metadata_scaler",
        source / "sklearn/preprocessing/_data.py",
    ).StandardScaler
    GaussianNB = load(
        "sklearn._moxie_metadata_naive_bayes", source / "sklearn/naive_bayes.py"
    ).GaussianNB
    PLSRegression = load(
        "sklearn.cross_decomposition._moxie_metadata_pls", source / files[-1]
    ).PLSRegression
    reference_pipeline = load("sklearn._moxie_metadata_pipeline", source / files[4])
    LDA = load(
        "sklearn._moxie_metadata_lda", source / "sklearn/discriminant_analysis.py"
    ).LinearDiscriminantAnalysis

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

        scaler = FitOnlyScaler().set_fit_request(sample_weight="scaler_fit_weights")
        nested_scaler = Frozen(clone(Frozen(scaler)))
        fit_only_alias = nested_scaler.get_metadata_routing().fit.requests["sample_weight"]
        pipeline = make_pipeline(nested_scaler, LinearDiscriminantAnalysis())
        routed = process_routing(pipeline, "fit", **{fit_only_alias: [1.0, 2.0]})
        expected["fit_only_alias"] = fit_only_alias
        expected["fit_only_weights"] = " ".join(
            str(value) for value in routed.frozenestimator.fit["sample_weight"]
        )

        features = np.array([[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]])
        labels = [0, 0, 0, 1, 1, 1]
        query = np.array([[-2.0], [2.0]])
        weights = [99.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        pipe = reference_pipeline.make_pipeline(nested_scaler, LinearDiscriminantAnalysis())
        try:
            pipe.fit(features, labels, **{fit_only_alias: weights})
        except NotFittedError:
            pass
        else:
            raise AssertionError("Pipeline accepted an unfitted frozen scaler with weights")
        scaler.fit([[0.0], [2.0]])
        pipe.fit(features, labels, **{fit_only_alias: weights})
        expected["routed_fit_predictions"] = " ".join(map(str, pipe.predict(query)))
        expected["routed_fit_scaled"] = " ".join(map(str, pipe[0].transform(query).ravel()))

        scaler = StandardScaler().set_transform_request(copy="scaler_copy").fit(features)
        prefix = Frozen(clone(Frozen(scaler)))
        pipe = make_pipeline(prefix, LinearDiscriminantAnalysis()).fit(features, labels)
        expected["transform_alias"] = prefix.get_metadata_routing().transform.requests["copy"]
        predictions = pipe.predict(np.array([[-2.0], [2.0]]), scaler_copy=False)
        expected["routed_predictions"] = " ".join(map(str, predictions))

        inverse_input = np.array([[0.0], [4.0]])
        scaler = FitOnlyScaler().set_inverse_transform_request(copy="inverse_copy")
        scaler.fit(inverse_input)
        frozen_scaler = Frozen(clone(Frozen(scaler)))
        inverse_alias = frozen_scaler.get_metadata_routing().inverse_transform.requests["copy"]
        pipe = reference_pipeline.make_pipeline(FitOnlyScaler(), frozen_scaler).fit(inverse_input)
        transformed = pipe.transform(inverse_input)
        in_place = transformed.copy()
        recovered = pipe.inverse_transform(in_place, **{inverse_alias: False})
        np.testing.assert_array_equal(recovered, inverse_input)
        np.testing.assert_array_equal(in_place.ravel(), [-1.0, 1.0])
        np.testing.assert_array_equal(
            recovered, pipe.inverse_transform(transformed, **{inverse_alias: True})
        )
        np.testing.assert_array_equal(transformed.ravel(), [-1.5, -0.5])
        expected["inverse_copy_alias"] = inverse_alias
        expected["inverse_copy_recovered"] = " ".join(map(str, recovered.ravel()))

        wrapped = Frozen(Frozen(pipe))
        direct = wrapped.inverse_transform(transformed.copy(), **{inverse_alias: False})
        np.testing.assert_array_equal(direct, wrapped.inverse_transform(transformed, **{inverse_alias: True}))
        expected["frozen_pipeline_inverse_copy"] = " ".join(map(str, direct.ravel()))

        outer = FitOnlyScaler().set_inverse_transform_request(copy="outer_inverse").fit(inverse_input)
        parent = reference_pipeline.make_pipeline(Frozen(outer), wrapped)
        parent_input = parent.transform(inverse_input)
        np.testing.assert_array_equal(parent_input.ravel(), [-1.75, -1.25])
        with np.testing.assert_raises_regex(TypeError, "unexpected argument"):
            parent.inverse_transform(parent_input, outer_inverse=True, **{inverse_alias: False})
        nested = outer.inverse_transform(
            wrapped.inverse_transform(parent_input.copy(), **{inverse_alias: False}), copy=True,
        )
        expected["nested_frozen_pipeline_inverse_copy"] = " ".join(map(str, nested.ravel()))

        features = np.array([[1.0], [3.0], [5.0], [7.0]])
        targets = np.array([5.0, 11.0, 17.0, 23.0])
        projection = PLSRegression(n_components=1, scale=False)
        projection.set_transform_request(copy="projection_copy")
        frozen_projection = Frozen(projection)
        query = np.array([[2.0], [6.0]])
        try:
            frozen_projection.transform(query, copy=False)
        except NotFittedError:
            pass
        else:
            raise AssertionError("Unfitted frozen PLS accepted transform")
        np.testing.assert_array_equal(query.ravel(), [2.0, 6.0])
        projection.fit(features, targets)
        nested_projection = Frozen(clone(frozen_projection))
        projection_alias = nested_projection.get_metadata_routing().transform.requests["copy"]
        expected["mutable_transform_copy_alias"] = projection_alias
        projection_pipeline = reference_pipeline.make_pipeline(nested_projection)
        ordinary = projection_pipeline.transform(query)
        np.testing.assert_array_equal(
            projection_pipeline.transform(query, **{projection_alias: True}), ordinary
        )
        unchanged_projection_input = query.ravel().copy()
        np.testing.assert_array_equal(unchanged_projection_input, [2.0, 6.0])
        scores = projection_pipeline.transform(query, **{projection_alias: False})
        np.testing.assert_array_equal(scores, ordinary)
        assert scores.shape == (2, 1)
        projection_copy_observations = {
            "mutable_transform_copy_unchanged": unchanged_projection_input,
            "mutable_transform_copy_centered": query.ravel().copy(),
            "mutable_transform_copy_scores": scores.ravel(),
        }
        scaler = FitOnlyScaler(with_std=False).set_transform_request(copy="scale_copy")
        scaler.fit(features)
        nested_pipeline = reference_pipeline.make_pipeline(
            scaler, reference_pipeline.make_pipeline(nested_projection, clone(frozen_projection))
        )
        query = np.array([[2.0], [6.0]])
        scores = nested_pipeline.transform(query, **{projection_alias: False})
        np.testing.assert_array_equal(scores, nested_pipeline.transform(query, **{projection_alias: True}))
        np.testing.assert_array_equal(scores, nested_pipeline.transform(query, scale_copy=True))
        projection_copy_observations["nested_pipeline_transform_copy_scores"] = scores.ravel()
        projection_copy_observations["nested_pipeline_transform_copy_input"] = query.ravel().copy()

        regressor = PLSRegression(n_components=1, scale=False)
        # The pinned Pipeline.score injects the standard sample_weight key.
        regressor.set_score_request(sample_weight=True)
        # The outer scaler creates an intermediate that PLS may overwrite.
        predictor = reference_pipeline.make_pipeline(
            FitOnlyScaler(with_std=False),
            reference_pipeline.make_pipeline(clone(nested_projection), regressor),
        ).fit(features, targets)
        copy_metadata = {projection_alias: False}
        predictions = predictor.predict(query, **copy_metadata)
        score = predictor.score(query, [7.0, 17.0], sample_weight=[1.0, 3.0], **copy_metadata)
        np.testing.assert_array_equal(query.ravel(), [2.0, 6.0])
        projection_copy_observations["nested_mutable_prefix_predictions"] = predictions
        projection_copy_observations["nested_mutable_prefix_score"] = [score]

        first_query = query.copy()
        first_predictor = predictor[1]
        predictions = first_predictor.predict(first_query, **copy_metadata)
        np.testing.assert_array_equal(first_query.ravel(), [-2.0, 2.0])
        score = first_predictor.score(
            query.copy(), [7.0, 17.0], sample_weight=[1.0, 3.0], **copy_metadata
        )
        first_projection = reference_pipeline.make_pipeline(
            clone(nested_projection), clone(frozen_projection)
        )
        scores = first_projection.transform(query.copy(), **copy_metadata)
        projection_copy_observations["first_mutable_prefix_predictions"] = predictions
        projection_copy_observations["first_mutable_prefix_score"] = [score]
        projection_copy_observations["first_mutable_prefix_scores"] = scores.ravel()
        # Mojo borrows the entry array immutably and makes its own workspace.
        projection_copy_observations["first_mutable_prefix_input"] = query.ravel().copy()
        for dtype in (np.float32, np.float64):
            pls = PLSRegression(n_components=1, scale=False)
            pls.set_transform_request(copy=projection_alias)
            pls.fit(features.astype(dtype), targets.astype(dtype))
            pipeline = reference_pipeline.make_pipeline(Frozen(pls), "passthrough")
            backing = np.array([[99, 2], [99, 6]], dtype=dtype)
            result = pipeline.transform(backing[::-1, 1:], **copy_metadata)
            key = f"first_mutable_view_{np.dtype(dtype).name}_scores"
            projection_copy_observations[key] = result.ravel()

        union = reference_pipeline.FeatureUnion(
            [("scores", Frozen(projection)), ("scale", Frozen(scaler)), ("raw", "passthrough")],
            transformer_weights={"scores": 0.5},
        )
        view = np.array([[99, 2], [99, 6]], dtype=np.float64)[::-1, 1:]
        routed = process_routing(
            union, "transform", projection_copy=False, scale_copy=True,
        )
        assert routed.scores.transform == {"copy": False}
        assert routed.scale.transform == {"copy": True}
        reference = union.transform(view, projection_copy=True, scale_copy=True)
        # The sequential sklearn union shares X across branches.
        shared_view = view.copy()
        shared_result = union.transform(shared_view, projection_copy=False, scale_copy=True)
        np.testing.assert_array_equal(shared_view.ravel(), [2.0, -2.0])
        np.testing.assert_array_equal(shared_result[:, -1], shared_view.ravel())
        np.testing.assert_array_equal(reference[:, -1], view.ravel())
        projection_copy_observations["feature_union_float64_scores"] = reference.ravel()

        training_union = reference_pipeline.FeatureUnion([("nested", union)])
        training = training_union.fit_transform(
            view, [0.0, 0.0], projection_copy=True, scale_copy=True,
        )
        shared_view = view.copy()
        shared_training = training_union.fit_transform(
            shared_view, [0.0, 0.0], projection_copy=False, scale_copy=True,
        )
        np.testing.assert_array_equal(shared_view.ravel(), [2.0, -2.0])
        np.testing.assert_array_equal(shared_training[:, -1], shared_view.ravel())
        np.testing.assert_array_equal(training, reference)
        # Each native branch receives the original input values during training.
        projection_copy_observations["feature_union_training_float64_scores"] = training.ravel()
        training_pipe = reference_pipeline.make_pipeline(
            training_union, PLSRegression(n_components=1, scale=False),
        )
        training_pipe.fit(features, targets, projection_copy=True, scale_copy=True)
        projection_copy_observations["pipeline_union_training_copy_predictions"] = (
            training_pipe.predict(view)
        )

        fit_queries = np.array([[3.5], [4.5]])
        fit_pipeline = reference_pipeline.make_pipeline(
            FitOnlyScaler(with_std=False).set_transform_request(copy="fused_copy"),
            reference_pipeline.make_pipeline(
                clone(nested_projection), PLSRegression(n_components=1, scale=False),
            ),
        )
        try:
            fit_pipeline.fit(features, targets, projection_copy=False, fused_copy=False)
        except TypeError as error:
            # The inherited fit_transform forwards copy to StandardScaler.fit.
            assert "copy" in str(error)
        else:
            raise AssertionError("Pipeline.fit accepted an inference-only copy request")
        fit_input = np.array([[99, 7], [99, 5], [99, 3], [99, 1]], dtype=float)[::-1, 1:]
        fit_pipeline.fit(fit_input, targets, projection_copy=False)
        fit_predictions = fit_pipeline.predict(fit_queries)
        fit_pipeline.fit(fit_input, targets, projection_copy=True)
        np.testing.assert_array_equal(fit_pipeline.predict(fit_queries), fit_predictions)
        projection_copy_observations["nested_pipeline_training_copy_predictions"] = fit_predictions
        direct_fit_input = fit_input.copy()
        direct = fit_pipeline[-1].fit(direct_fit_input, targets, projection_copy=False)
        np.testing.assert_array_equal(direct_fit_input.ravel(), [-3, -1, 1, 3])
        projection_copy_observations["first_pipeline_training_copy_predictions"] = (
            direct.predict(fit_queries)
        )
        # The native first step works on an independent workspace.
        projection_copy_observations["first_pipeline_training_copy_input"] = fit_input[[0, -1], 0]

        final_projection = Frozen(
            PLSRegression(n_components=1, scale=False)
            .set_transform_request(copy="final_copy")
            .fit(features, targets)
        )
        training_projection = reference_pipeline.make_pipeline(
            FitOnlyScaler(with_mean=False, with_std=False),
            reference_pipeline.make_pipeline(clone(nested_projection), final_projection),
        )
        nested_routing = process_routing(
            training_projection, "fit_transform", projection_copy=False, final_copy=True,
        )
        assert nested_routing.pipeline.fit_transform == {"projection_copy": False, "final_copy": True}
        try:
            training_projection.fit_transform(
                fit_input, targets, projection_copy=False, final_copy=True,
            )
        except KeyError as error:
            # The pinned final fallback indexes an absent "fit" routing entry.
            assert error.args == ("fit",)
        else:
            raise AssertionError("Expected the pinned final-step routing error")

        inner = training_projection[-1]
        nested_params = nested_routing.pipeline.fit_transform
        routed = process_routing(inner, "fit_transform", **nested_params)
        first, final = inner.steps
        assert routed[final[0]] == {}
        # Resolve the terminal transform's alias through the inference mapping.
        final_params = process_routing(inner, "transform", final_copy=nested_params["final_copy"])
        incoming = fit_input.copy()
        scaled = training_projection[0].fit_transform(incoming, targets)
        projected = first[1].fit(scaled, targets).transform(scaled, **routed[first[0]].transform)
        expected_projection = final[1].fit(projected, targets).transform(
            projected, **final_params[final[0]].transform,
        )
        np.testing.assert_array_equal(scaled.ravel(), [-3, -1, 1, 3])
        np.testing.assert_array_equal(incoming, fit_input)
        projection_copy_observations["nested_pipeline_fit_transform_copy_scores"] = (
            expected_projection.ravel()
        )

        center = FitOnlyScaler(with_std=False).set_transform_request(copy="center_copy")
        center.fit(fit_input)
        optional_pipeline = reference_pipeline.make_pipeline(
            FitOnlyScaler(with_mean=False, with_std=False),
            reference_pipeline.make_pipeline(Frozen(center), FitOnlyScaler()),
        )
        for method in ("fit", "fit_transform"):
            routed = process_routing(optional_pipeline, method, center_copy=False)
            assert routed.pipeline[method] == {"center_copy": False}
        optional_pipeline.fit(fit_input, center_copy=False)
        projected = optional_pipeline.transform(fit_queries)
        optional_pipeline.fit(fit_input, center_copy=True)
        np.testing.assert_array_equal(optional_pipeline.transform(fit_queries), projected)
        projection_copy_observations["optional_pipeline_fit_copy_scores"] = projected.ravel()
        transformed = optional_pipeline.fit_transform(fit_input, center_copy=False)
        np.testing.assert_array_equal(
            optional_pipeline.fit_transform(fit_input, center_copy=True), transformed,
        )
        np.testing.assert_array_equal(fit_input.ravel(), [1, 3, 5, 7])
        projection_copy_observations["optional_pipeline_fit_transform_copy_scores"] = transformed.ravel()

        classifier = reference_pipeline.make_pipeline(
            FitOnlyScaler(with_std=False),
            reference_pipeline.make_pipeline(clone(nested_projection), LDA()),
        ).fit(features, [0, 0, 1, 1])
        wrapped_classifier = Frozen(Frozen(classifier[1]))
        outer_scaler = classifier[0].set_transform_request(copy="outer_copy")
        outer_classifier = reference_pipeline.make_pipeline(outer_scaler, wrapped_classifier)
        classification_query = np.array([[3.5], [4.5]])
        for method, key in (
            ("predict_proba", "probability"),
            ("predict_log_proba", "log_probability"),
            ("decision_function", "decision"),
        ):
            infer = getattr(classifier, method)
            result = infer(classification_query, **copy_metadata)
            np.testing.assert_array_equal(
                result, infer(classification_query, **{projection_alias: True})
            )
            projection_copy_observations[f"nested_mutable_prefix_{key}"] = result.ravel()
            first_query = classification_query.copy()
            infer_first = getattr(classifier[1], method)
            result = infer_first(first_query, **copy_metadata)
            np.testing.assert_array_equal(first_query.ravel(), [-0.5, 0.5])
            projection_copy_observations[f"first_mutable_prefix_{key}"] = result.ravel()
            infer_wrapped = getattr(wrapped_classifier, method)
            np.testing.assert_array_equal(
                infer_wrapped(classification_query.copy(), **copy_metadata), result
            )
            with np.testing.assert_raises_regex(TypeError, "unexpected argument"):
                getattr(outer_classifier, method)(
                    classification_query, outer_copy=True, **copy_metadata,
                )
            # The pinned parent rejects aliases from the wrapped pipeline.
            # Route the prefix separately to compare the final responses.
            np.testing.assert_array_equal(
                infer_wrapped(
                    outer_scaler.transform(classification_query, copy=True), **copy_metadata,
                ).ravel(),
                projection_copy_observations[f"nested_mutable_prefix_{key}"],
            )
        np.testing.assert_array_equal(classification_query.ravel(), [3.5, 4.5])

        model = PLSRegression(n_components=1).set_predict_request(copy="predict_copy")
        model.fit(features, targets)
        nested = Frozen(clone(Frozen(model)))
        predict_alias = nested.get_metadata_routing().predict.requests["copy"]
        query = np.array([[2.0], [6.0]])
        copied = nested.predict(query, copy=True)
        unchanged = query.ravel().copy()
        in_place = nested.predict(query, copy=False)
        np.testing.assert_array_equal(in_place, copied)
        expected["predict_copy_alias"] = predict_alias
        predict_copy_observations = {
            "predict_copy_unchanged": unchanged,
            "predict_copy_centered": query.ravel(),
            "predict_copy_predictions": in_place,
        }

        query = np.array([[2.0], [6.0]])
        pipeline = reference_pipeline.make_pipeline(
            FunctionTransformer(np.copy), clone(nested)
        ).fit(features, targets)
        predictions = pipeline.predict(query, predict_copy=False)
        predict_copy_observations["pipeline_predict_copy_input"] = query.ravel().copy()
        predict_copy_observations["pipeline_predict_copy_predictions"] = predictions
        scaler = StandardScaler().set_transform_request(copy="scaler_copy")
        pipeline = reference_pipeline.make_pipeline(
            reference_pipeline.make_pipeline(scaler, FunctionTransformer(np.copy)),
            reference_pipeline.make_pipeline(FunctionTransformer(np.copy), clone(nested)),
        ).fit(features, targets)
        predictions = pipeline.predict(query, scaler_copy=True, predict_copy=False)
        predict_copy_observations["nested_pipeline_predict_copy_predictions"] = predictions

        wrapped = Frozen(Frozen(pipeline))
        predict_metadata = {"scaler_copy": True, "predict_copy": False}
        predict_copy_observations["frozen_pipeline_predict_predictions"] = (
            wrapped.predict(query, **predict_metadata)
        )
        outer_scaler = FitOnlyScaler(with_std=False).set_transform_request(copy="outer_copy")
        outer = reference_pipeline.make_pipeline(outer_scaler, clone(wrapped)).fit(
            features, targets
        )
        with np.testing.assert_raises_regex(TypeError, "unexpected argument"):
            outer.predict(query.copy(), outer_copy=False, **predict_metadata)
        # The reference wrapper exposes its own request record to the parent.
        # Route the prefix separately so the frozen pipeline still predicts
        # with its original fitted state and both of its requested aliases.
        predict_copy_observations["outer_frozen_pipeline_predict_predictions"] = (
            wrapped.predict(outer_scaler.transform(query.copy(), copy=False), **predict_metadata)
        )

        features = np.array([[1.0], [3.0], [5.0], [7.0]])
        query = np.array([[2.0], [6.0]])
        projected_output_observations = {}
        for dtype in (np.float32, np.float64):
            fitted_scaler = (
                FitOnlyScaler(with_std=False)
                .set_transform_request(copy="scaler_copy")
                .fit(features.astype(dtype))
            )
            scaler = clone(Frozen(fitted_scaler))
            dense = scaler.transform(query.astype(dtype))
            scaler.set_output(transform="pandas")
            nested_scaler = Frozen(clone(scaler))
            pipe = reference_pipeline.make_pipeline(
                FunctionTransformer(np.copy), nested_scaler
            ).fit(features.astype(dtype))
            frame = pipe.transform(query.astype(dtype), scaler_copy=False)
            assert frame.to_numpy().dtype == dense.dtype == dtype
            np.testing.assert_array_equal(dense, frame.to_numpy())
            wrapped_frame = Frozen(clone(Frozen(pipe))).transform(
                query.astype(dtype), scaler_copy=False,
            )
            assert wrapped_frame.to_numpy().dtype == dtype
            assert list(wrapped_frame.columns) == list(frame.columns)
            np.testing.assert_array_equal(wrapped_frame.to_numpy(), frame.to_numpy())
            key = f"frozen_scaler_{dtype.__name__}"
            expected[f"{key}_names"] = " ".join(frame.columns)
            projected_output_observations[f"{key}_scores"] = dense.ravel()

        fitted_pls = PLSRegression(n_components=1, scale=False).fit(
            features, [5.0, 11.0, 17.0, 23.0],
        )
        fitted_pls.set_transform_request(copy="projection_copy").set_output(transform="pandas")
        frozen_pls = Frozen(clone(Frozen(fitted_pls)))
        pipe = reference_pipeline.make_pipeline(FunctionTransformer(np.copy), frozen_pls)
        pipe.fit(features, [5.0, 11.0, 17.0, 23.0])
        pipe_frame = pipe.transform(query, projection_copy=False)
        frame = frozen_pls.transform(query, copy=False)
        np.testing.assert_array_equal(pipe_frame.to_numpy(), frame.to_numpy())
        assert list(pipe_frame.columns) == list(frame.columns)
        expected["frozen_projection_names"] = " ".join(frame.columns)
        projected_output_observations["frozen_projection_output_input"] = query.ravel()
        projected_output_observations["frozen_projection_output_scores"] = frame.to_numpy().ravel()

        prefix = clone(fitted_pls).set_output(transform="default").fit(
            features, [5.0, 11.0, 17.0, 23.0],
        )
        final_projection = (
            PLSRegression(n_components=1, scale=False)
            .set_transform_request(copy="final_copy")
            .set_output(transform="pandas")
            .fit(features, [5.0, 11.0, 17.0, 23.0])
        )
        wrapped = Frozen(reference_pipeline.make_pipeline(Frozen(prefix), final_projection))
        mutable_query = np.array([[2.0], [6.0]])
        frame = wrapped.transform(mutable_query, projection_copy=False, final_copy=True)
        expected["frozen_pipeline_output_names"] = " ".join(frame.columns)
        projected_output_observations["frozen_pipeline_output_input"] = mutable_query.ravel()
        projected_output_observations["frozen_pipeline_output_scores"] = frame.to_numpy().ravel()

        final_projection.set_output(transform="default")
        dense_query = np.array([[2.0], [6.0]])
        dense = wrapped.transform(dense_query, projection_copy=False, final_copy=True)
        assert dense.dtype == np.float64
        assert dense.shape == dense_query.shape
        projected_output_observations["frozen_pipeline_dense_scores"] = dense.ravel()
        projected_output_observations["frozen_pipeline_dense_inplace_input"] = dense_query.ravel()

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
    copy_observations = (
        predict_copy_observations | projection_copy_observations | projected_output_observations
    )
    for key, reference in copy_observations.items():
        # PLS and LDA can differ from sklearn in final rounding. Centering
        # and the untouched input use exactly representable fixture values.
        tol = 1e-12 if key.endswith(
            ("_predictions", "_score", "_scores", "_probability", "_decision")
        ) and not key.startswith("frozen_scaler_") else 0
        np.testing.assert_allclose(
            np.fromstring(actual.pop(key), sep=" "), reference,
            rtol=tol, atol=tol, err_msg=key,
        )
    for key in ("prediction", "weighted_score"):
        actual[key] = str(float(actual[key]))
    for key in ("fit_only_weights", "routed_fit_scaled", "inverse_copy_recovered",
                "frozen_pipeline_inverse_copy", "nested_frozen_pipeline_inverse_copy",
                "partial_fit_first_counts", "partial_fit_second_counts"):
        actual[key] = " ".join(str(float(value)) for value in actual[key].split())
    assert actual == expected, (actual, expected)
    print(f"Passed {len(expected)} exact routing comparisons and "
          f"{len(copy_observations)} copy observations at sklearn {revision}")


if __name__ == "__main__":
    main()
