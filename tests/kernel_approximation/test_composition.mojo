"""Kernel feature maps inside moxie.pipeline: Pipeline with a linear classifier,
FeatureUnion branches, clone, feature names and input feature counts.

Expected names are sklearn's at 4358542a: make_union prefixes each branch's
names with `<lowercased class>__`, so RBFSampler gives `rbfsampler__rbfsampler0`
and AdditiveChi2Sampler `additivechi2sampler__additivechi2sampler_x0_sqrt`.
"""
from numojo import NDArray, Shape, zeros
from moxie.kernel_approximation import RBFSampler, SkewedChi2Sampler, AdditiveChi2Sampler, PolynomialCountSketch, Nystroem
from moxie.linear_model import RidgeClassifier
from moxie.model_selection import DenseSupervisedAdapter, GridSearchCV, select_rows
from moxie.pipeline import Pipeline, make_pipeline, make_union
from moxie.base import clone
from moxie.utils._random import RandomState, check_random_state, seed_global_random_state
from std.testing import assert_equal, assert_true, assert_false, assert_raises


def data[dtype: DType]() raises -> NDArray[dtype]:
    var x = zeros[dtype](Shape(12, 3))
    for i in range(12):
        for j in range(3):
            # Nonnegative, distinct, class-dependent values (chi2 maps need x >= 0).
            x.unsafe_set(i * 3 + j, Scalar[dtype](Float64((i * 7 + j * 3) % 11) / 10 + Float64(i % 2)))
    return x^


def labels() raises -> NDArray[DType.int64]:
    var y = zeros[DType.int64](Shape(12))
    for i in range(12):
        y.unsafe_set(i, Int64(i % 2))
    return y^


def same[dtype: DType](a: NDArray[dtype], b: NDArray[dtype]) raises:
    assert_equal(a.ndim, b.ndim)
    assert_equal(a.size, b.size)
    for k in range(a.size):
        assert_equal(a.unsafe_get(k), b.unsafe_get(k))


def pipeline_matches_two_stages[dtype: DType]() raises:
    # Pipeline.fit forwards y only to the classifier (the prefix target type
    # differs), exactly what sklearn's unsupervised map does by ignoring y.
    var x = data[dtype]()
    var y = labels()
    var pipe = make_pipeline(RBFSampler[dtype](gamma=0.5, n_components=20, random_state=3), RidgeClassifier[dtype]())
    assert_equal(pipe.transformer_name, "rbfsampler")
    assert_equal(pipe.estimator_name, "ridgeclassifier")
    _ = pipe.fit(x, y)
    var sampler = RBFSampler[dtype](gamma=0.5, n_components=20, random_state=3)
    var features = sampler.fit_transform(x)
    var model = RidgeClassifier[dtype]()
    _ = model.fit(features, y)
    same(pipe.predict(x), model.predict(features))
    same(pipe.transformer.random_weights_, sampler.random_weights_)
    assert_equal(pipe.score(x, y), model.score(features, y))
    assert_equal(pipe.n_features_in_(), 3)
    # Clone: configuration copied, nothing fitted.
    var fresh = clone(pipe)
    assert_false(fresh.transformer.__sklearn_is_fitted__())
    with assert_raises():
        _ = fresh.n_features_in_()
    # Typed nested set_params then refit replaces the learned basis.
    var params = fresh.get_params()
    params.transformer.n_components = 7
    _ = fresh.set_params(params)
    _ = fresh.fit(x, y)
    assert_equal(fresh.transformer.random_weights_.shape[1], 7)
    assert_equal(pipe.transformer.random_weights_.shape[1], 20)


comptime KernelPipeline = Pipeline[RBFSampler[], RidgeClassifier[]]
comptime SearchAdapter = DenseSupervisedAdapter[
    KernelPipeline, NDArray[DType.int64], V=Int,
]
comptime ComponentsKey = "feature_map__n_components"


def configure_components(
    mut pipe: KernelPipeline, candidate: Dict[String, Int],
) raises:
    var params = pipe.get_params()
    for key in candidate.keys():
        if key != ComponentsKey:
            raise Error("ValueError: unknown parameter " + key)
        params.transformer.n_components = candidate[key]
    _ = pipe.set_params(params)


def grid_search_matches_manual_refits() raises:
    var x = data[DType.float64]()
    var y = labels()
    var pipe = Pipeline(
        RBFSampler(gamma=2.0, n_components=20, random_state=3),
        RidgeClassifier(),
        transformer_name="feature_map",
        estimator_name="classifier",
    )
    var adapter = SearchAdapter(configure_components, classifier=True)
    var widths = List[Int]([1, 3, 7, 15])
    var grid = Dict[String, List[Int]]()
    grid[ComponentsKey] = widths.copy()
    var search = GridSearchCV[SearchAdapter](pipe, grid, adapter)
    _ = search.fit(x, y)

    var folds = adapter.default_cv(x, y)
    assert_equal(len(folds), 5)
    assert_equal(search.n_splits_(), len(folds))
    # Correct-prediction counts from the pinned sklearn GridSearchCV fixture.
    var expected_correct = [
        [1, 1, 0, 1, 1],
        [2, 3, 0, 2, 2],
        [3, 3, 1, 2, 1],
        [3, 3, 2, 2, 2],
    ]
    var results = search.cv_results_()
    assert_equal(len(results.params), len(widths))
    var best_index = 0
    var best_mean: Float64 = -1.0
    for candidate in range(len(widths)):
        var width = widths[candidate]
        assert_equal(results.params[candidate][ComponentsKey], width)
        var total: Float64 = 0.0
        for split in range(len(folds)):
            ref fold = folds[split]
            var sampler = RBFSampler(gamma=2.0, n_components=width, random_state=3)
            var classifier = RidgeClassifier()
            _ = classifier.fit(
                sampler.fit_transform(select_rows(x, fold.train)),
                select_rows(y, fold.train),
            )
            var score = classifier.score(
                sampler.transform(select_rows(x, fold.test)),
                select_rows(y, fold.test),
            )
            assert_equal(results.scores.test_scores.item(candidate, split, 0), score)
            assert_equal(
                score, Float64(expected_correct[candidate][split]) / Float64(fold.test.size),
            )
            total += score
        var mean = total / Float64(len(folds))
        assert_equal(results.mean_test_score.item(candidate, 0), mean)
        if mean > best_mean:
            best_mean = mean
            best_index = candidate

    assert_equal(search.best_index_(), best_index)
    assert_equal(search.best_score_(), best_mean)
    var best_width = widths[best_index]
    assert_equal(best_width, 15)
    assert_equal(search.best_params_()[ComponentsKey], best_width)
    assert_equal(search.best_estimator_().get_params().transformer.n_components, best_width)
    var sampler = RBFSampler(gamma=2.0, n_components=best_width, random_state=3)
    var features = sampler.fit_transform(x)
    var classifier = RidgeClassifier()
    _ = classifier.fit(features, y)
    var prediction = search.predict(x)
    same(prediction, classifier.predict(features))
    same(prediction, y)
    same(search.best_estimator_().transformer.random_weights_, sampler.random_weights_)
    same(search.best_estimator_().estimator.coef_, classifier.coef_)
    same(search.best_estimator_().estimator.intercept_, classifier.intercept_)
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    assert_equal(pipe.get_params().transformer.n_components, 20)


def nystroem_pipeline[dtype: DType]() raises:
    var x = data[dtype]()
    var y = labels()
    var pipe = Pipeline(Nystroem[dtype](gamma=0.2, n_components=5, random_state=1), RidgeClassifier[dtype](),
                        transformer_name="feature_map", estimator_name="svm")
    _ = pipe.fit(x, y)
    var nys = Nystroem[dtype](gamma=0.2, n_components=5, random_state=1)
    var model = RidgeClassifier[dtype]()
    _ = model.fit(nys.fit_transform(x), y)
    same(pipe.predict(x), model.predict(nys.transform(x)))
    same(pipe.transformer.component_indices_, nys.component_indices_)


def default_stream_in_composition() raises:
    var x = data[DType.float64]()
    var y = labels()
    var rbf = make_pipeline(RBFSampler(n_components=8), RidgeClassifier())
    var sketch = make_pipeline(PolynomialCountSketch(n_components=8), RidgeClassifier())
    var skew = SkewedChi2Sampler(n_components=8)
    var nystroem = Nystroem(n_components=5)
    seed_global_random_state(42)
    var invalid = RBFSampler(n_components=0)
    with assert_raises(contains="n_components"):
        _ = invalid.fit(x)
    var explicit_rng = RandomState(42)
    var rbf_reference = RBFSampler(n_components=8)
    var sketch_reference = PolynomialCountSketch(n_components=8)
    var skew_reference = SkewedChi2Sampler(n_components=8)
    var nystroem_reference = Nystroem(n_components=5)
    var model = RidgeClassifier()
    for _ in range(2):
        _ = rbf.fit(x, y)
        var rbf_features = rbf_reference.fit_transform_with_rng(x, explicit_rng)
        same(rbf.transformer.random_weights_, rbf_reference.random_weights_)
        same(rbf.transformer.random_offset_, rbf_reference.random_offset_)
        _ = model.fit(rbf_features, y)
        same(rbf.predict(x), model.predict(rbf_features))

        _ = sketch.fit(x, y)
        var sketch_features = sketch_reference.fit_transform_with_rng(x, explicit_rng)
        same(sketch.transformer.indexHash_, sketch_reference.indexHash_)
        same(sketch.transformer.bitHash_, sketch_reference.bitHash_)
        _ = model.fit(sketch_features, y)
        same(sketch.predict(x), model.predict(sketch_features))

        same(skew.fit_transform(x), skew_reference.fit_transform_with_rng(x, explicit_rng))
        same(nystroem.fit_transform(x), nystroem_reference.fit_transform_with_rng(x, explicit_rng))
        same(nystroem.component_indices_, nystroem_reference.component_indices_)
    with check_random_state() as rng:
        assert_equal(rng[].next_uint32(), explicit_rng.next_uint32())
        with assert_raises(contains="RuntimeError"):
            _ = rbf.fit(x, y)
        var seeded = RBFSampler(n_components=8, random_state=42)
        _ = seeded.fit(x)


def union[dtype: DType]() raises:
    var x = data[dtype]()
    var u = make_union[dtype=dtype](RBFSampler[dtype](n_components=4, random_state=0), AdditiveChi2Sampler[dtype](sample_steps=1))
    with assert_raises():
        _ = u.get_feature_names_out()
    var z = u.fit_transform(x)
    assert_equal(z.shape[0], 12)
    assert_equal(z.shape[1], 4 + 3)
    var rbf = RBFSampler[dtype](n_components=4, random_state=0)
    var a = rbf.fit_transform(x)
    var additive = AdditiveChi2Sampler[dtype](sample_steps=1)
    var b = additive.fit_transform(x)
    for i in range(12):
        for j in range(4):
            assert_equal(z.unsafe_get(i * 7 + j), a.unsafe_get(i * 4 + j))
        for j in range(3):
            assert_equal(z.unsafe_get(i * 7 + 4 + j), b.unsafe_get(i * 3 + j))
    var names = u.get_feature_names_out()
    assert_equal(len(names), 7)
    assert_equal(names[0], "rbfsampler__rbfsampler0")
    assert_equal(names[3], "rbfsampler__rbfsampler3")
    assert_equal(names[4], "additivechi2sampler__additivechi2sampler_x0_sqrt")
    assert_equal(names[6], "additivechi2sampler__additivechi2sampler_x2_sqrt")
    var given: List[String] = ["a", "b", "c"]
    var named = u.get_feature_names_out(given.copy())
    assert_equal(named[4], "additivechi2sampler__additivechi2sampler_a_sqrt")
    assert_equal(u.n_features_in_(), 3)


def float32_polynomial_composition() raises:
    comptime Sketch = PolynomialCountSketch[DType.float32, output_dtype=DType.float32]
    var x = data[DType.float32]()
    var y = labels()
    var pipe = make_pipeline(Sketch(n_components=7, random_state=0), RidgeClassifier[DType.float32]())
    _ = pipe.fit(x, y)
    var wide = PolynomialCountSketch[DType.float32](n_components=7, random_state=0)
    var expected = wide.fit_transform(x).astype[DType.float32]()
    same(pipe.transformer.transform(x), expected)
    var model = RidgeClassifier[DType.float32]()
    _ = model.fit(expected, y)
    same(pipe.predict(x), model.predict(expected))

    var fresh = clone(pipe)
    assert_false(fresh.transformer.__sklearn_is_fitted__())
    var rng = RandomState(0)
    same(fresh.transformer.fit_transform_with_rng(x, rng), expected)

    var joined = make_union[dtype=DType.float32](
        Sketch(n_components=7, random_state=0),
        AdditiveChi2Sampler[DType.float32](sample_steps=1),
    )
    var features: NDArray[DType.float32] = joined.fit_transform(x)
    assert_equal(features.shape[0], 12)
    assert_equal(features.shape[1], 10)
    var additive = AdditiveChi2Sampler[DType.float32](sample_steps=1)
    var other = additive.fit_transform(x)
    for i in range(12):
        for j in range(7):
            assert_equal(features.unsafe_get(i * 10 + j), expected.unsafe_get(i * 7 + j))
        for j in range(3):
            assert_equal(features.unsafe_get(i * 10 + 7 + j), other.unsafe_get(i * 3 + j))
    assert_equal(joined.get_feature_names_out()[6], "polynomialcountsketch__polynomialcountsketch6")
    assert_equal(joined.n_features_in_(), 3)


def counts[dtype: DType]() raises:
    # get_n_features_in mirrors sklearn's n_features_in_ attribute: absent before fit.
    var x = data[dtype]()
    var r = RBFSampler[dtype](random_state=0)
    var s = SkewedChi2Sampler[dtype](random_state=0)
    var a = AdditiveChi2Sampler[dtype]()
    var p = PolynomialCountSketch[dtype](random_state=0)
    var n = Nystroem[dtype](random_state=0, n_components=4)
    with assert_raises():
        _ = r.get_n_features_in()
    with assert_raises():
        _ = s.get_n_features_in()
    with assert_raises():
        _ = a.get_n_features_in()
    with assert_raises():
        _ = p.get_n_features_in()
    with assert_raises():
        _ = n.get_n_features_in()
    # Stateless transform does not record a width, as in sklearn.
    _ = a.transform(x)
    with assert_raises():
        _ = a.get_n_features_in()
    assert_equal(r.fit(x).get_n_features_in(), 3)
    assert_equal(s.fit(x).get_n_features_in(), 3)
    assert_equal(a.fit(x).get_n_features_in(), 3)
    assert_equal(p.fit(x).get_n_features_in(), 3)
    assert_equal(n.fit(x).get_n_features_in(), 3)


def main() raises:
    pipeline_matches_two_stages[DType.float32]()
    pipeline_matches_two_stages[DType.float64]()
    grid_search_matches_manual_refits()
    nystroem_pipeline[DType.float32]()
    nystroem_pipeline[DType.float64]()
    default_stream_in_composition()
    union[DType.float32]()
    union[DType.float64]()
    float32_polynomial_composition()
    counts[DType.float32]()
    counts[DType.float64]()
    print("PASS kernel feature maps in Pipeline/FeatureUnion and GridSearchCV")
