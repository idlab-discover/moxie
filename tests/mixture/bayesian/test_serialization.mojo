from numojo import NDArray, NDArrayStrides, Shape, zeros
from std.math import inf, nan
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.base import clone
from moxie.mixture import BayesianGaussianMixture
from moxie.mixture._gaussian_kernels import dtype_eps
from moxie.mixture_serialization import BayesianGaussianMixtureSchema, GaussianMixtureSchema
from moxie.serialization import ModelArchive, dumps, load_model, loads, save_model


def data[dtype: DType]() raises -> NDArray[dtype]:
    # The empirical covariance prior has rank one. The default ridge makes
    # the posterior covariances positive definite in both tested dtypes.
    var x = zeros[dtype](Shape(8, 2))
    for row in range(8):
        x.unsafe_set(row * 2, Scalar[dtype](row))
    return x^


def same_array[dtype: DType](actual: NDArray[dtype], expected: NDArray[dtype]) raises:
    assert_equal(actual.shape, expected.shape)
    for index in range(actual.size):
        assert_equal(actual.unsafe_get(index), expected.unsafe_get(index))


def unfitted_configuration() raises:
    comptime Schema = BayesianGaussianMixtureSchema[]
    var backing = zeros[DType.float64](Shape(4))
    backing.unsafe_set(3, 1.25)
    backing.unsafe_set(1, -0.75)
    var reversed = backing.view_with_layout(Shape(2), NDArrayStrides(-2), 3)
    var model = BayesianGaussianMixture(
        n_components=-2, covariance_type="pending", tol=-0.25, reg_covar=0.1,
        max_iter=12, n_init=4, init_params="random_from_data",
        weight_concentration_prior_type="pending", weight_concentration_prior=0.03125,
        mean_precision_prior=1.5, mean_prior=reversed^, degrees_of_freedom_prior=3.5,
        covariance_prior=zeros[DType.float64](Shape(1, 0, 2)), warm_start=True,
        verbose=2, verbose_interval=3,
    )
    var path = "builds/mixture-bayesian-unfitted.moxie"
    save_model[Schema](model, path)
    var restored = load_model[Schema](path)
    assert_false(restored.__sklearn_is_fitted__())
    assert_false(Bool(restored.random_state))
    assert_equal(restored.n_components, -2)
    assert_equal(restored.tol, -0.25)
    assert_equal(restored.reg_covar, 0.1)
    assert_equal(restored.max_iter, 12)
    assert_equal(restored.n_init, 4)
    assert_equal(restored.init_params, "random_from_data")
    assert_equal(restored.covariance_type, "pending")
    assert_equal(restored.weight_concentration_prior_type, "pending")
    assert_equal(restored.weight_concentration_prior.or_else(0.0), 0.03125)
    assert_equal(restored.mean_precision_prior.or_else(0.0), 1.5)
    assert_equal(restored.degrees_of_freedom_prior.or_else(0.0), 3.5)
    assert_true(restored.warm_start)
    assert_equal(restored.verbose, 2)
    assert_equal(restored.verbose_interval, 3)
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))
    backing.unsafe_set(3, 99)
    assert_true(Bool(restored.mean_prior))
    ref restored_mean = restored.mean_prior.value()
    assert_equal(restored_mean.unsafe_get(0), 1.25)
    assert_equal(restored_mean.unsafe_get(1), -0.75)
    assert_true(Bool(restored.covariance_prior))
    ref restored_covariance = restored.covariance_prior.value()
    assert_equal(restored_covariance.shape, Shape(1, 0, 2))
    var x = data[DType.float64]()
    with assert_raises(contains="NotFittedError"):
        _ = restored.predict(x)
    with assert_raises(contains="invalid BayesianGaussianMixture parameters"):
        _ = restored.fit(x)

    model.covariance_prior_ = zeros[DType.float64](Shape(0, 0))
    with assert_raises(contains="unfitted BayesianGaussianMixture has learned state"):
        save_model[Schema](model, path)
    assert_equal(
        dumps(Schema.encode(load_model[Schema](path))), dumps(Schema.encode(restored)),
    )

    # This view has no elements and needs no strides in its source layout.
    # Its shape cannot be reconstructed with NuMojo's default C strides.
    comptime large = 2147483647
    var shape = Shape(0, large, large, large)
    model = restored.copy()
    model.covariance_prior = backing.view_with_layout(shape, NDArrayStrides(0, 0, 0, 0), 0)
    with assert_raises(contains="mixture array dimensions overflow"):
        save_model[Schema](model, path)
    assert_equal(
        dumps(Schema.encode(load_model[Schema](path))), dumps(Schema.encode(restored)),
    )

    var archive = Schema.encode(restored)
    replace_array[DType.float64](archive, "covariance_prior", [0, large, large, large], [])
    with assert_raises(contains="mixture array dimensions overflow"):
        _ = Schema.decode(loads(dumps(archive)))
    replace_array[DType.float64](archive, "covariance_prior", [large, large, large, 0], [])
    with assert_raises(contains="mixture array dimensions overflow"):
        _ = Schema.decode(loads(dumps(archive)))


def fitted_round_trips[dtype: DType]() raises:
    comptime Schema = BayesianGaussianMixtureSchema[dtype]
    var x = data[dtype]()
    var path = "builds/mixture-bayesian-fitted-" + String(dtype) + ".moxie"
    var kinds: List[String] = ["full", "tied", "diag", "spherical"]
    var prior_types: List[String] = ["dirichlet_process", "dirichlet_distribution"]
    for kind in kinds:
        for prior_type in prior_types:
            var model = BayesianGaussianMixture[dtype](
                n_components=2, covariance_type=kind, weight_concentration_prior_type=prior_type,
                warm_start=True, max_iter=1, random_state=7,
            )
            _ = model.fit(x)
            var labels = model.predict(x)
            var probabilities = model.predict_proba(x)
            var scores = model.score_samples(x)
            var sample = model.sample(8)
            _ = model.set_params(
                n_components=3, covariance_type="pending", weight_concentration_prior_type="pending",
                weight_concentration_prior=9.0, max_iter=5,
            )
            save_model[Schema](model, path)
            var restored = load_model[Schema](path)
            assert_true(restored.__sklearn_is_fitted__())
            assert_false(clone(restored).__sklearn_is_fitted__())
            assert_equal(restored.random_state.or_else(-1), 7)
            assert_equal(restored.n_components, 3)
            assert_equal(restored.covariance_type, "pending")
            assert_equal(restored.weight_concentration_prior_type, "pending")
            assert_equal(restored.weight_concentration_prior.or_else(0.0), 9.0)
            assert_equal(restored.weight_concentration_prior_, 0.5)
            assert_equal(restored.n_features_in_, 2)
            assert_equal(restored.n_iter_, 1)
            assert_equal(restored.convergence_warning_, model.convergence_warning_)
            assert_true(restored.convergence_warning_ != "")
            assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))

            _ = restored.set_params(n_components=2, covariance_type=kind, weight_concentration_prior_type=prior_type)
            _ = model.set_params(n_components=2, covariance_type=kind, weight_concentration_prior_type=prior_type)
            same_array(restored.predict(x), labels)
            same_array(restored.predict_proba(x), probabilities)
            same_array(restored.score_samples(x), scores)
            assert_equal(restored.score(x), model.score(x))
            var restored_sample = restored.sample(8)
            same_array(restored_sample[0], sample[0])
            same_array(restored_sample[1], sample[1])
            same_array(restored.fit_predict(x), model.fit_predict(x))
            assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))
            var original = model.weight_concentration_[0].unsafe_get(0)
            restored.weight_concentration_[0].unsafe_set(0, 999)
            assert_equal(model.weight_concentration_[0].unsafe_get(0), original)

    var zero_iteration = BayesianGaussianMixture[dtype](
        covariance_type="spherical", max_iter=0, random_state=7,
    )
    _ = zero_iteration.fit(x)
    save_model[Schema](zero_iteration, path)
    var restored = load_model[Schema](path)
    assert_equal(restored.n_iter_, 0)
    assert_equal(restored.lower_bound_, -inf[DType.float64]())
    assert_equal(len(restored.lower_bounds_), 0)
    assert_equal(restored.convergence_warning_, "")
    same_array(restored.predict(x), zero_iteration.predict(x))


def pending_layout_changes() raises:
    comptime Schema = BayesianGaussianMixtureSchema[]
    var x = data[DType.float64]()
    var model = BayesianGaussianMixture(
        n_components=2, covariance_type="spherical", warm_start=True, random_state=7,
        weight_concentration_prior_type="dirichlet_distribution",
    )
    _ = model.fit(x)
    var probabilities = model.predict_proba(x)
    _ = model.set_params(weight_concentration_prior_type="dirichlet_process")
    var restored = Schema.decode(loads(dumps(Schema.encode(model))))
    with assert_raises(contains="weight_concentration_prior_type differs from the fitted"):
        _ = restored.predict_proba(x)
    with assert_raises(contains="weight_concentration_prior_type differs from the fitted"):
        _ = restored.sample()
    with assert_raises(contains="weight_concentration_prior_type differs from the fitted"):
        _ = restored.fit_predict(x)

    _ = restored.set_params(weight_concentration_prior_type="dirichlet_distribution", covariance_type="tied")
    with assert_raises(contains="covariance_type differs from the fitted"):
        _ = restored.score_samples(x)
    with assert_raises(contains="covariance_type differs from the fitted"):
        _ = restored.fit(x)
    _ = restored.set_params(covariance_type="spherical", n_components=3)
    with assert_raises(contains="n_components"):
        _ = restored.score(x)
    with assert_raises(contains="n_components"):
        _ = restored.fit(x)
    _ = restored.set_params(n_components=2)
    same_array(restored.predict_proba(x), probabilities)

    _ = restored.set_params(
        n_components=3, covariance_type="tied", warm_start=False,
        weight_concentration_prior_type="dirichlet_process",
    )
    _ = restored.fit(x)
    assert_equal(restored.predict_proba(x).shape, Shape(8, 3))
    assert_equal(restored.covariances_.shape, Shape(2, 2))
    assert_equal(len(restored.weight_concentration_), 2)
    _ = Schema.encode(restored)


def replace_array[dtype: DType](
    mut archive: ModelArchive, name: String, shape: List[Int], values: List[Scalar[dtype]],
) raises:
    for index in range(len(archive.payloads)):
        if archive.payloads[index].name == name:
            _ = archive.payloads.pop(index)
            archive.add_array[dtype](name, shape, values)
            return
    raise Error("Missing test payload")


def invalid_archives() raises:
    comptime Schema = BayesianGaussianMixtureSchema[]
    var x = data[DType.float64]()
    var model = BayesianGaussianMixture(n_components=2, covariance_type="spherical", max_iter=1, random_state=7)
    _ = model.fit(x)
    var archive = Schema.encode(model)
    with assert_raises(contains="dtype mismatch"):
        _ = BayesianGaussianMixtureSchema[DType.float32].decode(archive)
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = GaussianMixtureSchema[].decode(archive)
    var wrong = archive.copy()
    wrong.schema_version += 1
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = Schema.decode(wrong)
    wrong = archive.copy()
    _ = wrong.manifest.pop()
    with assert_raises(contains="history length"):
        _ = Schema.decode(wrong)
    wrong = archive.copy()
    wrong.manifest.append(0)
    with assert_raises(contains="trailing data"):
        _ = Schema.decode(wrong)
    wrong = archive.copy()
    wrong.payloads.append(wrong.payloads[0].copy())
    with assert_raises(contains="unexpected BayesianGaussianMixture arrays"):
        _ = Schema.decode(wrong)
    wrong = archive.copy()
    replace_array(wrong, "weight_concentration_a", [2], [0.0, 1.0])
    with assert_raises(contains="weight concentration"):
        _ = Schema.decode(wrong)
    wrong = archive.copy()
    replace_array(wrong, "weight_concentration_b", [1, 2], [1.0, 1.0])
    with assert_raises(contains="array rank"):
        _ = Schema.decode(wrong)
    wrong = archive.copy()
    replace_array(wrong, "degrees_of_freedom_", [2], [0.5, 2.5])
    with assert_raises(contains="degrees of freedom"):
        _ = Schema.decode(wrong)
    wrong = archive.copy()
    replace_array(wrong, "covariance_prior_", [1], [-1.0])
    with assert_raises(contains="prior variance"):
        _ = Schema.decode(wrong)
    wrong = archive.copy()
    replace_array(wrong, "mean_prior_", [2], [nan[DType.float64](), 0.0])
    with assert_raises(contains="non-finite mixture mean prior"):
        _ = Schema.decode(wrong)
    wrong = archive.copy()
    replace_array(wrong, "weights_", [2], [0.0, 1.0])
    with assert_raises(contains="weights differ from their concentration"):
        _ = Schema.decode(wrong)
    wrong = archive.copy()
    replace_array(wrong, "precisions_cholesky_", [2], [0.0, 1.0])
    with assert_raises(contains="nonpositive mixture precision diagonal"):
        _ = Schema.decode(wrong)

    var backing = zeros[DType.float64](Shape(3))
    backing.unsafe_set(0, model.weight_concentration_[0].unsafe_get(0))
    backing.unsafe_set(2, model.weight_concentration_[0].unsafe_get(1))
    model.weight_concentration_[0] = backing.view_with_layout(Shape(2), NDArrayStrides(2), 0)
    assert_equal(dumps(Schema.encode(model)), dumps(archive))

    var path = "builds/mixture-bayesian-rejected-save.moxie"
    save_model[Schema](model, path)
    model.precisions_cholesky_.unsafe_set(0, 0.0)
    with assert_raises(contains="nonpositive mixture precision diagonal"):
        save_model[Schema](model, path)
    model = load_model[Schema](path)
    var first_weight = model.weights_.unsafe_get(0)
    model.weights_.unsafe_set(0, 0.0)
    with assert_raises(contains="weights differ from their concentration"):
        save_model[Schema](model, path)
    assert_equal(dumps(Schema.encode(load_model[Schema](path))), dumps(archive))
    model.weights_.unsafe_set(0, first_weight)

    model.convergence_warning_ = "unknown"
    with assert_raises(contains="invalid BayesianGaussianMixture convergence warning"):
        _ = Schema.encode(model)


def small_stick_breaking_weight[dtype: DType]() raises:
    comptime Schema = BayesianGaussianMixtureSchema[dtype]
    var x = zeros[dtype](Shape(8, 2))
    var model = BayesianGaussianMixture[dtype](
        n_components=2, covariance_type="spherical", init_params="kmeans",
        max_iter=0, random_state=7, weight_concentration_prior=1e-16,
    )
    _ = model.fit(x)
    var weight = model.weights_.unsafe_get(1)
    assert_true(weight > 0)
    comptime old_tolerance = 1e-6 if dtype == DType.float32 else 1e-12
    assert_true(Float64(weight) < old_tolerance)
    var archive = Schema.encode(model)
    var path = "builds/mixture-bayesian-small-weight-" + String(dtype) + ".moxie"
    save_model[Schema](model, path)
    same_array(load_model[Schema](path).weights_, model.weights_)

    var invalid_weights: List[Scalar[dtype]] = [0, weight * 2]
    for invalid_weight in invalid_weights:
        model.weights_.unsafe_set(1, invalid_weight)
        with assert_raises(contains="weights differ from their concentration"):
            save_model[Schema](model, path)
        assert_equal(dumps(Schema.encode(load_model[Schema](path))), dumps(archive))

        var malformed = archive.copy()
        var weights: List[Scalar[dtype]] = [model.weights_.unsafe_get(0), invalid_weight]
        replace_array(malformed, "weights_", [2], weights)
        with assert_raises(contains="weights differ from their concentration"):
            _ = Schema.decode(loads(dumps(malformed)))


def matrix_covariance_priors() raises:
    comptime Schema = BayesianGaussianMixtureSchema[]
    var x = data[DType.float64]()
    for row in range(x.shape[0]):
        x.unsafe_set(row * 2 + 1, x.unsafe_get(row * 2))
    var path = "builds/mixture-bayesian-rejected-save.moxie"
    var kinds: List[String] = ["full", "tied"]
    for kind in kinds:
        var model = BayesianGaussianMixture(covariance_type=kind, random_state=7)
        _ = model.fit(x)
        # The empirical prior is singular with a nonzero off-diagonal.
        assert_equal(model.covariance_prior_.unsafe_get(0), model.covariance_prior_.unsafe_get(1))
        assert_true(model.covariance_prior_.unsafe_get(1) > 0)
        save_model[Schema](model, path)
        var archive = Schema.encode(model)
        same_array(load_model[Schema](path).covariance_prior_, model.covariance_prior_)

        # A symmetric matrix with positive diagonals can still have a negative eigenvalue.
        model.covariance_prior_.unsafe_set(1, 2 * model.covariance_prior_.unsafe_get(0))
        model.covariance_prior_.unsafe_set(2, model.covariance_prior_.unsafe_get(1))
        with assert_raises(contains="covariance prior is not positive semidefinite"):
            save_model[Schema](model, path)
        assert_equal(dumps(Schema.encode(load_model[Schema](path))), dumps(archive))

        replace_array(archive, "covariance_prior_", [2, 2], [1.0, 2.0, 2.0, 1.0])
        with assert_raises(contains="covariance prior is not positive semidefinite"):
            _ = Schema.decode(loads(dumps(archive)))


def invalid_stick_breaking_concentrations() raises:
    comptime Schema = BayesianGaussianMixtureSchema[]
    var model = BayesianGaussianMixture(
        n_components=2, covariance_type="diag", random_state=7,
    )
    _ = model.fit(data[DType.float64]())
    var path = "builds/mixture-bayesian-rejected-save.moxie"
    save_model[Schema](model, path)
    var original = Schema.encode(model)

    # Scaling both concentrations at a stick leaves the weights unchanged.
    # Test each invalid posterior independently of the weight check.
    var first_a = model.weight_concentration_[0].unsafe_get(0)
    var first_b = model.weight_concentration_[1].unsafe_get(0)
    var last_a = model.weight_concentration_[0].unsafe_get(1)
    var last_b = model.weight_concentration_[1].unsafe_get(1)
    model.weight_concentration_[0].unsafe_set(0, first_a / 16)
    model.weight_concentration_[1].unsafe_set(0, first_b / 16)
    with assert_raises(contains="first concentration is below one"):
        save_model[Schema](model, path)
    var wrong = original.copy()
    replace_array(wrong, "weight_concentration_a", [2], [first_a / 16, last_a])
    replace_array(wrong, "weight_concentration_b", [2], [first_b / 16, last_b])
    with assert_raises(contains="first concentration is below one"):
        _ = Schema.decode(loads(dumps(wrong)))

    model.weight_concentration_[0].unsafe_set(0, first_a)
    model.weight_concentration_[1].unsafe_set(0, first_b)
    model.weight_concentration_[0].unsafe_set(1, last_a * 32)
    model.weight_concentration_[1].unsafe_set(1, last_b * 32)
    with assert_raises(contains="second concentrations increase"):
        save_model[Schema](model, path)
    wrong = original.copy()
    replace_array(wrong, "weight_concentration_a", [2], [first_a, last_a * 32])
    replace_array(wrong, "weight_concentration_b", [2], [first_b, last_b * 32])
    with assert_raises(contains="second concentrations increase"):
        _ = Schema.decode(loads(dumps(wrong)))

    model = load_model[Schema](path)
    # Scale the first stick while keeping both concentrations positive and
    # the second array decreasing. The posterior tail counts now disagree.
    model.weight_concentration_[0].unsafe_set(0, first_a * 2)
    model.weight_concentration_[1].unsafe_set(0, first_b * 2)
    with assert_raises(contains="stick-breaking tail counts disagree"):
        save_model[Schema](model, path)
    wrong = original.copy()
    replace_array(wrong, "weight_concentration_a", [2], [first_a * 2, last_a])
    replace_array(wrong, "weight_concentration_b", [2], [first_b * 2, last_b])
    with assert_raises(contains="stick-breaking tail counts disagree"):
        _ = Schema.decode(loads(dumps(wrong)))
    assert_equal(dumps(Schema.encode(load_model[Schema](path))), dumps(original))


def posterior_weight_priors() raises:
    comptime Schema = BayesianGaussianMixtureSchema[]
    var x = data[DType.float64]()
    var path = "builds/mixture-bayesian-rejected-save.moxie"
    var prior_types: List[String] = ["dirichlet_process", "dirichlet_distribution"]
    for prior_type in prior_types:
        var process = prior_type == "dirichlet_process"
        var model = BayesianGaussianMixture(
            covariance_type="diag", weight_concentration_prior_type=prior_type,
            weight_concentration_prior=0.5, max_iter=1, random_state=7, warm_start=True,
        )
        _ = model.fit(x)
        assert_equal(model.n_iter_, 1)
        save_model[Schema](model, path)
        var original = Schema.encode(model)

        # With one component either posterior still yields weight one.
        var index = 1 if process else 0
        var name = String("weight_concentration_b") if process else String("weight_concentration_a")
        var invalid = 1.0 if process else 0.25
        var message = (
            String("terminal concentration differs from its prior")
            if process else String("concentration is below its prior")
        )
        model.weight_concentration_[index].unsafe_set(0, invalid)
        with assert_raises(contains=message):
            save_model[Schema](model, path)
        model = load_model[Schema](path)
        assert_equal(dumps(Schema.encode(model)), dumps(original))

        replace_array(original, name, [1], [invalid])
        with assert_raises(contains=message):
            _ = Schema.decode(loads(dumps(original)))

        var concentration = model.weight_concentration_[index].copy()
        _ = model.set_params(weight_concentration_prior=100.0, max_iter=0)
        _ = model.fit(x)
        var restored = Schema.decode(loads(dumps(Schema.encode(model))))
        assert_equal(restored.n_iter_, 0)
        assert_equal(restored.weight_concentration_prior_, 100.0)
        same_array(restored.weight_concentration_[index], concentration)


def posterior_gaussian_priors[dtype: DType]() raises:
    comptime Schema = BayesianGaussianMixtureSchema[dtype]
    var x = data[dtype]()
    var path = "builds/mixture-bayesian-rejected-save.moxie"
    var model = BayesianGaussianMixture[dtype](
        covariance_type="tied", mean_precision_prior=4.0,
        degrees_of_freedom_prior=4.0, max_iter=1, random_state=7, warm_start=True,
    )
    _ = model.fit(x)
    assert_equal(model.n_iter_, 1)
    save_model[Schema](model, path)
    var original = dumps(Schema.encode(model))
    var invalid = Scalar[dtype](2)

    model.mean_precision_.unsafe_set(0, invalid)
    with assert_raises(contains="mean precision is below its prior"):
        save_model[Schema](model, path)
    model = load_model[Schema](path)
    assert_equal(dumps(Schema.encode(model)), original)

    model.degrees_of_freedom_.unsafe_set(0, invalid)
    with assert_raises(contains="degrees of freedom is below its prior"):
        save_model[Schema](model, path)
    model = load_model[Schema](path)
    assert_equal(dumps(Schema.encode(model)), original)

    var names: List[String] = ["mean_precision_", "degrees_of_freedom_"]
    for name in names:
        var archive = loads(original)
        replace_array[dtype](archive, name, [1], [invalid])
        with assert_raises(contains="is below its prior"):
            _ = Schema.decode(loads(dumps(archive)))

    var mean_precision = model.mean_precision_.copy()
    var degrees_of_freedom = model.degrees_of_freedom_.copy()
    _ = model.set_params(
        mean_precision_prior=1_000_000_001.0, degrees_of_freedom_prior=1_000_000_001.0,
        max_iter=0,
    )
    _ = model.fit(x)
    var restored = Schema.decode(loads(dumps(Schema.encode(model))))
    assert_equal(restored.n_iter_, 0)
    assert_equal(restored.mean_precision_prior_, 1_000_000_001.0)
    assert_equal(restored.degrees_of_freedom_prior_, 1_000_000_001.0)
    same_array(restored.mean_precision_, mean_precision)
    same_array(restored.degrees_of_freedom_, degrees_of_freedom)

    _ = model.set_params(max_iter=1)
    _ = model.fit(x)
    comptime if dtype == DType.float32:
        assert_equal(model.mean_precision_.unsafe_get(0), Scalar[dtype](1_000_000_000))
        assert_equal(model.degrees_of_freedom_.unsafe_get(0), Scalar[dtype](1_000_000_000))
    restored = Schema.decode(loads(dumps(Schema.encode(model))))
    same_array(restored.mean_precision_, model.mean_precision_)
    same_array(restored.degrees_of_freedom_, model.degrees_of_freedom_)


def posterior_gaussian_counts[dtype: DType](zero_iteration: Bool = False) raises:
    comptime Schema = BayesianGaussianMixtureSchema[dtype]
    var x = data[dtype]()
    var path = "builds/mixture-bayesian-rejected-save.moxie"
    var kinds: List[String] = ["full", "tied", "diag", "spherical"]
    for kind in kinds:
        var model = BayesianGaussianMixture[dtype](
            n_components=3, covariance_type=kind, mean_precision_prior=4.0,
            degrees_of_freedom_prior=8.0, max_iter=1, random_state=7, warm_start=True,
        )
        _ = model.fit(x)
        assert_equal(model.n_iter_, 1)
        assert_true(model.mean_precision_.unsafe_get(0) != model.mean_precision_.unsafe_get(1))
        if zero_iteration:
            var previous_precision = model.mean_precision_.copy()
            var previous_dof = model.degrees_of_freedom_.copy()
            _ = model.set_params(mean_precision_prior=10.0, degrees_of_freedom_prior=32.0, max_iter=0)
            _ = model.fit(x)
            assert_equal(model.n_iter_, 0)
            assert_equal(model.mean_precision_prior_, 10.0)
            assert_equal(model.degrees_of_freedom_prior_, 32.0)
            var restored = Schema.decode(loads(dumps(Schema.encode(model))))
            same_array(restored.mean_precision_, previous_precision)
            same_array(restored.degrees_of_freedom_, previous_dof)
            if kind == "tied":
                continue
        save_model[Schema](model, path)
        var original = dumps(Schema.encode(model))
        var dof = model.degrees_of_freedom_.copy()
        dof.unsafe_set(0, dof.unsafe_get(0) + 1)

        model.degrees_of_freedom_ = dof.copy()
        with assert_raises(contains="Gaussian posterior counts disagree"):
            save_model[Schema](model, path)
        assert_equal(dumps(Schema.encode(load_model[Schema](path))), original)

        var archive = loads(original)
        var values = List[Scalar[dtype]](capacity=dof.size)
        for index in range(dof.size):
            values.append(dof.unsafe_get(index))
        replace_array[dtype](archive, "degrees_of_freedom_", [dof.size], values)
        with assert_raises(contains="Gaussian posterior counts disagree"):
            _ = Schema.decode(loads(dumps(archive)))


def zero_iteration_small_posterior_counts[dtype: DType]() raises:
    comptime Schema = BayesianGaussianMixtureSchema[dtype]
    var x = zeros[dtype](Shape(64, 2))
    x.unsafe_set(124, -100)
    x.unsafe_set(126, 100)
    var path = "builds/mixture-bayesian-rejected-save.moxie"
    var model = BayesianGaussianMixture[dtype](
        n_components=3, covariance_type="diag",
        weight_concentration_prior_type="dirichlet_distribution",
        max_iter=1, random_state=7, warm_start=True,
    )
    _ = model.fit(x)
    var fitted_precision = model.mean_precision_.copy()
    var fitted_dof = model.degrees_of_freedom_.copy()
    _ = model.set_params(mean_precision_prior=10.0, degrees_of_freedom_prior=32.0, max_iter=0)
    _ = model.fit(x)
    assert_equal(model.n_iter_, 0)
    save_model[Schema](model, path)
    var original = dumps(Schema.encode(model))
    var restored = load_model[Schema](path)
    same_array(restored.mean_precision_, fitted_precision)
    same_array(restored.degrees_of_freedom_, fitted_dof)
    assert_true(fitted_precision.unsafe_get(0) > 60)
    assert_true(fitted_precision.unsafe_get(1) < 3 and fitted_precision.unsafe_get(2) < 3)

    var adjustment = Scalar[dtype](32 * dtype_eps[dtype]())
    var dof: List[Scalar[dtype]] = [
        fitted_dof.unsafe_get(0), fitted_dof.unsafe_get(1),
        fitted_dof.unsafe_get(2) + adjustment,
    ]
    model.degrees_of_freedom_.unsafe_set(2, dof[2])
    with assert_raises(contains="Gaussian posterior counts disagree"):
        save_model[Schema](model, path)
    assert_equal(dumps(Schema.encode(load_model[Schema](path))), original)
    var archive = loads(original)
    replace_array[dtype](archive, "degrees_of_freedom_", [3], dof)
    with assert_raises(contains="Gaussian posterior counts disagree"):
        _ = Schema.decode(loads(dumps(archive)))

    # Apply the same change to both Gaussian posteriors. They agree with
    # each other again, but the weight concentration still gives the old count.
    var precision: List[Scalar[dtype]] = [
        fitted_precision.unsafe_get(0), fitted_precision.unsafe_get(1),
        fitted_precision.unsafe_get(2) + adjustment,
    ]
    model.mean_precision_.unsafe_set(2, precision[2])
    with assert_raises(contains="weight and Gaussian posterior counts disagree"):
        save_model[Schema](model, path)
    assert_equal(dumps(Schema.encode(load_model[Schema](path))), original)
    replace_array[dtype](archive, "mean_precision_", [3], precision)
    with assert_raises(contains="weight and Gaussian posterior counts disagree"):
        _ = Schema.decode(loads(dumps(archive)))


def posterior_weight_counts[dtype: DType]() raises:
    comptime Schema = BayesianGaussianMixtureSchema[dtype]
    var x = data[dtype]()
    var path = "builds/mixture-bayesian-rejected-save.moxie"
    var prior_types: List[String] = ["dirichlet_process", "dirichlet_distribution"]
    for prior_type in prior_types:
        var model = BayesianGaussianMixture[dtype](
            n_components=3, covariance_type="diag", weight_concentration_prior_type=prior_type,
            weight_concentration_prior=0.5, max_iter=1, random_state=7, warm_start=True,
        )
        _ = model.fit(x)
        assert_equal(model.n_iter_, 1)
        save_model[Schema](model, path)
        var original = dumps(Schema.encode(model))

        # Change both Gaussian posteriors so that their own count check passes.
        model.mean_precision_.unsafe_set(0, model.mean_precision_.unsafe_get(0) + 1)
        model.degrees_of_freedom_.unsafe_set(0, model.degrees_of_freedom_.unsafe_get(0) + 1)
        with assert_raises(contains="weight and Gaussian posterior counts disagree"):
            save_model[Schema](model, path)
        assert_equal(dumps(Schema.encode(load_model[Schema](path))), original)

        var archive = loads(original)
        var mean_precision = List[Scalar[dtype]](capacity=3)
        var degrees_of_freedom = List[Scalar[dtype]](capacity=3)
        for index in range(3):
            mean_precision.append(model.mean_precision_.unsafe_get(index))
            degrees_of_freedom.append(model.degrees_of_freedom_.unsafe_get(index))
        replace_array[dtype](archive, "mean_precision_", [3], mean_precision)
        replace_array[dtype](archive, "degrees_of_freedom_", [3], degrees_of_freedom)
        with assert_raises(contains="weight and Gaussian posterior counts disagree"):
            _ = Schema.decode(loads(dumps(archive)))

        model = load_model[Schema](path)
        _ = model.set_params(
            mean_precision_prior=1_000_000_001.0, weight_concentration_prior=2.0,
            max_iter=0,
        )
        _ = model.fit(x)
        save_model[Schema](model, path)
        var warm_archive = dumps(Schema.encode(model))
        var restored = load_model[Schema](path)
        assert_equal(restored.n_iter_, 0)
        same_array(restored.mean_precision_, model.mean_precision_)
        same_array(restored.weight_concentration_[0], model.weight_concentration_[0])

        # The current priors differ from the priors that produced the arrays.
        # Change both Gaussian posteriors so that the weight comparison is
        # the only count check that fails.
        mean_precision[1] = model.mean_precision_.unsafe_get(1) + 1
        mean_precision[0] = model.mean_precision_.unsafe_get(0)
        degrees_of_freedom[1] = model.degrees_of_freedom_.unsafe_get(1) + 1
        degrees_of_freedom[0] = model.degrees_of_freedom_.unsafe_get(0)
        model.mean_precision_.unsafe_set(1, mean_precision[1])
        model.degrees_of_freedom_.unsafe_set(1, degrees_of_freedom[1])
        with assert_raises(contains="weight and Gaussian posterior counts disagree"):
            save_model[Schema](model, path)
        assert_equal(dumps(Schema.encode(load_model[Schema](path))), warm_archive)
        archive = loads(warm_archive)
        replace_array[dtype](archive, "mean_precision_", [3], mean_precision)
        replace_array[dtype](archive, "degrees_of_freedom_", [3], degrees_of_freedom)
        with assert_raises(contains="weight and Gaussian posterior counts disagree"):
            _ = Schema.decode(loads(dumps(archive)))

        model = restored^
        _ = model.set_params(max_iter=1)
        _ = model.fit(x)
        comptime if dtype == DType.float32:
            assert_equal(model.mean_precision_.unsafe_get(0), Scalar[dtype](1_000_000_000))
        restored = Schema.decode(loads(dumps(Schema.encode(model))))
        same_array(restored.mean_precision_, model.mean_precision_)
        same_array(restored.weight_concentration_[0], model.weight_concentration_[0])

        # Carry the rounded posterior through a warm start with smaller priors.
        _ = model.set_params(mean_precision_prior=1.0, max_iter=0)
        _ = model.fit(x)
        var carried = Schema.decode(loads(dumps(Schema.encode(model))))
        same_array(carried.mean_precision_, restored.mean_precision_)
        same_array(carried.degrees_of_freedom_, restored.degrees_of_freedom_)


def zero_iteration_stick_breaking_gaussian_floors[dtype: DType]() raises:
    comptime Schema = BayesianGaussianMixtureSchema[dtype]
    var x = data[dtype]()
    var path = "builds/mixture-bayesian-rejected-save.moxie"
    var kinds: List[String] = ["diag", "tied"]
    for kind in kinds:
        var model = BayesianGaussianMixture[dtype](
            n_components=1 if kind == "diag" else 2, covariance_type=kind,
            mean_precision_prior=0.0000000001, degrees_of_freedom_prior=1.0000000001,
            max_iter=1, random_state=7, warm_start=True,
        )
        _ = model.fit(x)
        var previous_precision = model.mean_precision_.copy()
        var previous_dof = model.degrees_of_freedom_.copy()
        _ = model.set_params(mean_precision_prior=10.0, degrees_of_freedom_prior=32.0, max_iter=0)
        _ = model.fit(x)
        assert_equal(model.n_iter_, 0)
        save_model[Schema](model, path)
        var original = dumps(Schema.encode(model))
        var restored = load_model[Schema](path)
        same_array(restored.mean_precision_, previous_precision)
        same_array(restored.degrees_of_freedom_, previous_dof)

        # A common shift preserves differences between components but implies
        # a nonpositive old mean-precision prior.
        var precision = List[Scalar[dtype]]()
        for index in range(model.mean_precision_.size):
            var value = model.mean_precision_.unsafe_get(index) - Scalar[dtype](0.25)
            model.mean_precision_.unsafe_set(index, value)
            precision.append(value)
        with assert_raises(contains="mean precision is below the stick-breaking count"):
            save_model[Schema](model, path)
        assert_equal(dumps(Schema.encode(load_model[Schema](path))), original)
        var archive = loads(original)
        replace_array[dtype](archive, "mean_precision_", [len(precision)], precision)
        with assert_raises(contains="mean precision is below the stick-breaking count"):
            _ = Schema.decode(loads(dumps(archive)))

        # The same shift implies a degrees-of-freedom prior below features - 1.
        model = restored^
        var dof = model.degrees_of_freedom_.unsafe_get(0) - Scalar[dtype](0.25)
        model.degrees_of_freedom_.unsafe_set(0, dof)
        with assert_raises(contains="degrees of freedom are below the stick-breaking count"):
            save_model[Schema](model, path)
        assert_equal(dumps(Schema.encode(load_model[Schema](path))), original)
        archive = loads(original)
        replace_array[dtype](archive, "degrees_of_freedom_", [1], [dof])
        with assert_raises(contains="degrees of freedom are below the stick-breaking count"):
            _ = Schema.decode(loads(dumps(archive)))


def zero_iteration_dirichlet_tied_dof_floor[dtype: DType](
    hide_concentration_spread: Bool = False,
) raises:
    comptime Schema = BayesianGaussianMixtureSchema[dtype]
    var x = data[dtype]()
    for row in range(2, x.shape[0]):
        x.unsafe_set(2 * row, x.unsafe_get(2 * row) + 20)
    var path = "builds/mixture-bayesian-rejected-save.moxie"
    var model = BayesianGaussianMixture[dtype](
        n_components=2, covariance_type="tied",
        weight_concentration_prior_type="dirichlet_distribution",
        weight_concentration_prior=1e17 if hide_concentration_spread else 0.5,
        degrees_of_freedom_prior=1.00000001,
        max_iter=1, random_state=7, warm_start=True,
    )
    _ = model.fit(x)
    assert_equal(model.n_iter_, 1)
    var previous_dof = model.degrees_of_freedom_.copy()
    var previous_concentrations = model.weight_concentration_[0].copy()
    _ = model.set_params(weight_concentration_prior=2e8, degrees_of_freedom_prior=32.0, max_iter=0)
    _ = model.fit(x)
    assert_equal(model.n_iter_, 0)
    save_model[Schema](model, path)
    var original = dumps(Schema.encode(model))
    var restored = load_model[Schema](path)
    same_array(restored.degrees_of_freedom_, previous_dof)
    same_array(restored.weight_concentration_[0], previous_concentrations)

    # A spread above three requires an average count above 1.5, so a tied
    # posterior of 2 is impossible. A large prior can erase the weight
    # concentration spread while the mean precision spread remains visible.
    var spread = previous_concentrations.unsafe_get(0) - previous_concentrations.unsafe_get(1)
    var message = String("tied degrees of freedom are below the Dirichlet count bound")
    if hide_concentration_spread:
        assert_equal(spread, 0)
        spread = restored.mean_precision_.unsafe_get(0) - restored.mean_precision_.unsafe_get(1)
        message = "tied degrees of freedom are below the mean precision count bound"
    assert_true(spread > 3 or spread < -3)
    var invalid = Scalar[dtype](2)
    model.degrees_of_freedom_.unsafe_set(0, invalid)
    with assert_raises(contains=message):
        save_model[Schema](model, path)
    assert_equal(dumps(Schema.encode(load_model[Schema](path))), original)
    var archive = loads(original)
    replace_array[dtype](archive, "degrees_of_freedom_", [1], [invalid])
    with assert_raises(contains=message):
        _ = Schema.decode(loads(dumps(archive)))


def zero_iteration_warm_start_concentrations[dtype: DType]() raises:
    comptime Schema = BayesianGaussianMixtureSchema[dtype]
    var x = data[dtype]()
    var model = BayesianGaussianMixture[dtype](
        n_components=3, covariance_type="diag", weight_concentration_prior=0.1,
        max_iter=1, random_state=7, warm_start=True,
    )
    _ = model.fit(x)
    _ = Schema.decode(loads(dumps(Schema.encode(model))))
    var first = model.weight_concentration_[0].copy()
    var second = model.weight_concentration_[1].copy()
    _ = model.set_params(weight_concentration_prior=1e10, max_iter=0)
    _ = model.fit(x)
    var restored = Schema.decode(loads(dumps(Schema.encode(model))))
    assert_equal(restored.n_iter_, 0)
    assert_equal(restored.weight_concentration_prior_, 1e10)
    same_array(restored.weight_concentration_[0], first)
    same_array(restored.weight_concentration_[1], second)

    # Now update the posterior. In Float32, the large prior hides the change
    # between adjacent second concentrations when they round to storage.
    _ = model.set_params(max_iter=1)
    _ = model.fit(x)
    comptime if dtype == DType.float32:
        assert_true(model.weight_concentration_[0].unsafe_get(1) > 1)
        assert_equal(
            model.weight_concentration_[1].unsafe_get(0),
            model.weight_concentration_[1].unsafe_get(1),
        )
    restored = Schema.decode(loads(dumps(Schema.encode(model))))
    same_array(restored.weight_concentration_[0], model.weight_concentration_[0])
    same_array(restored.weight_concentration_[1], model.weight_concentration_[1])


def main() raises:
    unfitted_configuration()
    fitted_round_trips[DType.float32]()
    fitted_round_trips[DType.float64]()
    pending_layout_changes()
    invalid_archives()
    small_stick_breaking_weight[DType.float32]()
    small_stick_breaking_weight[DType.float64]()
    matrix_covariance_priors()
    invalid_stick_breaking_concentrations()
    posterior_weight_priors()
    posterior_gaussian_priors[DType.float32]()
    posterior_gaussian_priors[DType.float64]()
    posterior_gaussian_counts[DType.float32]()
    posterior_gaussian_counts[DType.float64]()
    posterior_gaussian_counts[DType.float32](zero_iteration=True)
    posterior_gaussian_counts[DType.float64](zero_iteration=True)
    zero_iteration_small_posterior_counts[DType.float32]()
    zero_iteration_small_posterior_counts[DType.float64]()
    posterior_weight_counts[DType.float32]()
    posterior_weight_counts[DType.float64]()
    zero_iteration_stick_breaking_gaussian_floors[DType.float32]()
    zero_iteration_stick_breaking_gaussian_floors[DType.float64]()
    zero_iteration_dirichlet_tied_dof_floor[DType.float32]()
    zero_iteration_dirichlet_tied_dof_floor[DType.float64]()
    zero_iteration_dirichlet_tied_dof_floor[DType.float32](hide_concentration_spread=True)
    zero_iteration_dirichlet_tied_dof_floor[DType.float64](hide_concentration_spread=True)
    zero_iteration_warm_start_concentrations[DType.float32]()
    zero_iteration_warm_start_concentrations[DType.float64]()
    print("PASS: BayesianGaussianMixture archive round trips and invalid state")
