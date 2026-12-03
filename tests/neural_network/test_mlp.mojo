"""Dense public MLP configuration, state and input contracts."""

from numojo import NDArray, NDArrayStrides, Shape, arange, ones, zeros
from std.math import nan
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.utils._random import RandomState
from moxie.base import clone
from moxie.neural_network import MLPClassifier, MLPRegressor


def equal[dtype: DType](left: NDArray[dtype], right: NDArray[dtype]) raises:
    assert_equal(left.shape, right.shape)
    for i in range(left.size):
        assert_equal(left.unsafe_get(i), right.unsafe_get(i))


def classifier() raises:
    var X = arange[DType.float64](12).reshape(Shape(6, 2))
    var y = arange[DType.int32](6)
    var model = MLPClassifier[DType.float64, DType.int32]([3], random_state=17, max_iter=3)
    var defaults = MLPClassifier().get_params()
    assert_equal(defaults.hidden_layer_sizes[0], 100)
    assert_equal(defaults.solver, "adam")
    assert_false(defaults.random_state)
    assert_false(defaults.batch_size)
    with assert_raises(
        contains="NotFittedError: This MLPClassifier instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator."
    ):
        _ = model.predict_proba(X)
    with assert_raises(contains="NotFittedError"):
        _ = model.coefs_()
    with assert_raises(contains="NotFittedError"):
        _ = model.classes_()
    with assert_raises(contains="explicit mutable RNG context"):
        var unseeded = MLPClassifier()
        _ = unseeded.fit(X, y.astype[DType.int64]())

    var expected = model.fit(X, y).predict_proba(X)
    assert_true(model.__sklearn_is_fitted__())
    assert_equal(model.get_n_features_in(), 2)
    assert_equal(model.n_layers_(), 3)
    assert_equal(model.n_outputs_(), 6)
    assert_equal(model.out_activation_(), "softmax")
    var classes = model.classes_()
    assert_equal(classes.unsafe_get(5), Int32(5))
    classes.unsafe_set(5, Int32(99))
    assert_equal(model.classes_().unsafe_get(5), Int32(5))
    _ = model.fit(X, y)
    equal(expected, model.predict_proba(X))

    var widths = Optional[List[Int]]([4, 2])
    var automatic = Optional[Optional[Int]](Optional[Int]())
    _ = model.set_params(
        hidden_layer_sizes=widths, batch_size=Optional[Int](4), shuffle=False,
        random_state=Optional[Int](0), n_iter_no_change=Optional[Int](3),
    )
    widths.value()[0] = 9
    var updated = model.get_params()
    assert_equal(updated.hidden_layer_sizes[0], 4)
    assert_equal(updated.hidden_layer_sizes[1], 2)
    assert_equal(updated.batch_size.value(), 4)
    assert_equal(updated.random_state.value(), 0)
    assert_equal(updated.n_iter_no_change.value(), 3)
    assert_false(updated.shuffle)
    assert_equal(updated.max_iter, 3)
    assert_equal(updated.loss, "log_loss")
    _ = model.set_params(batch_size=automatic, random_state=automatic, n_iter_no_change=automatic)
    updated = model.get_params()
    assert_false(updated.batch_size)
    assert_false(updated.random_state)
    assert_false(updated.n_iter_no_change)
    equal(expected, model.set_params().predict_proba(X))
    equal(model.classes_(), y)
    assert_equal(len(model.fit_warnings), 1)
    assert_equal(model.n_layers_(), 3)

    # Restore the original seed for the later fit error checks.
    _ = model.set_params(random_state=Optional[Int](17))

    var copied = model.copy()
    var coefs = model.coefs_()
    coefs[0].unsafe_set(0, 12345.0)
    equal(expected, model.predict_proba(X))
    var changed = clone(model)
    assert_false(changed.__sklearn_is_fitted__())
    assert_equal(len(changed.fit_warnings), 0)
    var params = changed.get_params()
    params.hidden_layer_sizes = []
    params.max_iter = 1
    params.batch_size = 100
    _ = changed.set_params(params).fit(X, y)
    assert_equal(len(changed.fit_warnings), 2)
    assert_equal(changed.fit_warnings[0].category, "UserWarning")
    assert_equal(changed.fit_warnings[1].category, "ConvergenceWarning")
    assert_equal(changed.n_layers_(), 2)
    assert_equal(model.n_layers_(), 3)

    var warm = MLPClassifier[DType.float64, DType.int32](
        [3], warm_start=True, max_iter=1, shuffle=False,
    )
    var rng = RandomState(17)
    _ = warm.fit(X, y, rng)
    var probe = rng.copy()
    var warm_prediction = warm.predict_proba(X)
    with assert_raises(contains="same classes"):
        _ = warm.fit(X, zeros[DType.int32](Shape(6)), rng)
    equal(warm_prediction, warm.predict_proba(X))
    equal(warm.classes_(), y)
    assert_equal(len(warm.fit_warnings), 1)
    _ = warm.fit(X, y, rng)
    assert_equal(warm.t_(), 12)
    assert_equal(rng.next_uint32(), probe.next_uint32())
    var fresh = clone(warm)
    assert_true(fresh.get_params().warm_start)
    assert_false(fresh.__sklearn_is_fitted__())

    with assert_raises(contains="vector or one column"):
        _ = model.fit(X, zeros[DType.int32](Shape(6, 1, 2)))
    with assert_raises(
        contains="ValueError: Found input variables with inconsistent numbers of samples: [6, 5]"
    ):
        _ = model.fit(X, zeros[DType.int32](Shape(5)))
    with assert_raises(
        contains="ValueError: X has 3 features, but MLPClassifier is expecting 2 features as input."
    ):
        _ = model.predict(zeros[DType.float64](Shape(6, 3)))
    with assert_raises(contains="sample weights"):
        _ = model.fit(X, y, sample_weight=zeros[DType.float64](Shape(6)))
    with assert_raises(contains="finite matrix"):
        var invalid = X.copy()
        invalid.unsafe_set(0, nan[DType.float64]())
        _ = model.fit(invalid, y)
    equal(expected, model.predict_proba(X))
    equal(expected, copied.predict_proba(X))
    assert_equal(len(model.fit_warnings), 1)


def regressor[dtype: DType]() raises:
    # The reversed strided view and its compact copy give identical seeded fits.
    var source = arange[dtype](32).reshape(Shape(8, 4))
    var X = source.view_with_layout(Shape(6, 2), NDArrayStrides(-4, 2), 24)
    var dense = X.contiguous()
    var target_source = arange[dtype](12)
    var y = target_source.view_with_layout(Shape(6), NDArrayStrides(2), 1)
    var target = y.contiguous()
    var weights_source = ones[dtype](Shape(12))
    var weights = weights_source.view_with_layout(Shape(6), NDArrayStrides(-2), 10)
    var first = MLPRegressor[dtype](solver="lbfgs", hidden_layer_sizes=[2], max_iter=2)
    var second = MLPRegressor[dtype](solver="lbfgs", hidden_layer_sizes=[2], max_iter=2, random_state=23)
    var rng = RandomState(23)
    _ = first.fit(X, y, rng, sample_weight=weights)
    _ = second.fit(dense, target, sample_weight=weights.contiguous())
    equal(first.predict(X), second.predict(dense))
    equal(first.coefs_[DType.float64]()[0], second.coefs_[DType.float64]()[0])
    assert_equal(first.parameter_dtype(), DType.float64)
    assert_false(first.loss_curve_())
    assert_false(first.best_loss_())
    assert_equal(first.t_(), 0)
    assert_equal(first.predict(X).ndim, 1)
    assert_equal(first.score(X, y), second.score(dense, target))

    comptime if dtype == DType.float32:
        with assert_raises(contains="requested dtype"):
            _ = first.coefs_()
    with assert_raises(contains="same output width"):
        _ = first.score(X, zeros[dtype](Shape(6, 2)))
    with assert_raises(contains="Poisson targets must be nonnegative"):
        var poisson = MLPRegressor[dtype](loss="poisson", random_state=0)
        _ = poisson.fit(X, target - 2)
    with assert_raises(contains="validation set is too small"):
        var stopping = MLPRegressor[dtype](early_stopping=True, random_state=0)
        _ = stopping.fit(X, target)
    var warm = MLPRegressor[dtype](warm_start=True, random_state=0, max_iter=1)
    _ = warm.fit(X, target)
    var warm_copy = warm.copy()
    with assert_raises(contains="input width"):
        _ = warm.fit(zeros[dtype](Shape(6, 1)), target)
    assert_equal(warm.t_(), 6)
    _ = warm.fit(X, target)
    assert_equal(warm.t_(), 12)
    assert_equal(warm_copy.t_(), 6)
    assert_equal(warm.n_iter_(), 1)

    var warm_params = warm.get_params()
    warm_params.solver = "lbfgs"
    _ = warm.set_params(warm_params).fit(X, target)
    assert_equal(warm.parameter_dtype(), DType.float64)
    assert_equal(warm.t_(), 12)
    var history = warm.loss_curve_()
    assert_equal(len(history.value()), 2)
    warm_params.solver = "sgd"
    _ = warm.set_params(warm_params).fit(X, target)
    assert_equal(warm.parameter_dtype(), dtype)
    assert_equal(warm.t_(), 18)
    history = warm.loss_curve_()
    assert_equal(len(history.value()), 3)

    var lbfgs_first = clone(warm)
    warm_params.solver = "lbfgs"
    _ = lbfgs_first.set_params(warm_params).fit(X, target)
    warm_params.solver = "adam"
    _ = lbfgs_first.set_params(warm_params).fit(X, target)
    assert_equal(lbfgs_first.parameter_dtype(), dtype)
    assert_equal(lbfgs_first.t_(), 6)

    var constant = MLPRegressor[dtype](
        hidden_layer_sizes=[], solver="sgd", max_iter=1, random_state=0,
    )
    _ = constant.fit(dense, target)
    assert_equal(constant.score(dense, ones[dtype](Shape(6))), 0.0)
    var initial_prediction = constant.predict(dense)
    equal(initial_prediction, constant.set_params(loss="poisson").predict(dense))
    assert_equal(constant.out_activation_(), "identity")
    var poisson_config = clone(constant)
    assert_false(poisson_config.__sklearn_is_fitted__())
    assert_equal(poisson_config.get_params().loss, "poisson")
    _ = constant.set_params(max_iter=2).fit(dense, target)
    assert_equal(constant.out_activation_(), "exp")
    assert_equal(constant.n_iter_(), 2)
    var poisson_prediction = constant.predict(dense)
    _ = constant.set_params(loss="invalid")
    with assert_raises(contains="loss must be"):
        _ = constant.fit(dense, target)
    equal(poisson_prediction, constant.predict(dense))


def early_stopping() raises:
    var X = arange[DType.float64](16).reshape(Shape(8, 2))
    var y = zeros[DType.int64](Shape(8))
    var model = MLPClassifier(
        [3], early_stopping=True, validation_fraction=0.25,
        max_iter=2, random_state=17, warm_start=True,
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.validation_scores_()
    _ = model.fit(X, y)
    assert_equal(model.t_(), 12)
    assert_false(model.best_loss_())
    assert_equal(model.best_validation_score_().value(), 1.0)
    var scores = model.validation_scores_()
    assert_equal(len(scores.value()), 2)
    scores.value().append(-1.0)
    var saved = model.copy()
    _ = model.fit(X, y)
    assert_equal(model.t_(), 24)
    scores = model.validation_scores_()
    assert_equal(len(scores.value()), 4)
    scores = saved.validation_scores_()
    assert_equal(len(scores.value()), 2)
    var saved_coefs = saved.coefs_()
    var current_coefs = model.coefs_()
    for layer in range(len(saved_coefs)):
        equal(saved_coefs[layer], current_coefs[layer])

    _ = model.set_params(validation_fraction=0.1)
    with assert_raises(contains="validation set is too small"):
        _ = model.fit(X, y)
    assert_equal(model.t_(), 24)

    _ = model.set_params(early_stopping=False).fit(X, y)
    assert_false(model.validation_scores_())
    assert_false(model.best_validation_score_())
    assert_true(model.best_loss_())

    var lbfgs = MLPClassifier(
        [3], solver="lbfgs", random_state=17, max_iter=1, early_stopping=True,
    )
    _ = lbfgs.fit(X, y)
    assert_false(lbfgs.validation_scores_())
    assert_false(lbfgs.best_validation_score_())
    assert_false(lbfgs.best_loss_())


def multilabel() raises:
    var X = arange[DType.float64](12).reshape(Shape(6, 2))
    var backing = zeros[DType.int32](Shape(6, 4))
    for row in range(6):
        backing.unsafe_set(row * 4 + 3, Int32(row % 2))
        backing.unsafe_set(row * 4 + 1, Int32(row % 3 == 0))
    var y = backing.view_with_layout(Shape(6, 2), NDArrayStrides(4, -2), 3)
    var model = MLPClassifier[DType.float64, DType.int32](
        [3], random_state=17, max_iter=3, solver="sgd",
    )
    var domain = arange[DType.int32](2)
    with assert_raises(contains="classes must be provided"):
        _ = model.partial_fit(X, y)
    with assert_raises(contains="classes must match the indicator columns"):
        _ = model.partial_fit(X, y, classes=arange[DType.int32](3))
    var wrong_domain = domain.copy()
    wrong_domain.unsafe_set(1, 2)
    with assert_raises(contains="classes must match the indicator columns"):
        _ = model.partial_fit(X, y, classes=wrong_domain.copy())
    assert_false(model.__sklearn_is_fitted__())
    _ = model.partial_fit(X, y, classes=domain.copy())
    equal(model.classes_(), domain)
    assert_equal(model.n_outputs_(), 2)
    assert_equal(model.out_activation_(), "logistic")
    var prediction = model.predict(X)
    assert_equal(prediction.shape, Shape(6, 2))
    assert_equal(model.predict_proba(X).shape, prediction.shape)
    # A single wrong column makes its whole row incorrect.
    var expected = prediction.copy()
    expected.unsafe_set(0, 1 - expected.unsafe_get(0))
    assert_equal(model.score(X, expected), 5.0 / 6)
    assert_equal(model.score(X, prediction), 1.0)
    expected.unsafe_set(1, -1)
    with assert_raises(contains="indicators must be zero or one"):
        _ = model.score(X, expected)
    with assert_raises(contains="indicator matrix matching the prediction shape"):
        _ = model.score(X, zeros[DType.int32](Shape(6, 1)))
    with assert_raises(contains="indicators must be zero or one"):
        _ = model.fit(X, expected)
    with assert_raises(contains="output shape"):
        _ = model.partial_fit(X, zeros[DType.int32](Shape(6, 3)))
    _ = model.set_params(warm_start=True)
    var single_labels = zeros[DType.int32](Shape(6))
    with assert_raises(contains="target kind differs"):
        _ = model.fit(X, single_labels)
    equal(model.predict(X), prediction)
    assert_false(clone(model).__sklearn_is_fitted__())
    _ = model.set_params(warm_start=False).fit(X, single_labels)
    assert_equal(model.predict(X).shape, Shape(6))
    _ = model.fit(X, y)
    var contiguous = clone(model)
    _ = contiguous.fit(X, y.contiguous())
    equal(model.predict_proba(X), contiguous.predict_proba(X))
    assert_equal(model.score(X, y), model.score(X, y.contiguous()))


def main() raises:
    classifier()
    early_stopping()
    multilabel()
    regressor[DType.float32]()
    regressor[DType.float64]()
    print("PASS dense public MLP validation, cloning, atomic refit, RNG and strided input")
