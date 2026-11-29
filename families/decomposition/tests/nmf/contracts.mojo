"""NMF/MiniBatchNMF lifecycle, ownership, invalid settings and dtype contracts."""
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from std.math import abs
from numojo import NDArray, Shape, zeros, NDArrayStrides
from moxie.base import clone
from moxie.decomposition import NMF, MiniBatchNMF, non_negative_factorization
from moxie.decomposition._nmf import NMFComponents, BetaLoss, AlphaH


def counts[dtype: DType](n: Int, p: Int) raises -> NDArray[dtype]:
    var x = zeros[dtype](Shape(n, p))
    for i in range(n):
        for j in range(p): x.unsafe_set(i * p + j, Scalar[dtype](Float64((i * 5 + j * 3) % 7) + Float64(i % 3) * 0.5))
    return x^


def rejects[dtype: DType](var model: NMF[dtype], x: NDArray[dtype], message: String) raises:
    with assert_raises(contains=message):
        model.fit(x)


def check[dtype: DType]() raises:
    var x = counts[dtype](12, 5)
    var model = NMF[dtype](2, random_state=0)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(x)
    var w = model.fit_transform(x)
    assert_equal(w.shape[0], 12)
    assert_equal(w.shape[1], 2)
    assert_equal(model.n_components_, 2)
    assert_true(model.n_iter_ >= 1)
    assert_true(model.reconstruction_err_ >= 0)
    assert_equal(model.get_feature_names_out()[1], "nmf1")
    for i in range(w.size): assert_true(w.unsafe_get(i) >= 0)
    var first = model.components_.value().unsafe_get(0)
    model.fit(x)
    assert_equal(model.components_.value().unsafe_get(0), first)
    x.unsafe_set(0, 50)
    assert_equal(model.components_.value().unsafe_get(0), first)
    x = counts[dtype](12, 5)
    var projected = model.transform(x)
    assert_equal(model.inverse_transform(projected).shape, x.shape)
    var empty = zeros[dtype](Shape(0, 2))
    assert_equal(model.inverse_transform(empty).shape, Shape(0, 5))
    with assert_raises(contains="inverse_transform expects 2 columns"):
        _ = model.inverse_transform(zeros[dtype](Shape(0, 3)))
    with assert_raises(contains="insufficient samples"):
        _ = model.transform(zeros[dtype](Shape(0, 5)))
    var copy = clone(model)
    assert_false(copy.__sklearn_is_fitted__())
    copy.set_params(solver="mu", beta_loss=BetaLoss(String("kullback-leibler")))
    copy.fit(x.view_with_layout(Shape(12, 5), NDArrayStrides(-5, 1), 55))
    assert_true(copy.__sklearn_is_fitted__())
    var auto = NMF[dtype]()
    auto.fit(x)
    assert_equal(auto.n_components_, 5)  # auto -> n_features
    var negative = x.copy()
    negative.unsafe_set(3, -1)
    rejects(NMF[dtype](2), negative, "Negative values")
    rejects(NMF[dtype](0), x, "n_components must be >= 1")
    rejects(NMF[dtype](2, solver="pg"), x, "NMF solver must be")
    rejects(NMF[dtype](2, beta_loss=BetaLoss(String("kullback-leibler"))), x, "does not handle beta_loss")  # cd needs frobenius
    rejects(NMF[dtype](2, solver="mu", beta_loss=BetaLoss(String("itakura-saito"))), x, "beta_loss <= 0")  # zeros with beta <= 0
    rejects(NMF[dtype](2, init=Optional[String]("svd")), x, "init must be one of")
    rejects(NMF[dtype](8, init=Optional[String]("nndsvd")), x, "n_components <= min")  # k > min(n, p)
    rejects(NMF[dtype](2, init=Optional[String]("custom")), x, "requires both W and H")  # custom needs W and H
    rejects(NMF[dtype](2, l1_ratio=2.0), x, "l1_ratio must be")
    rejects(NMF[dtype](2, alpha_W=-1.0), x, "alpha_W must be")
    rejects(NMF[dtype](2, alpha_H=AlphaH(String("other"))), x, "alpha_H must be")
    rejects(NMF[dtype](2, max_iter=0), x, "max_iter must be >= 1")
    with assert_raises(contains="NMF is expecting 5"):
        _ = model.transform(zeros[dtype](Shape(2, 4)))
    var fixed = non_negative_factorization(x, None, model.components_.copy(), NMFComponents(String("auto")), update_H=False)
    assert_equal(fixed.H.shape[0], 2)
    var mb = MiniBatchNMF[dtype](2, batch_size=5, random_state=0)
    var wb = mb.fit_transform(x)
    assert_equal(wb.shape[1], 2)
    assert_true(mb.n_steps_ >= 1)
    assert_equal(mb.inverse_transform(empty).shape, Shape(0, 5))
    with assert_raises(contains="inverse_transform expects 2 columns"):
        _ = mb.inverse_transform(zeros[dtype](Shape(0, 3)))
    with assert_raises(contains="insufficient samples"):
        _ = mb.transform(zeros[dtype](Shape(0, 5)))
    var online = MiniBatchNMF[dtype](2, batch_size=5, random_state=0)
    online.partial_fit(x)
    online.partial_fit(x)
    assert_equal(online.n_steps_, 2)
    with assert_raises(contains="MiniBatchNMF is expecting 5"):
        online.partial_fit(zeros[dtype](Shape(3, 4)))
    assert_equal(online.transform(x).shape[1], 2)
    # sklearn's partial_fit, unlike fit, accepts zeros under beta_loss <= 0.
    var with_zero = x.copy()
    with_zero.unsafe_set(0, 0)
    var itakura = MiniBatchNMF[dtype](2, beta_loss=BetaLoss(String("itakura-saito")), batch_size=5, random_state=0)
    itakura.partial_fit(with_zero)
    assert_equal(itakura.n_steps_, 1)
    var itakura_fit = MiniBatchNMF[dtype](2, beta_loss=BetaLoss(String("itakura-saito")), random_state=0)
    with assert_raises(contains="beta_loss <= 0"):
        itakura_fit.fit(with_zero)
    var negative_batch = x.copy()
    negative_batch.unsafe_set(0, -1)
    var online_negative = MiniBatchNMF[dtype](2, random_state=0)
    with assert_raises(contains="Negative values"):
        online_negative.partial_fit(negative_batch)
    var bad = MiniBatchNMF[dtype](2, batch_size=0)
    with assert_raises(contains="batch_size must be >= 1"):
        bad.fit(x)


def check_warning_lifecycle[dtype: DType]() raises:
    var x = counts[dtype](12, 5)
    var model = NMF[dtype](2, max_iter=1, random_state=0)
    assert_equal(len(model.fit_warnings), 0)
    _ = model.fit(x)
    assert_equal(len(model.fit_warnings), 1)
    assert_equal(model.fit_warnings[0].category, "ConvergenceWarning")
    assert_equal(len(clone(model).fit_warnings), 0)
    _ = model.transform(x)
    assert_equal(len(model.fit_warnings), 1)
    _ = model.set_params(tol=0.0)
    with assert_raises(contains="ValueError"):
        _ = model.fit(zeros[dtype](Shape(0, 5)))
    assert_equal(len(model.fit_warnings), 1)
    _ = model.fit(x)
    assert_equal(model.n_iter_, 1)
    assert_equal(len(model.fit_warnings), 0)

    var online = MiniBatchNMF[dtype](2, max_iter=1, random_state=0)
    assert_equal(len(online.fit_warnings), 0)
    _ = online.fit(x)
    assert_equal(len(online.fit_warnings), 1)
    assert_equal(online.fit_warnings[0].category, "ConvergenceWarning")
    assert_equal(len(clone(online).fit_warnings), 0)
    _ = online.transform(x)
    assert_equal(len(online.fit_warnings), 1)
    _ = online.partial_fit(x)
    assert_equal(len(online.fit_warnings), 0)


def check_minibatch_snapshot[dtype: DType]() raises:
    var x = counts[dtype](12, 5)
    var model = MiniBatchNMF[dtype](2, batch_size=5, random_state=0)
    _ = model.partial_fit(x)
    var snapshot = model.copy()
    var next_batch = x.copy()
    next_batch.unsafe_set(0, 8)
    _ = snapshot.partial_fit(next_batch)
    assert_equal(model.n_steps_, 1)
    assert_equal(snapshot.n_steps_, 2)

    # The two fitted copies resume from the same independent accumulators.
    _ = model.partial_fit(next_batch)
    ref original = model.components_.value()
    ref copied = snapshot.components_.value()
    assert_equal(original.shape, copied.shape)
    for i in range(original.size):
        assert_equal(original.unsafe_get(i), copied.unsafe_get(i))

    var copied_view = copied.view()
    var original_value = original.unsafe_get(0)
    copied_view.unsafe_set(0, Scalar[dtype](100))
    assert_equal(original.unsafe_get(0), original_value)
    assert_equal(copied.unsafe_get(0), Scalar[dtype](100))
    assert_false(clone(snapshot).__sklearn_is_fitted__())


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_warning_lifecycle[DType.float32]()
    check_warning_lifecycle[DType.float64]()
    check_minibatch_snapshot[DType.float32]()
    check_minibatch_snapshot[DType.float64]()
    print("PASS: NMF contracts in Float32 and Float64")
