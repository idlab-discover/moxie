"""Public BernoulliRBM lifecycle sequences compared by lifecycle_parity.py.

Covers binary data with more hidden than visible units, partial_fit and Gibbs
after fit, an explicit shared RNG context (sklearn's RandomState instance),
verbose training through that context, n_iter=0, set_params then refit and a
negative-stride input view and restoration of owned RNG streams.
"""
from numojo import NDArray, NDArrayStrides, zeros, Shape
from moxie.utils._random import RandomState
from moxie.neural_network import BernoulliRBM
from moxie.neural_network.rbm_serialization import BernoulliRBMSchema
from kernel_dump import emit


def binary[dtype: DType](n: Int, d: Int) raises -> NDArray[dtype]:
    var X = zeros[dtype](Shape(n, d))
    for i in range(n):
        for j in range(d):
            X.unsafe_set(i * d + j, SIMD[dtype, 1](Int((i * 5 + j * 3 + i * j) % 7 < 3)))
    return X^


def state[dtype: DType](model: BernoulliRBM[dtype], X: NDArray[dtype]) raises:
    emit("weights", model.components_)
    emit("hidden_bias", model.intercept_hidden_)
    emit("visible_bias", model.intercept_visible_)
    emit("particles", model.h_samples_)
    emit("transform", model.transform(X))


def check[dtype: DType]() raises:
    var X = binary[dtype](23, 12)
    # Integer seed: fit, score, then partial_fit and Gibbs share one lazily created stream.
    var model = BernoulliRBM[dtype](16, learning_rate=0.05, batch_size=5, n_iter=4, random_state=3)
    _ = model.fit(X)
    state(model, X)
    emit("scores", model.score_samples(X))
    emit("gibbs", model.gibbs(X))
    comptime Schema = BernoulliRBMSchema[dtype]
    model = Schema.decode(Schema.encode(model))
    _ = model.partial_fit(X)
    state(model, X)
    emit("gibbs", model.gibbs(X))
    # Explicit context, the native counterpart of random_state=np.random.RandomState(11).
    var rng = RandomState(11)
    var shared = BernoulliRBM[dtype](6, batch_size=4, n_iter=3)
    _ = shared.fit(X, rng)
    state(shared, X)
    emit("scores", shared.score_samples(X, rng))
    emit("gibbs", shared.gibbs(X, rng))
    emit("scores", shared.score_samples(X, rng))
    _ = shared.partial_fit(X, rng)
    state(shared, X)
    # Verbose training scores through the same context, which changes later draws.
    var noisy_rng = RandomState(5)
    var noisy = BernoulliRBM[dtype](4, batch_size=6, n_iter=2, verbose=1)
    _ = noisy.fit(X, noisy_rng)
    state(noisy, X)
    # n_iter=0 keeps the initial normal draws.
    var idle = BernoulliRBM[dtype](3, n_iter=0, random_state=8)
    _ = idle.fit(X)
    state(idle, X)
    # set_params then refit replaces every learned array.
    _ = model.set_params(n_components=4, learning_rate=0.2, batch_size=7).fit(X)
    state(model, X)
    # Reversed-column view: arbitrary strides read the same logical matrix.
    var view = X.view_with_layout(Shape(23, 12), NDArrayStrides(12, -1), 11)
    var strided = BernoulliRBM[dtype](5, batch_size=10, n_iter=2, random_state=1)
    _ = strided.fit(view)
    state(strided, view)
    emit("scores", strided.score_samples(view))


def check_promoted_input() raises:
    # A fresh incremental fit promotes Float32 batches, including strided views.
    var X = binary[DType.float32](23, 12)
    var reversed = X.view_with_layout(Shape(23, 12), NDArrayStrides(12, -1), 11)
    var offset = X.view_with_layout(Shape(8, 12), NDArrayStrides(12, 1), 48)
    var model = BernoulliRBM[DType.float64](5, batch_size=7, random_state=19)
    _ = model.partial_fit(reversed)
    var query = X.astype[DType.float64]()
    state(model, query)
    comptime Schema = BernoulliRBMSchema[DType.float64]
    model = Schema.decode(Schema.encode(model))
    _ = model.partial_fit(offset)
    state(model, query)
    emit("gibbs", model.gibbs(query))

    var rng = RandomState(19)
    var shared = BernoulliRBM[DType.float64](5, batch_size=7)
    _ = shared.partial_fit(reversed, rng)
    _ = shared.partial_fit(offset, rng)
    state(shared, query)
    print("next_draw", rng.random_sample())

    # Continue from Float32 fit with a step below the Float32 exponent range.
    # The promoted batch product makes the resulting parameter update observable.
    var large = zeros[DType.float32](Shape(2, 1))
    large.unsafe_set(0, 1e34)
    large.unsafe_set(1, 1e34)
    var small_step = BernoulliRBM[DType.float32](
        1, batch_size=2, n_iter=0, random_state=19, learning_rate=1e-50
    )
    _ = small_step.fit(large)
    _ = small_step.partial_fit(large)
    emit("small_step", small_step.intercept_visible_)


def main() raises:
    check[DType.float64]()
    check[DType.float32]()
    check_promoted_input()
