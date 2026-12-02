from std.math import nan
from std.sys import argv
from std.testing import assert_equal, assert_raises, assert_true

from moxie.utils._random import RandomState
from moxie.linear_model import LinearRegression
from moxie.metrics import PredictionErrorDisplay
from numojo import Item, NDArray, NDArrayStrides, Shape, array


def save(display: PredictionErrorDisplay, output: String, name: String) raises:
    display.figure_.value().savefig(output + "/" + name + ".svg")


def main() raises:
    var output = String(argv()[1])
    var truth = array[DType.float32]([2, 1, 5, 8, 4, 9], [6])
    var prediction = array[DType.float64]([1, 3, 4, 7, 4, 8], [6])
    var display = PredictionErrorDisplay(y_true=truth, y_pred=prediction)
    assert_true(not display.figure_)
    truth[Item(0)] = 99
    assert_equal(display.y_true[Item(0)], 2.0)
    truth[Item(0)] = 2
    display.plot(kind="actual_vs_predicted")
    save(display, output, "actual")
    var snapshot = display.copy()
    display.plot()
    save(display, output, "residual")
    assert_true("Actual values" in snapshot.figure_.value().to_svg())
    with assert_raises():
        display.figure_.value().savefig(output + "/wrong.png")

    var sampled = PredictionErrorDisplay.from_predictions(
        y_true=truth, y_pred=prediction, subsample=4, random_state=7,
    )
    assert_equal(sampled.y_pred.size, 4)
    save(sampled, output, "sampled")

    var rng = RandomState(11)
    var strided = prediction.view_with_layout(Shape(6, 1), NDArrayStrides(-1, 1), offset=5)
    var fraction = PredictionErrorDisplay.from_predictions(
        y_true=truth, y_pred=strided, subsample=0.5, random_state=rng,
        kind="actual_vs_predicted",
    )
    save(fraction, output, "fraction")
    var next = PredictionErrorDisplay.from_predictions(
        y_true=truth, y_pred=strided, subsample=0.5, random_state=rng,
    )
    save(next, output, "next")

    var X = array[DType.float64]([0, 1, 2, 3, 4, 5], [6, 1])
    var linear = LinearRegression()
    with assert_raises():
        _ = PredictionErrorDisplay.from_estimator(linear, X, truth)
    _ = linear.fit(X, truth.astype[DType.float64]())
    var fitted = PredictionErrorDisplay.from_estimator(linear, X, truth, subsample=None)
    save(fitted, output, "estimator")
    var fitted_sample = PredictionErrorDisplay.from_estimator(
        linear, X, truth, subsample=4, random_state=7,
    )
    save(fitted_sample, output, "estimator_sample")
    var borrowed = RandomState(7)
    var fitted_borrowed = PredictionErrorDisplay.from_estimator(
        linear, X, truth, subsample=4, random_state=borrowed,
    )
    assert_equal(
        fitted_sample.figure_.value().to_svg(), fitted_borrowed.figure_.value().to_svg(),
    )
    assert_equal(borrowed.choice(6, size=1)[Item(0)], 4)

    var single = LinearRegression[DType.float32]()
    var X32 = X.astype[DType.float32]()
    _ = single.fit(X32, truth)
    var fitted32 = PredictionErrorDisplay.from_estimator(single, X32, truth)
    save(fitted32, output, "estimator_float32")

    var no_draws = RandomState(7)
    _ = PredictionErrorDisplay.from_predictions(
        y_true=truth, y_pred=prediction, subsample=None, random_state=no_draws,
    )
    assert_equal(no_draws.choice(6, size=1)[Item(0)], 4)
    var multioutput = NDArray[DType.float64](Shape(6, 2))
    with assert_raises():
        _ = PredictionErrorDisplay.from_predictions(y_true=multioutput, y_pred=prediction)

    var constant = array[DType.int32]([3, 3], [2])
    var flat = PredictionErrorDisplay.from_predictions(y_true=constant, y_pred=constant)
    save(flat, output, "constant")
    var large = array[DType.float64]([-1.7e308, 1.7e308], [2])
    var extreme = PredictionErrorDisplay.from_predictions(
        y_true=large, y_pred=large, kind="actual_vs_predicted",
    )
    save(extreme, output, "extreme")

    var long = NDArray[DType.float64](Shape(1005))
    for row in range(long.size):
        long[Item(row)] = Float64(row)
    var capped = PredictionErrorDisplay.from_predictions(y_true=long, y_pred=long, random_state=7)
    assert_equal(capped.y_true.size, 1000)
    save(capped, output, "default")
    with assert_raises():
        _ = PredictionErrorDisplay.from_predictions(y_true=truth, y_pred=prediction, subsample=0)
    with assert_raises():
        _ = PredictionErrorDisplay.from_predictions(y_true=truth, y_pred=prediction, subsample=1.0)
    with assert_raises():
        _ = PredictionErrorDisplay.from_predictions(y_true=truth, y_pred=prediction, subsample=0.01)
    with assert_raises():
        _ = PredictionErrorDisplay.from_predictions(y_true=truth, y_pred=constant)
    with assert_raises():
        display.plot(kind="unrecognized")
    prediction[Item(0)] = nan[DType.float64]()
    with assert_raises():
        _ = PredictionErrorDisplay.from_predictions(y_true=truth, y_pred=prediction)
