"""Exercise dense regression metrics and emit results for the pinned oracle."""
from std.math import inf, nan
from std.testing import assert_equal, assert_raises

from moxie.metrics import d2_absolute_error_score, d2_absolute_error_score_raw
from moxie.metrics import d2_pinball_score, d2_pinball_score_raw
from moxie.metrics import explained_variance_score, explained_variance_score_raw
from moxie.metrics import max_error, mean_absolute_error, mean_absolute_error_raw
from moxie.metrics import mean_absolute_percentage_error, mean_absolute_percentage_error_raw
from moxie.metrics import mean_gamma_deviance, mean_poisson_deviance
from moxie.metrics import d2_tweedie_score, mean_tweedie_deviance
from moxie.metrics import mean_pinball_loss, mean_pinball_loss_raw
from moxie.metrics import mean_squared_error, mean_squared_error_raw
from moxie.metrics import mean_squared_log_error, mean_squared_log_error_raw
from moxie.metrics import median_absolute_error, median_absolute_error_raw
from moxie.metrics import r2_score, r2_score_raw, root_mean_squared_error
from moxie.metrics import root_mean_squared_error_raw
from moxie.metrics import root_mean_squared_log_error, root_mean_squared_log_error_raw
from numojo import NDArray, Shape
from numojo.core.layout.ndstrides import NDArrayStrides

comptime Dense = NDArray[DType.float64]
comptime Weights = Optional[Dense]


def array[dtype: DType = DType.float64](
    values: List[Scalar[dtype]], shape: Shape
) raises -> NDArray[dtype]:
    var result = NDArray[dtype](shape)
    assert_equal(result.size, len(values))
    for i in range(len(values)):
        result.unsafe_set(i, values[i])
    return result^


def raw_line(name: String, scores: Dense, columns: Int) raises:
    assert_equal(scores.ndim, 1)
    assert_equal(scores.shape[0], columns)
    var line = name.copy()
    for column in range(columns):
        line += String(" ", scores.unsafe_get(column))
    print(line)


def scores[actual_dtype: DType, predicted_dtype: DType](
    name: String, truth: NDArray[actual_dtype], pred: NDArray[predicted_dtype],
    weights: Weights = None, outputs: Weights = None, force_finite: Bool = True,
) raises:
    var columns = truth.shape[1] if truth.ndim == 2 else 1
    print(
        String(name, "_aggregate"),
        mean_absolute_error(truth, pred, sample_weight=weights, output_weight=outputs),
        median_absolute_error(truth, pred, sample_weight=weights, output_weight=outputs),
        mean_squared_error(truth, pred, sample_weight=weights, output_weight=outputs),
        root_mean_squared_error(truth, pred, sample_weight=weights, output_weight=outputs),
        r2_score(truth, pred, sample_weight=weights, output_weight=outputs, force_finite=force_finite),
        explained_variance_score(
            truth, pred, sample_weight=weights, output_weight=outputs, force_finite=force_finite,
        ),
    )
    raw_line(String(name, "_mae"), mean_absolute_error_raw(truth, pred, sample_weight=weights), columns)
    raw_line(String(name, "_median"), median_absolute_error_raw(truth, pred, sample_weight=weights), columns)
    raw_line(String(name, "_mse"), mean_squared_error_raw(truth, pred, sample_weight=weights), columns)
    raw_line(String(name, "_rmse"), root_mean_squared_error_raw(truth, pred, sample_weight=weights), columns)
    raw_line(String(name, "_r2"), r2_score_raw(truth, pred, sample_weight=weights, force_finite=force_finite), columns)
    raw_line(
        String(name, "_ev"),
        explained_variance_score_raw(truth, pred, sample_weight=weights, force_finite=force_finite),
        columns,
    )
    if columns == 1:
        print(String(name, "_max"), max_error(truth, pred))
    else:
        print(
            String(name, "_variance"),
            r2_score(truth, pred, sample_weight=weights, multioutput="variance_weighted", force_finite=force_finite),
            explained_variance_score(
                truth, pred, sample_weight=weights, multioutput="variance_weighted", force_finite=force_finite,
            ),
        )


def invalid(vec: Dense, matrix: Dense) raises:
    var wrong_rows = array([0.0, 1.0], Shape(2))
    var bad_rank = array([0.0, 1.0, 2.0, 3.0], Shape(4, 1, 1))
    var bad_value = array([0.0, 1.0, 2.0, nan[DType.float64]()], Shape(4))
    var bad_weight = array([0.0, 1.0, 2.0, inf[DType.float64]()], Shape(4))
    var column_weight = array([0.0, 1.0, 2.0, 3.0], Shape(4, 1))
    var zero_weight = array([0.0, 0.0, 0.0, 0.0], Shape(4))
    var cancel_weight = array([1.0, -1.0, 0.0, 0.0], Shape(4))
    var cancel_output = array([1.0, -1.0], Shape(2))
    var empty = Dense(Shape(0))
    var no_columns = Dense(Shape(4, 0))

    with assert_raises(contains="ValueError"):
        _ = mean_absolute_error(vec, wrong_rows)
    with assert_raises(contains="ValueError"):
        _ = mean_squared_error(vec, bad_rank)
    with assert_raises(contains="ValueError"):
        _ = r2_score(vec, matrix)
    with assert_raises(contains="ValueError"):
        _ = explained_variance_score(vec, bad_value)
    with assert_raises(contains="ValueError"):
        _ = max_error(matrix, matrix)
    with assert_raises(contains="ValueError"):
        _ = median_absolute_error(empty, empty)
    with assert_raises(contains="ValueError"):
        _ = mean_absolute_error(no_columns, no_columns)
    with assert_raises(contains="ValueError"):
        _ = mean_absolute_error(vec, vec, sample_weight=wrong_rows.view())
    with assert_raises(contains="ValueError"):
        _ = mean_absolute_error(vec, vec, sample_weight=bad_weight^)
    with assert_raises(contains="ValueError"):
        _ = mean_absolute_error(vec, vec, sample_weight=column_weight^)
    with assert_raises(contains="ValueError"):
        _ = median_absolute_error(vec, vec, sample_weight=zero_weight^)
    with assert_raises(contains="ZeroDivisionError"):
        _ = mean_absolute_error(vec, vec, sample_weight=cancel_weight^)
    with assert_raises(contains="ValueError"):
        _ = mean_absolute_error(vec, vec, output_weight=wrong_rows.view())
    with assert_raises(contains="ValueError"):
        _ = mean_absolute_error(matrix, matrix, output_weight=vec.copy())
    with assert_raises(contains="ZeroDivisionError"):
        _ = mean_squared_error(matrix, matrix, output_weight=cancel_output^)
    with assert_raises(contains="ValueError"):
        _ = r2_score(matrix, matrix, multioutput="invalid")
    with assert_raises(contains="ValueError"):
        _ = r2_score(
            matrix, matrix, multioutput="variance_weighted", output_weight=array([1.0, 1.0], Shape(2)),
        )


def additional_losses() raises:
    var targets = array([-0.5, 2.0, 1.0, 6.0, 3.0, 18.0, 4.0, 10.0], Shape(4, 2))
    var truth = targets.view_with_layout(Shape(4, 2), NDArrayStrides(-2, -1), 7)
    var pred = array[DType.float32]([9, 2, 20, 6, 3, 1, 0, -0.25], Shape(4, 2))
    var weights = array([0.0, 1.0, 0.0, 1.0], Shape(4))
    var output = array([0.25, 0.75], Shape(2))
    print(
        "mixed_loss_aggregate",
        d2_absolute_error_score(truth, pred, sample_weight=weights.view(), output_weight=output.view()),
        mean_absolute_percentage_error(truth, pred, sample_weight=weights.view(), output_weight=output.view()),
        mean_squared_log_error(truth, pred, sample_weight=weights.view(), output_weight=output.view()),
        root_mean_squared_log_error(truth, pred, sample_weight=weights.view(), output_weight=output.view()),
    )
    raw_line("mixed_loss_d2", d2_absolute_error_score_raw(truth, pred, sample_weight=weights.view()), 2)
    raw_line("mixed_loss_mape", mean_absolute_percentage_error_raw(truth, pred, sample_weight=weights.view()), 2)
    raw_line("mixed_loss_msle", mean_squared_log_error_raw(truth, pred, sample_weight=weights.view()), 2)
    raw_line("mixed_loss_rmsle", root_mean_squared_log_error_raw(truth, pred, sample_weight=weights.view()), 2)

    var small = array([1e-20, -1e-20], Shape(2))
    var zeros = array([0.0, 0.0], Shape(2))
    print("loss_tiny_msle_scaled", mean_squared_log_error(small, zeros) / 1e-40)
    var counts = array[DType.int64]([2, 0, 1, 4], Shape(4))
    var positive = array([2.0, 0.5, 1.0, 4.0], Shape(4))
    var rates = array([0.5, 0.5, 2.0, 2.0], Shape(4, 1))
    print("loss_mape_zero", mean_absolute_percentage_error(counts, rates))
    print("loss_poisson", mean_poisson_deviance(counts, rates))
    print("loss_gamma", mean_gamma_deviance(positive, rates, sample_weight=weights.view()))
    print("loss_d2_constant", d2_absolute_error_score(zeros, zeros), d2_absolute_error_score(zeros, small))
    var singleton = array([1.0, 2.0], Shape(1, 2))
    print("loss_d2_singleton", d2_absolute_error_score(singleton, singleton))
    raw_line("loss_d2_singleton_raw", d2_absolute_error_score_raw(singleton, singleton), 2)

    var minus_one = array([-1.0, 0.0], Shape(2))
    var unit = array([1.0, 1.0], Shape(2))
    with assert_raises(contains="greater than -1"):
        _ = mean_squared_log_error(minus_one, zeros)
    with assert_raises(contains="greater than -1"):
        _ = root_mean_squared_log_error(zeros, minus_one)
    with assert_raises(contains="nonnegative y_true"):
        _ = mean_poisson_deviance(minus_one, unit)
    with assert_raises(contains="positive y_pred"):
        _ = mean_poisson_deviance(zeros, zeros)
    with assert_raises(contains="positive y_true and y_pred"):
        _ = mean_gamma_deviance(zeros, unit)
    with assert_raises(contains="positive y_true and y_pred"):
        _ = mean_gamma_deviance(unit, zeros)
    with assert_raises(contains="single output"):
        _ = mean_poisson_deviance(targets, targets)
    with assert_raises(contains="single output"):
        _ = mean_gamma_deviance(targets, targets)
    with assert_raises(contains="ZeroDivisionError"):
        _ = d2_absolute_error_score(unit, zeros, sample_weight=array([1.0, -1.0], Shape(2)))


def pinball_cases() raises:
    var backing = array([2.0, 0.0, 2.0, 2.0, 5.0, 4.0, 8.0, 8.0], Shape(4, 2))
    var truth = backing.view_with_layout(Shape(4, 2), NDArrayStrides(-2, -1), 7)
    var pred = array[DType.float32]([3.0, 4.0, 9.0, 2.0, 1.0, 5.0, -1.0, 4.0], Shape(4, 2))
    var weight_backing = array([0.0, 1.0, 0.0, 3.0], Shape(4))
    var weights = weight_backing.view_with_layout(Shape(4), NDArrayStrides(-1), 3)
    var outputs = array([0.25, 0.75], Shape(2))
    var levels: List[Float64] = [0.0, 0.25, 0.5, 0.6, 0.75, 1.0]
    for i in range(len(levels)):
        var alpha = levels[i]
        print(
            String("mixed_pinball_", i),
            mean_pinball_loss(truth, pred, sample_weight=weights.view(), alpha=alpha, output_weight=outputs.view()),
            d2_pinball_score(truth, pred, sample_weight=weights.view(), alpha=alpha, output_weight=outputs.view()),
            mean_pinball_loss(truth, pred, alpha=alpha),
            d2_pinball_score(truth, pred, alpha=alpha),
        )
        raw_line(
            String("mixed_pinball_loss_raw_", i),
            mean_pinball_loss_raw(truth, pred, sample_weight=weights.view(), alpha=alpha),
            2,
        )
        raw_line(
            String("mixed_pinball_d2_raw_", i),
            d2_pinball_score_raw(truth, pred, sample_weight=weights.view(), alpha=alpha),
            2,
        )
    var constant = array([2.0, 2.0], Shape(2))
    var shifted = array([1.0, 4.0], Shape(2))
    var signed_truth = array([0.0, 2.0, 4.0, 8.0], Shape(4))
    var signed_pred = array([3.0, 1.0, 2.0, 7.0], Shape(4))
    var signed = array([-1.0, 2.0, 1.0, 3.0], Shape(4))
    var singleton = array([1.0, 2.0], Shape(1, 2))
    print(
        "pinball_defaults",
        mean_pinball_loss(signed_truth, signed_pred),
        d2_pinball_score(signed_truth, signed_pred),
        d2_absolute_error_score(signed_truth, signed_pred),
        mean_pinball_loss(signed_truth, signed_pred, sample_weight=signed.view(), alpha=0.4),
        d2_pinball_score(signed_truth, signed_pred, sample_weight=signed.view(), alpha=0.4),
        d2_pinball_score(constant, constant, alpha=0.9),
        d2_pinball_score(constant, shifted, alpha=0.9),
    )
    raw_line("pinball_singleton_raw", d2_pinball_score_raw(singleton, singleton, alpha=0.2), 2)

    for alpha in [-0.1, 1.1, nan[DType.float64](), inf[DType.float64]()]:
        with assert_raises(contains="ValueError"):
            _ = mean_pinball_loss(constant, shifted, alpha=alpha)
        with assert_raises(contains="ValueError"):
            _ = d2_pinball_score(constant, shifted, alpha=alpha)
    with assert_raises(contains="ValueError"):
        _ = d2_pinball_score_raw(truth, pred, sample_weight=outputs.view())
    with assert_raises(contains="ZeroDivisionError"):
        _ = mean_pinball_loss_raw(constant, shifted, sample_weight=array([1.0, -1.0], Shape(2)))
    with assert_raises(contains="ZeroDivisionError"):
        _ = d2_pinball_score(truth, pred, output_weight=array([1.0, -1.0], Shape(2)))
    with assert_raises(contains="ValueError"):
        _ = mean_pinball_loss(truth, pred, output_weight=weights.view())


def tweedie_cases() raises:
    var backing = array[DType.int64]([8, 4, 2, 1], Shape(4))
    var truth = backing.view_with_layout(Shape(4), NDArrayStrides(-1), 3)
    var pred = array[DType.float32]([0.5, 3.0, 2.0, 7.0], Shape(4, 1))
    var weight_backing = array([3.0, 1.0, 0.0, 2.0], Shape(4))
    var weights = weight_backing.view_with_layout(Shape(4), NDArrayStrides(-1), 3)
    var powers: List[Float64] = [-2.5, -0.0000000001, 0.0, 1.0, 1.5, 2.0, 3.0, 4.5]
    for i in range(len(powers)):
        var power = powers[i]
        print(
            String("mixed_tweedie_", i),
            mean_tweedie_deviance(truth, pred, power=power),
            mean_tweedie_deviance(truth, pred, sample_weight=weights.view(), power=power),
            d2_tweedie_score(truth, pred, power=power),
            d2_tweedie_score(truth, pred, sample_weight=weights.view(), power=power),
        )

    var signed = array([-1.0, 0.0, 2.0, 4.0], Shape(4))
    var counts = array([0.0, 0.0, 2.0, 4.0], Shape(4))
    var positive = array([0.5, 3.0, 2.0, 7.0], Shape(4))
    var signed_weight = array([-1.0, 2.0, 1.0, 3.0], Shape(4))
    print(
        "tweedie_domains",
        mean_tweedie_deviance(signed, counts),
        d2_tweedie_score(signed, counts),
        mean_tweedie_deviance(signed, positive, power=-1.5),
        d2_tweedie_score(signed, positive, sample_weight=signed_weight.view(), power=-1.5),
        mean_tweedie_deviance(counts, positive, power=1.5),
        d2_tweedie_score(counts, positive, power=1.5),
    )
    print(
        "tweedie_near_limits",
        mean_tweedie_deviance(truth, positive, power=1.0000000001),
        mean_tweedie_deviance(truth, positive, power=1.9999999999),
        mean_tweedie_deviance(truth, positive, power=2.0000000001),
    )
    var single = array([1.0], Shape(1, 1))
    var zero = array([0.0], Shape(1))
    print("tweedie_singleton", d2_tweedie_score(single, zero, power=1.0))
    var small = array([0.0, 0.0], Shape(2))
    var constant = array([2.0, 2.0], Shape(2))
    for power in [0.5, nan[DType.float64](), inf[DType.float64](), -inf[DType.float64]()]:
        with assert_raises(contains="ValueError"):
            _ = mean_tweedie_deviance(constant, constant, power=power)
        with assert_raises(contains="ValueError"):
            _ = d2_tweedie_score(constant, constant, power=power)
    with assert_raises(contains="positive y_pred"):
        _ = mean_tweedie_deviance(constant, small, power=-1.0)
    with assert_raises(contains="nonnegative y_true"):
        _ = mean_tweedie_deviance(signed, positive, power=1.5)
    with assert_raises(contains="positive y_true"):
        _ = d2_tweedie_score(small, constant, power=3.0)
    with assert_raises(contains="ZeroDivisionError"):
        _ = d2_tweedie_score(constant, constant)
    with assert_raises(contains="ZeroDivisionError"):
        _ = d2_tweedie_score(small, constant, power=1.0)
    with assert_raises(contains="ZeroDivisionError"):
        _ = d2_tweedie_score(constant, constant, sample_weight=array([1.0, -1.0], Shape(2)))
    with assert_raises(contains="ValueError"):
        _ = mean_tweedie_deviance(constant, constant, sample_weight=small.view())
    with assert_raises(contains="ValueError"):
        _ = d2_tweedie_score(single, array([nan[DType.float64]()], Shape(1)), power=1.0)
    var matrix = array([1.0, 2.0, 3.0, 4.0], Shape(2, 2))
    with assert_raises(contains="single output"):
        _ = mean_tweedie_deviance(matrix, matrix)
    with assert_raises(contains="single output"):
        _ = d2_tweedie_score(matrix, matrix)


def main() raises:
    var vector = array([3.0, -0.5, 2.0, 7.0], Shape(4))
    var pred = array([2.5, 0.0, 2.0, 8.0], Shape(4, 1))
    scores("vector", vector, pred)

    var truth = array([1.0, 8.0, 2.0, 8.0, 4.0, 8.0, 6.0, 8.0], Shape(4, 2))
    var predicted = array([1.0, 7.0, 3.0, 5.0, 2.0, 7.0, 8.0, 4.0], Shape(4, 2))
    var weights = array([1.0, 0.0, 1.0, 2.0], Shape(4))
    var outputs = array([0.25, 0.75], Shape(2))
    scores("multi", truth, predicted, weights.view(), outputs.view())
    var view = truth.view_with_layout(Shape(4, 2), NDArrayStrides(-2, -1), 7)
    var reversed_weights = weights.view_with_layout(Shape(4), NDArrayStrides(-1), 3)
    var reversed_outputs = outputs.view_with_layout(Shape(2), NDArrayStrides(-1), 1)
    scores("strided", view, predicted, reversed_weights^, reversed_outputs^)
    var signed = array([-1.0, 2.0, 0.5, 3.0], Shape(4))
    scores("signed", truth, predicted, signed^)

    var constant = array([1.0, 1.0, 1.0], Shape(3))
    var shifted = array([2.0, 2.0, 2.0], Shape(3))
    scores("constant_perfect", constant, constant, force_finite=False)
    scores("constant_shifted", constant, shifted, force_finite=False)
    scores("constant_multi", truth, predicted, force_finite=False)
    var flat = array([1.0, 4.0, 1.0, 4.0, 1.0, 4.0], Shape(3, 2))
    var flat_pred = array([1.0, 3.0, 1.0, 4.0, 1.0, 5.0], Shape(3, 2))
    scores("all_constant", flat, flat_pred)
    scores("singleton", array([1.0, 2.0], Shape(1, 2)), array([2.0, 2.0], Shape(1, 2)))

    var f32_truth = array[DType.float32]([0.2, 1.7, 2.1], Shape(3))
    var f32_pred = array[DType.float32]([0.1, 1.2, 2.6], Shape(3))
    scores("float32", f32_truth, f32_pred)
    var int_truth = array[DType.int64]([0, 1, 2], Shape(3))
    scores("mixed", int_truth, f32_pred)
    scores("integral", int_truth, array[DType.int64]([2, -1, 4], Shape(3)))

    # At the median boundary, skip the following zero-weight residual.
    var zeros = array([0.0, 0.0, 0.0, 0.0], Shape(4))
    var errors = array([1.0, 2.0, 3.0, 4.0], Shape(4))
    var gapped = array([1.0, 0.0, 1.0, 0.0], Shape(4))
    var leading = array([0.0, 1.0, 0.0, 1.0], Shape(4))
    var zero_total = array([0.0, 2.0, 1.0, -3.0], Shape(4))
    print("median_zero_total", median_absolute_error(zeros, errors, sample_weight=zero_total^))
    print("median_gap", median_absolute_error(zeros, errors, sample_weight=gapped^))
    print("median_leading", median_absolute_error(zeros, errors, sample_weight=leading^))
    invalid(vector, truth)
    additional_losses()
    pinball_cases()
    tweedie_cases()
