"""moxie.utils.validation: fitted-state bookkeeping and sklearn's messages."""
from std.testing import assert_equal, assert_false, assert_true

from moxie.utils.validation import (
    EstimatorClassName, FittedState, check_array_shape, check_consistent_length,
    check_feature_names, check_feature_names_in, check_n_features, estimator_name,
    not_fitted_error,
)


struct Plain:
    pass


struct Renamed[dtype: DType](EstimatorClassName):
    @staticmethod
    def name() -> String:
        return "PublicName"


def message(err: Error) -> String:
    return String(err)


def expect_error(expected: String, err: Error) raises:
    assert_equal(message(err), expected)


def test_names() raises:
    assert_equal(estimator_name[Plain](), "Plain")
    assert_equal(estimator_name[Renamed[DType.float32]](), "PublicName")
    expect_error(
        "NotFittedError: This Plain instance is not fitted yet. Call 'fit' with "
        "appropriate arguments before using this estimator.",
        not_fitted_error[Plain](),
    )


def test_shape_and_length() raises:
    check_array_shape[Plain](1, 1)
    try:
        check_array_shape[Plain](0, 3)
        raise Error("missing")
    except e:
        expect_error(
            "ValueError: Found array with 0 sample(s) (shape=(0, 3)) while a "
            "minimum of 1 is required by Plain.", e,
        )
    try:
        check_array_shape[Plain](4, 0)
        raise Error("missing")
    except e:
        expect_error(
            "ValueError: Found array with 0 feature(s) (shape=(4, 0)) while a "
            "minimum of 1 is required by Plain.", e,
        )
    check_array_shape[Plain](1, 0, ensure_min_features=0)
    check_consistent_length(3, 3, 3)
    try:
        check_consistent_length(3, 4)
        raise Error("missing")
    except e:
        expect_error(
            "ValueError: Found input variables with inconsistent numbers of "
            "samples: [3, 4]", e,
        )


def test_n_features() raises:
    check_n_features[Plain](3, 3)
    try:
        check_n_features[Plain](2, 3)
        raise Error("missing")
    except e:
        expect_error(
            "ValueError: X has 2 features, but Plain is expecting 3 features as input.", e,
        )


def test_feature_names() raises:
    var fitted: List[String] = ["b", "a", "c"]
    check_feature_names(None, Optional(fitted.copy()))
    check_feature_names(Optional(fitted.copy()), None)
    check_feature_names(Optional(fitted.copy()), Optional(fitted.copy()))
    var reordered: List[String] = ["a", "b", "c"]
    try:
        check_feature_names(Optional(reordered^), Optional(fitted.copy()))
        raise Error("missing")
    except e:
        expect_error(
            "ValueError: The feature names should match those that were passed during fit.\n"
            "Feature names must be in the same order as they were in fit.\n", e,
        )
    var other: List[String] = ["z", "a", "y", "q", "r", "s", "t"]
    try:
        check_feature_names(Optional(other^), Optional(fitted.copy()))
        raise Error("missing")
    except e:
        expect_error(
            "ValueError: The feature names should match those that were passed during fit.\n"
            "Feature names unseen at fit time:\n- q\n- r\n- s\n- t\n- y\n- ...\n"
            "Feature names seen at fit time, yet now missing:\n- b\n- c\n", e,
        )


def test_feature_names_in() raises:
    var generated = check_feature_names_in(None, Optional(2), None)
    assert_equal(len(generated), 2)
    assert_equal(generated[1], "x1")
    assert_equal(len(check_feature_names_in(None, Optional(2), None, generate_names=False)), 0)
    var names: List[String] = ["u", "v"]
    assert_equal(check_feature_names_in(None, Optional(2), Optional(names.copy()))[0], "u")
    var wrong: List[String] = ["v", "u"]
    try:
        _ = check_feature_names_in(Optional(wrong^), Optional(2), Optional(names.copy()))
        raise Error("missing")
    except e:
        expect_error("ValueError: input_features is not equal to feature_names_in_", e)
    var short: List[String] = ["u"]
    try:
        _ = check_feature_names_in(Optional(short^), Optional(2), None)
        raise Error("missing")
    except e:
        expect_error(
            "ValueError: input_features should have length equal to number of "
            "features (2), got 1", e,
        )
    try:
        _ = check_feature_names_in(None, None, None)
        raise Error("missing")
    except e:
        expect_error("ValueError: Unable to generate feature names without n_features_in_", e)


def test_fitted_state() raises:
    var state = FittedState()
    assert_false(state.is_fitted())
    try:
        state.check_n_features[Plain](2)
        raise Error("missing")
    except e:
        expect_error(message(not_fitted_error[Plain]()), e)
    var names: List[String] = ["a", "b"]
    try:
        state.record_fit(3, Optional(names.copy()))
        raise Error("missing")
    except e:
        assert_true(message(e).startswith("ValueError: "))
    assert_false(state.is_fitted())
    state.record_fit(2, Optional(names.copy()))
    assert_true(state.is_fitted())
    state.check_input[Plain](2, Optional(names.copy()))
    assert_equal(state.feature_names_in[Plain]()[1], "b")
    # Ordinary fit replaces both attributes.
    state.record_fit(3)
    assert_equal(state.n_features_in_.value(), 3)
    assert_false(Bool(state.feature_names_in_))
    assert_equal(state.feature_names_in[Plain]()[2], "x2")
    try:
        state.check_input[Plain](2)
        raise Error("missing")
    except e:
        expect_error(
            "ValueError: X has 2 features, but Plain is expecting 3 features as input.", e,
        )
    state.reset()
    assert_false(state.is_fitted())
    assert_false(Bool(state.feature_names_in_))


def main() raises:
    test_names()
    test_shape_and_length()
    test_n_features()
    test_feature_names()
    test_feature_names_in()
    test_fitted_state()
    print("validation contracts passed")
