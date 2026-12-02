# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Fitted-state bookkeeping and input checks, independent of array storage.

Native counterparts of `sklearn.utils.validation`: `check_is_fitted`,
`_check_n_features`, `_check_feature_names`, `_check_feature_names_in`,
the sample/feature minimums of `check_array` and `check_consistent_length`.
Messages match scikit-learn; errors carry a `NotFittedError: ` or
`ValueError: ` prefix (see "Explicit Mojo differences" in docs/interfaces.md).
"""
from std.iter import downcast
from std.reflection import reflect

from ..base import BaseEstimator


trait FeatureNamesOut:
    """None selects learned/default names; an explicit empty list stays empty."""
    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        ...


trait InputFeatureCount:
    """Read learned input width without prescribing attribute storage."""
    def get_n_features_in(self) raises -> Int: ...


trait EstimatorClassName:
    """Public estimator class name when the reflected struct name differs."""
    @staticmethod
    def name() -> String: ...


def estimator_name[E: AnyType]() -> String:
    """`type(estimator).__name__`: `EstimatorClassName.name()` or the struct name."""
    comptime if conforms_to(E, EstimatorClassName):
        return downcast[E, EstimatorClassName].name()
    else:
        comptime info = reflect[E]
        return String(info.base_name())


def not_fitted_error[E: AnyType]() -> Error:
    """scikit-learn's default `NotFittedError` for estimator type `E`."""
    return Error(
        "NotFittedError: This " + estimator_name[E]() + " instance is not fitted yet. "
        "Call 'fit' with appropriate arguments before using this estimator."
    )


def check_is_fitted[E: BaseEstimator](
    estimator: E, *, msg: Optional[String] = None,
) raises:
    """Check the fitted-state hook and substitute %(name)s in a custom message."""
    if not estimator.__sklearn_is_fitted__():
        if msg:
            raise Error("NotFittedError: " + msg.value().replace("%(name)s", estimator_name[E]()))
        raise not_fitted_error[E]()


def _shape(n_samples: Int, n_features: Int) -> String:
    return "(" + String(n_samples) + ", " + String(n_features) + ")"


def check_2d[E: AnyType](ndim: Int) raises:
    """`check_array(ensure_2d=True)` rank check, without the `array=` dump."""
    if ndim == 2:
        return
    if ndim > 2:
        raise Error(
            "ValueError: Found array with dim " + String(ndim)
            + ", while dim <= 2 is required by " + estimator_name[E]() + "."
        )
    raise Error(
        "ValueError: Expected 2D array, got " + ("scalar" if ndim == 0 else "1D")
        + " array instead.\nReshape your data either using array.reshape(-1, 1) if "
        "your data has a single feature or array.reshape(1, -1) if it contains a "
        "single sample."
    )


def check_array_shape[E: AnyType](
    n_samples: Int,
    n_features: Int,
    *,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
) raises:
    """`check_array` minimums for a 2-D input, with the ` by <Name>` context."""
    var context = " by " + estimator_name[E]() + "."
    if ensure_min_samples > 0 and n_samples < ensure_min_samples:
        raise Error(
            "ValueError: Found array with " + String(n_samples) + " sample(s) (shape="
            + _shape(n_samples, n_features) + ") while a minimum of "
            + String(ensure_min_samples) + " is required" + context
        )
    if ensure_min_features > 0 and n_features < ensure_min_features:
        raise Error(
            "ValueError: Found array with " + String(n_features) + " feature(s) (shape="
            + _shape(n_samples, n_features) + ") while a minimum of "
            + String(ensure_min_features) + " is required" + context
        )


def check_consistent_length(*lengths: Int) raises:
    """Raise unless every sample count agrees."""
    var consistent = True
    for i in range(1, len(lengths)):
        if lengths[i] != lengths[0]:
            consistent = False
    if consistent:
        return
    var text = String("[")
    for i in range(len(lengths)):
        if i > 0:
            text += ", "
        text += String(lengths[i])
    raise Error(
        "ValueError: Found input variables with inconsistent numbers of samples: "
        + text + "]"
    )


def check_n_features[E: AnyType](n_features: Int, n_features_in: Int) raises:
    """`_check_n_features(reset=False)` once `n_features_in_` exists."""
    if n_features != n_features_in:
        raise Error(
            "ValueError: X has " + String(n_features) + " features, but "
            + estimator_name[E]() + " is expecting " + String(n_features_in)
            + " features as input."
        )


def check_feature_names_length(n_names: Int, n_features: Int) raises:
    """Explicit fit-time names (Moxie's stand-in for DataFrame columns) cover X."""
    if n_names != n_features:
        raise Error(
            "ValueError: feature_names has " + String(n_names)
            + " entries for " + String(n_features) + " features"
        )


def _name_list(names: List[String]) -> String:
    var out = String()
    for i in range(len(names)):
        if i >= 5:
            out += "- ...\n"
            break
        out += "- " + names[i] + "\n"
    return out^


def _sorted_difference(a: List[String], b: List[String]) -> List[String]:
    var out = List[String]()
    for name in a:
        if name not in b and name not in out:
            out.append(name)
    sort(out)
    return out^


def check_feature_names(
    names: Optional[List[String]], fitted_names: Optional[List[String]],
) raises:
    """`_check_feature_names(reset=False)`: named input must match fit exactly.

    scikit-learn only warns when exactly one side has names; Moxie has no
    warnings channel and accepts those inputs silently.
    """
    if not names or not fitted_names:
        return
    ref x = names.value()
    ref fitted = fitted_names.value()
    if x == fitted:
        return
    var message = String(
        "ValueError: The feature names should match those that were passed during fit.\n"
    )
    var unexpected = _sorted_difference(x, fitted)
    var missing = _sorted_difference(fitted, x)
    if len(unexpected) > 0:
        message += "Feature names unseen at fit time:\n" + _name_list(unexpected)
    if len(missing) > 0:
        message += "Feature names seen at fit time, yet now missing:\n" + _name_list(missing)
    if len(unexpected) == 0 and len(missing) == 0:
        message += "Feature names must be in the same order as they were in fit.\n"
    raise Error(message)


def check_feature_names_in(
    input_features: Optional[List[String]],
    n_features_in: Optional[Int],
    feature_names_in: Optional[List[String]],
    *,
    generate_names: Bool = True,
) raises -> List[String]:
    """`_check_feature_names_in`: validate `input_features` or produce names in.

    With `generate_names=False` and no recorded names, returns an empty list
    (scikit-learn returns None).
    """
    if input_features:
        ref supplied = input_features.value()
        if feature_names_in and supplied != feature_names_in.value():
            raise Error("ValueError: input_features is not equal to feature_names_in_")
        if n_features_in and len(supplied) != n_features_in.value():
            raise Error(
                "ValueError: input_features should have length equal to number of features ("
                + String(n_features_in.value()) + "), got " + String(len(supplied))
            )
        return supplied.copy()
    if feature_names_in:
        return feature_names_in.value().copy()
    if not generate_names:
        return List[String]()
    if not n_features_in:
        raise Error("ValueError: Unable to generate feature names without n_features_in_")
    var generated = List[String](capacity=n_features_in.value())
    for i in range(n_features_in.value()):
        generated.append("x" + String(i))
    return generated^


struct FittedState(Copyable, Movable, Defaultable):
    """`n_features_in_` and optional `feature_names_in_` of a fitted estimator.

    Compose into an estimator and expose the public attributes from it.
    `record_fit` replaces both fields (ordinary fit resets state); call it only
    after the input has been validated. Every check takes the owning estimator
    type `E` for scikit-learn's messages and raises `NotFittedError` before fit.
    """

    var n_features_in_: Optional[Int]
    var feature_names_in_: Optional[List[String]]

    def is_fitted(self) -> Bool:
        return Bool(self.n_features_in_)

    def reset(mut self):
        self.n_features_in_ = None
        self.feature_names_in_ = None

    def record_fit(
        mut self, n_features: Int, feature_names: Optional[List[String]] = None,
    ) raises:
        if feature_names:
            check_feature_names_length(len(feature_names.value()), n_features)
        self.n_features_in_ = n_features
        self.feature_names_in_ = feature_names.copy()

    def check_fitted[E: AnyType](self) raises:
        if not self.n_features_in_:
            raise not_fitted_error[E]()

    def check_n_features[E: AnyType](self, n_features: Int) raises:
        self.check_fitted[E]()
        check_n_features[E](n_features, self.n_features_in_.value())

    def check_feature_names[E: AnyType](self, names: Optional[List[String]]) raises:
        self.check_fitted[E]()
        check_feature_names(names, self.feature_names_in_)

    def check_input[E: AnyType](
        self, n_features: Int, names: Optional[List[String]] = None,
    ) raises:
        """Feature names first, then the count, as `validate_data(reset=False)`."""
        self.check_fitted[E]()
        check_feature_names(names, self.feature_names_in_)
        check_n_features[E](n_features, self.n_features_in_.value())

    def feature_names_in[E: AnyType](
        self, input_features: Optional[List[String]] = None,
        *, generate_names: Bool = True,
    ) raises -> List[String]:
        self.check_fitted[E]()
        return check_feature_names_in(
            input_features, self.n_features_in_, self.feature_names_in_,
            generate_names=generate_names,
        )
