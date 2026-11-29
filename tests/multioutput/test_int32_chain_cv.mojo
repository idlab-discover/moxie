"""Native chain CV retains Int32 targets while using the shared splitters."""
import numojo as nm
from std.testing import assert_equal, assert_false
from moxie.base import clone
from moxie.model_selection import KFold, StratifiedKFold
from moxie.multioutput import ClassifierChain, RegressorChain
from test_estimators import Nearest


def report[dtype: DType](key: String, values: nm.NDArray[dtype]) raises:
    for value in values.tolist():
        print(key, value)


def main() raises:
    var X = nm.array[DType.float64]([0, 1, 2, 3, 4, 5, 6, 7], [8, 1])
    var query = nm.array[DType.float64]([0.25, 2.75, 4.25, 6.75], [4, 1])
    var y = nm.array[DType.int32]([5, 20, -3, 27, 2, 23, -4, 25, 6, 15, -8, 17, 3, 16, 1, 19], [8, 2])
    var labels = nm.array[DType.int32]([1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1], [8, 2])

    comptime R = Nearest[DType.int32]
    var reg = RegressorChain[R, DType.float64, DType.int32](
        R(), order=List[Int]([1, 0]), cv=2,
    )
    _ = reg.fit(X, y)
    var reg_prediction = reg.predict(query)
    report("reg_predictions", reg_prediction)
    report("reg_training_features", reg.estimators_[1].x)
    _ = reg.fit(X, y, cv=KFold(2))
    assert_equal(reg.predict(query).tolist(), reg_prediction.tolist())

    comptime C = Nearest[DType.int32, classifier=True]
    var clf = ClassifierChain[C, DType.float64, DType.int32](
        C(), order=List[Int]([1, 0]), chain_method="predict_proba", cv=2,
    )
    _ = clf.fit(X, labels)
    var clf_prediction = clf.predict(query)
    var probabilities = clf.predict_proba(query)
    report("clf_predictions", clf_prediction)
    report("clf_probabilities", probabilities)
    report("clf_training_features", clf.estimators_[1].x)

    var cloned = clone(clf)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_equal(cloned.get_params().cv[Int], 2)
    _ = cloned.fit(X, labels, cv=StratifiedKFold(2))
    assert_equal(cloned.predict(query).tolist(), clf_prediction.tolist())
    assert_equal(cloned.predict_proba(query).tolist(), probabilities.tolist())
