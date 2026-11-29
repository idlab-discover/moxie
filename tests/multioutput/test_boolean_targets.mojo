"""Boolean labels stay Boolean through independent and chain fitting."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises
from moxie.base import clone
from moxie.model_selection import KFold, StratifiedKFold
from moxie.multioutput import ClassifierChain, MultiOutputClassifier
from moxie.naive_bayes import GaussianNB, NumericDomain

comptime Component = GaussianNB[NumericDomain[DType.bool]]
comptime Chain = ClassifierChain[Component, DType.float64, DType.bool]
comptime Labels = nm.NDArray[DType.bool]


def report_labels(key: String, labels: Labels) raises:
    for i in range(labels.size):
        print(key, Int(labels.unsafe_get(i)))


def report_probability(key: String, values: nm.NDArray[DType.float64]) raises:
    for i in range(values.size):
        print(key, values.unsafe_get(i))


def main() raises:
    var X = nm.array[DType.float64]([0, 1, 2, 3, 4, 5, 6, 7], [8, 1])
    var y = Labels(nm.Shape(8, 2))
    for i in range(8):
        y.unsafe_set(2 * i, i >= 4)
        y.unsafe_set(2 * i + 1, i % 2 == 0)
    var component = Component()
    var independent = MultiOutputClassifier[Component, DType.float64, DType.bool](component.copy())
    _ = independent.fit(X, y)
    report_labels("independent_labels", independent.predict(X))
    report_labels("independent_second_classes", independent.classes_[1])
    report_probability("independent_second_proba", independent.predict_proba(X)[1])
    print("independent_score", independent.score(X, y))

    var chain = Chain(component^, order=List[Int]([1, 0]), chain_method="predict_proba", cv=2)
    with assert_raises(contains="NotFittedError"):
        _ = chain.predict(X)
    _ = chain.fit(X, y)
    report_labels("chain_labels", chain.predict(X))
    report_probability("chain_proba", chain.predict_proba(X))
    print("chain_score", chain.score(X, y))

    var refit = clone(chain)
    assert_false(refit.__sklearn_is_fitted__())
    _ = refit.fit(X, y, cv=StratifiedKFold(2))
    assert_equal(refit.predict(X).tolist(), chain.predict(X).tolist())
    assert_equal(refit.predict_proba(X).tolist(), chain.predict_proba(X).tolist())

    # A fold sees only True, which is global code 1 and must keep that column.
    for i in range(8):
        y.unsafe_set(2 * i + 1, i != 0)
    _ = chain.fit(X, y, cv=KFold(2))
    report_labels("rare_chain_labels", chain.predict(X))
    report_probability("rare_chain_proba", chain.predict_proba(X))
    report_labels("rare_chain_first_classes", chain.classes_[0])

    var last_prediction = chain.predict(X)
    with assert_raises(contains="rank 2"):
        _ = chain.fit(X, Labels(nm.Shape(8)))
    assert_equal(chain.predict(X).tolist(), last_prediction.tolist())
