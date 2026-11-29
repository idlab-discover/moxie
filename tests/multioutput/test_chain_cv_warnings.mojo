"""Native chain CV records scikit-learn's fold warnings in fit order."""
import numojo as nm
from std.testing import assert_equal, assert_raises
from moxie.base import clone
from moxie.dummy import DummyRegressor
from moxie.model_selection import KFold, StratifiedKFold
from moxie.multioutput import ClassifierChain, RegressorChain
from moxie.naive_bayes import GaussianNB, NumericDomain
from moxie.warnings import FitWarning


def report(key: String, warnings: List[FitWarning]):
    for warning in warnings:
        print(key, warning.category, warning.message)


def main() raises:
    var X = nm.array[DType.float64]([0, 1, 2, 3, 4, 5, 6, 7], [8, 1])
    var labels = nm.array[DType.int64]([0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1], [8, 2])
    var chain = ClassifierChain(
        GaussianNB[NumericDomain[DType.int64]](), chain_method="predict_proba", cv=2,
    )
    assert_equal(len(chain.fit_warnings), 0)
    _ = chain.fit(X, labels)
    assert_equal(len(chain.fit_warnings), 2)
    report("integer", chain.fit_warnings)

    _ = chain.fit(X, labels, cv=StratifiedKFold(2))
    assert_equal(len(chain.fit_warnings), 2)
    report("stratified", chain.fit_warnings)

    _ = chain.fit(X, labels, cv=KFold(2))
    assert_equal(len(chain.fit_warnings), 1)
    report("plain", chain.fit_warnings)
    var copy = chain.copy()
    var unfitted = clone(chain)
    assert_equal(len(unfitted.fit_warnings), 0)
    var predicted = chain.predict(X)
    with assert_raises(contains="n_splits"):
        _ = chain.fit(X, labels, cv=StratifiedKFold(8))
    assert_equal(chain.predict(X).tolist(), predicted.tolist())
    assert_equal(len(chain.fit_warnings), 1)
    assert_equal(chain.fit_warnings[0].message, copy.fit_warnings[0].message)

    _ = chain.fit(X, labels, cv=None)
    assert_equal(len(chain.fit_warnings), 0)
    assert_equal(len(copy.fit_warnings), 1)

    var regression = RegressorChain(DummyRegressor(), cv=StratifiedKFold(2))
    _ = regression.fit(X, labels.astype[DType.float64]())
    assert_equal(len(regression.fit_warnings), 1)
    report("regression", regression.fit_warnings)
