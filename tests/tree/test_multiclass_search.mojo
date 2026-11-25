"""Fit a depth search independently inside each multiclass binary problem."""
from numojo import Item
from std.testing import assert_equal, assert_false, assert_raises
from moxie.base import clone
from moxie.multiclass import OneVsOneClassifier, OneVsRestClassifier
from test_composition import Tree64, TreeAdapter, TreeSearch, apply_depth, dataset


def main() raises:
    var data = dataset()
    var X = data[0].astype[DType.float64]()
    var y = data[1].copy()
    for row in range(y.size):
        if row % 11 == 0:
            y[Item(row)] = Int64(((row % 3 + 1) % 3) * 2 - 1)

    var grid = Dict[String, List[Int]]()
    grid["max_depth"] = [1, 2, 4]
    var search = TreeSearch(Tree64(random_state=0), grid, TreeAdapter(apply_depth))
    var ovr = OneVsRestClassifier[TreeSearch](clone(search))
    var ovo = OneVsOneClassifier[TreeSearch](clone(search))
    with assert_raises(contains="NotFittedError"):
        _ = ovr.predict_proba(X)
    with assert_raises(contains="NotFittedError"):
        _ = ovo.predict(X)

    var ovr_prediction = ovr.fit(X, y).predict(X)
    var ovo_prediction = ovo.fit(X, y).predict(X)
    var probabilities = ovr.predict_proba(X)
    var decisions = ovo.decision_function(X)
    assert_false(search.__sklearn_is_fitted__())
    assert_false(clone(ovr).__sklearn_is_fitted__())
    assert_false(clone(ovo).__sklearn_is_fitted__())
    assert_equal(len(ovr.estimators_), 3)
    assert_equal(len(ovo.estimators_), 3)
    assert_equal(probabilities.ndim, 2)
    assert_equal(decisions.ndim, 2)
    assert_equal(probabilities.shape[0], y.size)
    assert_equal(decisions.shape[0], y.size)
    assert_equal(probabilities.shape[1], 3)
    assert_equal(decisions.shape[1], 3)
    for k in range(3):
        ref rest_search = ovr.estimators_[k].estimator()
        ref pair_search = ovo.estimators_[k]
        assert_equal(rest_search.n_splits_(), 5)
        assert_equal(pair_search.n_splits_(), 5)
        print("ovr_class", ovr.classes_.item(k))
        print("ovo_class", ovo.classes_.item(k))
        print("ovr_depth", rest_search.best_params_()["max_depth"])
        print("ovo_depth", pair_search.best_params_()["max_depth"])
        print("ovr_cv_score", rest_search.best_score_())
        print("ovo_cv_score", pair_search.best_score_())
    for row in range(y.size):
        print("ovr_prediction", ovr_prediction.item(row))
        print("ovo_prediction", ovo_prediction.item(row))
        print("ovr_probability", probabilities.item(row, 0),
              probabilities.item(row, 1), probabilities.item(row, 2))
        print("ovo_decision", decisions.item(row, 0),
              decisions.item(row, 1), decisions.item(row, 2))
    print("ovr_score", ovr.score(X, y))
    print("ovo_score", ovo.score(X, y))
