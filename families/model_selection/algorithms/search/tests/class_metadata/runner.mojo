"""Ordered classifier metadata through both search types."""
from moxie.base import ClassifierClasses, NumericClassifierClasses, clone
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.model_selection import (
    DenseSupervisedAdapter, GridSearchCV, ParameterGrid, RandomizedSearchCV,
    SearchRefit,
)
from numojo import array
from std.testing import assert_equal, assert_raises


comptime Labels = List[String]
comptime Model = LinearDiscriminantAnalysis[L=String]
comptime Adapter = DenseSupervisedAdapter[Model, Labels]
comptime NumericAdapter = DenseSupervisedAdapter[LinearDiscriminantAnalysis[], List[Int]]


def set_tolerance(mut model: Model, params: Dict[String, Float64]) raises:
    _ = model.set_params(tol=params["tol"])


def ordered[E: ClassifierClasses](estimator: E) raises -> E.Target:
    return estimator.get_classes()


def main() raises:
    var X = array[DType.float64]([-6.0, -5.0, -4.0, -3.0, -2.0, -1.0,
                                  1.0,  2.0,  3.0,  4.0,  5.0,  6.0], [12, 1])
    var y: Labels = ["zebra", "zebra", "zebra", "zebra", "zebra", "zebra",
                     "ant", "ant", "ant", "ant", "ant", "ant"]
    var values = Dict[String, List[Float64]]()
    values["tol"] = [0.0001, 0.01]
    var space = ParameterGrid[Float64](values)
    var adapter = Adapter(set_tolerance, n_splits=3)
    var grid = GridSearchCV[Adapter](Model(), space, adapter)
    var random = RandomizedSearchCV[Adapter](
        Model(), space, adapter, n_iter=2, random_state=42,
    )
    comptime assert not conforms_to(GridSearchCV[Adapter], NumericClassifierClasses)
    comptime assert not conforms_to(RandomizedSearchCV[Adapter], NumericClassifierClasses)
    comptime assert conforms_to(GridSearchCV[NumericAdapter], NumericClassifierClasses)
    comptime assert conforms_to(RandomizedSearchCV[NumericAdapter], NumericClassifierClasses)
    with assert_raises(contains="AttributeError"):
        _ = grid.classes_()
    with assert_raises(contains="AttributeError"):
        _ = random.classes_()

    _ = grid.fit(X, y)
    _ = random.fit(X, y)
    assert_equal(ordered(grid), ordered(random))
    var classes = grid.classes_()
    classes[0] = "changed"
    assert_equal(ordered(grid), ["ant", "zebra"])
    classes = random.classes_()
    _ = classes.pop()
    assert_equal(ordered(random), ["ant", "zebra"])
    print("grid", grid.n_features_in_(), " ".join(grid.classes_()), " ".join(grid.predict(X)))
    print("random", random.n_features_in_(), " ".join(random.classes_()), " ".join(random.predict(X)))

    var cloned = clone(grid)
    with assert_raises(contains="AttributeError"):
        _ = cloned.classes_()
    cloned = GridSearchCV[Adapter](Model(), space, adapter, refit=SearchRefit[Float64](False))
    _ = cloned.fit(X, y)
    with assert_raises(contains="AttributeError"):
        _ = cloned.classes_()
    var no_refit = RandomizedSearchCV[Adapter](
        Model(), space, adapter, n_iter=1, random_state=42, refit=SearchRefit[Float64](False),
    )
    _ = no_refit.fit(X, y)
    with assert_raises(contains="AttributeError"):
        _ = no_refit.classes_()

    var renamed: Labels = ["bee", "bee", "bee", "bee", "bee", "bee",
                           "owl", "owl", "owl", "owl", "owl", "owl"]
    _ = grid.fit(X, renamed)
    _ = random.fit(X, renamed)
    assert_equal(ordered(grid), ["bee", "owl"])
    assert_equal(ordered(random), ["bee", "owl"])
    print("grid-refit", grid.n_features_in_(), " ".join(grid.classes_()), " ".join(grid.predict(X)))
    print("random-refit", random.n_features_in_(), " ".join(random.classes_()), " ".join(random.predict(X)))
