"""Trees inside clone, Pipeline, cross_val_score and GridSearchCV.

Each composed result is checked against the same steps fitted by hand, so the
composition adds no behavior of its own (sklearn's Pipeline/CV/search contract).
"""
from numojo import NDArray, Shape, Item
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.base import clone
from moxie.tree import DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier
from moxie.preprocessing import StandardScaler
from moxie.pipeline import make_pipeline
from moxie.model_selection import (
    DenseSupervisedAdapter, GridSearchCV, IndexArray, IndexSplit, SearchAdapter, SearchScorer,
    StratifiedKFold, cross_val_score, select_rows,
)

comptime Dense = NDArray[DType.float32]
comptime Labels = NDArray[DType.int64]
comptime Tree = DecisionTreeClassifier[DType.int64]
comptime Dense64 = NDArray[DType.float64]
comptime Tree64 = DecisionTreeClassifier[label_dtype=DType.int64, feature_dtype=DType.float64]
comptime TreeAdapter = DenseSupervisedAdapter[Tree64, Labels, V=Int]
comptime TreeSearch = GridSearchCV[TreeAdapter]
comptime OuterAdapter = DenseSupervisedAdapter[TreeSearch, Labels]


def dataset() raises -> Tuple[Dense, Labels]:
    var X = Dense(Shape(60, 3))
    var y = Labels(Shape(60))
    for i in range(60):
        var label = i % 3
        X[Item(i, 0)] = Float32(label) * 1.5 + Float32((i * 7) % 5) / 3
        X[Item(i, 1)] = Float32((i * 5) % 11) / 4 - Float32(label)
        X[Item(i, 2)] = 100.0 + Float32((i * 3) % 7) * 10
        y[Item(i)] = Int64(label * 2 - 1)
    return (X^, y^)


def stratified(y: Labels) raises -> List[IndexSplit]:
    var cursor = StratifiedKFold(3).split(y.size, y.copy())
    var out = List[IndexSplit]()
    while True:
        var pair = cursor.next()
        if not pair:
            break
        out.append(pair.value().copy())
    return out^


def assert_same(a: Labels, b: Labels) raises:
    assert_equal(a.size, b.size)
    for i in range(a.size):
        assert_equal(a.item(i), b.item(i))


struct Accuracy(SearchScorer):
    comptime Estimator = Tree
    comptime Input = Dense
    comptime Target = Labels
    comptime Metadata = NoneType

    def __init__(out self):
        pass

    def __init__(out self, *, copy: Self):
        pass

    def score(self, estimator: Tree, X: Dense, y: Labels, metadata: NoneType) raises -> Float64:
        return estimator.score(X, y)


struct DepthSearch(SearchAdapter):
    """Tunes max_depth; sklearn's GridSearchCV(tree, {"max_depth": [...]})."""
    comptime Scorer = Accuracy
    comptime Value = Int

    def __init__(out self):
        pass

    def __init__(out self, *, copy: Self):
        pass

    def n_samples(self, X: Dense, y: Labels) raises -> Int:
        return y.size

    def input_rows(self, X: Dense, rows: IndexArray, train: IndexArray) raises -> Dense:
        return select_rows(X, rows)

    def target_rows(self, y: Labels, rows: IndexArray) raises -> Labels:
        return select_rows(y, rows)

    def metadata_rows(self, metadata: NoneType, rows: IndexArray) raises -> NoneType:
        return None

    def fit(self, mut estimator: Tree, X: Dense, y: Labels, metadata: NoneType) raises:
        _ = estimator.fit(X, y)

    def configure(self, mut estimator: Tree, params: Dict[String, Int]) raises:
        var config = estimator.get_params()
        for key in params.keys():
            if key != "max_depth":
                raise Error("ValueError: Invalid parameter " + key)
            config.max_depth = params[key]
        _ = estimator.set_params(config)

    def default_scorer(self) raises -> Accuracy:
        return Accuracy()

    def default_cv(self, X: Dense, y: Labels) raises -> List[IndexSplit]:
        return stratified(y)


def apply_depth(mut estimator: Tree64, params: Dict[String, Int]) raises:
    var config = estimator.get_params()
    for key in params.keys():
        if key != "max_depth":
            raise Error("ValueError: Invalid parameter " + key)
        config.max_depth = params[key]
    _ = estimator.set_params(config)


def check_nested_search(X: Dense64, y: Labels) raises:
    var grid = Dict[String, List[Int]]()
    grid["max_depth"] = [1, 2, 4]
    var search = TreeSearch(Tree64(random_state=0), grid, TreeAdapter(apply_depth))
    with assert_raises(contains="NotFittedError"):
        _ = search.predict(X)

    var outer = stratified(y)
    var scores = cross_val_score[OuterAdapter](search, X, y, OuterAdapter(), cv=stratified(y))
    assert_equal(scores.size, len(outer))
    assert_false(search.__sklearn_is_fitted__())
    for fold in range(len(outer)):
        ref split = outer[fold]
        var fitted = clone(search)
        var X_test = select_rows(X, split.test)
        var y_test = select_rows(y, split.test)
        _ = fitted.fit(select_rows(X, split.train), select_rows(y, split.train))
        assert_equal(fitted.n_splits_(), 5)
        assert_equal(scores.item(fold), fitted.score(X_test, y_test))
        print("nested", fold, fitted.best_params_()["max_depth"], scores.item(fold))

    var pipeline = make_pipeline(StandardScaler(), clone(search))
    var predicted = pipeline.fit(X, y).predict(X)
    assert_false(clone(pipeline).__sklearn_is_fitted__())
    var scaler = StandardScaler()
    var scaled = scaler.fit(X).transform(X)
    var manual = clone(search)
    assert_same(predicted, manual.fit(scaled, y).predict(scaled))
    for row in range(predicted.size):
        print("search_pipeline_prediction", predicted.item(row))
    var probabilities = pipeline.predict_proba(X)
    assert_equal(len(probabilities), 1)
    assert_equal(probabilities[0].shape[0], y.size)
    assert_equal(probabilities[0].shape[1], 3)
    for row in range(y.size):
        print("search_pipeline_probability", probabilities[0].item(row, 0),
              probabilities[0].item(row, 1), probabilities[0].item(row, 2))
    print("search_pipeline_score", pipeline.score(X, y))


def main() raises:
    var data = dataset()
    var X = data[0].copy()
    var y = data[1].copy()

    # clone copies configuration, not the fitted tree; refitting reproduces it.
    var model = Tree(max_depth=3, random_state=0)
    _ = model.fit(X, y)
    var copied = clone(model)
    assert_true(not copied.__sklearn_is_fitted__())
    assert_equal(copied.get_params().max_depth.value(), 3)
    _ = copied.fit(X, y)
    assert_same(model.predict(X), copied.predict(X))
    assert_equal(model.tree_.node_count, copied.tree_.node_count)

    # Pipeline: Float32 scaling then a tree equals the manual composition.
    var pipe = make_pipeline(StandardScaler[DType.float32](), Tree(random_state=0))
    _ = pipe.fit(X, y)
    var scaler = StandardScaler[DType.float32]()
    _ = scaler.fit(X)
    var Xs = scaler.transform(X)
    var manual = Tree(random_state=0)
    _ = manual.fit(Xs, y)
    assert_same(pipe.predict(X), manual.predict(Xs))
    assert_equal(pipe.score(X, y), manual.score(Xs, y))
    var pipe_proba = pipe.predict_proba(X)
    var manual_proba = manual.predict_proba(Xs)
    assert_equal(pipe_proba[0].item(5, 1), manual_proba[0].item(5, 1))

    # The default Float64 scaler composes with an explicitly typed tree.
    var X64 = X.astype[DType.float64]()
    var pipe64 = make_pipeline(
        StandardScaler(),
        DecisionTreeClassifier[label_dtype=DType.int64, feature_dtype=DType.float64](random_state=0),
    )
    _ = pipe64.fit(X64, y)
    var scaler64 = StandardScaler()
    var Xs64 = scaler64.fit(X64).transform(X64).astype[DType.float32]()
    var manual64 = Tree(random_state=0)
    _ = manual64.fit(Xs64, y)
    assert_same(pipe64.predict(X64), manual64.predict(Xs64))
    assert_equal(pipe64.score(X64, y), manual64.score(Xs64, y))

    # cross_val_score clones the tree per stratified fold; scores equal manual fits.
    var splits = stratified(y)
    var template = Tree(max_depth=2, random_state=0)
    var scores = cross_val_score[DepthSearch](template, X, y, DepthSearch(), Accuracy(), splits, None, None)
    assert_equal(scores.size, 3)
    for k in range(3):
        var fold = clone(template)
        _ = fold.fit(select_rows(X, splits[k].train), select_rows(y, splits[k].train))
        assert_equal(scores.item(k), fold.score(select_rows(X, splits[k].test), select_rows(y, splits[k].test)))

    # GridSearchCV over max_depth refits the best configuration on all rows.
    var depths: List[Int] = [1, 2, 4]
    var grid = Dict[String, List[Int]]()
    grid["max_depth"] = depths.copy()
    var search = GridSearchCV[DepthSearch](Tree(random_state=0), grid, DepthSearch(), cv=stratified(y))
    _ = search.fit(X, y, None, None)
    var means = search.cv_results_().mean_test_score.copy()
    var best = 0
    for i in range(3):
        var candidate = Tree(max_depth=depths[i], random_state=0)
        var by_hand = cross_val_score[DepthSearch](candidate, X, y, DepthSearch(), Accuracy(), splits, None, None)
        var mean = (by_hand.item(0) + by_hand.item(1) + by_hand.item(2)) / 3
        assert_equal(means.item(i), mean)
        if mean > means.item(best):
            best = i
    assert_equal(search.best_params_()["max_depth"], depths[best])
    var refit = Tree(max_depth=depths[best], random_state=0)
    _ = refit.fit(X, y)
    assert_same(search.best_estimator_().predict(X), refit.predict(X))
    # Perturb every eleventh label so the best depth can vary across folds.
    var search_labels = y.copy()
    for row in range(0, y.size, 11):
        search_labels[Item(row)] = Int64(((row % 3 + 1) % 3) * 2 - 1)
    check_nested_search(X64, search_labels)
    print("PASS: tree clone, Pipeline, cross_val_score and GridSearchCV composition")
