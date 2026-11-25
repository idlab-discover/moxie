"""Use the public ranking metrics through cross-validation scorers."""

from std.testing import assert_false

from moxie.metrics import (
    average_precision_score,
    roc_auc_score,
    top_k_accuracy_score,
)
from moxie.model_selection import CVAdapter, ErrorPolicy, IndexArray, IndexSplit
from moxie.model_selection import KFold, TypedScorer, cross_val_score, select_rows
from moxie.naive_bayes import GaussianNB, NumericDomain
from numojo import Item, NDArray, Shape

comptime Dense = NDArray[DType.float64]
comptime Labels = NDArray[DType.int64]
comptime Classifier = GaussianNB[NumericDomain[DType.int64]]


@fieldwise_init
struct RankingScorer[metric: Int](TypedScorer):
    comptime Estimator = Classifier
    comptime Input = Dense
    comptime Target = Labels
    comptime Metadata = Optional[Dense]

    def score(
        self,
        estimator: Classifier,
        X: Dense,
        y: Labels,
        metadata: Self.Metadata,
    ) raises -> Float64:
        var probabilities = estimator.predict_proba(X)
        comptime if Self.metric == 4:
            return average_precision_score(y, probabilities, sample_weight=metadata)
        elif Self.metric >= 2:
            # Test folds can omit classes. Probability columns still follow
            # the three classes learned by the estimator.
            var labels = List[Int64](capacity=estimator.classes_.shape[0])
            for column in range(estimator.classes_.shape[0]):
                labels.append(estimator.classes_[Item(column)])
            comptime if Self.metric == 2:
                return top_k_accuracy_score(
                    y, probabilities, labels=labels^, sample_weight=metadata
                )
            else:
                return roc_auc_score(
                    y, probabilities, labels=labels^, sample_weight=metadata,
                    multi_class="ovr", average="weighted",
                )
        else:
            var positive = Dense(Shape(X.shape[0]))
            for row in range(X.shape[0]):
                positive[Item(row)] = probabilities[Item(row, 1)]
            comptime if Self.metric == 0:
                return roc_auc_score(y, positive, sample_weight=metadata)
            else:
                return average_precision_score(
                    y, positive, sample_weight=metadata
                )


@fieldwise_init
struct Adapter[metric: Int](CVAdapter):
    comptime Scorer = RankingScorer[Self.metric]

    def n_samples(self, X: Dense, y: Labels) raises -> Int:
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise Error("ValueError: incompatible feature and target shapes")
        return X.shape[0]

    def input_rows(self, X: Dense, rows: IndexArray, train: IndexArray) raises -> Dense:
        return select_rows(X, rows)

    def target_rows(self, y: Labels, rows: IndexArray) raises -> Labels:
        return select_rows(y, rows)

    def metadata_rows(self, metadata: Optional[Dense], rows: IndexArray) raises -> Optional[Dense]:
        if metadata:
            return select_rows(metadata.value(), rows)
        return None

    def fit(self, mut estimator: Classifier, X: Dense, y: Labels, metadata: Optional[Dense]) raises:
        _ = estimator.fit(X, y)


def main() raises:
    var features: List[Float64] = [0, 1, 7, 8, 2, 3, 6, 9, 0.5, 2.5, 7.5, 9.5]
    var labels = [0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1]
    var multiclass = [1, 0, 1, 0, 0, 2, 1, 2, 2, 0, 2, 1]
    var complete_multiclass = [1, 0, 2, 0, 0, 2, 1, 2, 2, 0, 2, 1]
    var X = Dense(Shape(len(labels), 1))
    var y = Labels(Shape(len(labels)))
    var y_multi = Labels(Shape(len(labels)))
    var y_complete = Labels(Shape(len(labels)))
    var weights = Dense(Shape(len(labels)))
    for i in range(len(labels)):
        X[Item(i, 0)] = features[i]
        y[Item(i)] = Int64(labels[i])
        y_multi[Item(i)] = Int64(multiclass[i])
        y_complete[Item(i)] = Int64(complete_multiclass[i])
        weights[Item(i)] = Float64(i + 1)

    var model = Classifier()
    var splits = List[IndexSplit]()
    var cursor = KFold(3).split(len(labels))
    while True:
        var split = cursor.next()
        if not split:
            break
        splits.append(split.value().copy())

    var names: List[String] = ["cv_auc", "cv_ap", "cv_top_k", "cv_ovr_auc", "cv_multiclass_ap"]
    var targets = List[Labels]()
    targets.append(y^)
    targets.append(y_multi^)
    targets.append(y_complete^)
    var target_indices: List[Int] = [0, 0, 1, 1, 2]
    comptime for index in range(5):
        ref target = targets[target_indices[index]]
        var scores = cross_val_score[Adapter[index]](
            model,
            X,
            target,
            Adapter[index](),
            RankingScorer[index](),
            splits,
            None,
            weights.view(),
            error_score=ErrorPolicy(True, 0),
        )
        assert_false(model.__sklearn_is_fitted__())
        print(names[index], scores[Item(0)], scores[Item(1)], scores[Item(2)])
