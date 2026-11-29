"""Native cross-validation folds for dense linear estimators."""

from std.utils import Variant

from moxie.model_selection._indices import IndexArray, IndexSplit, SplitCursor
from moxie.model_selection._split import KFold, StratifiedKFold


def _is_unweighted_scorer(scoring: String) -> Bool:
    return scoring in (
        "positive_likelihood_ratio", "neg_negative_likelihood_ratio",
        "adjusted_rand_score", "rand_score", "fowlkes_mallows_score",
        "homogeneity_score", "completeness_score", "v_measure_score",
        "mutual_info_score", "adjusted_mutual_info_score", "normalized_mutual_info_score",
        "neg_max_error",
    )


struct LinearCV(Copyable, Movable):
    """Configure linear-model CV with a count, KFold, or explicit indices."""

    comptime _Pairs = List[Tuple[IndexArray, IndexArray]]
    var _value: Variant[Int, KFold, Self._Pairs]

    @implicit
    def __init__(out self, n_splits: Int):
        self._value = n_splits

    @implicit
    def __init__(out self, var splitter: KFold):
        self._value = splitter^

    @implicit
    def __init__(out self, splits: List[IndexSplit]) raises:
        var pairs = Self._Pairs()
        for i in range(len(splits)):
            ref split = splits[i]
            pairs.append((split.train.copy(), split.test.copy()))
        self._value = pairs^

    @staticmethod
    def from_cursor[C: SplitCursor & Deinitable](var cursor: C) raises -> Self:
        """Materialize folds from a native splitter with caller-supplied metadata."""
        return Self(_collect_splits(cursor^))

    def _classification_splits(self, labels: IndexArray) raises -> List[IndexSplit]:
        if self._value.isa[Int]():
            var splitter = StratifiedKFold(self._value[Int])
            return _collect_splits(splitter.split(labels.size, Optional(labels.copy())))
        return self._splits(labels.size)

    def _splits(self, n_samples: Int) raises -> List[IndexSplit]:
        if self._value.isa[Self._Pairs]():
            var splits = List[IndexSplit]()
            for pair in self._value[Self._Pairs]:
                splits.append(IndexSplit(pair[0].copy(), pair[1].copy()))
            return splits^
        if self._value.isa[KFold]():
            return _collect_splits(self._value[KFold].split(n_samples))
        return _collect_splits(KFold(self._value[Int]).split(n_samples))


def _collect_splits[C: SplitCursor & Deinitable](var cursor: C) raises -> List[IndexSplit]:
    var splits = List[IndexSplit]()
    while True:
        var split = cursor.next()
        if not split:
            break
        splits.append(split.take())
    return splits^
