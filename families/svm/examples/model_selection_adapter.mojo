"""Dense model-selection adapters for SVC and StandardScaler/SVC."""
import numojo as nm
from moxie.metrics import (
    ClassificationScorer, MetricScorer, get_scorer, make_scorer, roc_auc_score,
)
from moxie.model_selection import (
    DenseSupervisedAdapter, IndexArray, IndexSplit, SearchAdapter, select_rows,
)
from moxie.pipeline import Pipeline
from moxie.preprocessing import StandardScaler
from moxie.svm import SVC

comptime Dense = nm.NDArray[DType.float64]
comptime Labels = List[Float64]
comptime ScaledSVC = Pipeline[StandardScaler[], SVC[]]
comptime SVCSearch = DenseSupervisedAdapter[SVC[], Labels]
comptime ScaledSVCSearch = DenseSupervisedAdapter[ScaledSVC, Labels]
comptime NamedScaledSVCSearch = DenseSupervisedAdapter[
    ScaledSVC, Labels, S=ClassificationScorer[ScaledSVC],
]
comptime ScaledSVCROCAUCSearch = DenseSupervisedAdapter[
    ScaledSVC, Labels, S=MetricScorer[ScaledSVC, Dense, Labels, Dense, Optional[Dense]],
]


def _set_svc_candidates(
    mut config: SVC[].Params, prefix: String, params: Dict[String, Float64],
) raises:
    for key in params.keys():
        if key == prefix + "C":
            config.C = params[key]
        elif key == prefix + "gamma":
            config.gamma = params[key]
        else:
            raise Error("ValueError: Invalid parameter " + key)


def _configure_svc(mut model: SVC[], params: Dict[String, Float64]) raises:
    var config = model.get_params()
    _set_svc_candidates(config, "", params)
    _ = model.set_params(config)


def _configure_pipeline(mut pipeline: ScaledSVC, params: Dict[String, Float64]) raises:
    var config = pipeline.get_params()
    _set_svc_candidates(config.estimator, pipeline.estimator_name + "__", params)
    _ = pipeline.set_params(config)


def svc_search_adapter(n_splits: Int = 5) -> SVCSearch:
    return SVCSearch(_configure_svc, n_splits=n_splits)


struct PrecomputedSVCSearch(SearchAdapter):
    """Use training indices as kernel columns in both train and test folds."""

    comptime Scorer = SVCSearch.Scorer
    comptime Value = SVCSearch.Value

    var _dense: SVCSearch

    def __init__(out self, n_splits: Int = 5):
        self._dense = svc_search_adapter(n_splits)

    def configure(self, mut estimator: SVC[], params: Dict[String, Float64]) raises:
        self._dense.configure(estimator, params)

    def n_samples(self, X: Dense, y: Labels) raises -> Int:
        var count = self._dense.n_samples(X, y)
        if X.shape[1] != count:
            raise Error("ValueError: expected a square kernel matrix")
        return count

    def input_rows(self, X: Dense, rows: IndexArray, train: IndexArray) raises -> Dense:
        return select_rows(X, rows, columns=train)

    def target_rows(self, y: Labels, rows: IndexArray) raises -> Labels:
        return self._dense.target_rows(y, rows)

    def validate_metadata(self, metadata: Optional[Dense], n_samples: Int) raises:
        self._dense.validate_metadata(metadata, n_samples)

    def metadata_rows(self, metadata: Optional[Dense], rows: IndexArray) raises -> Optional[Dense]:
        return self._dense.metadata_rows(metadata, rows)

    def fit(self, mut estimator: SVC[], X: Dense, y: Labels, metadata: Optional[Dense]) raises:
        if not estimator.pairwise_input():
            raise Error('ValueError: PrecomputedSVCSearch requires SVC(kernel="precomputed")')
        self._dense.fit(estimator, X, y, metadata)

    def default_scorer(self) -> Self.Scorer:
        return self._dense.default_scorer()

    def default_cv(self, X: Dense, y: Labels) raises -> List[IndexSplit]:
        _ = self.n_samples(X, y)
        return self._dense.default_cv(X, y)


def scaled_svc_search_adapter() -> ScaledSVCSearch:
    return ScaledSVCSearch(_configure_pipeline, classifier=True)


def scaled_svc_search_adapter(scoring: String) raises -> NamedScaledSVCSearch:
    return NamedScaledSVCSearch(
        _configure_pipeline, classifier=True, scoring=get_scorer[ScaledSVC](scoring),
    )


def _binary_margins(pipeline: ScaledSVC, X: Dense) raises -> Dense:
    var margins = pipeline.decision_function(X)
    if margins.ndim != 1:
        raise Error("ValueError: the decision-margin ROC AUC scorer requires binary SVC")
    return margins^


def _roc_auc(y: Labels, margins: Dense, weights: Optional[Dense]) raises -> Float64:
    return roc_auc_score(nm.array(y, shape=[len(y)]), margins, sample_weight=weights)


def scaled_svc_roc_auc_adapter() -> ScaledSVCROCAUCSearch:
    """Evaluate binary SVC margins with optional per-fold score weights."""
    var scorer = make_scorer[ScaledSVC, Labels, Dense, Optional[Dense]](
        _roc_auc, response_method=_binary_margins,
    )
    return ScaledSVCROCAUCSearch(_configure_pipeline, classifier=True, scoring=scorer^)


def _multiclass_probabilities(pipeline: ScaledSVC, X: Dense) raises -> Dense:
    var probabilities = pipeline.predict_proba(X)
    if probabilities.shape[1] < 3:
        raise Error("ValueError: the OvR ROC AUC scorer requires multiclass SVC")
    return probabilities^


def _roc_auc_ovr(y: Labels, probabilities: Dense, weights: Optional[Dense]) raises -> Float64:
    return roc_auc_score(
        nm.array(y, shape=[len(y)]), probabilities,
        sample_weight=weights, multi_class="ovr",
    )


def scaled_svc_roc_auc_ovr_adapter() -> ScaledSVCROCAUCSearch:
    """Evaluate macro OvR ROC AUC from multiclass SVC probabilities."""
    var scorer = make_scorer[ScaledSVC, Labels, Dense, Optional[Dense]](
        _roc_auc_ovr, response_method=_multiclass_probabilities,
    )
    return ScaledSVCROCAUCSearch(_configure_pipeline, classifier=True, scoring=scorer^)
