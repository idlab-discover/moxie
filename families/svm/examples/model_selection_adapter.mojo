"""Dense model-selection adapters for SVC and StandardScaler/SVC."""
import numojo as nm
from moxie.metrics import ClassificationScorer, get_scorer
from moxie.model_selection import DenseSupervisedAdapter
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


def scaled_svc_search_adapter() -> ScaledSVCSearch:
    return ScaledSVCSearch(_configure_pipeline, classifier=True)


def scaled_svc_search_adapter(scoring: String) raises -> NamedScaledSVCSearch:
    return NamedScaledSVCSearch(
        _configure_pipeline, classifier=True, scoring=get_scorer[ScaledSVC](scoring),
    )
