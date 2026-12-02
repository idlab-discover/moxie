# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Raising declarations for the successive-halving searches, not yet implemented."""
from moxie.model_selection._api_types import APIValue
from std.memory import bitcast

struct HalvingGridSearchCV(Movable):

    "API scaffold for sklearn.model_selection._search_successive_halving.HalvingGridSearchCV. Operations are deferred."

    var estimator: APIValue

    var param_grid: APIValue

    var factor: APIValue

    var resource: APIValue

    var max_resources: APIValue

    var min_resources: APIValue

    var aggressive_elimination: APIValue

    var cv: APIValue

    var scoring: APIValue

    var refit: APIValue

    var error_score: APIValue

    var return_train_score: APIValue

    var random_state: APIValue

    var n_jobs: APIValue

    var verbose: APIValue

    var n_resources_: APIValue

    var n_candidates_: APIValue

    var n_remaining_candidates_: APIValue

    var max_resources_: APIValue

    var min_resources_: APIValue

    var n_iterations_: APIValue

    var n_possible_iterations_: APIValue

    var n_required_iterations_: APIValue

    var cv_results_: APIValue

    var all_cv_results_: APIValue

    var best_estimator_: APIValue

    var best_score_: APIValue

    var best_params_: APIValue

    var best_index_: APIValue

    var scorer_: APIValue

    var n_splits_: APIValue

    var refit_time_: APIValue

    var multimetric_: APIValue

    var classes_: APIValue

    var n_features_in_: APIValue

    var feature_names_in_: APIValue

    def get_metadata_routing(mut self) raises -> APIValue:
        "Scikit-learn signature: get_metadata_routing(self)."
        raise Error("NotImplementedError: HalvingGridSearchCV.get_metadata_routing is an API scaffold")

    def get_params(mut self, deep: Some[Movable] = True) raises -> APIValue:
        "Scikit-learn signature: get_params(self, deep=True)."
        raise Error("NotImplementedError: HalvingGridSearchCV.get_params is an API scaffold")

    def set_params(mut self, params: Some[Movable] = None) raises:
        "Scikit-learn signature: set_params(self, **params)."
        raise Error("NotImplementedError: HalvingGridSearchCV.set_params is an API scaffold")

    def set_callbacks(mut self, *callbacks: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: set_callbacks(self, *callbacks)."
        raise Error("NotImplementedError: HalvingGridSearchCV.set_callbacks is an API scaffold")

    def __init__(out self, estimator: Some[Movable], param_grid: Some[Movable], *, factor: Some[Movable] = 3, resource: Some[Movable] = "n_samples", max_resources: Some[Movable] = "auto", min_resources: Some[Movable] = "exhaust", aggressive_elimination: Some[Movable] = False, cv: Some[Movable] = 5, scoring: Some[Movable] = None, refit: Some[Movable] = True, error_score: Some[Movable] = bitcast[DType.float64](UInt64(0x7ff8000000000000)), return_train_score: Some[Movable] = True, random_state: Some[Movable] = None, n_jobs: Some[Movable] = None, verbose: Some[Movable] = 0) raises:
        "Scikit-learn signature: __init__(self, estimator, param_grid, *, factor=3, resource='n_samples', max_resources='auto', min_resources='exhaust', aggressive_elimination=False, cv=5, scoring=None, refit=True, error_score=np.nan, return_train_score=True, random_state=None, n_jobs=None, verbose=0)."
        raise Error("NotImplementedError: HalvingGridSearchCV.__init__ is an API scaffold")

    def score(mut self, X: Some[Movable], y: Some[Movable] = None, params: Some[Movable] = None) raises -> APIValue:
        "Scikit-learn signature: score(self, X, y=None, **params)."
        raise Error("NotImplementedError: HalvingGridSearchCV.score is an API scaffold")

    def score_samples(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: score_samples(self, X)."
        raise Error("NotImplementedError: HalvingGridSearchCV.score_samples is an API scaffold")

    def predict(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: predict(self, X)."
        raise Error("NotImplementedError: HalvingGridSearchCV.predict is an API scaffold")

    def predict_proba(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: predict_proba(self, X)."
        raise Error("NotImplementedError: HalvingGridSearchCV.predict_proba is an API scaffold")

    def predict_log_proba(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: predict_log_proba(self, X)."
        raise Error("NotImplementedError: HalvingGridSearchCV.predict_log_proba is an API scaffold")

    def decision_function(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: decision_function(self, X)."
        raise Error("NotImplementedError: HalvingGridSearchCV.decision_function is an API scaffold")

    def transform(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: transform(self, X)."
        raise Error("NotImplementedError: HalvingGridSearchCV.transform is an API scaffold")

    def inverse_transform(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: inverse_transform(self, X)."
        raise Error("NotImplementedError: HalvingGridSearchCV.inverse_transform is an API scaffold")

    def fit(mut self, X: Some[Movable], y: Some[Movable] = None, params: Some[Movable] = None) raises:
        "Scikit-learn signature: fit(self, X, y=None, **params)."
        raise Error("NotImplementedError: HalvingGridSearchCV.fit is an API scaffold")

struct HalvingRandomSearchCV(Movable):

    "API scaffold for sklearn.model_selection._search_successive_halving.HalvingRandomSearchCV. Operations are deferred."

    var estimator: APIValue

    var param_distributions: APIValue

    var n_candidates: APIValue

    var factor: APIValue

    var resource: APIValue

    var max_resources: APIValue

    var min_resources: APIValue

    var aggressive_elimination: APIValue

    var cv: APIValue

    var scoring: APIValue

    var refit: APIValue

    var error_score: APIValue

    var return_train_score: APIValue

    var random_state: APIValue

    var n_jobs: APIValue

    var verbose: APIValue

    var n_resources_: APIValue

    var n_candidates_: APIValue

    var n_remaining_candidates_: APIValue

    var max_resources_: APIValue

    var min_resources_: APIValue

    var n_iterations_: APIValue

    var n_possible_iterations_: APIValue

    var n_required_iterations_: APIValue

    var cv_results_: APIValue

    var all_cv_results_: APIValue

    var best_estimator_: APIValue

    var best_score_: APIValue

    var best_params_: APIValue

    var best_index_: APIValue

    var scorer_: APIValue

    var n_splits_: APIValue

    var refit_time_: APIValue

    var multimetric_: APIValue

    var classes_: APIValue

    var n_features_in_: APIValue

    var feature_names_in_: APIValue

    def get_metadata_routing(mut self) raises -> APIValue:
        "Scikit-learn signature: get_metadata_routing(self)."
        raise Error("NotImplementedError: HalvingRandomSearchCV.get_metadata_routing is an API scaffold")

    def get_params(mut self, deep: Some[Movable] = True) raises -> APIValue:
        "Scikit-learn signature: get_params(self, deep=True)."
        raise Error("NotImplementedError: HalvingRandomSearchCV.get_params is an API scaffold")

    def set_params(mut self, params: Some[Movable] = None) raises:
        "Scikit-learn signature: set_params(self, **params)."
        raise Error("NotImplementedError: HalvingRandomSearchCV.set_params is an API scaffold")

    def set_callbacks(mut self, *callbacks: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: set_callbacks(self, *callbacks)."
        raise Error("NotImplementedError: HalvingRandomSearchCV.set_callbacks is an API scaffold")

    def __init__(out self, estimator: Some[Movable], param_distributions: Some[Movable], *, n_candidates: Some[Movable] = "exhaust", factor: Some[Movable] = 3, resource: Some[Movable] = "n_samples", max_resources: Some[Movable] = "auto", min_resources: Some[Movable] = "smallest", aggressive_elimination: Some[Movable] = False, cv: Some[Movable] = 5, scoring: Some[Movable] = None, refit: Some[Movable] = True, error_score: Some[Movable] = bitcast[DType.float64](UInt64(0x7ff8000000000000)), return_train_score: Some[Movable] = True, random_state: Some[Movable] = None, n_jobs: Some[Movable] = None, verbose: Some[Movable] = 0) raises:
        "Scikit-learn signature: __init__(self, estimator, param_distributions, *, n_candidates='exhaust', factor=3, resource='n_samples', max_resources='auto', min_resources='smallest', aggressive_elimination=False, cv=5, scoring=None, refit=True, error_score=np.nan, return_train_score=True, random_state=None, n_jobs=None, verbose=0)."
        raise Error("NotImplementedError: HalvingRandomSearchCV.__init__ is an API scaffold")

    def score(mut self, X: Some[Movable], y: Some[Movable] = None, params: Some[Movable] = None) raises -> APIValue:
        "Scikit-learn signature: score(self, X, y=None, **params)."
        raise Error("NotImplementedError: HalvingRandomSearchCV.score is an API scaffold")

    def score_samples(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: score_samples(self, X)."
        raise Error("NotImplementedError: HalvingRandomSearchCV.score_samples is an API scaffold")

    def predict(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: predict(self, X)."
        raise Error("NotImplementedError: HalvingRandomSearchCV.predict is an API scaffold")

    def predict_proba(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: predict_proba(self, X)."
        raise Error("NotImplementedError: HalvingRandomSearchCV.predict_proba is an API scaffold")

    def predict_log_proba(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: predict_log_proba(self, X)."
        raise Error("NotImplementedError: HalvingRandomSearchCV.predict_log_proba is an API scaffold")

    def decision_function(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: decision_function(self, X)."
        raise Error("NotImplementedError: HalvingRandomSearchCV.decision_function is an API scaffold")

    def transform(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: transform(self, X)."
        raise Error("NotImplementedError: HalvingRandomSearchCV.transform is an API scaffold")

    def inverse_transform(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: inverse_transform(self, X)."
        raise Error("NotImplementedError: HalvingRandomSearchCV.inverse_transform is an API scaffold")

    def fit(mut self, X: Some[Movable], y: Some[Movable] = None, params: Some[Movable] = None) raises:
        "Scikit-learn signature: fit(self, X, y=None, **params)."
        raise Error("NotImplementedError: HalvingRandomSearchCV.fit is an API scaffold")

