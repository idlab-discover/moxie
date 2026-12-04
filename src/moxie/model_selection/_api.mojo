# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Raising declarations for the successive-halving searches, not yet implemented."""


struct HalvingGridSearchCV(Movable):
    """Declared for sklearn.model_selection.HalvingGridSearchCV; not implemented."""

    def __init__(
        out self, estimator: Some[Movable], param_grid: Some[Movable]
    ) raises:
        """Scikit-learn signature: __init__(self, estimator, param_grid, *, factor=3, resource='n_samples', max_resources='auto', min_resources='exhaust', aggressive_elimination=False, cv=5, scoring=None, refit=True, error_score=np.nan, return_train_score=True, random_state=None, n_jobs=None, verbose=0).
        """
        raise Error("NotImplementedError: HalvingGridSearchCV.__init__ is not implemented")


struct HalvingRandomSearchCV(Movable):
    """Declared for sklearn.model_selection.HalvingRandomSearchCV; not implemented."""

    def __init__(
        out self, estimator: Some[Movable], param_distributions: Some[Movable]
    ) raises:
        """Scikit-learn signature: __init__(self, estimator, param_distributions, *, n_candidates='exhaust', factor=3, resource='n_samples', max_resources='auto', min_resources='smallest', aggressive_elimination=False, cv=5, scoring=None, refit=True, error_score=np.nan, return_train_score=True, random_state=None, n_jobs=None, verbose=0).
        """
        raise Error("NotImplementedError: HalvingRandomSearchCV.__init__ is not implemented")
