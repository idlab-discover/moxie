"""Dense log loss and weighted probability scorer comparisons."""
import warnings

import numpy as np
from sklearn import config_context
from sklearn.metrics import log_loss, make_scorer
from sklearn.model_selection import KFold, cross_val_score
from sklearn.naive_bayes import GaussianNB


def check_log_loss(executable, scorer, native_output, revision):
    truth = [0, 1, 0]
    binary = np.array([0.1, 0.7, 0.2])
    multiclass = np.array([[0.2, 0.7, 0.1], [0.6, 0.2, 0.2], [0.6, 0.1, 0.3]])
    weights = np.array([0.5, 2.0, 1.0])
    indicators = np.array([[1, 1], [0, 0], [0, 1]])
    indicator_prob = np.array([[0.3, 0.7], [0.4, 0.6], [0.2, 0.8]])
    cancel = [1.0, -1.0, 0.0]
    native_warnings = [
        "UserWarning: log_loss assumes labels are ordered lexicographically.",
        "UserWarning: The y_prob values do not sum to one. Make sure to pass probabilities.",
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        expected = {
            "binary": [log_loss(truth, binary), log_loss(truth, binary[:, None])],
            "multiclass": [
                log_loss([1, 0, 2], multiclass, sample_weight=weights),
                log_loss([1, 0, 2], multiclass, sample_weight=weights, normalize=False),
            ],
            "missing_class": [log_loss([1, 0, 1], multiclass, labels=[0, 1, 2])],
            "strings": [log_loss(["z", "a", "z"], multiclass, labels=["z", "a", "é"])],
            "string_target": [log_loss(np.array(["a", "z", "a"])[:, None], binary[:, None])],
            "int64_identity": [log_loss(np.array([2**63 - 1, 2**63 - 2, 2**63 - 1])[:, None], binary)],
            "signed_zero": [log_loss(np.array([-0.0, 1.0, 0.0], np.float32), binary, labels=[0, 1])],
            "strided": [log_loss([2, 1, 0], multiclass[::-1, ::-1], sample_weight=weights[::-1])],
            "indicator": [
                log_loss(indicators, indicator_prob),
                log_loss(indicators, binary[:, None], sample_weight=weights),
            ],
            "unnormalized": [log_loss(truth, [[0.2, 0.6], [0.3, 0.6], [0.1, 0.1]])],
            "signed_total": [log_loss(truth, binary, normalize=False, sample_weight=cancel)],
        }
        for dtype in (np.float32, np.float64):
            endpoints = np.zeros(3, dtype=dtype)
            expected[f"endpoints{endpoints.itemsize * 8}"] = [
                log_loss(truth, endpoints),
                log_loss([0, 0, 0], endpoints, labels=[0, 1]),
            ]
    assert [item.category for item in caught] == [UserWarning, UserWarning]
    assert "ordered lexicographically" in str(caught[0].message)
    assert "values do not sum to one" in str(caught[1].message)
    actual = native_output(executable, native_warnings)
    assert actual.keys() == expected.keys()
    for key, values in expected.items():
        # Float32 references round the log and final result to Float32.
        tolerance = 2e-7 if key == "endpoints32" else 1e-14
        np.testing.assert_allclose(actual[key], values, rtol=tolerance, atol=0, err_msg=key)

    errors = [
        ([0, 0, 0], binary, {}),
        (truth, multiclass, {}),
        (truth, binary, {"labels": [0, 2]}),
        (truth, binary, {"labels": [0, 1, 1]}),
        ([0, 1], binary, {}),
        (truth, [0, 0.5, 1.01], {}),
        (truth, [0, 0.5, -0.01], {}),
        (truth, [0, 0.5, np.nan], {}),
        (truth, [0, 0.5, np.inf], {}),
        (truth, np.zeros((3, 1, 1)), {}),
        (truth, np.zeros((3, 0)), {}),
        ([], [], {"labels": [0, 1]}),
        (truth, binary, {"sample_weight": binary[:, None]}),
        (truth, binary, {"sample_weight": np.zeros(3), "normalize": False}),
        (truth, binary, {"sample_weight": cancel}),
        (indicators, indicator_prob, {"labels": [0, 1]}),
        ([0.1, 1, 0], binary, {}),
    ]
    for i, (y_true, y_proba, kwargs) in enumerate(errors):
        error = ZeroDivisionError if i == 14 else ValueError
        with np.testing.assert_raises(error):
            log_loss(y_true, y_proba, **kwargs)

    X = np.array([0, 1, 7, 8, 2, 3, 6, 9, 0.5, 2.5, 7.5, 9.5])[:, None]
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1])
    with config_context(enable_metadata_routing=True):
        model = GaussianNB().set_fit_request(sample_weight=False)
        metric = make_scorer(
            log_loss, response_method="predict_proba", greater_is_better=False, labels=[0, 1],
        ).set_score_request(sample_weight=True)
        scores = cross_val_score(
            model, X, y, cv=KFold(3), scoring=metric, error_score="raise",
            params={"sample_weight": np.arange(1.0, 13.0)},
        )
    np.testing.assert_allclose(
        native_output(scorer, [])["cv_log_loss"], scores, rtol=1e-13, atol=0,
    )
    print(
        f"Matched {sum(map(len, expected.values()))} log loss values, "
        f"{len(errors)} errors, {len(caught)} warnings and {len(scores)} weighted CV scores "
        f"against sklearn {revision}"
    )
