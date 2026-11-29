"""Compare a searched tree inside each binary multiclass component."""
from collections import defaultdict
import subprocess

import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier
from sklearn.tree import DecisionTreeClassifier

from composition_parity import dataset
from parity import ROOT, check_reference


def main():
    check_reference()
    output = subprocess.check_output(
        [ROOT / "builds/tree/test_multiclass_search"], text=True
    )
    actual = defaultdict(list)
    for line in output.splitlines():
        tag, *values = line.split()
        actual[tag].append([float(value) for value in values])

    X, y = dataset()
    search = GridSearchCV(DecisionTreeClassifier(random_state=0), {"max_depth": [1, 2, 4]})
    ovr = OneVsRestClassifier(search).fit(X, y)
    ovo = OneVsOneClassifier(search).fit(X, y)
    output_code = OutputCodeClassifier(search, code_size=1.75, random_state=42).fit(X, y)
    expected = {}
    for prefix, wrapper in (("ovr", ovr), ("ovo", ovo)):
        expected[f"{prefix}_class"] = wrapper.classes_[:, None]
        expected[f"{prefix}_depth"] = [
            [component.best_params_["max_depth"]] for component in wrapper.estimators_
        ]
        expected[f"{prefix}_cv_score"] = [
            [component.best_score_] for component in wrapper.estimators_
        ]
        expected[f"{prefix}_prediction"] = wrapper.predict(X)[:, None]
        expected[f"{prefix}_score"] = [[wrapper.score(X, y)]]
    expected["code_class"] = output_code.classes_[:, None]
    expected["code_book"] = output_code.code_book_.reshape(-1, 1)
    expected["code_prediction"] = output_code.predict(X)[:, None]
    expected["code_score"] = [[output_code.score(X, y)]]
    expected["code_constant"] = []
    expected["code_depth"] = []
    expected["code_cv_score"] = []
    for column, component in enumerate(output_code.estimators_):
        if isinstance(component, GridSearchCV):
            expected["code_depth"].append([column, component.best_params_["max_depth"]])
            expected["code_cv_score"].append([column, component.best_score_])
        else:
            expected["code_constant"].append([column, component.y_.item()])
    assert expected["code_constant"] == [[0, 0], [2, 1]]
    assert len(expected["code_depth"]) == 3
    assert actual.keys() == expected.keys() | {"ovr_probability", "ovo_decision"}
    for tag, values in expected.items():
        if tag.endswith("_cv_score"):
            np.testing.assert_allclose(actual[tag], values, rtol=0, atol=1e-15, err_msg=tag)
        else:
            np.testing.assert_array_equal(actual[tag], values, err_msg=tag)

    # Probabilities and decisions combine binary leaf probabilities across classes.
    np.testing.assert_allclose(actual["ovr_probability"], ovr.predict_proba(X), rtol=0, atol=1e-15)
    np.testing.assert_allclose(actual["ovo_decision"], ovo.decision_function(X), rtol=0, atol=1e-15)
    print(
        "PASS tree search in OvR, OvO and OutputCodeClassifier: "
        f"{sum(np.size(values) for values in actual.values())} comparisons across nine searches"
    )


if __name__ == "__main__":
    main()
