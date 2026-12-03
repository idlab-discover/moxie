"""Check the native solve with the scikit-learn wheel's _fit_lbfgs and locked SciPy."""
import argparse
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import patch
import warnings

import numpy as np
import scipy
import scipy.optimize
from sklearn.exceptions import ConvergenceWarning

from objective_parity import ROOT, reference_functions


def load_reference():
    reference = reference_functions("_fit_lbfgs", "_loss_grad_lbfgs", "_unpack")
    fit_lbfgs = reference["_fit_lbfgs"]
    minimize = scipy.optimize.minimize

    def recording_minimize(*args, **kwargs):
        # Keep the SciPy result so its function-evaluation count can be compared.
        reference["result"] = minimize(*args, **kwargs)
        return reference["result"]

    def recorded_fit_lbfgs(*args):
        with patch.object(scipy.optimize, "minimize", recording_minimize):
            return fit_lbfgs(*args)

    reference["_fit_lbfgs"] = recorded_fit_lbfgs
    return reference


def expected_case(reference, kind, weighted, budget, dtype, *, check_endpoint=None):
    units, hidden, output, loss = [
        ([2, 1], "identity", "identity", "squared_error"),
        ([2, 3, 1], "tanh", "logistic", "log_loss"),
        ([2, 3], "identity", "softmax", "log_loss"),
        ([2, 1], "identity", "exp", "poisson"),
        ([2, 2], "identity", "identity", "squared_error"),
    ][kind]
    width = units[-1]
    rows = np.arange(8)
    a, b = (rows - 3) / 4, (rows**2 % 7 - 3) / 4
    X = np.column_stack([a, b]).astype(dtype)
    y = 1 + (a - b)[:, None] / np.arange(1, width + 1)
    if kind == 1:
        y = (a + b > 0)[:, None]
    elif kind == 2:
        y = np.eye(width)[rows % width]
    elif kind == 3:
        y = (rows % 3)[:, None]
    y = y.astype(dtype)
    weights = (rows % 4 / 2).astype(dtype) if weighted else None

    model = SimpleNamespace(
        activation=hidden,
        out_activation_=output,
        loss=loss,
        n_layers_=len(units),
        _random_state=np.random.RandomState(42),
        verbose=False,
        max_iter=2 if budget == 1 else 100,
        max_fun=1 if budget == 2 else 15000,
        tol=100 if budget == 3 else 0.001,
        alpha=0.25,
    )
    for name in ("_forward_pass", "_compute_loss_grad", "_unpack", "_loss_grad_lbfgs", "_backprop"):
        setattr(model, name, reference[name].__get__(model))
    model.coefs_, model.intercepts_ = map(list, zip(*[
        reference["_init_coef"](model, n_in, n_out, dtype)
        for n_in, n_out in zip(units, units[1:])
    ]))
    count = len(units) - 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        reference["_fit_lbfgs"](
            model, X, y, weights, [X] + [None] * count,
            [None] * count, [None] * count, [None] * count, units,
        )
    warning = "\n".join(str(item.message) for item in caught)
    assert all(c.dtype == np.float64 for c in (*model.coefs_, *model.intercepts_))
    learned = reference["_pack"](model.coefs_, model.intercepts_)
    prediction = model._forward_pass([X] + [None] * count)[-1].ravel()
    if check_endpoint is not None:
        _, gradient = model._loss_grad_lbfgs(
            check_endpoint[:learned.size].astype(dtype), X, y, weights, [X] + [None] * count,
            [None] * count, [None] * count, [None] * count,
        )
        assert np.max(np.abs(gradient)) <= model.tol, gradient
    return model.n_iter_, reference["result"].nfev, model.loss_, learned, prediction, warning


def main(binary):
    reference = load_reference()
    actual = subprocess.check_output([binary], text=True)
    cases = actual.split("CASE ")[1:]
    expected_cases = [
        (kind, weighted, budget, dtype)
        for kind in range(5)
        for weighted in (0, 1)
        for budget in range(1 if kind == 4 else 0, 4)
        for dtype in (np.float32, np.float64)
    ]
    assert len(cases) == len(expected_cases)
    for case, args in zip(cases, expected_cases):
        kind, weighted, budget, dtype = args
        data, warning = case.split("WARNING\n")
        title, numbers = data.split("\n", 1)
        assert title == f"{kind} {weighted} {budget} {dtype.__name__}"
        values = np.fromstring(numbers, sep=" ")
        sensitive = dtype == np.float32 and (kind, weighted, budget) == (1, 0, 0)
        n_iter, nfev, loss, params, predictions, expected_warning = expected_case(
            reference, *args, check_endpoint=values[3:] if sensitive else None,
        )
        iterations, evaluations, actual_loss = values[:3]
        assert (iterations, evaluations) == (n_iter, nfev), (title, iterations, evaluations, n_iter, nfev)
        assert warning.removesuffix("\n") == expected_warning, (title, warning, expected_warning)
        parameter_tol = 1e-5 if dtype == np.float32 else 5e-12
        output_tol = 3e-6 if dtype == np.float32 else 2e-12
        # The full-budget unweighted tanh fit amplifies small objective
        # rounding differences. Check stationarity there as well as proximity.
        parameter_atol = 2e-4 if sensitive else parameter_tol
        prediction_atol = 8e-6 if sensitive else output_tol
        assert values.size == 3 + params.size + predictions.size, title
        np.testing.assert_allclose(
            values[3:3 + params.size], params, rtol=parameter_tol, atol=parameter_atol, err_msg=title,
        )
        np.testing.assert_allclose(
            values[3 + params.size:], predictions, rtol=output_tol, atol=prediction_atol, err_msg=title,
        )
        np.testing.assert_allclose(actual_loss, loss, rtol=output_tol, atol=output_tol, err_msg=title)
    print(f"PASS {len(cases)} dense MLP L-BFGS-B fixtures against scikit-learn and SciPy {scipy.__version__}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "builds/lbfgs_dump")
    main(parser.parse_args().binary)
