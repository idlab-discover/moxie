"""Differential checks against pinned _kernel_pca.py, including held-out rows."""
import os
import sys
import warnings
from pathlib import Path
import numpy as np
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'support'))
from oracle import ROOT, REVISION, load_pinned, run_native, assert_close
module = load_pinned('sklearn/decomposition/_kernel_pca.py')
DRIVER = Path(os.environ.get("MOXIE_KERNEL_PCA_DRIVER", ROOT / "builds/kernel_pca_driver"))
count = 0


def compare(x, y, k=3, kernel='rbf', solver='dense', inverse=False, remove=False, gamma=.2, power=4, subspace=False,
            alpha=1.0, degree=3, coef0=1.0, *, named=False):
    global count
    m = module.KernelPCA(k, kernel=kernel, eigen_solver=solver, fit_inverse_transform=inverse,
                        remove_zero_eig=remove, gamma=gamma, random_state=42, iterated_power=power if power >= 0 else "auto",
                        alpha=alpha, degree=degree, coef0=coef0)
    train_input, held_input = x, y
    if named:
        import pandas as pd

        columns = [f"feature{i}" for i in range(x.shape[1])]
        train_input = pd.DataFrame(x, columns=columns)
        held_input = pd.DataFrame(y, columns=columns)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        z = m.fit_transform(train_input)
        test = m.transform(held_input)
    got = run_native(DRIVER, x.dtype, [x, y], k or 0, kernel, solver, int(inverse), int(remove),
                     42, gamma if gamma is not None else -1, power, alpha, degree, coef0,
                     *(["named"] if named else []))
    tol = 2e-7 if x.dtype == np.float64 else 8e-4
    label = f'{x.dtype} {x.shape} {kernel} {solver} {k=} {inverse=} {remove=} {power=} {alpha=} {degree=} {coef0=} {named=}'
    train_projection = m.transform(train_input)
    if named:
        for kind, expected_names in (
            ("input", m.feature_names_in_), ("output", m.get_feature_names_out(columns))
        ):
            assert [got[f"{kind}_name_{i}"] for i in range(len(expected_names))] == list(expected_names), label

    def check_projection(key, expected):
        shape = tuple(got[key + suffix].item() for suffix in ("_rows", "_columns"))
        assert shape == expected.shape, (label, key, shape, expected.shape)
        assert expected.dtype == x.dtype, (label, key, expected.dtype)

    for key, expected in (("fit", z), ("transform", train_projection), ("test", test)):
        check_projection(key, expected)
    assert_close(got.get('values'), m.eigenvalues_, tol, label+' values')
    # Signs are public; compare directly for these nondegenerate fixtures.
    # Zero-eigenvalue vectors have no unique basis, compare the embedding.
    assert_close(got['gamma'], m.gamma_, tol, label+' gamma')
    if subspace:
        fit = got['fit'].reshape(z.shape)
        train = got['transform'].reshape(z.shape)
        held = got['test'].reshape(test.shape)
        assert_close(fit @ fit.T, z @ z.T, tol, label+' embedding Gram')
        assert_close(train @ fit.T, train_projection @ z.T, tol, label+' train subspace')
        assert_close(held @ fit.T, test @ z.T, tol, label+' held-out subspace')
    else:
        assert_close(got.get('fit'), z, tol, label+' fit')
        assert_close(got.get('transform'), train_projection, tol, label+' transform')
        assert_close(got.get('test'), test, tol, label+' held-out')
    positive = m.eigenvalues_ > 1e-6
    if positive.any() and not subspace:
        v = got['vectors'].reshape(m.eigenvectors_.shape)
        assert_close(v[:,positive], m.eigenvectors_[:,positive], tol, label+' vectors')
    if inverse:
        for key, expected in (("inverse", m.inverse_transform(z)),
                              ("inverse_test", m.inverse_transform(test))):
            check_projection(key, expected)
            assert_close(got[key], expected, tol * 4, f"{label} {key}")
        assert_close(got['dual'], m.dual_coef_, tol*4, label+' dual')
    count += 1


rng = np.random.RandomState(4)
for dtype in (np.float64, np.float32):
    x = rng.uniform(.1, 2, (17, 5)).astype(dtype)
    y = rng.uniform(.1, 2, (6, 5)).astype(dtype)
    for kernel in ('linear','poly','rbf','cosine'):
        for solver in ('dense','arpack','randomized','auto'):
            compare(x,y,kernel=kernel,solver=solver)
        compare(x,y,kernel=kernel,inverse=True)
    # Sigmoid can be indefinite. Retain just the largest positive eigenvalue.
    compare(x, y, k=1, kernel="sigmoid", gamma=0.05, coef0=-0.4)
    compare(x, y, kernel="poly", solver="randomized", power=-1, inverse=True,
            alpha=0.3, degree=2, coef0=0.5)
    repeated=(np.eye(4)-np.ones((4,4))/4).astype(dtype)
    compare(repeated,repeated[:2],k=3,kernel="precomputed",subspace=True)
    compare(x,y,k=1,gamma=None,power=-1)
    compare(x,y,k=None,remove=True)
    compare(x,y,k=30)
    compare(x@x.T,y@x.T,kernel='precomputed')
    compare(np.zeros((4,3),dtype=dtype),np.zeros((2,3),dtype=dtype),k=None,kernel='linear')
    compare(np.zeros((4,3),dtype=dtype),np.zeros((2,3),dtype=dtype),k=3,kernel='linear')
    # A single training row centers to zero. Retaining one axis permits an
    # inverse map, while automatic or explicit removal returns empty matrices.
    compare(x[:1], y[:1], k=1, gamma=None, inverse=True)
    compare(x[:1], y[:1], k=None, gamma=None)
    compare(x[:1], y, k=1, remove=True, solver="randomized", power=-1)
    compare(x, y[:1], k=3, gamma=None, inverse=True)
    if "--named" in sys.argv:
        compare(x, y, kernel="linear", named=True)
        compare(x, y[:1], gamma=None, inverse=True, named=True)
        compare(x @ x.T, y @ x.T, kernel="precomputed", named=True)
        compare(np.zeros_like(x), np.zeros_like(y), k=None, kernel="linear", named=True)
compare(rng.normal(size=(201,3)),rng.normal(size=(2,3)),k=2,kernel='linear',solver='auto')
# The gallery uses a 750-by-750 centered RBF kernel and fits a pre-image.
# Compare the whole retained subspace so clustered tail eigenvectors can rotate.
circles, labels = make_circles(n_samples=1000, factor=0.3, noise=0.05, random_state=0)
train, held_out, _, _ = train_test_split(circles, labels, stratify=labels, random_state=0)
compare(train, held_out, k=None, inverse=True, gamma=10, alpha=0.1, subspace=True)
print(f'PASS: {count} KernelPCA cases against local sklearn {REVISION}')
