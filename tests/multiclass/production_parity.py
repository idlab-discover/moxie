"""Compare the multiclass wrappers around production Moxie components to sklearn.

The other runners use paired test doubles to isolate wrapper logic. This one
wraps real Moxie estimators and their sklearn counterparts:

- `moxie.linear_model.RidgeClassifier` (decision_function component),
- `moxie.linear_model.LogisticRegression` (direct Int64 target, decision
  and probability component, including repeated OutputCode fits with a
  caller-owned random stream),
- `moxie.tree.DecisionTreeClassifier` with native Float32 features, Int64
  component targets and one Float64 probability matrix per output, and
- `moxie.svm.SVC`, `moxie.svm.NuSVC` and `moxie.svm.LinearSVC`,
  `moxie.discriminant_analysis.LinearDiscriminantAnalysis` and
  `QuadraticDiscriminantAnalysis`, and
  `moxie.naive_bayes.GaussianNB` through `BinaryAdapter` for the native List
  targets, `StringTarget`, or Boolean, integer and floating-point
  array targets. GaussianNB also exercises unweighted and weighted incremental
  OvR and OvO updates.
- Dense MultinomialNB, ComplementNB, BernoulliNB and CategoricalNB with
  their native Int64 array target domain, including incremental OvR and OvO.
- `moxie.kernel_ridge.KernelRidge` with native floating targets in OvR and OvO.
- `moxie.dummy.DummyClassifier` with integer-valued native labels through
  `BinaryAdapter`, including exact fitted class order.
- `moxie.neighbors.KNeighborsClassifier` with Int64 array component targets
  and one native Float64 probability matrix per output.

Cases cover OvR, OvO and OutputCode; 2, 3 and 5 classes; int64, float64 and
string labels; Float32 and Float64 features; seeded OutputCode codebooks.
The svc-multilabel group checks weighted OvR with dense indicator targets.

Run with the locked toolchain and current sources assembled in builds/deps:
    builds/reference-env/bin/python tests/multiclass/production_parity.py --group svc

Tolerances:
- classes, component counts, codebooks, predictions and scores must match exactly;
- Float64 Ridge decisions: 1e-9 relative / 1e-11 absolute. Moxie solves the
  ridge system with its own Cholesky kernels while sklearn calls LAPACK
  (`scipy.linalg.solve`); the solves differ by reduction order only;
- Float32 Ridge decisions: 2e-4 relative / 1e-5 absolute, float32 epsilon
  (1.2e-7) amplified by the conditioning of the centered normal equations;
- LogisticRegression uses L-BFGS with tol=1e-10 and the linear-model
  parity bounds. Absolute tolerances for margins and probabilities are
  5e-6 and 2e-6 in Float64, and 3e-3 and 9e-4 in Float32. The native
  solver evaluates the objective in Float64, while the pinned Float32
  objective rounds intermediate values.
- tree probabilities are leaf class frequencies (exact ratios of small
  integers) and must agree within 1e-15; OvO tree decisions combine them with
  votes through one division, allowed 1e-14 relative;
- KernelRidge responses: 3e-9 relative / 1e-11 absolute for Float64,
  2e-4 relative / 1e-5 absolute for Float32. Native Cholesky and kernel
  arithmetic differ in accumulation order from scipy/NumPy.
- Dummy prior probabilities use the same tolerance for small count ratios.
- LinearSVC uses the primal solver with tol=1e-9. Allow 1e-7 relative and
  1e-8 absolute for wrapper decisions, or 4e-8 absolute for the raw margins
  used by OutputCode, because of solver reduction order and stopping.
  Native outputs must agree exactly across Float64, Int8, Int16, Int32 and
  String component labels. OvR and OvO also cover Bool and unsigned integer
  component labels, which accept 0/1 codes.
- SVC uses the SVM family's public parity tolerance (3e-5 relative / 3e-6
  absolute) for LIBSVM solver, kernel and probability calibration rounding.
- LDA uses the default SVD solver. Allow 1e-9 relative / 1e-11 absolute for
  Float64 responses across SVD implementations, and 1e-5 relative / 5e-6
  absolute for Float32 responses because Moxie accumulates in Float64.
- QDA uses the default SVD solver and the eigen solver with fixed shrinkage.
  Allow the same tolerances as LDA for factorization differences and
  Float32 rounding of fitted parameters and responses.
- GaussianNB allows 1e-9 relative / 1e-11 absolute for Float64 responses,
  and 1e-5 relative / 5e-6 absolute for Float32 responses because the
  native estimator stores its running moments and computes likelihoods in
  Float32, while sklearn retains Float64 learned means and variances.
- Discrete Naive Bayes uses Float64 statistics and probabilities with either
  feature dtype. Allow 1e-12 relative and absolute for reduction and
  normalization differences, as in the Naive Bayes family checks.
- Uniform KNN votes use the tree probability tolerance. Distance weighting
  allows 1e-6 relative / 1e-7 absolute for Float32, where Moxie retains
  distances in the feature dtype before computing Float64 weights. Float64
  distance weighting allows 1e-12 relative / 1e-14 absolute for rounding.
"""
import argparse
import inspect
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np
import sklearn
from sklearn import discriminant_analysis, naive_bayes
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier, _predict_binary
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, _classification as neighbors_classification
from sklearn.svm import LinearSVC, NuSVC, SVC, _base as svm_base, _classes as svm_classes
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import _classes as tree_classes

from ovr_parity import OUT, REFERENCE, REVISION, ROOT, driver, lit, matrix, parse

TOLERANCE = {
    "ridge64": (1e-9, 1e-11),
    "ridge32": (2e-4, 1e-5),
    "logistic64": (0, 5e-6),
    "logistic64-proba": (0, 2e-6),
    "logistic32": (0, 3e-3),
    "logistic32-proba": (0, 9e-4),
    "tree": (1e-14, 1e-15),
    "kernel-ridge64": (3e-9, 1e-11),
    "kernel-ridge32": (2e-4, 1e-5),
    "linear-svc": (1e-7, 1e-8),
    "svc": (3e-5, 3e-6),
    "lda64": (1e-9, 1e-11),
    "lda32": (1e-5, 5e-6),
    "gaussian-nb64": (1e-9, 1e-11),
    "gaussian-nb32": (1e-5, 5e-6),
    "discrete-nb": (1e-12, 1e-12),
    "knn-distance64": (1e-12, 1e-14),
    "knn-distance32": (1e-6, 1e-7),
}

DISCRETE_NB = {
    "multinomial-nb": naive_bayes.MultinomialNB,
    "complement-nb": naive_bayes.ComplementNB,
    "bernoulli-nb": naive_bayes.BernoulliNB,
    "categorical-nb": naive_bayes.CategoricalNB,
}
DISCRETE_NB_TYPE = {
    name: model.__name__ + "[NumericDomain[DType.int64], {dtype}]"
    for name, model in DISCRETE_NB.items()
}
GAUSSIAN_NB_DOMAIN = {
    "gaussian-nb": "IntListDomain",
    "gaussian-nb-string": "StringDomain",
    "gaussian-nb-bool-labels": "NumericDomain[DType.bool]",
    "gaussian-nb-int8-labels": "NumericDomain[DType.int8]",
    "gaussian-nb-int16-labels": "NumericDomain[DType.int16]",
    "gaussian-nb-int64-labels": "NumericDomain[DType.int64]",
    "gaussian-nb-uint8-labels": "NumericDomain[DType.uint8]",
    "gaussian-nb-uint16-labels": "NumericDomain[DType.uint16]",
    "gaussian-nb-uint32-labels": "NumericDomain[DType.uint32]",
    "gaussian-nb-uint64-labels": "NumericDomain[DType.uint64]",
    "gaussian-nb-float32-labels": "NumericDomain[DType.float32]",
    "gaussian-nb-float64-labels": "NumericDomain[DType.float64]",
}
GAUSSIAN_NB_TYPE = {
    name: f"BinaryAdapter[GaussianNB[{domain}, {{dtype}}]]"
    for name, domain in GAUSSIAN_NB_DOMAIN.items()
}

LINEAR_SVC_SIGNED_LABELS = {
    "linear-svc-int8": "Int8",
    "linear-svc-int16": "Int16",
    "linear-svc-int32": "Int32",
    "linear-svc-string": "String",
}
LINEAR_SVC_ZERO_ONE_LABELS = {
    "linear-svc-bool": "Bool",
    "linear-svc-uint8": "UInt8",
    "linear-svc-uint16": "UInt16",
    "linear-svc-uint32": "UInt32",
    "linear-svc-uint64": "UInt64",
}
LINEAR_SVC_LABELS = LINEAR_SVC_SIGNED_LABELS | LINEAR_SVC_ZERO_ONE_LABELS
LINEAR_SVC_GROUPS = {
    "linear-svc": LINEAR_SVC_SIGNED_LABELS,
    "linear-svc-zero-one-labels": LINEAR_SVC_ZERO_ONE_LABELS,
}

COMPONENTS = {
    **{name: (model, DISCRETE_NB_TYPE[name] + "()") for name, model in DISCRETE_NB.items()},
    # Each OvO pair sees only part of the training data. Give every component
    # the full category range so it can also score rows from the other classes.
    "categorical-nb": (lambda: naive_bayes.CategoricalNB(min_categories=5),
                       DISCRETE_NB_TYPE["categorical-nb"] + "(min_categories=5)"),
    "ridge": (lambda: RidgeClassifier(),
              "RidgeClassifier[{dtype}]()"),
    "ridge-noint": (lambda: RidgeClassifier(alpha=0.1, fit_intercept=False),
                    "RidgeClassifier[{dtype}](0.1, fit_intercept=False)"),
    "logistic": (lambda: LogisticRegression(tol=1e-10, max_iter=500),
                 "LogisticRegression[{dtype}](tol=1e-10, max_iter=500)"),
    "logistic-int32-labels": (lambda: LogisticRegression(tol=1e-10, max_iter=500),
                              "BinaryAdapter(LogisticRegression[{dtype}, DType.int32](tol=1e-10, max_iter=500))"),
    "tree": (lambda: DecisionTreeClassifier(random_state=0),
             "DecisionTreeClassifier[DType.int64](random_state=0)"),
    "tree-depth2": (lambda: DecisionTreeClassifier(max_depth=2, random_state=0),
                    "DecisionTreeClassifier[DType.int64](max_depth=2, random_state=0)"),
    "linear-svc": (lambda: LinearSVC(dual=False, tol=1e-9, random_state=0),
                   "BinaryAdapter(LinearSVC(dual=False, tol=1e-9, random_state=0))"),
    **{
        name: (lambda: LinearSVC(dual=False, tol=1e-9, random_state=0),
               f"BinaryAdapter(LinearSVC[{label}](dual=False, tol=1e-9, random_state=0))")
        for name, label in LINEAR_SVC_LABELS.items()
    },
    "svc": (lambda: SVC(tol=1e-6, random_state=0),
            "BinaryAdapter(SVC(tol=1e-6, random_state=0))"),
    "svc-probability": (lambda: SVC(probability=True, tol=1e-6, random_state=0),
                        "BinaryAdapter(SVC(probability=True, tol=1e-6, random_state=0))"),
    "svc-precomputed": (lambda: SVC(kernel="precomputed", tol=1e-6, random_state=0),
                        'BinaryAdapter(SVC(kernel="precomputed", tol=1e-6, random_state=0))'),
    "svc-int8": (lambda: SVC(tol=1e-6, random_state=0),
                 "BinaryAdapter(SVC[Int8](tol=1e-6, random_state=0))"),
    "nu-svc-string": (lambda: NuSVC(nu=0.25, tol=1e-6, random_state=0),
                      "BinaryAdapter(NuSVC[String](nu=0.25, tol=1e-6, random_state=0))"),
    "nu-svc-probability": (
        lambda: NuSVC(nu=0.25, probability=True, tol=1e-6, random_state=0),
        "BinaryAdapter(NuSVC[String](nu=0.25, probability=True, tol=1e-6, random_state=0))",
    ),
    "lda": (LinearDiscriminantAnalysis,
            "BinaryAdapter(LinearDiscriminantAnalysis[{dtype}]())"),
    "qda": (QuadraticDiscriminantAnalysis,
            "BinaryAdapter(QuadraticDiscriminantAnalysis[{dtype}]())"),
    "qda-eigen": (lambda: QuadraticDiscriminantAnalysis(solver="eigen", shrinkage=0.1),
                  'BinaryAdapter(QuadraticDiscriminantAnalysis[{dtype}](solver="eigen", shrinkage=0.1))'),
    **{name: (GaussianNB, f"BinaryAdapter(GaussianNB[{domain}, {{dtype}}]())")
       for name, domain in GAUSSIAN_NB_DOMAIN.items()},
    "kernel-ridge": (KernelRidge, "KernelRidge[{dtype}]()"),
    "kernel-ridge-precomputed": (
        lambda: KernelRidge(kernel="precomputed"),
        'KernelRidge[{dtype}](kernel="precomputed")',
    ),
    "dummy": (DummyClassifier,
              "BinaryAdapter(DummyClassifier[dtype={dtype}]())"),
    "knn": (lambda: KNeighborsClassifier(n_neighbors=3),
            "KNeighborsClassifier[{dtype}, Y=NDArray[DType.int64]](3)"),
    "knn-distance": (lambda: KNeighborsClassifier(n_neighbors=3, weights="distance"),
                     'KNeighborsClassifier[{dtype}, Y=NDArray[DType.int64]](3, weights="distance")'),
    "knn-precomputed": (
        lambda: KNeighborsClassifier(n_neighbors=3, metric="precomputed"),
        'KNeighborsClassifier[{dtype}, Y=NDArray[DType.int64]](3, metric="precomputed")',
    ),
    "knn-precomputed-distance": (
        lambda: KNeighborsClassifier(n_neighbors=3, metric="precomputed", weights="distance"),
        'KNeighborsClassifier[{dtype}, Y=NDArray[DType.int64]](3, metric="precomputed", weights="distance")',
    ),
}
COMPONENT_TYPE = {
    **DISCRETE_NB_TYPE,
    **GAUSSIAN_NB_TYPE,
    "ridge": "RidgeClassifier[{dtype}]", "ridge-noint": "RidgeClassifier[{dtype}]",
    "logistic": "LogisticRegression[{dtype}]",
    "logistic-int32-labels": "BinaryAdapter[LogisticRegression[{dtype}, DType.int32]]",
    "tree": "DecisionTreeClassifier[DType.int64]",
    "tree-depth2": "DecisionTreeClassifier[DType.int64]",
    "linear-svc": "BinaryAdapter[LinearSVC[]]",
    **{name: f"BinaryAdapter[LinearSVC[{label}]]" for name, label in LINEAR_SVC_LABELS.items()},
    "svc": "BinaryAdapter[SVC[]]",
    "svc-probability": "BinaryAdapter[SVC[]]",
    "svc-precomputed": "BinaryAdapter[SVC[]]",
    "svc-int8": "BinaryAdapter[SVC[Int8]]",
    "nu-svc-string": "BinaryAdapter[NuSVC[String]]",
    "nu-svc-probability": "BinaryAdapter[NuSVC[String]]",
    "lda": "BinaryAdapter[LinearDiscriminantAnalysis[{dtype}]]",
    "qda": "BinaryAdapter[QuadraticDiscriminantAnalysis[{dtype}]]",
    "qda-eigen": "BinaryAdapter[QuadraticDiscriminantAnalysis[{dtype}]]",
    "kernel-ridge": "KernelRidge[{dtype}]",
    "kernel-ridge-precomputed": "KernelRidge[{dtype}]",
    "dummy": "BinaryAdapter[DummyClassifier[dtype={dtype}]]",
    "knn": "KNeighborsClassifier[{dtype}, Y=NDArray[DType.int64]]",
    "knn-distance": "KNeighborsClassifier[{dtype}, Y=NDArray[DType.int64]]",
    "knn-precomputed": "KNeighborsClassifier[{dtype}, Y=NDArray[DType.int64]]",
    "knn-precomputed-distance": "KNeighborsClassifier[{dtype}, Y=NDArray[DType.int64]]",
}
GAUSSIAN_NB_COMPONENTS = tuple(GAUSSIAN_NB_DOMAIN)
SVC_COMPONENTS = ("svc", "svc-probability", "svc-precomputed")
TYPED_SVC_COMPONENTS = ("svc-int8", "nu-svc-string", "nu-svc-probability")
PROBABILITY_SVC_COMPONENTS = ("svc-probability", "nu-svc-probability")
MARGIN_SVC_COMPONENTS = ("svc", "svc-int8", "nu-svc-string")
KNN_PRECOMPUTED = ("knn-precomputed", "knn-precomputed-distance")
KERNEL_RIDGE_COMPONENTS = ("kernel-ridge", "kernel-ridge-precomputed")
OVO_ONLY_COMPONENTS = ("svc-precomputed", *KNN_PRECOMPUTED)
PAIRWISE_COMPONENTS = (*OVO_ONLY_COMPONENTS, "kernel-ridge-precomputed")
OUTPUT_CODE_RESPONSE = {
    **{name: ("predict_proba", "response[Item(i, 1)]") for name in DISCRETE_NB},
    "logistic": ("decision_function", "Float64(response[Item(i)])"),
    "logistic-int32-labels": ("decision_function", "Float64(response[Item(i)])"),
    "tree": ("predict_proba", "response[0][Item(i, 1)]"),
    "tree-depth2": ("predict_proba", "response[0][Item(i, 1)]"),
    **{name: ("predict_proba", "response[Item(i, 1)]") for name in GAUSSIAN_NB_COMPONENTS},
    "dummy": ("predict_proba", "response[Item(i, 1)]"),
    "knn": ("predict_proba", "response[0][Item(i, 1)]"),
    "knn-distance": ("predict_proba", "response[0][Item(i, 1)]"),
    **{name: ("decision_function", "response[Item(i)]") for name in MARGIN_SVC_COMPONENTS},
    "linear-svc": ("decision_function", "response[Item(i)]"),
    **{name: ("decision_function", "response[Item(i)]") for name in LINEAR_SVC_LABELS},
    "qda": ("decision_function", "Float64(response[Item(i)])"),
    "qda-eigen": ("decision_function", "Float64(response[Item(i)])"),
}
STRINGS = ["setosa", "versicolor", "virginica", "", "zeta"]


def cases(components):
    rng = np.random.default_rng(20261021)
    result = []
    for wrapper in ("ovr", "ovo", "oc"):
        for component in components:
            if component in PROBABILITY_SVC_COMPONENTS and wrapper != "ovr":
                continue
            if component in KERNEL_RIDGE_COMPONENTS and wrapper == "oc":
                continue
            if component in OVO_ONLY_COMPONENTS and wrapper != "ovo":
                continue
            for k in (2, 3, 5):
                for labels in ("int64", "float64", "string", "float32-features"):
                    if labels == "float32-features" and component in (
                        "linear-svc", *SVC_COMPONENTS, *TYPED_SVC_COMPONENTS,
                    ):
                        continue
                    if labels != "int64" and k != 3:
                        continue
                    repeats = 6 if component in KNN_PRECOMPUTED else 12
                    n = repeats * k
                    y = np.tile(np.arange(k), repeats)
                    rng.shuffle(y)
                    X = rng.normal(size=(n, 4)) + y[:, None] * np.array([0.8, -0.5, 0.3, 0.0])
                    Xt = rng.normal(size=(15, 4)) + rng.integers(0, k, 15)[:, None] * 0.6
                    dtype = "float32" if labels == "float32-features" or component.startswith("tree") else "float64"
                    if component in ("multinomial-nb", "complement-nb"):
                        X, Xt = np.abs(X), np.abs(Xt)
                    elif component == "categorical-nb":
                        X = np.clip(np.floor(X + 2), 0, 4)
                        Xt = np.clip(np.floor(Xt + 2), 0, 4)
                    if labels == "float32-features":
                        X, Xt = X.astype(np.float32), Xt.astype(np.float32)
                    if labels == "string":
                        target = np.array([STRINGS[v] for v in y])
                    elif labels == "float64":
                        target = (y * 3 - 7).astype(np.float64)
                    else:
                        target = y * 3 - 7
                    if component in ("svc-precomputed", "kernel-ridge-precomputed"):
                        X, Xt = X @ X.T, Xt @ X.T
                    if component in KNN_PRECOMPUTED:
                        X, Xt = (
                            np.linalg.norm(rows[:, None, :] - X[None, :, :], axis=2)
                            for rows in (X, Xt)
                        )
                    for code_size, seed in (((1.5, 0), (2.0, 3)) if wrapper == "oc" else ((None, None),)):
                        result.append(dict(
                            name=f"{wrapper}-{component}-k{k}-{labels}" + (f"-size{code_size}-seed{seed}" if seed is not None else ""),
                            wrapper=wrapper, component=component, labels=labels, dtype=dtype,
                            code_size=code_size, seed=seed, X=X, Xt=Xt, y=target))
    return result


def svc_multilabel_cases():
    rng = np.random.default_rng(20261129)
    X = rng.normal(size=(36, 3))
    Xt = rng.normal(size=(15, 3))
    indicators = np.column_stack((X[:, 0] > 0, X[:, 1] > 0,
                                  np.zeros(len(X)), np.ones(len(X))))
    return [
        dict(name=f"ovr-{component}-multilabel-{labels}", wrapper="ovr",
             component=component, labels=labels, dtype="float64", X=X, Xt=Xt,
             y=indicators.astype(labels), fit_weights=0.5 + (np.arange(len(X)) % 7) / 4)
        for component in ("svc-int8", "svc-probability")
        for labels in ("int64", "float64")
    ]


def reference(c):
    base = COMPONENTS[c["component"]][0]()
    if c["wrapper"] == "ovr":
        model = OneVsRestClassifier(base)
    elif c["wrapper"] == "ovo":
        model = OneVsOneClassifier(base)
    else:
        random_state = np.random.RandomState(c["seed"]) if c.get("borrow_stream") else c["seed"]
        model = OutputCodeClassifier(base, code_size=c["code_size"], random_state=random_state)
    target = c["y"]
    first_book = None
    if c.get("borrow_stream"):
        random_state.uniform()
        model.fit(c["X"], target)
        first_book = model.code_book_.tolist()
    decoded_classes = None
    if c.get("incremental"):
        mid = len(target) // 2
        if c["wrapper"] == "ovo" and c["labels"] == "string":
            # Pinned sklearn uses zeros_like(y) for OvO batch codes. GaussianNB
            # rejects the resulting strings. Discrete NB treats them as
            # unknown labels and counts every sample in class 0.
            if c["component"] in GAUSSIAN_NB_COMPONENTS:
                with np.testing.assert_raises_regex(ValueError, "initial classes"):
                    model.partial_fit(c["X"][:mid], target[:mid], classes=np.unique(target))
            else:
                model.partial_fit(c["X"][:mid], target[:mid], classes=np.unique(target))
                assert all(e.class_count_[1] == 0 for e in model.estimators_)
            decoded_classes, target = np.unique(target, return_inverse=True)
            model = OneVsOneClassifier(base)
        if "weights" in c:
            with sklearn.config_context(enable_metadata_routing=True):
                base.set_partial_fit_request(sample_weight="batch_weight")
                model.partial_fit(c["X"][:mid], target[:mid], classes=np.unique(target),
                                  batch_weight=c["weights"][:mid])
                model.partial_fit(c["X"][mid:], target[mid:], batch_weight=c["weights"][mid:])
        else:
            model.partial_fit(c["X"][:mid], target[:mid], classes=np.unique(target))
            model.partial_fit(c["X"][mid:], target[mid:])
    else:
        with catch_warnings():
            if c["component"] in PROBABILITY_SVC_COMPONENTS:
                filterwarnings("ignore", r"The `probability` parameter was deprecated", FutureWarning)
            if "fit_weights" in c:
                with sklearn.config_context(enable_metadata_routing=True):
                    base.set_fit_request(sample_weight="train_weight")
                    model.fit(c["X"], target, train_weight=c["fit_weights"])
            else:
                model.fit(c["X"], target)
    classes, predict = model.classes_, model.predict(c["Xt"])
    if decoded_classes is not None:
        classes, predict = decoded_classes[classes], decoded_classes[predict]
    convert = str if c["labels"] == "string" else float
    out = dict(classes=[convert(v) for v in classes],
               n_estimators=len(model.estimators_),
               predict=predict.tolist() if target.ndim == 2 else [convert(v) for v in predict],
               score=float(model.score(c["X"], target)))
    if "fit_weights" in c:
        assert model.multilabel_
        out["weighted_score"] = float(model.score(c["X"], target, sample_weight=c["fit_weights"]))
    if "weights" in c:
        assert all(np.array_equal(estimator.classes_, [0, 1]) for estimator in model.estimators_)
        out["class_counts"] = [estimator.class_count_.tolist() for estimator in model.estimators_]
        out["component_classes"] = [estimator.classes_.tolist() for estimator in model.estimators_]
    if c["component"] == "dummy":
        for k, estimator in enumerate(model.estimators_):
            # sklearn uses a constant predictor for degenerate OutputCode columns.
            out[f"dummy_classes_{k}"] = (
                estimator.classes_.tolist() if isinstance(estimator, DummyClassifier) else None
            )
    if c["wrapper"] in ("ovr", "ovo") and hasattr(model, "decision_function"):
        out["decision"] = np.asarray(model.decision_function(c["Xt"]), dtype=float).tolist()
    if c["wrapper"] == "ovr" and c["component"] in (*MARGIN_SVC_COMPONENTS, *PROBABILITY_SVC_COMPONENTS):
        assert hasattr(model, "predict_proba") == (c["component"] in PROBABILITY_SVC_COMPONENTS)
    if c["wrapper"] == "ovr" and hasattr(model, "predict_proba"):
        out["proba"] = model.predict_proba(c["Xt"]).tolist()
    if c["component"] in KERNEL_RIDGE_COMPONENTS and c["wrapper"] == "ovr":
        out["scores"] = np.array([e.predict(c["Xt"]) for e in model.estimators_]).T.tolist()
    if c["component"] in PAIRWISE_COMPONENTS and c["wrapper"] == "ovo":
        out["pairwise_indices"] = [indices.tolist() for indices in model.pairwise_indices_]
    if c["wrapper"] == "oc":
        out["code_book"] = model.code_book_.tolist()
        out["scores"] = np.array([_predict_binary(e, c["Xt"]) for e in model.estimators_]).T.tolist()
    if first_book is not None:
        out["first_book"] = first_book
        out["next_uniform"] = random_state.uniform()
    return out


def exact_tie(ref, row, a, b):
    """Whether codewords a and b are both nearest to row in exact arithmetic."""
    y = [Fraction(v) for v in ref["scores"][row]]
    dist = [sum((v - Fraction(bit)) ** 2 for v, bit in zip(y, word)) for word in ref["code_book"]]
    index = {label: i for i, label in enumerate(ref["classes"])}
    return dist[index[a]] == dist[index[b]] == min(dist)


def target_source(values, label):
    if label is None:
        return "StringTarget([" + ", ".join(json.dumps(str(v)) for v in values) + "])"
    if values.ndim == 2:
        return f"mat({matrix(values)}).astype[{label}]()"
    return f"vec[{label}]([{', '.join(lit(v) for v in values)}])"


def native_source(all_cases, expected):
    header = driver([]).split("def main() raises:")[0]
    header += '''
from moxie.multiclass import BinaryAdapter, OneVsOneClassifier, OutputCodeClassifier, StringLabels, StringTarget
from moxie.base import clone
from moxie.utils._random import RandomState
from moxie.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from moxie.dummy import DummyClassifier
from moxie.kernel_ridge import KernelRidge
from moxie.linear_model import LogisticRegression, RidgeClassifier
from moxie.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, IntListDomain, MultinomialNB, NumericDomain, StringDomain
from moxie.neighbors import KNeighborsClassifier
from moxie.svm import LinearSVC, NuSVC, SVC
from moxie.tree import DecisionTreeClassifier
from std.testing import assert_equal, assert_raises


def emit(name: String, values: List[String]):
    var line = String('"') + name + '": ['
    for i in range(len(values)):
        line += (", " if i else "") + String('"') + values[i] + '"'
    print(line + "],")


def emit(name: String, y: StringTarget) raises:
    emit(name, y.values())

'''
    body = []
    for i, (c, ref) in enumerate(zip(all_cases, expected)):
        dtype = "DType." + c["dtype"]
        ctype = COMPONENT_TYPE[c["component"]].format(dtype=dtype)
        component = COMPONENTS[c["component"]][1].format(dtype=dtype)
        cls = {"ovr": "OneVsRestClassifier", "ovo": "OneVsOneClassifier", "oc": "OutputCodeClassifier"}[c["wrapper"]]
        if c["labels"] == "string":
            params = f"{ctype}, {dtype}, kind=StringLabels"
            label = None
        else:
            label = "DType.float64" if c["labels"] == "float64" else "DType.int64"
            params = f"{ctype}, {dtype}, {label}"

        extra = (f", code_size={lit(c['code_size'])}, random_state={c['seed']}" if c["wrapper"] == "oc" else "")
        body += [
            f"# {c['name']}", "@no_inline", f"def case_{i}() raises:",
            f"    var X = mat({matrix(c['X'])}).astype[{dtype}]()",
            f"    var Xt = mat({matrix(c['Xt'])}).astype[{dtype}]()",
            f"    var y = {target_source(c['y'], label)}",
            f"    var m = {cls}[{params}]({component}{extra})",
        ]
        if c.get("borrow_stream"):
            body += [
                f"    var stream = RandomState({c['seed']})",
                "    _ = stream.uniform()",
                "    _ = m.fit(X, y, random_state=stream)",
                f"    print('{{\"case\": {i},')",
                "    emit('first_book', m.code_book_)",
                "    _ = m.fit(X, y, random_state=stream)",
                "    print('\"next_uniform\":', stream.uniform(), ',')",
            ]
        elif c.get("incremental"):
            mid = len(c["y"]) // 2
            known = "StringTarget" if label is None else f"NDArray[{label}]"
            first = matrix(c["X"][:mid])
            second = matrix(c["X"][mid:])
            body.append(f"    var classes = Optional[{known}]({target_source(np.unique(c['y']), label)})")
            if "weights" in c:
                body += [
                    '    _ = m.estimator.estimator.set_partial_fit_request(sample_weight=String("batch_weight"))',
                    "    var metadata = Dict[String, List[Float64]]()",
                    f'    metadata["batch_weight"] = {c["weights"][:mid].tolist()}',
                ]
            weight_arg = ", metadata=metadata" if "weights" in c else ""
            body.append(
                f"    _ = m.partial_fit(mat({first}).astype[{dtype}](), "
                f"{target_source(c['y'][:mid], label)}, classes^{weight_arg})"
            )
            if "weights" in c:
                body.append(f'    metadata["batch_weight"] = {c["weights"][mid:].tolist()}')
            body.append(
                f"    _ = m.partial_fit(mat({second}).astype[{dtype}](), "
                f"{target_source(c['y'][mid:], label)}{weight_arg})"
            )
        elif "fit_weights" in c:
            weights = target_source(c["fit_weights"], "DType.float64")
            body += [
                '    _ = m.estimator.estimator.set_fit_request(sample_weight=String("train_weight"))',
                f"    var weights = {weights}",
                '    _ = m.fit(X, y, metadata={"train_weight": weights.copy()})',
                "    assert_equal(m.multilabel_(), True)",
                f"    var prediction: NDArray[{label}] = m.predict(Xt)",
                f"    ref classes: NDArray[{label}] = m.classes_",
                "    assert_equal(prediction.shape, Shape(Xt.shape[0], y.shape[1]))",
                "    assert_equal(classes.shape, Shape(y.shape[1]))",
                "    assert_equal(m.estimators_[2].constant(), 0)",
                "    assert_equal(m.estimators_[3].constant(), 1)",
                "    for k in range(2):",
                "        var codes = m.estimators_[k].estimator().get_classes()",
                "        assert_equal(codes.shape, Shape(2))",
                "        assert_equal(codes[Item(0)], 0)",
                "        assert_equal(codes[Item(1)], 1)",
                "    assert_equal(clone(m).__sklearn_is_fitted__(), False)",
                "    var invalid = y.copy()",
                "    invalid[Item(0, 0)] = 2",
                '    with assert_raises(contains="ValueError"):',
                '        _ = m.fit(X, invalid, metadata={"train_weight": weights.copy()})',
                "    assert_equal(m.multilabel_(), True)",
            ]
        else:
            body.append("    _ = m.fit(X, y)")
        if not c.get("borrow_stream"):
            body.append(f"    print('{{\"case\": {i},')")
        body += [
            "    emit('classes', m.get_classes())",
            "    print('\"n_estimators\":', len(m.estimators_), ',')",
            "    emit('predict', m.predict(Xt))",
            "    print('\"score\":', m.score(X, y), ',')",
        ]
        if "fit_weights" in c:
            body += [
                f"    assert_equal(m.has_predict_proba(), {str('proba' in ref)})",
                "    print('\"weighted_score\":', m.score(X, y, sample_weight=Optional(weights^)), ',')",
            ]
        if "decision" in ref:
            body.append("    emit('decision', m.decision_function(Xt))")
        if "proba" in ref:
            body.append("    emit('proba', m.predict_proba(Xt))")
        elif c["wrapper"] == "ovr" and c["component"] in MARGIN_SVC_COMPONENTS:
            body += [
                '    with assert_raises(contains="AttributeError: predict_proba is unavailable"):',
                "        _ = m.predict_proba(Xt)",
            ]
        if "class_counts" in ref:
            adapter = "m.estimators_[k].estimator()" if c["wrapper"] == "ovr" else "m.estimators_[k]"
            body += [
                "    var component_classes = NDArray[DType.int64](Shape(len(m.estimators_), 2))",
                "    var counts = NDArray[DType.float64](Shape(len(m.estimators_), 2))",
                "    for k in range(len(m.estimators_)):",
                f"        ref component = {adapter}",
                "        var codes = component.get_classes()",
                "        assert_equal(codes.shape, Shape(2))",
                "        for j in range(2):",
                "            component_classes[Item(k, j)] = codes[Item(j)]",
                "            counts[Item(k, j)] = Float64(component.estimator.class_count_.item(j))",
                "    emit('component_classes', component_classes)",
                "    emit('class_counts', counts)",
            ]
        if c["component"] == "dummy":
            body += [
                "    for k in range(len(m.estimators_)):",
                "        ref fitted = m.estimators_[k]",
                "        var key = 'dummy_classes_' + String(k)",
            ]
            if c["wrapper"] == "ovo":
                body.append("        emit(key, fitted.get_classes())")
            else:
                body += [
                    "        if fitted.is_constant():",
                    """            print('"', key, '": null,', sep='')""",
                    "        else:",
                    "            emit(key, fitted.estimator().get_classes())",
                ]
        if "pairwise_indices" in ref:
            body.append("""    print('"n_pairs":', len(m.pairwise_indices_.value()), ',')""")
            for pair in range(len(ref["pairwise_indices"])):
                body.append(f"    emit('pairwise_{pair}', m.pairwise_indices_.value()[{pair}])")
        if c["component"] in KERNEL_RIDGE_COMPONENTS and c["wrapper"] == "ovr":
            body += [
                "    var scores = NDArray[DType.float64](Shape(Xt.shape[0], len(m.estimators_)))",
                "    for k in range(len(m.estimators_)):",
                "        var response = m.estimators_[k].estimator().predict(Xt)",
                f"        ref values = response[NDArray[{dtype}]]",
                "        for i in range(Xt.shape[0]):",
                "            scores[Item(i, k)] = Float64(values[Item(i)])",
                "    emit('scores', scores)",
            ]
        if "code_book" in ref:
            body.append("    emit('code_book', m.code_book_)")
            if c["component"] in OUTPUT_CODE_RESPONSE:
                method, value = OUTPUT_CODE_RESPONSE[c["component"]]
                if c["component"] in GAUSSIAN_NB_COMPONENTS and c["dtype"] == "float32":
                    value = f"Float64({value})"
                body += [
                    "    var scores = NDArray[DType.float64](Shape(Xt.shape[0], len(m.estimators_)))",
                    "    for k in range(len(m.estimators_)):",
                    "        ref fitted = m.estimators_[k]",
                    "        if fitted.is_constant():",
                    "            for i in range(Xt.shape[0]):",
                    "                scores[Item(i, k)] = Float64(fitted.constant())",
                    "        else:",
                    f"            var response = fitted.estimator().{method}(Xt)",
                    "            for i in range(Xt.shape[0]):",
                    f"                scores[Item(i, k)] = {value}",
                    "    emit('scores', scores)",
                ]
        body.append("    print('\"end\": 0}')")
    body.append("def main() raises:")
    body += [f"    case_{i}()" for i in range(len(all_cases))]
    return header + "\n".join(body) + "\n"


def tolerance(c, key):
    if c["component"] in ("logistic", "logistic-int32-labels"):
        dtype = "logistic32" if c["dtype"] == "float32" else "logistic64"
        return TOLERANCE[f"{dtype}-proba" if key == "proba" else dtype]
    if c["component"] in KERNEL_RIDGE_COMPONENTS:
        return TOLERANCE["kernel-ridge32" if c["dtype"] == "float32" else "kernel-ridge64"]
    if c["component"] in ("linear-svc", *LINEAR_SVC_LABELS):
        rtol, atol = TOLERANCE["linear-svc"]
        return rtol, 4e-8 if key == "scores" else atol
    if c["component"] in (*SVC_COMPONENTS, *TYPED_SVC_COMPONENTS):
        return TOLERANCE["svc"]
    if c["component"] in ("lda", "qda", "qda-eigen"):
        return TOLERANCE["lda32" if c["dtype"] == "float32" else "lda64"]
    if c["component"] in GAUSSIAN_NB_COMPONENTS:
        return TOLERANCE["gaussian-nb32" if c["dtype"] == "float32" else "gaussian-nb64"]
    if c["component"] in DISCRETE_NB:
        return TOLERANCE["discrete-nb"]
    if c["component"] in ("dummy", "knn", "knn-precomputed"):
        return TOLERANCE["tree"]
    if c["component"] in ("knn-distance", "knn-precomputed-distance"):
        return TOLERANCE["knn-distance32" if c["dtype"] == "float32" else "knn-distance64"]
    if c["component"].startswith("tree"):
        return (1e-14, 1e-15) if key == "decision" else TOLERANCE["tree"]
    return TOLERANCE["ridge32" if c["dtype"] == "float32" else "ridge64"]


def run_native(group, all_cases, expected):
    source = OUT / f"production_{group}_driver.mojo"
    source.write_text(native_source(all_cases, expected))
    binary = OUT / f"production_{group}_driver"
    subprocess.run(["mojo", "build", "-O3", "--fp-mode=contract=off", "-I", ROOT / "builds/deps",
                    "-I", ROOT / "tests/multiclass", source, "-o", binary], check=True)
    got = parse(subprocess.run([binary], check=True, capture_output=True, text=True).stdout)
    assert len(got) == len(all_cases), (len(got), len(all_cases))
    return got


def main():
    groups = {
        "ridge-tree": ("ridge", "ridge-noint", "tree", "tree-depth2"),
        "logistic": ("logistic",),
        "logistic-int32-labels": ("logistic-int32-labels",),
        "output-code-stream": ("logistic",),
        "tree": ("tree", "tree-depth2"),
        **{group: ("linear-svc",) for group in LINEAR_SVC_GROUPS},
        "svc": SVC_COMPONENTS,
        "typed-svc": TYPED_SVC_COMPONENTS,
        "svc-multilabel": (),
        "lda": ("lda",),
        "qda": ("qda", "qda-eigen"),
        **{name: (name,) for name in GAUSSIAN_NB_COMPONENTS},
        **{name: (name,) for name in DISCRETE_NB},
        "kernel-ridge": KERNEL_RIDGE_COMPONENTS,
        "dummy": ("dummy",),
        "knn": ("knn", "knn-distance"),
        "knn-precomputed": KNN_PRECOMPUTED,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("all", *groups), default="all")
    selection = parser.parse_args().group
    all_cases, expected, got = [], [], []
    for group, components in groups.items():
        if selection == "all" and group == "tree":
            continue  # The combined ridge-tree group already covers native trees.
        if selection not in ("all", group):
            continue
        if group in ("ridge-tree", "tree"):
            assert Path(inspect.getfile(tree_classes)).read_bytes() == (
                REFERENCE / "sklearn/tree/_classes.py"
            ).read_bytes(), "install the pinned local scikit-learn checkout"
        if group in ("logistic", "logistic-int32-labels", "output-code-stream"):
            assert Path(inspect.getfile(LogisticRegression)).read_bytes() == (
                REFERENCE / "sklearn/linear_model/_logistic.py"
            ).read_bytes(), "install the pinned local scikit-learn checkout"
        if group in (*LINEAR_SVC_GROUPS, "logistic-int32-labels", "output-code-stream", *GAUSSIAN_NB_COMPONENTS):
            assert Path(inspect.getfile(OutputCodeClassifier)).read_bytes() == (
                REFERENCE / "sklearn/multiclass.py"
            ).read_bytes(), "install the pinned local scikit-learn checkout"
        if group in (*LINEAR_SVC_GROUPS, "svc", "typed-svc", "svc-multilabel"):
            for module in (svm_classes, svm_base):
                source = Path(inspect.getfile(module))
                assert source.read_bytes() == (
                    REFERENCE / "sklearn/svm" / source.name
                ).read_bytes(), "install the pinned local scikit-learn checkout"
        if group in ("lda", "qda"):
            assert Path(inspect.getfile(discriminant_analysis)).read_bytes() == (
                REFERENCE / "sklearn/discriminant_analysis.py"
            ).read_bytes(), "install the pinned local scikit-learn checkout"
        if group in ("knn", "knn-precomputed"):
            assert Path(inspect.getfile(neighbors_classification)).read_bytes() == (
                REFERENCE / "sklearn/neighbors/_classification.py"
            ).read_bytes(), "install the pinned local scikit-learn checkout"
        if group == "kernel-ridge":
            assert Path(inspect.getfile(KernelRidge)).read_bytes() == (
                REFERENCE / "sklearn/kernel_ridge.py"
            ).read_bytes(), "install the pinned local scikit-learn checkout"
            with np.testing.assert_raises_regex(ValueError, "estimator"):
                OutputCodeClassifier(KernelRidge()).fit([[0.0], [1.0]], [0, 1])
        batch = svc_multilabel_cases() if group == "svc-multilabel" else cases(components)
        if group == "linear-svc-zero-one-labels":
            # Decision-based OutputCode fits nonconstant columns with -1/+1.
            batch = [c for c in batch if c["wrapper"] != "oc"]
        if group in LINEAR_SVC_GROUPS:
            # Reuse the sklearn fixtures for every native label type.
            n_baseline = len(batch)
            batch += [
                dict(c, name=c["name"] + "-native-" + variant.removeprefix("linear-svc-"),
                     component=variant)
                for variant in LINEAR_SVC_GROUPS[group]
                for c in batch
            ]
        if group == "output-code-stream":
            batch = [
                dict(c, name=c["name"] + "-borrowed-stream", borrow_stream=True)
                for c in batch if c["wrapper"] == "oc"
            ]
        if group in GAUSSIAN_NB_COMPONENTS or group in DISCRETE_NB:
            assert Path(inspect.getfile(naive_bayes)).read_bytes() == (
                REFERENCE / "sklearn/naive_bayes.py"
            ).read_bytes(), "install the pinned local scikit-learn checkout"
            batch += [
                dict(c, name=c["name"] + "-incremental", incremental=True)
                for c in batch if c["wrapper"] in ("ovr", "ovo")
            ]
        if group in GAUSSIAN_NB_COMPONENTS:
            batch += [
                dict(c, name=c["name"] + "-weighted", incremental=True,
                     weights=0.5 + (np.arange(len(c["y"])) % 11) * 0.25)
                for c in batch if c["wrapper"] in ("ovr", "ovo")
                and not c.get("incremental") and c["labels"] in ("int64", "float32-features")
            ]
        if group == "dummy":
            assert Path(inspect.getfile(DummyClassifier)).read_bytes() == (
                REFERENCE / "sklearn/dummy.py"
            ).read_bytes(), "install the pinned local scikit-learn checkout"
            assert Path(inspect.getfile(OneVsRestClassifier)).read_bytes() == (
                REFERENCE / "sklearn/multiclass.py"
            ).read_bytes(), "install the pinned local scikit-learn checkout"
        ref = [reference(c) for c in batch]
        native = run_native(group, batch, ref)
        if group in LINEAR_SVC_GROUPS:
            for offset in range(n_baseline, len(native), n_baseline):
                variant_cases = native[offset:offset + n_baseline]
                for baseline, variant in zip(native[:n_baseline], variant_cases, strict=True):
                    assert all(baseline[key] == variant[key] for key in baseline if key != "case"), (
                        batch[variant["case"]]["name"],
                        "native outputs differ by component label type",
                    )
        got.extend(native)
        all_cases.extend(batch)
        expected.extend(ref)
    failures, worst, tied_rows = [], {}, []
    for c, ref, out in zip(all_cases, expected, got):
        checks = {key: ref[key] == out[key] for key in ("classes", "n_estimators", "predict", "score")}
        if "weighted_score" in ref:
            checks["weighted_score"] = ref["weighted_score"] == out["weighted_score"]
        if "code_book" in ref and not checks["predict"] and len(ref["predict"]) == len(out["predict"]):
            # sklearn resolves exact codeword ties by BLAS rounding (see output_code.md).
            rows = [i for i, (a, b) in enumerate(zip(ref["predict"], out["predict"])) if a != b]
            if all(exact_tie(ref, i, ref["predict"][i], out["predict"][i]) for i in rows):
                checks["predict"] = True
                tied_rows.append((c["name"], rows))
        if "code_book" in ref:
            checks["code_book"] = np.array_equal(ref["code_book"], out["code_book"])
        if "first_book" in ref:
            checks["first_book"] = np.array_equal(ref["first_book"], out["first_book"])
            checks["next_uniform"] = ref["next_uniform"] == out["next_uniform"]
        if "pairwise_indices" in ref:
            checks["pairwise_indices"] = out["n_pairs"] == len(ref["pairwise_indices"]) and all(
                indices == out[f"pairwise_{pair}"]
                for pair, indices in enumerate(ref["pairwise_indices"])
            )
        if "class_counts" in ref:
            checks["class_counts"] = np.array_equal(ref["class_counts"], out["class_counts"])
            checks["component_classes"] = ref["component_classes"] == out["component_classes"]
        if c["component"] == "dummy":
            checks["component_classes"] = all(
                ref[f"dummy_classes_{k}"] == out[f"dummy_classes_{k}"]
                for k in range(ref["n_estimators"])
            )
        for key in ("decision", "proba", "scores"):
            if key in ref and (key != "scores" or c["component"] in (*OUTPUT_CODE_RESPONSE, *KERNEL_RIDGE_COMPONENTS)):
                a, b = np.asarray(ref[key], float), np.asarray(out.get(key, []), float)
                rtol, atol = tolerance(c, key)
                checks[key] = a.shape == b.shape and np.allclose(b, a, rtol=rtol, atol=atol)
                if a.shape == b.shape:
                    component = c["component"].removesuffix("-noint").removesuffix("-depth2")
                    group = f"{key}-{component}-{c['dtype']}"
                    worst[group] = max(worst.get(group, 0.0), float(np.max(np.abs(a - b))))
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            failures.append((c["name"], bad))
    report = dict(sklearn=sklearn.__version__, revision=REVISION, cases=len(all_cases),
                  tolerance=TOLERANCE, max_absolute_error=worst, exact_ties=tied_rows,
                  failures=failures)
    report_name = "production-parity-report.json" if selection == "all" else f"production-{selection}-report.json"
    (OUT / report_name).write_text(json.dumps(report, indent=2))
    if failures:
        for name, bad in failures:
            print("FAIL", name, bad)
        sys.exit(1)
    print(f"PASS: {len(all_cases)} production-component cases ({selection}) "
          f"match scikit-learn {sklearn.__version__}; max absolute error {worst}; "
          f"OutputCode rows resolved differently at exact codeword ties: {tied_rows}")


if __name__ == "__main__":
    main()
