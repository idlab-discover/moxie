# Multioutput estimators

Moxie owns `MultiOutputClassifier`, `MultiOutputRegressor`, `ClassifierChain`,
and `RegressorChain` in `src/moxie/multioutput.mojo`. Layout helpers and capability
contracts live in adjacent private modules. The retired sibling is not a build
input; its Git history preserves the original implementation.

- [Native API](api-surface.md) covers parameters, learned attributes and composition.
- [Scope](scope.md) records supported behavior and deferred features.
- [Plumbing](plumbing.md) specifies layout helpers, CV and validation.
- [Production example](../../examples/multioutput.mojo) uses DummyRegressor.

Tests live in `tests/multioutput/`. Run
`pixi run python tools/multioutput_checks.py test` followed by
`pixi run python tools/multioutput_checks.py parity-only` for focused validation.
The parity oracle uses scikit-learn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. The comparisons cover a test
component and production `Ridge`, `RidgeClassifier`, `RandomForestClassifier`,
`LogisticRegression`, `DecisionTreeClassifier`, `KNeighborsClassifier`,
`GaussianNB`, `LinearDiscriminantAnalysis`, `DummyClassifier`, and `SVC`
components. Labels, orders, and the tested tree, KNN, dummy and seeded forest
probabilities match exactly. The SVC chain uses the SVM family's decision
tolerances of `rtol=3e-5` and `atol=3e-6`.
Float64 scores and Ridge outputs use 1e-12 and Float32 Ridge outputs 2e-5. Logistic
probabilities use a 2e-6 absolute tolerance for differences in L-BFGS iterates.
`ClassifierChain.predict_log_proba` uses Numax Float64 `log`. Parity checks
fractional probabilities from Float32-input tree and Float64-input dummy
chains with an absolute tolerance of 2e-15 for rounding and serialization.
Probabilities of zero and one map exactly to negative infinity and zero.
Run `python tests/multioutput/parity.py --strided-responses` after building
`test_responses` to compare skipped and reversed Float32 probability and
decision views with Float64 wrapper outputs, including the out-of-fold
decisions used to train the next chain link. These fixture values match exactly.
Run `python tests/multioutput/parity.py --strided-fit-weights` after building
`test_strided_fit_weights`. It checks all four wrappers with Float32 Ridge
components and stepped or reversed Float64 sample weights. Labels match
exactly. Predictions and decisions use `rtol=2e-5` and `atol=2e-6` for
Float32 arithmetic and differences in chain augmentation dtype.
Weighted GaussianNB uses 1e-12 for differences in accumulation order and
log-probability normalization. The same bound covers incremental GaussianNB
and GaussianNB chain CV with native List labels. Parallel parity covers weighted
Ridge in both dtypes and weighted and incremental GaussianNB with native List
labels, all with `n_jobs=2`. Float64 LDA probabilities use
1e-12 for differences in the SVD and probability normalization.
Chain CV parity exercises native KFold and integer CV for both chain types,
including stratified classifier responses and missing classes in forest and
tree folds. Build `test_int32_chain_cv` and run
`python tests/multioutput/parity.py --int32-chain-cv` to compare predictions,
probabilities, and out-of-fold features for Int32 targets exactly.
Build `test_chain_cv_warnings` and run
`python tests/multioutput/parity.py --chain-cv-warnings` to compare warning
categories, messages and order exactly for built-in stratified and
unstratified chain CV.
Build `test_shuffled_chain_cv` and run
`python tests/multioutput/parity.py --shuffled-chain-cv` to compare shuffled
KFold and StratifiedKFold with no splitter seed. The fixture compares chain
orders, augmented training matrices, predictions, and subsequent default
stream draws exactly across repeated fits.
Mixed-dtype parity covers Float32 input with Float64 augmentation
using Ridge and RidgeClassifier, with the same 1e-12 tolerance as the other
Float64 Ridge cases. Fit metadata parity covers standard-name regression
weights and aliased GaussianNB weights with independent fits and chain CV.
Run `python tests/multioutput/parity.py --fit-params` after building
`test_fit_params` to compare predictions after independent and chain fits
with additional component arguments, repeated fits, and the feature passed
to the second chain link with and without CV. The same fixture covers
routing a list by alias and a Boolean by its original name, including
cloning a configured wrapper and fitting both chains with CV. It also
compares trait-generic parent forwarding for all four wrappers with
scikit-learn Pipeline routing. These comparisons are exact.
Run `python tests/multioutput/parity.py --partial-fit-params` after building
`test_partial_fit_params` to compare incremental predictions and classifier
class order exactly against the pinned reference. The fixture covers direct
and trait-generic parent forwarding, aliased metadata, omitted values and
rejection of unexpected keys.
Incremental metadata parity covers standard-name weights and aliases across
successive GaussianNB and MLPRegressor batches, including signed weights for
GaussianNB. MLPRegressor predictions use 2e-6 for Float32 and 1e-12 for
Float64 to account for differences in arithmetic order.
Random-order parity checks permutations and subsequent RNG draws exactly
across both chains. It also checks predictions with configured CV and
weighted fit. Named-input contracts cover fitted name ownership, cloning, refit,
mismatch errors, incremental updates, weights and CV. With pandas available in the
oracle's Python environment, run `python tests/multioutput/parity.py --named`
after building the family test binaries. This also checks the four scikit-learn
wrappers with named DataFrame inputs, including rejection of renamed columns.
Mixed numeric tables use Float32, Float64, Int64 and Boolean columns. The
named oracle compares all four wrappers' predictions and both classifiers'
probabilities exactly on that fixture. Run
`python tests/multioutput/parity.py --string-labels` after building
`test_string_labels` to compare independent string-label predictions, class
order, probabilities, subset accuracy, and incremental predictions exactly.
Run `python tests/multioutput/parity.py --nested-fit-metadata` after building
`test_nested_fit_metadata` to compare all four wrappers with nested Pipelines
and separate weight aliases, including when each wrapper is itself a Pipeline
step. The chain comparisons cover teacher forcing and unweighted out-of-fold
responses with weighted full-data links. Classifier labels compare exactly.
Probabilities, fitted scaler statistics, GaussianNB class counts, and Ridge
predictions use absolute and relative tolerances of `1e-12` for Float64 rounding.
The Float32 routing fixture uses `2e-5` for scaler statistics and Ridge
predictions to account for Float32 arithmetic and chain augmentation.

Run `python tests/multioutput/parity.py --chain-string-labels` after building
`test_chain_string_labels`. The oracle fits scikit-learn chains on sorted
per-output Int64 codes and decodes their predictions. It compares the decoded
labels and weighted subset accuracy exactly. GaussianNB probability and log
probability responses use 1e-12 absolute and relative tolerance for arithmetic
order differences. The fixture covers weighted teacher forcing, reversed link
order, and integer CV with probability responses.
Side-by-side notebooks for the gallery examples live in `notebooks/multioutput/`.
The classifier-chain notebook uses dense logistic regression in
`OneVsRestClassifier` for the independent baseline and in ten
`ClassifierChain` models for the probability ensemble. It compares OvR class
order, indicator predictions, subset accuracy and marginal probabilities, plus
the Jaccard scores for the baseline, each chain and the ensemble. Seeded
synthetic count data make the example runnable offline. Run it with
`pixi run -e notebooks notebooks notebooks/multioutput/plot_classifier_chain_yeast.ipynb`.

Toolchain compatibility remains Mojo 1.0.0 and MAX 26.5.0 through Moxie's Pixi
lock. Shared numerical and random sources are assembled live.

## Estimator tags

Call `get_tags(model)` from `moxie.base` on any of the four wrappers,
before or after fit. The result is a value snapshot. All four wrappers
report two-dimensional input support and set the one-dimensional input
tag to false. The classifier wrappers set `_skip_test=True`, matching
scikit-learn's generic estimator-check flag. All four report
`target_tags.required=True`, `single_output=False`, and `multi_output=True`,
matching scikit-learn's tags. A one-column target matrix is valid in the
native API. The parity runner compares all six tag fields exactly. The
classifier and regressor capability traits identify the estimator kind.

## Model files

Use the experimental [native model file API](../serialization.md) with a
`MultiOutputRegressorSchema`, `MultiOutputClassifierSchema`,
`RegressorChainSchema` or `ClassifierChainSchema` from
`moxie.multioutput_serialization`. Supply the component type and its schema at
compile time. Specify the wrapper's feature and target dtypes when they differ
from the defaults. For example, use
`MultiOutputClassifierSchema[DummyClassifier[], DummyClassifierSchema[]]`
for a Float64-input `DummyClassifier` with Int64 targets.

```mojo
from moxie.dummy import DummyRegressor
from moxie.dummy_serialization import DummyRegressorSchema
from moxie.multioutput_serialization import MultiOutputRegressorSchema
from moxie.serialization import load_model, save_model

comptime Schema = MultiOutputRegressorSchema[DummyRegressor[], DummyRegressorSchema[]]
save_model[Schema](model, "regressor.moxie")
var restored = load_model[Schema]("regressor.moxie")
```

For `MultiOutputClassifier[E, string_labels=True]`, also select
`string_labels=True` on its model schema. For example, a string-label wrapper
around `DummyClassifier[]` uses:

```mojo
from moxie.dummy import DummyClassifier
from moxie.dummy_serialization import DummyClassifierSchema
from moxie.multioutput_serialization import MultiOutputClassifierSchema
from moxie.serialization import load_model, save_model

comptime Schema = MultiOutputClassifierSchema[
    DummyClassifier[], DummyClassifierSchema[], string_labels=True,
]
save_model[Schema](model, "classifier.moxie")
var restored = load_model[Schema]("classifier.moxie")
```

Each schema preserves the configured estimator and `n_jobs` separately from
the fitted components and feature names. Loading reconstructs both fitted and
unfitted models without fitting. Each classifier also restores one ordered
`classes_` vector per output in the original label dtype or as a `List[String]`.
String archives store length-prefixed UTF-8 class labels in the manifest and
require the matching string-label schema when loading. The component
schema validates its own state. The wrapper validates fitted-state consistency,
feature names, component order and fitted status, and the classifier's class
vector count, shape, and labels. When an independent classifier's component
implements `ClassifierClasses`, the saved class order must match the fitted
component's probability columns. All component arrays count toward the shared
archive limits.

Both chain schemas take `[E, Component, dtype, label, feature_dtype]` and save
the configured order, random seed, verbosity, chain method and built-in CV
configuration (`None`, integer fold count, `KFold`, `StratifiedKFold` or
`ChainFolds`). They verify that the learned order is a permutation with one
fitted link per output and restore those links in chain order. Use the
chain's input, target and augmentation dtypes when selecting the schema.
`ClassifierChainSchema` stores sorted class domains in learned link order.
It restores the exposed class order from components implementing
`ClassifierClasses`, including when loading existing version 1 files. It keeps
the configured `chain_method` string or preference list separately from the
resolved `chain_method_` used by the fitted links. Fixed fold indices are
stored in the manifest and count toward its size limit.
Use `ClassifierChainSchema[E, Component, string_labels=True]` with a UTF-8
classifier chain. The schema stores the original strings, including embedded
NULs, and restores their mapping to the Int64 codes used by components. The
numeric and UTF-8 schemas each require the corresponding archive label tag.
For a custom constructor `cv`, pass the concrete `ChainSplitter` type and
a matching `ModelSchema`. The splitter schema owns its archive ID, version,
configuration validation, and reconstruction.

```mojo
comptime Schema = RegressorChainSchema[
    DummyRegressor[], DummyRegressorSchema[],
    Splitter=MySplitter, cv_schema=MySplitterSchema,
]
save_model[Schema](chain, "chain.moxie")
var restored = load_model[Schema]("chain.moxie")
```

The same parameters work with `ClassifierChainSchema`. The caller selects the
schema when loading. Splitter arrays use the `cv/` prefix and count toward
shared archive limits. The restored splitter supplies CV on a subsequent fit.
A per-fit provider or borrowed random stream is fit input, and its learned
effects are saved in the links and order.

After building `tests/multioutput/test_serialization.mojo`, run
`python tests/multioutput/parity.py --persistence` to compare the restored
weighted DummyRegressor predictions and weighted DummyClassifier predictions,
classes, scores, and probabilities with the pinned scikit-learn fixtures,
including UTF-8 classes and predictions for both classifiers.
The independent estimators exercise Float32 and Float64 features. The
chain fixtures check exact predictions, scores and learned orders with Float32
input and Float64 augmentation. The regressor uses seeded KFold. The classifier
uses integer CV and checks class order and probabilities after changing the
configured chain method. The custom splitter fixtures compare both restored
chains against scikit-learn with seeded folds that depend on the augmented
feature count.

## Boolean target validation

After compiling `tests/multioutput/test_boolean_targets.mojo`, run
`python tests/multioutput/parity.py --boolean-targets`. The fixture uses a
Boolean-target GaussianNB in both classifier wrappers. It compares labels,
class order and scores exactly, and probabilities within 1e-12 relative or
1e-14 absolute tolerance for floating-point differences in GaussianNB.
It covers integer CV, explicit native splitters, and class-column alignment
when one training fold sees only `True`.

## Capability contracts

| Contract | Shared capabilities |
| --- | --- |
| `MultiOutputClassifierAPI` | `ClassifierMixin` |
| `MultiOutputRegressorAPI` | `RegressorMixin` |
| `MultiOutputProbability` | `MultiOutputClassifierAPI`, `ProbabilityPredictor` |

Independent probabilities are a list of matrices. Classifier-chain probabilities
and decisions are matrices in original target order. Optional capabilities depend
on the component traits and remain absent for unsupported components.
