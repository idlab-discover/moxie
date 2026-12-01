# Multiclass classifiers

Moxie owns `OneVsRestClassifier`, `OneVsOneClassifier`, and
`OutputCodeClassifier` under `moxie.multiclass`. They accept dense numeric or
string single-label targets. OvR also accepts dense multilabel indicators.
Implementation is in `src/moxie/multiclass.mojo` and `_multiclass_*.mojo`.
The retired sibling is not a source or build dependency.

- [OneVsRestClassifier](one_vs_rest.md)
- [OneVsOneClassifier](one_vs_one.md)
- [OutputCodeClassifier](output_code.md)
- [Component contracts](family.md) and [public API](api-surface.md)
- [Shared estimator interfaces](../interfaces.md)
- Verification notebook: [`plot_multiclass_overview`](../../notebooks/multiclass/plot_multiclass_overview.ipynb) (`pixi run -e notebooks notebooks notebooks/multiclass`)

Run from the Moxie root:

```sh
pixi run build
pixi run test
pixi run parity
# Focused build, native contracts, capability rejections and isolated consumer:
pixi run python tools/multiclass_checks.py test
# Eight parity runners, using the pinned local sklearn installation:
pixi run python tools/multiclass_checks.py parity
```

For parity, create `builds/reference-env` and install the local scikit-learn
checkout at `4358542a1bd39af2e7e1cbace8b9fed067473c5b` as described in
[the runner](../../tests/multiclass/ovr_parity.py). Most comparisons use paired test
components to establish wrapper behavior; the production runner adds real
base estimators.
All original numerical tolerances and exact comparisons are retained.

Moxie's dependency assembly supplies live shared label domains, random state,
preprocessing `label_binarize`, and numerical dependencies. The build retains
Mojo 1.0.0, MAX 26.5.0 and `--fp-mode=contract=off`. Assembly receipts and the
isolated consumer check verify Moxie ownership. No inherited framework copy or
historical source pin is used.

Mutation methods follow current Moxie fluent contracts. `fit`, `set_params`,
and supported `partial_fit` return a mutable borrow of the estimator. Optional
classes still require explicit copies when passed as owned optional values.
Transactional fit and update behavior, class ordering, capability distinctions,
reference quirks and seeded/default random-stream behavior remain unchanged.

The isolated consumer exercises all three wrappers, numeric/string labels,
probabilities, decision values, incremental updates and fluent calls.

Production components: `moxie.linear_model.RidgeClassifier` satisfies the
binary component contract directly (decision values; Float32 or Float64
features). `moxie.linear_model.LogisticRegression` works directly in all
three wrappers. See [logistic regression components](family.md#logistic-regression-components).
`moxie.tree.DecisionTreeClassifier` works directly with Float32
features and an Int64 component target. See [tree composition](family.md#decision-tree-components).
`moxie.svm.SVC`, `moxie.svm.NuSVC`, and `moxie.svm.LinearSVC` work through
[`BinaryAdapter`](family.md#binary-adapter-for-list-labels), which converts
Int64 binary codes to the component's native target type.
`moxie.discriminant_analysis.LinearDiscriminantAnalysis` and
`QuadraticDiscriminantAnalysis` work through the same adapter with their
default `Int` labels and Float32 or Float64 features.
`moxie.naive_bayes.GaussianNB` works through the adapter in both feature dtypes,
including incremental OvR and OvO with the default List labels, `StringDomain`
labels, and arrays of Boolean, signed or unsigned integer, Float32 or Float64 values.
`MultinomialNB`, `ComplementNB`, `BernoulliNB` and `CategoricalNB` work directly
with a [native Int64 array target domain](family.md#discrete-naive-bayes-components).
Single-output `moxie.dummy.DummyClassifier` works through the adapter with
integer-valued native labels and either feature dtype.
`moxie.neighbors.KNeighborsClassifier` works with dense feature matrices and
an explicit Int64 array target type. See [KNN composition](family.md#k-nearest-neighbors-components).
`moxie.kernel_ridge.KernelRidge` works directly in OvR and OvO with
Float32 or Float64 features. The wrappers fit exact 0/1 codes in the
regressor's floating target dtype and read either dtype of its native
prediction variant. For example, use `OneVsOneClassifier(KernelRidge())`
with Float64 features, or `OneVsRestClassifier[KernelRidge[DType.float32],
DType.float32](KernelRidge[DType.float32]())` with Float32 features.
OutputCode requires a decision or probability method, as in sklearn.

`tests/multiclass/production_parity.py` compares these production
compositions against pinned sklearn. Pass `--group logistic`,
`--group logistic-int32-labels`, `--group tree`,
`--group svc`, `--group typed-svc`, `--group linear-svc`, `--group lda`, `--group qda`, `--group gaussian-nb`,
`--group gaussian-nb-string`, `--group gaussian-nb-bool-labels`, `--group gaussian-nb-int8-labels`,
`--group gaussian-nb-int16-labels`, `--group gaussian-nb-int64-labels`,
`--group gaussian-nb-uint8-labels`, `--group gaussian-nb-uint16-labels`,
`--group gaussian-nb-uint32-labels`, `--group gaussian-nb-uint64-labels`,
`--group gaussian-nb-float32-labels`,
`--group gaussian-nb-float64-labels`,
`--group multinomial-nb`, `--group complement-nb`, `--group bernoulli-nb`, `--group categorical-nb`,
`--group dummy`, `--group knn` or `--group kernel-ridge` to
check one component after assembly. The SVC group checks RBF margins in all three
wrappers, OvR with probability enabled, and OvO with a precomputed kernel,
including the training indices retained for each class pair.
The typed SVC group checks Int8 SVC and string NuSVC components in all
three wrappers, including OvR probabilities for NuSVC.
`--group svc-multilabel` checks weighted OvR with `BinaryAdapter(SVC[Int8]())`
and probability-enabled SVC on dense Int64 and Float64 indicators. Set
`sample_weight="train_weight"` on the underlying SVC via `set_fit_request`, then
pass the weight array under that key in OvR's `fit(X, Y, metadata=...)`.
Predictions and class indices retain the indicator dtype. The checks compare
class order, predictions, subset accuracy, margins and marginal probabilities
against pinned scikit-learn, including always-absent and always-present labels.
The [multilabel gallery notebook](../../notebooks/cross_decomposition/plot_multilabel.ipynb)
also compares linear SVC boundaries after native PCA and CCA.
The LinearSVC group compares all three wrappers with Float64, Int8, Int16,
Int32 and string component labels using the same sklearn fixtures.
`--group linear-svc-zero-one-labels` compares OvR and OvO with Bool and
UInt8, UInt16, UInt32 and UInt64 component labels against the Float64
component label baseline and pinned sklearn.
The [precision–recall comparison](../../tests/multiclass/precision_recall_parity.py)
covers the noisy Iris multilabel section of sklearn's `plot_precision_recall`
example with an independent split and a fixed integer solver seed. With the
locked toolchain and current dependencies assembled, run
`builds/reference-env/bin/python tests/multiclass/precision_recall_parity.py`.
The native composition wraps `make_pipeline(StandardScaler(), LinearSVC(random_state=0))`
in `BinaryAdapter` before passing it to `OneVsRestClassifier`. Each fitted
pipeline receives its column as native `List[Float64]` codes while the outer
targets and predictions remain Int64 indicator matrices. The comparison
checks decisions, predictions, subset accuracy, and per-label and micro
precision–recall curves and average precision.
The [classifier-chain gallery notebook](../../notebooks/multioutput/plot_classifier_chain_yeast.ipynb)
uses `OneVsRestClassifier(LogisticRegression())` as its dense multilabel
baseline. With seeded synthetic count data, it compares the ordered label
indices, indicator predictions, subset accuracy, marginal probabilities and
samples-averaged Jaccard score against the same composition in scikit-learn.
The KernelRidge group covers linear and precomputed kernels in OvR and OvO,
including OvO's retained pairwise training indices.
The QDA group checks the default SVD solver and the eigen solver with fixed
shrinkage, including the signed decision margins used by OutputCode.
The GaussianNB groups exercise native list, `StringTarget`, and Boolean, signed
Int8, Int16 and Int64, unsigned 8- through 64-bit, Float32 and Float64 array
component labels. They check the reference's
string OvO incremental error, then compare Moxie's string predictions and decisions
against sklearn with labels encoded as sorted integers.
See [OvO string labels](one_vs_one.md#string-labels).
They also check aliased sample weights in two incremental batches for OvR and
OvO in both feature dtypes. Inner binary classes and weighted counts match
exactly. The response tolerance allows for Float32 running-moment rounding and
the different reduction order of the Float64 implementation.

Composition: the wrappers work as `Pipeline` final steps and under `clone`,
`cross_val_score` and `GridSearchCV` (nested `estimator__alpha` through the
typed deep `Params` record). Adapters and scorers may name a concrete wrapper
type (`tests/multiclass/test_concrete_adapters.mojo`) or stay generic over the
estimator (`tests/multiclass/test_composition.mojo`). Using a refitting
`GridSearchCV` as the inner component requires its adapter to expose the
multiclass feature and binary target types and supply default fit metadata.
The notebook wraps a refitting `GridSearchCV` over a Float32 decision tree in
all three wrappers. It sets `n_splits=3` on the dense adapter, so each inner
search derives its folds from the data that its wrapper passes to `fit`.
Its parameter applier maps the integer `max_depth` candidates to the typed
tree parameter record. The notebook compares all 15 outer fold scores for
each tuned strategy against scikit-learn.

`tests/multiclass/test_nested_randomized_search.mojo` exercises a refitting
`RandomizedSearchCV` inside OvR. Its seeded two-candidate draw, fold scores,
tie ranks, chosen depths, labels and probabilities can be compared with
pinned scikit-learn by passing the compiled fixture to
`tests/multiclass/nested_randomized_search_parity.py`. The fixture uses a
typed integer grid and a parameter applier for `max_depth`. It also checks
that cloning drops fitted state and editing a fitted search copy leaves the
original predictor fitted.

OutputCode accepts a caller-owned native random stream through a
[fit overload](output_code.md#configuration-and-learned-state).
OvR supports row-group and sample-weight routing into
[batch fit](one_vs_rest.md#batch-fit-metadata) and sample-weight routing into
[incremental fit](one_vs_rest.md#incremental-fit-metadata).
OvO supports row-group and sample-weight routing into [batch fit](one_vs_one.md#batch-fit-metadata)
and sample-weight routing into [incremental fit](one_vs_one.md#incremental-fit-metadata).
OutputCode supports [batch fit group and sample-weight routing](output_code.md#batch-fit-metadata).
All three wrappers support numeric `ColumnTable` batch fits and record ordered
feature names. See [named OvR inputs](one_vs_rest.md#named-inputs),
[named OvO inputs](one_vs_one.md#named-inputs), and
[named OutputCode inputs](output_code.md#named-batch-inputs).
OvR and OvO also accept named tables for incremental updates.
All three wrappers support native model files when the component has a schema.
See [OvR model files](one_vs_rest.md#native-model-files),
[OvO model files](one_vs_one.md#native-model-files) and
[OutputCode model files](output_code.md#native-model-files). Sparse inputs,
further metadata routing and bindings remain outside the supported scope.
