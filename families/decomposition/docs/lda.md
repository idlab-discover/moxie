# Dense LatentDirichletAllocation

`LatentDirichletAllocation[DType.float32|float64]` learns topic-word Dirichlet
parameters from finite, nonnegative dense document-term counts. Float64 is the
default. `fit` supports batch and online variational Bayes; `partial_fit` makes
online updates and retains its RNG and batch counter. Ordinary `fit` resets state.

```mojo
from moxie.decomposition import LatentDirichletAllocation
var model = LatentDirichletAllocation(3, random_state=0)
var topics = model.fit_transform(counts)
var unnormalized = model.transform(counts, normalize=False)
var bound = model.score(counts)
var perplexity = model.perplexity(counts)
```

Run [the self-contained example](../examples/lda.mojo) with
`MOXIE_ESTIMATORS=lda pixi run test`. Run differential checks with
`MOXIE_ESTIMATORS=lda pixi run parity`.

Constructor names/defaults follow the local sklearn reference
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. Learned arrays `components_` and
`exp_dirichlet_component_` are optional owned arrays of shape (topics, vocabulary).
`components_` is not a normalized probability matrix. Transform outputs
(documents, topics), normalized by default. `score` returns the variational
bound; `bound_` stores final training perplexity. `n_iter_`, `n_batch_iter_`,
`doc_topic_prior_`, `topic_word_prior_` and `n_features_in_` follow the reference.
No sample weights or inverse transform are part of this estimator.

Pass a numeric `ColumnTable` with the estimator's Float32 or Float64 table dtype
to `fit`, `partial_fit`, `fit_transform`, `transform`, `score`, or
`perplexity`. Table training records column names in `feature_names_in_`.
Ordinary array refits clear the names. Incremental training takes its feature
schema from the first batch. Later named batches and named inference validate
column names and order when the model has learned names. Switching between
arrays and tables uses positional matching without a warning.
`get_feature_names_out` validates supplied input names against the learned names
and returns topic names. Table inference returns native arrays or scalars.
`perplexity` checks the fitted schema and leaves it intact. The pinned sklearn
implementation resets feature metadata during that call.

For cross-validation, the default score is the variational bound. To evaluate
held-out perplexity, pass a typed scorer and negate the loss so higher scores
indicate better fits.

```mojo
from moxie.decomposition import LatentDirichletAllocation
from moxie.model_selection import cross_val_score, cross_validate
from numojo import NDArray

def negative_perplexity(
    model: LatentDirichletAllocation[DType.float64], X_test: NDArray[DType.float64],
) raises -> Float64:
    return -model.perplexity(X_test)

var model = LatentDirichletAllocation(random_state=0)
var scores = cross_val_score(model, counts, cv=3, scoring=negative_perplexity)
var diagnostics = cross_validate(
    model, counts, cv=3, scoring=negative_perplexity,
    return_train_score=True, return_estimator=True, return_indices=True,
)
```

Read held-out scores from `diagnostics.scores.test_scores` and training scores
from `diagnostics.scores.train_scores.value()` at `(0, fold, 0)`. The optional
`estimators` and `indices` lists follow the same fold order.

Mojo adaptations: fit/partial_fit/set_params mutate and return a mutable reference to self;
get_params returns a typed record and clone is unfitted. `model.copy()`
preserves fitted arrays, the batch counter and the random stream independently,
so the copy can continue with `partial_fit`. The record supports
all settings; named set_params updates support the common iteration, component,
batch, method and seed settings. Random state accepts an integer or None;
None uses the shared entropy context. Arrays preserve the selected compile-time
dtype and accept strided inputs, copied to owned contiguous working arrays.
Inference rejects feature-count mismatches without resetting feature metadata.

Only `n_jobs=None` or `1` is supported. Other values raise explicitly: sklearn's
parallel document partitioning changes random initialization. Verbose is
accepted but does not print progress. Python callbacks, metadata routing,
non-native output containers and sparse counts are unsupported.

The E-step uses the reference's AS 103 digamma approximation, not a general
special-function replacement; scalar `exp`/`log` go through the platform libm
(as NumPy does; `std.math` versions are off by up to ~1e-10) and log-gamma uses
Mojo's standard library. `random_state_` (the seeded stream used for the
initial `components_`) is stored as in the reference. No Python executes during learning or inference. Parity checks use
pinned `_lda.py` and compile its pinned `_online_lda_fast.pyx` for the oracle.
Float64 tolerance is 1e-7; Float32 is 2e-3, allowing rounding differences through
iterative variational updates and tolerance-dependent stopping. Array comparisons
use that relative tolerance and a maximum-value-scaled absolute tolerance;
iteration counters are exact. Contract tests separately cover unfitted calls,
refits, clone, parameters, negative/nonfinite/empty inputs and reversed strides.
After building the LDA driver, run
`pixi run python families/decomposition/tests/lda/parity.py --named` from the
repository root with pandas installed to compare the named paths and exact
feature names.
