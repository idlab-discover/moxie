# Online dictionary learning

`MiniBatchDictionaryLearning` learns dictionary atoms from dense Float32 or
Float64 NuMojo matrices with samples in rows. `fit` cycles through
mini-batches for up to `max_iter` epochs and shuffles the training rows once
when `shuffle=True`. `partial_fit` processes its entire argument as one batch
in input order. It retains the dictionary, sufficient statistics and random
stream across calls. An ordinary `fit` starts over from the configured
initializer and seed. Both methods return a mutable borrow and accept an
ignored optional dense target.

```mojo
from moxie.decomposition import MiniBatchDictionaryLearning, dict_learning_online

var model = MiniBatchDictionaryLearning(
    4, batch_size=8, fit_algorithm="cd", transform_algorithm="lasso_cd", random_state=0,
)
_ = model.partial_fit(first_batch).partial_fit(second_batch)
var code = model.transform(held_out)
var reconstruction = model.inverse_transform(code)

var result = dict_learning_online(training, 4, batch_size=8, random_state=0)
var dictionary = result.dictionary
```

`components_` has shape (atoms, features). `n_steps_` counts processed
mini-batches. `n_iter_` counts epochs started by the most recent ordinary fit,
including a shortened final epoch. For a model trained only with
`partial_fit`, this integer field is zero. Scikit-learn only creates
`n_iter_` during ordinary fit and stores it as a floating-point value.
`get_n_features_in()` and `get_feature_names_out()` require a fitted model.

`fit_transform` fits the model and recodes the full input using the transform
parameters. Transform defaults to OMP, and the five dense coding modes follow
the [sparse coding contract](sparse_coding.md). When `transform_alpha` is omitted
the estimator uses its training `alpha`. With `split_sign=True`, codes contain
the positive part followed by the absolute value of the negative part.
Split codes retain the native dtype. Scikit-learn allocates Float64 split
codes even for Float32 inputs. Inverse transformation merges the split and
multiplies by the dictionary. The feature names contain one name per atom.

`dict_learning_online` trains the same estimator with a Lasso transform
matching the fit solver. Its owned `OnlineDictionaryLearningResult` contains
`dictionary` and an optional `code`. With `return_code=False` the function
skips the full-input transform and the optional field is empty.

## Configuration and stopping

An omitted estimator component count uses the input feature count. The
function defaults to two atoms and accepts `None` to infer the count. An
explicit `dict_init` is copied, truncated or zero-padded. Without an
initializer, the dictionary starts from randomized SVD. `random_state` is
an integer seed or `None` for a fresh entropy-seeded stream. A typed
`MiniBatchDictionaryLearningParams` record and named `set_params` support
configuration updates. Clone copies configuration into an unfitted estimator.
Clear optional parameters via the record or pass an empty inner `Optional`
to the named setter.

Both fit solvers support `positive_dict`. Use CD for positive training
codes and a positivity-compatible transform such as `lasso_cd`. With zero
CD sweeps, codes remain zero. Coding runs serially. Set `verbose` to a positive
integer to print native summaries.

Full fit can stop on dictionary change (`tol`) or lack of improvement in
the smoothed per-sample objective (`max_no_improvement`). Pass `tol=0` and
`max_no_improvement=None` to disable both criteria. A thin, raising Mojo
callback receives `(step, dictionary, batch_cost)`, where the step is
zero-based, the dictionary is borrowed after the update, and the cost is a
Float64 measured before the update. The callback runs after the stopping
check. A callback error aborts the fit before publishing its new state.
`partial_fit` runs one update without stopping checks or a callback.

Save with `MiniBatchDictionaryLearningSchema` from
`moxie.decomposition_serialization`. The restored model can continue
`partial_fit` from its saved statistics and random stream. Clear `callback`
before saving and reattach it after loading if needed for a future `fit`.
See the [model file guide](serialization.md) for schema selection.

## Numerical operations and validation

Online fitting reuses the batch [dictionary atom update](dictionary.md),
family randomized SVD, dense sparse coding and NuMojo rank-2 products. The
Numax `linalg.blas.matmul` dynamic overload expects rank-2 `TensorLike` inputs,
which would require adapting the family’s NuMojo arrays to a second tensor
interface. The small-array overload requires static square extents. The
unshuffled training path borrows mini-batch views, while shuffling uses an
owned compact copy. Statistics stay in the input dtype and apply the discount
and batch contribution in place. Cost and dictionary-change reductions
widen to Float64.

The `online_dictionary` contracts and parity driver exercise both dtypes,
with the oracle pinned to scikit-learn
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. They check continued partial fits,
seeded initialization and shuffling, early stopping, callbacks, positivity,
transform and inverse-transform values, initializer ownership and strided
input. Single-row fixtures cover function and estimator training, partial
updates after restoring fitted state, and single-row inference with split
codes or a single atom. The native driver checks exact matrix shapes for
training codes, held-out codes and reconstructions. Counts are exact.
Floating-point comparisons use absolute and relative
tolerances of 1.5e-4 for Float32 and 2e-7 for Float64 to account for SVD,
accumulated statistics and solver rounding. The Float32 CD case with a
single-row remainder uses a Float64 oracle for that mixed-buffer reference
path and compares after eight sweeps.
