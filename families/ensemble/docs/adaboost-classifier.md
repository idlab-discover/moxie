# Dense AdaBoostClassifier

`AdaBoostClassifier(random_state=17)` fits decision stumps with discrete
SAMME. The default input is a Float64 feature matrix. Select
`feature_dtype=DType.float32` at compile time for a Float32 pipeline. The
default target is a Float64 label vector. The estimator also accepts a
single-column target, numeric labels in the selected `label_dtype`, and
`StringTarget` with `string_labels=True`.

Fit directly on a numeric `ColumnTable[feature_dtype]` to record the column
names in `feature_names_in_: Optional[List[String]]`. Weighted fits and
`fit_with_random_state` accept the table as well. Named prediction, decisions,
probabilities, scoring, and their staged variants validate those names in fit
order. The check also runs on one-class probability queries. Unnamed matrix
calls use positional columns without emitting sklearn's
mixed named and unnamed input warnings. A successful matrix fit clears the
names. The estimator's composition input type remains the matching NDArray.

Pass a typed native classifier as `estimator` to change the weak learner.
Its input and target types must match those of AdaBoost, its prediction must
contain one label per row, and it must implement weighted fit with Float64
weights. Decision and extra tree seeds are assigned per stage. Other members
can implement `SeededEstimator` to receive the same RNG stream. An integer
`random_state` replays the member seeds on each fit. Omission uses the shared
global stream. `fit_with_random_state` borrows a caller-owned stream for one
fit.

`get_params` and `set_params` use a typed configuration record. Fits replace
fitted members on success. `clone` retains the weak learner configuration and
starts unfitted. The training weights and errors are Float64 arrays of length
`n_estimators`. The fitted member list may be shorter after early stopping.
The fitted classifier exposes sorted `classes_`, `n_classes_`,
`n_features_in_`, and weight-averaged `feature_importances_()` when its
members supply Float64 importances. Inspect members through `estimators_`,
`len(model)` and integer indexing. Overflow warnings are available through
`fit_warnings_`.

Binary decisions are Float64 vectors and multiclass decisions are Float64
matrices in class order. `predict_proba` and `predict_log_proba` return
matrices. Staged methods return owned lists in fit order. A one-class fit returns zero decisions and
unit probabilities for its single stage. The pinned Python staged decision
path divides by zero on this input.

Run the scoped check from the repository root with the locked toolchain active
and the family oracle prepared. The import path exposes the toolchain's pandas
to the oracle while keeping the pinned scikit-learn build first.

```bash
oracle_site="$PWD/families/ensemble/builds/oracle-env/lib/python3.14/site-packages"
toolchain_site="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
PYTHONPATH="$oracle_site:$toolchain_site" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python families/ensemble/tools/check.py adaboost-classifier
```

The check exercises default and custom weak learners with `ColumnTable` and
pandas DataFrame inputs with the same column names. The fit reuses the
ensemble's NumPy-order weight reduction. The bounded SAMME logits let
probability conversion use Numax Float64 exponentials directly in the output array.
Using `numax.special.activations.softmax` would require materializing those
logits as a separate TileTensor and scanning for their maximum.

The pinned comparison uses exact labels and member seeds and `1e-12` absolute
and relative tolerances for Float64 outputs. On weighted Iris with depth-three
trees, the native and reference trees distribute importance differently between
the two petal features while their staged predictions and combined petal
importance agree. The weighted two-class fixture compares each feature
importance separately.

Reproduce the four-column Iris decision surfaces with
`python tools/run_notebooks.py notebooks/ensemble/plot_forest_iris.ipynb` in the
notebook environment. The notebook compares training scores, coarse-grid
predictions and member-tree predictions across all three feature pairs.

The [two-class gallery](../../../notebooks/ensemble/plot_adaboost_twoclass.ipynb)
compares stump-ensemble labels on the decision grid and decision scores on the
training data. The [multiclass gallery](../../../notebooks/ensemble/plot_adaboost_multiclass.ipynb)
compares held-out predictions, the staged error curve, and the weak learners'
weights and errors for the eight-leaf tree configuration. Both notebooks
document the explicit seeds used for the comparison.

The [classifier comparison gallery](../../../notebooks/pipeline/plot_classifier_comparison.ipynb)
fits AdaBoost after `StandardScaler()` on three two-feature datasets. It
compares class order, held-out accuracy, labels and probabilities, and renders
the native margins on the reference gallery grids.
