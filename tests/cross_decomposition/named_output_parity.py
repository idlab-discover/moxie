"""UNIMPLEMENTED parity test: named X-only PLS training projections, schema errors and compositions.

Intent: Moxie cross-decomposition estimators with pandas output trained on named, mixed-dtype tables must match
scikit-learn's `PLSRegression`, `PLSCanonical`, `CCA`, `PLSSVD` with `set_output(transform="pandas")`: X-score
values and column names from `fit_transform`, the exact `ValueError` messages for feature-name schema mismatches
at transform, PLS inside a `ColumnTransformer` (training, reordered inference, `copy` flag), and a direct
`make_pipeline(StandardScaler(), PLSSVD)` projection.

Scenarios:
- table columns "mass" (int64), non-ASCII "age" with a-circumflex (cast to the case dtype), "taux" (float64);
  x = ((i*i+3i) % 19 - 9) reshaped 6x3; y = ((i*i+2i) % 13 - 6) (1-D for PLSRegression, 6x2 otherwise).
- estimators/dtypes: PLSRegression Float32, PLSCanonical(algorithm="svd") Float64, CCA Float64, PLSSVD Float32;
  n_components=2.
- schema errors per estimator: reordered [taux, mass, age], missing [taux, mass], extra column, and 7 unseen
  names including non-ASCII -> exact "ValueError: ..." text.
- ColumnTransformer: PLSRegression(n_components=1, copy=False) on columns [2, 0] + remainder "age"; names
  `plsregression__<score>`, `remainder__age`; query with shifted first column for copy True/False.
- PLSSVD pipeline: Float64 x and 2-column y; fit_transform X scores == transform(x); names checked.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- training projections 1e-7 for Float32 and 1e-10 for Float64 (pandas may promote mixed columns before
  standardization); ColumnTransformer and PLSSVD pipeline 1e-10; names and error messages exact.

Native side: tests/cross_decomposition/named_output.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/cross_decomposition/named_output_parity.py`.
"""
