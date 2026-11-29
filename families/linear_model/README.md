# Linear models

Moxie owns the dense Float32/Float64 implementations of `LinearRegression`,
`Ridge`, `RidgeCV`, `RidgeClassifier`, `RidgeClassifierCV`, `ridge_regression`,
`ElasticNet`, `Lasso`, `MultiTaskElasticNet`, `MultiTaskLasso`, `ElasticNetCV`,
`LassoCV`, `MultiTaskElasticNetCV`, `MultiTaskLassoCV`, `BayesianRidge`, and
`LogisticRegression`. Import them from `moxie.linear_model`. Implementation modules
live in `../../src/moxie/linear_model`; this directory owns their tests,
examples, documentation, and internal-engine validation.

From the Moxie root:

```sh
pixi run linear-model-build
pixi run linear-model-test
pixi run linear-model-parity
pixi run linear-model-start
```

The build assembles Moxie's complete public namespace in `builds/deps`.
Compile applications with `-I builds/deps`. Focused family and child checks
also create isolated namespaces from their live dependency manifests. Root
`build`, `test`, and `parity` include the corresponding linear-model checks.

The family is partial. ElasticNet/Lasso support cyclic and random residual and
Gram solving. Ridge supports auto, svd, cholesky, lsqr, sparse_cg, sag, saga,
and positive lbfgs on dense inputs. BayesianRidge supports posterior covariance
and predictive uncertainty. LogisticRegression supports binary and multinomial
L-BFGS, Newton-CG, Newton-Cholesky, Newton-CD-Gram, SAG and SAGA fits with
L2 or no penalty. Newton-CD-Gram, SAGA and binary Newton-CD also support L1
and elastic net. Binary LIBLINEAR supports L1 and L2. See the
[coverage table](docs/coverage.md), [scope](docs/scope.md), and
[public API](docs/api-surface.md) for the supported contract.

The implemented estimators compose like their scikit-learn counterparts:
- inside `moxie.pipeline` pipelines, for example after `StandardScaler`,
  `PolynomialFeatures` or `SplineTransformer`;
- through `clone`, nested typed `set_params` and `TransformedTargetRegressor`;
- in `moxie.model_selection` `cross_val_score` and `GridSearchCV`, through
  that family's typed adapters.

See `tests/test_composition.mojo` and the side-by-side notebooks in
`notebooks/linear_model/`.

The standalone checkout is not a dependency. Its source revision and module
relocations are recorded in [PROVENANCE.json](PROVENANCE.json). Historical
scaffold declarations remain in that repository's Git history and are not
exported by Moxie. The original compatible Pixi locks, scikit-learn license,
and third-party notices are retained here. The oracle remains the local
scikit-learn revision `4358542a1bd39af2e7e1cbace8b9fed067473c5b`.

The existing external `mojo-linalg-linear_model` worktree supplies private
`moxie._linear_linalg` modules. Its namespace is separate from Moxie's other
linalg dependency because the worktrees have different solver implementations.
The existing `mojo-optimize-linear_model` worktree supplies NNLS and L-BFGS-B.
Both remain live external dependencies, as declared in `DEPENDENCIES.json`
at the Moxie root. This rollup does not transfer ownership of those libraries.
