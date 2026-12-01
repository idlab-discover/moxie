# Ensemble

Moxie owns `moxie.ensemble` in `src/moxie/ensemble`. This directory contains
its tests, examples, documentation, license assets and focused validation tools.
The standalone ensemble checkout is no longer a build dependency.

Implemented: RandomForestClassifier, RandomForestRegressor,
ExtraTreesClassifier, ExtraTreesRegressor, BaseEnsemble, the shared dense
forest/sampling engine, dense histogram gradient boosting
[classification](docs/hgb-classifier.md) and [regression](docs/hgb-regressor.md),
and dense CART gradient boosting for
[classification](docs/gradient-boosting-classifier.md) and
[regression](docs/gradient-boosting-regressor.md), plus dense
[VotingClassifier](docs/voting-classifier.md) and
[VotingRegressor](docs/voting-regressor.md),
[StackingClassifier](docs/stacking-classifier.md),
[StackingRegressor](docs/stacking-regressor.md),
[AdaBoostClassifier](docs/adaboost-classifier.md) and
[AdaBoostRegressor](docs/adaboost-regressor.md),
[BaggingClassifier](docs/bagging-classifier.md),
[BaggingRegressor](docs/bagging-regressor.md),
[IsolationForest](docs/isolation-forest.md), and
[RandomTreesEmbedding](docs/random-trees-embedding.md).
See [forests](docs/forests.md), [scope](docs/scope.md), and
[API status](docs/api-surface.md) for supported inputs and limitations. The private
[histogram bin mapper](docs/hgb-binning.md),
[node histograms](docs/hgb-histograms.md),
[splitter](docs/hgb-splitting.md),
[tree grower](docs/hgb-grower.md), and
[regression and classification losses](docs/hgb-losses.md) have focused contract and parity checks.

Run from the Moxie root, using its locked toolchain:

```sh
pixi run ensemble-build
pixi run ensemble-test
pixi run ensemble-start
pixi run ensemble-prepare-oracle
pixi run ensemble-parity
```

The tests assemble the full public namespace and two isolated consumers using
Moxie's current dependency manifest. They check module ownership, shared arrays,
clone lifecycle, missing-source failures and export/module collisions.
The oracle is built from local scikit-learn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b` into this family's ignored builds directory.
Sampling, engine and public-estimator comparisons retain their existing exact
comparisons and documented floating-point tolerances. They do not establish
full sklearn parity.

Examples are in [examples](examples). After building, run
`families/ensemble/builds/forest_engine_example` or `plumbing_example` there.
[Provenance](PROVENANCE.json) records the original source and transferred modules.
The original compatible Pixi manifest and lock are retained in `toolchain/` as
provenance; Moxie's root Pixi environment runs all current commands.
