# Public API implementation status

RandomForestClassifier/Regressor and ExtraTreesClassifier/Regressor are
implemented in `_forest`; see [forests.md](forests.md).
[HistGradientBoostingClassifier](hgb-classifier.md) and
[HistGradientBoostingRegressor](hgb-regressor.md) support dense arrays and
[named tables with categorical columns](hgb-categorical.md).
[GradientBoostingClassifier](gradient-boosting-classifier.md) and
[GradientBoostingRegressor](gradient-boosting-regressor.md) implement dense CART boosting.
[VotingClassifier](voting-classifier.md) and [VotingRegressor](voting-regressor.md)
fit heterogeneous native estimators over dense arrays.
[StackingClassifier](stacking-classifier.md) and
[StackingRegressor](stacking-regressor.md) use native out-of-fold predictions.
[AdaBoostClassifier](adaboost-classifier.md) implements dense SAMME boosting.
[AdaBoostRegressor](adaboost-regressor.md) implements dense AdaBoost.R2.
[BaggingClassifier](bagging-classifier.md) and [BaggingRegressor](bagging-regressor.md)
implement dense bootstrap aggregation.
[IsolationForest](isolation-forest.md) implements dense anomaly detection.
[RandomTreesEmbedding](random-trees-embedding.md) implements dense one-hot leaf
embeddings. Use `sparse_output=False` for this path.
[BaseEnsemble](forest_engine.md) provides typed member storage and inspection.

## Compile the API

From Moxie's root, run `pixi run ensemble-build`. This assembles the root
`DEPENDENCIES.json` and precompiles the complete public namespace, including
all concrete ensemble estimators. Sources belong to Moxie;
`EXPORTS.json` in this family is checked against the root manifest.
