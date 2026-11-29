"""ExtraTree defaults over the decision-tree owner and shared random splitter."""
from moxie.tree._classes import BaseDecisionTree

comptime ExtraTreeClassifier[label_dtype: DType = DType.float64, string_labels: Bool = False, feature_dtype: DType = DType.float32] = BaseDecisionTree[True, True, label_dtype, string_labels, feature_dtype]
comptime ExtraTreeRegressor[feature_dtype: DType = DType.float32] = BaseDecisionTree[False, True, feature_dtype=feature_dtype]
