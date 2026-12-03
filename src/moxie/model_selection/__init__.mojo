"""Dense model selection, owned by Moxie."""

from moxie.model_selection._api import (
    HalvingGridSearchCV,
    HalvingRandomSearchCV,
)
from moxie.model_selection._base import (
    CrossValidator,
    PredictiveSearch,
    SearchEstimator,
)
from moxie.model_selection._candidates import (
    Candidate,
    ParameterCandidates,
    ParameterDistribution,
)
from moxie.model_selection._classification_scoring import (
    Accuracy,
    F1Macro,
    PrecisionMacro,
    RecallMacro,
)
from moxie.model_selection._classification_threshold import (
    FixedThresholdClassifier,
    FixedThresholdParams,
    ThresholdCVResults,
    TunedThresholdClassifierCV,
    TunedThresholdParams,
)
from moxie.model_selection._evaluation import (
    clone_fit_score,
    EstimatorScore,
    FitAdapter,
    NegMeanAbsoluteError,
    NegMeanSquaredError,
    NegRootMeanSquaredError,
    ParameterAdapter,
    TypedScorer,
)
from moxie.model_selection._indices import (
    IndexArray,
    IndexSplit,
    SplitCursor,
    validate_indices,
)
from moxie.model_selection._plot import (
    CurveArtist,
    CurveAxes,
    CurveFigure,
    LearningCurveDisplay,
    ValidationCurveDisplay,
)
from moxie.model_selection._results import (
    ErrorPolicy,
    FitStatus,
    RefitSelector,
    require_refit,
    ScoreTable,
    validate_refit_index,
)
from moxie.model_selection._search import (
    DenseSupervisedAdapter,
    DenseUnsupervisedSearchAdapter,
    GridSearchCV,
    RandomizedSearchCV,
    RoutedSearchScoringAdapter,
    SearchAdapter,
    SearchParams,
    SearchRefit,
    SearchRefitPolicy,
    SearchResults,
    SearchScorer,
)
from moxie.model_selection._search_parameters import (
    DiscreteDistribution,
    ParameterDomain,
    ParameterGrid,
    ParameterSampler,
)
from moxie.model_selection._split import (
    BaseCrossValidator,
    BaseShuffleSplit,
    check_cv,
    CheckedCV,
    GroupKFold,
    GroupShuffleSplit,
    IterableCV,
    KFold,
    LeaveOneGroupOut,
    LeaveOneOut,
    LeavePGroupsOut,
    LeavePOut,
    PredefinedSplit,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    select_rows,
    ShuffleSplit,
    SplitLabels,
    SplitSize,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
    TimeSeriesSplit,
    train_test_split,
    TrainTestPartition,
)
from moxie.model_selection._validation import (
    ClassPredictionAdapter,
    ClassResponse,
    cross_val_predict,
    cross_val_score,
    cross_validate,
    CVAdapter,
    CVClassPrediction,
    CVResult,
    DefaultCVAdapter,
    DenseUnsupervisedAdapter,
    encode_prediction_target,
    FixedPermutationCV,
    IncrementalCVAdapter,
    learning_curve,
    LearningCurveResult,
    permutation_test_score,
    PermutationCV,
    PermutationTestResult,
    PredictionAdapter,
    RoutedPredictionAdapter,
    RoutedScoringAdapter,
    RoutedStringPredictionAdapter,
    StringPredictionAdapter,
    validation_curve,
)
