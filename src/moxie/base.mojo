"""Estimator capabilities following sklearn.base; see docs/interfaces.md."""


trait BaseEstimator(Movable):
    """Typed constructor configuration, unfitted cloning, and fitted-state query.

    Params is an estimator-specific record or mapping, never learned state.
    Concrete constructors retain sklearn keyword names and defaults.
    Mutations return a borrow of self. Explicit immutable input origins avoid
    Mojo 1.0 conversion thunks for register-passable associated types.
    """

    comptime Params: Copyable & Deinitable

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        ...

    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        ...

    def __sklearn_clone__(self) raises -> Self:
        ...

    def __sklearn_is_fitted__(self) -> Bool:
        ...


def clone[E: BaseEstimator](estimator: E) raises -> E:
    """Return an unfitted estimator with independently owned configuration."""
    return estimator.__sklearn_clone__()


@fieldwise_init
struct InputTags(ImplicitlyCopyable):
    """Array ranks supported by the general estimator contract."""

    var one_d_array: Bool
    var two_d_array: Bool


@fieldwise_init
struct TargetTags(ImplicitlyCopyable):
    """Dense target capabilities reported by an estimator."""

    var required: Bool
    var single_output: Bool
    var multi_output: Bool


struct EstimatorTags(ImplicitlyCopyable):
    """Native capabilities reported independently of fitted state."""

    var input_tags: InputTags
    var target_tags: Optional[TargetTags]
    var _skip_test: Bool

    def __init__(
        out self,
        input_tags: InputTags,
        *,
        target_tags: Optional[TargetTags] = None,
        _skip_test: Bool = False,
    ):
        self.input_tags = input_tags
        self.target_tags = target_tags
        self._skip_test = _skip_test


trait EstimatorTagsProvider(BaseEstimator):
    """Optional runtime tag query for generic consumers."""

    def __sklearn_tags__(self) -> EstimatorTags:
        ...


def get_tags[E: EstimatorTagsProvider](estimator: E) -> EstimatorTags:
    """Return an independently owned snapshot of the estimator's tags."""
    return estimator.__sklearn_tags__()


trait InputEstimator(BaseEstimator):
    comptime Input: Movable


trait TargetEstimator(InputEstimator):
    """Declare the training target type once for every trait that accepts one.

    Training traits inherit `Target` from here instead of redeclaring it, so a
    type that conforms to several of them has one `Target`, not one per trait.
    """

    comptime Target: Movable


trait TransformEstimator(InputEstimator):
    """Declare the transform result type once for transform and fit_transform."""

    comptime Transformed: Movable


trait FeatureImportancesProvider(BaseEstimator):
    """Expose an independent copy of the fitted per-feature importances."""

    comptime FeatureImportances: Movable

    def get_feature_importances(self) raises -> Self.FeatureImportances:
        """Return importances in input feature order, or raise before fit."""
        ...


trait SupervisedEstimator(TargetEstimator):

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        ...


trait UnsupervisedEstimator(TargetEstimator):
    """Accept an optional target for composition, even when it is ignored."""

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        ...


trait Predictor(InputEstimator):
    comptime Prediction: Movable

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        ...


trait SampleWeightEstimator(SupervisedEstimator):
    """Declare the supervised sample-weight type once for fit and score."""

    comptime SampleWeight: Movable


trait SupervisedScorer(SampleWeightEstimator):

    def score(
        self,
        X: Self.Input,
        y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        ...


trait ClassifierMixin(Predictor, SupervisedScorer):
    """Score is accuracy (subset accuracy for multilabel); classes_ orders columns.
    """

    pass


def is_classifier[E: BaseEstimator](estimator: E) -> Bool:
    """Return whether the estimator declares ClassifierMixin, before or after fit."""
    return conforms_to(E, ClassifierMixin)


trait ClassifierClasses(ClassifierMixin):
    """Read ordered fitted classes as an owned value in the target representation."""

    def get_classes(self) raises -> Self.Target:
        ...


trait NumericClassifierClasses(ClassifierClasses):
    """Ordered classes with a scalar dtype for numeric label selection."""

    comptime ClassLabelDType: DType


trait RegressorMixin(Predictor, SupervisedScorer):
    """Score is R2 with uniform averaging for multioutput, unless documented."""

    pass


def is_regressor[E: BaseEstimator](estimator: E) -> Bool:
    """Return whether the estimator declares RegressorMixin, before or after fit."""
    return conforms_to(E, RegressorMixin)


trait TransformerMixin(TransformEstimator):

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        ...


trait FitTransformer(TargetEstimator, TransformEstimator):
    """Separate from transform: some embeddings only support fit_transform."""

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None
    ) raises -> Self.Transformed:
        ...


trait LabeledTransform(InputEstimator):
    """Inference with statically typed labeled output."""

    comptime LabeledOutput: Movable

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        ...


trait LabeledTransformer(LabeledTransform, TargetEstimator):
    """Optional statically typed labeled output for training and inference."""

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None
    ) raises -> Self.LabeledOutput:
        ...


trait TransformOutputProvider(InputEstimator):
    """Inference in the currently selected transform result container."""

    comptime TransformOutput: Movable

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        ...


trait ConfigurableTransformOutput(TransformOutputProvider, TargetEstimator):
    """Optional runtime selection of the public transform result container."""

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        ...

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        ...


trait InverseTransformer(TransformerMixin):
    def inverse_transform(self, X: Self.Transformed) raises -> Self.Input:
        ...


trait ProbabilityPredictor(Predictor):
    comptime Probabilities: Movable

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        ...


trait ProbabilityAvailability(ProbabilityPredictor):
    """Opt in when probability methods depend on estimator configuration."""

    def has_predict_proba(self) raises -> Bool:
        """Query availability independently of fitting or inference input."""
        return True


trait LogProbabilityPredictor(ProbabilityPredictor):
    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities:
        ...


trait DecisionFunction(InputEstimator):
    comptime Decision: Movable

    def decision_function(self, X: Self.Input) raises -> Self.Decision:
        ...


trait SampleScorer(InputEstimator):
    comptime SampleScores: Movable

    def score_samples(self, X: Self.Input) raises -> Self.SampleScores:
        ...


trait UnsupervisedScorer(UnsupervisedEstimator):
    """Aggregate score available without a target."""

    def score(
        self, X: Self.Input, y: Optional[Self.Target] = None
    ) raises -> Float64:
        ...


trait WeightedUnsupervisedScorer(UnsupervisedScorer):
    """Opt-in aggregate scoring with per-sample weights and an optional target."""

    comptime ScoreWeight: Movable

    def score(
        self, X: Self.Input, y: Optional[Self.Target] = None,
        *, sample_weight: Optional[Self.ScoreWeight],
    ) raises -> Float64:
        ...


trait DensityMixin(SampleScorer, UnsupervisedScorer):
    """Score aggregation follows the estimator; score_samples is per sample."""

    pass


trait FitPredictor(UnsupervisedEstimator):
    """Fit and label the training rows."""

    comptime Labels: Movable

    def fit_predict(
        mut self, X: Self.Input, y: Optional[Self.Target] = None
    ) raises -> Self.Labels:
        ...


trait ClusterIdentity(BaseEstimator):
    """Identify a clusterer independently of its training capabilities."""

    pass


def is_clusterer[E: BaseEstimator](estimator: E) -> Bool:
    """Return whether the estimator has cluster identity, regardless of fit state."""
    return conforms_to(E, ClusterIdentity)


trait ClusterMixin(ClusterIdentity, FitPredictor):
    """Clustering fit_predict does not imply prediction of unseen data."""

    pass


trait OutlierMixin(DecisionFunction, Predictor, UnsupervisedEstimator):
    """Predict returns +1 for inliers and -1 for outliers; zero is the boundary.
    """

    pass


def is_outlier_detector[E: BaseEstimator](estimator: E) -> Bool:
    """Return whether the estimator declares OutlierMixin, before or after fit."""
    return conforms_to(E, OutlierMixin)


trait WeightedSupervisedEstimator(SampleWeightEstimator):
    """Opt-in fit overload; unweighted fit remains available."""

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
        sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        *,
        ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        ...


trait WeightedUnsupervisedEstimator(UnsupervisedEstimator):
    """Opt-in fit with per-sample weights and no required target."""

    comptime FitWeight: Movable

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        *,
        ref[sample_weight_origin] sample_weight: Self.FitWeight,
    ) raises -> ref[self] Self:
        ...


trait WeightedFitTransformer(FitTransformer):
    """Fit and transform a prefix using per-sample weights."""

    comptime FitTransformWeight: Movable

    def fit_transform(
        mut self, X: Self.Input, *, sample_weight: Self.FitTransformWeight,
    ) raises -> Self.Transformed:
        ...


trait IncrementalRegressor(RegressorMixin):
    def partial_fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        ...


trait WeightedIncrementalRegressor(IncrementalRegressor):
    """Opt-in weighted update, independent of weighted ordinary fit."""

    comptime PartialFitWeight: Movable

    def partial_fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
        weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        *,
        ref[weight_origin] sample_weight: Self.PartialFitWeight,
    ) raises -> ref[self] Self:
        ...


trait IncrementalClassifier(ClassifierMixin):
    comptime Classes: Movable

    def partial_fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
    ) raises -> ref[self] Self:
        ...


trait WeightedIncrementalClassifier(IncrementalClassifier):
    """Opt-in weighted update, independent of weighted ordinary fit."""

    comptime PartialFitWeight: Movable

    def partial_fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
        weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *,
        ref[weight_origin] sample_weight: Self.PartialFitWeight,
    ) raises -> ref[self] Self:
        ...


trait IncrementalTransformer(TransformerMixin, UnsupervisedEstimator):
    def partial_fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        ...
