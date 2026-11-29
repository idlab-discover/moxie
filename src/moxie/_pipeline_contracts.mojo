"""Stable pipeline capability traits, re-exported by moxie.pipeline."""
from moxie.base import (
    BaseEstimator, ClassifierClasses, DecisionFunction, InputEstimator, InverseTransformer,
    LogProbabilityPredictor, Predictor, ProbabilityAvailability, ProbabilityPredictor,
    SampleScorer, SupervisedScorer,
    TransformerMixin, UnsupervisedScorer, WeightedUnsupervisedScorer,
)
from moxie._feature_metadata import FeatureNamesOut
from moxie.utils.validation import check_is_fitted


trait PipelineEstimator(BaseEstimator):
    pass


trait PredictivePipeline(PipelineEstimator, Predictor):
    pass


trait TransformingPipeline(PipelineEstimator, TransformerMixin):
    pass


trait _PassthroughStep:
    pass


trait PipelineSteps(BaseEstimator, Sized):
    """Typed read-only access to the two stored steps of a sequential pipeline."""

    comptime Prefix: BaseEstimator
    comptime Final: BaseEstimator
    comptime StepAt[index: Int] = Self.Prefix if index == 0 or index == -2 else Self.Final

    def _step_name(self, index: Int) -> String:
        ...

    def _step_index(self, name: StringSpan) raises -> Int:
        # A duplicate introduced by a public field edit resolves to the last step.
        if name == self._step_name(1):
            return 1
        if name == self._step_name(0):
            return 0
        raise Error(t"KeyError: no pipeline step named '{name}'")

    def _prefix_step[origin: ImmOrigin](
        ref[origin] self,
    ) -> ref[origin] Self.Prefix:
        ...

    def _final_step[origin: ImmOrigin](
        ref[origin] self,
    ) -> ref[origin] Self.Final:
        ...

    def __len__(self) -> Int:
        return 2

    def named_steps[origin: ImmOrigin](
        ref[origin] self,
    ) -> NamedPipelineSteps[Self, origin]:
        """Borrow a name lookup view over the stored steps."""
        return NamedPipelineSteps[Self, origin](Pointer(to=self))

    def step[origin: ImmOrigin, //, index: Int](
        ref[origin] self,
    ) -> ref[origin] Self.StepAt[index]:
        """Borrow the step at a compile-time position."""
        comptime if index == 0 or index == -2:
            return rebind[Pointer[Self.StepAt[index], origin=origin]](
                Pointer(to=self._prefix_step())
            )[]
        else:
            comptime assert index == 1 or index == -1, "pipeline step index out of range"
            return rebind[Pointer[Self.StepAt[index], origin=origin]](
                Pointer(to=self._final_step())
            )[]

    def named_step[origin: ImmOrigin, //, Step: BaseEstimator](
        ref[origin] self,
        name: StringSpan,
    ) raises -> ref[origin] Step:
        """Borrow the step with the given name and concrete type."""
        var index = self._step_index(name)
        comptime if type_of(self._prefix_step()) == Step:
            if index == 0:
                return rebind[Pointer[Step, origin=origin]](
                    Pointer(to=self._prefix_step())
                )[]
        comptime if type_of(self._final_step()) == Step:
            if index == 1:
                return rebind[Pointer[Step, origin=origin]](
                    Pointer(to=self._final_step())
                )[]
        raise Error(t"TypeError: pipeline step '{name}' has a different type")


trait _ConfigurablePipelineSteps(PipelineSteps):
    """Update child configurations through the pipeline that owns them."""

    def _set_named_step_params[Step: BaseEstimator](
        mut self, name: StringSpan, params: Step.Params,
    ) raises:
        ...


def _set_named_step_params[Prefix: BaseEstimator, Final: BaseEstimator, //, Step: BaseEstimator](
    mut prefix: Prefix, mut final: Final, index: Int, name: StringSpan, params: Step.Params,
) raises:
    if index == 0:
        _set_step_params[Step](prefix, name, params)
    else:
        _set_step_params[Step](final, name, params)


def _set_flat_step_params[Prefix: BaseEstimator, Tail: _ConfigurablePipelineSteps, //, Step: BaseEstimator](
    mut prefix: Prefix, mut tail: Tail, prefix_name: StringSpan, name: StringSpan, params: Step.Params,
) raises:
    if name == tail._step_name(0) or name == tail._step_name(1):
        tail._set_named_step_params[Step](name, params)
    elif name == prefix_name:
        _set_step_params[Step](prefix, name, params)
    else:
        raise Error(t"KeyError: no pipeline step named '{name}'")


def _set_step_params[Child: BaseEstimator, //, Step: BaseEstimator](
    mut child: Child, name: StringSpan, params: Step.Params,
) raises:
    comptime if Child == Step:
        _ = child.set_params(
            rebind[Pointer[Child.Params, origin=origin_of(params)]](Pointer(to=params))[]
        )
    else:
        raise Error(t"TypeError: pipeline step '{name}' has a different type")


@fieldwise_init
struct NamedPipelineSteps[Parent: PipelineSteps, parent_origin: ImmOrigin](Sized):
    """Read-only, typed name lookup tied to the owning pipeline."""

    var _parent: Pointer[Self.Parent, origin=Self.parent_origin]

    def __len__(self) -> Int:
        return 1 if self._parent[]._step_name(0) == self._parent[]._step_name(1) else 2

    def __contains__(self, name: StringSpan) -> Bool:
        return name == self._parent[]._step_name(0) or name == self._parent[]._step_name(1)

    def keys(self) -> List[String]:
        """Return the unique step names in insertion order."""
        var first = self._parent[]._step_name(0)
        var last = self._parent[]._step_name(1)
        if first == last:
            return [first^]
        return [first^, last^]

    def get[Step: BaseEstimator](self, name: StringSpan) raises -> ref[Self.parent_origin] Step:
        """Borrow the step of the specified concrete type."""
        return self._parent[].named_step[Step](name)


@fieldwise_init
struct FlatPipelineSteps[Prefix: BaseEstimator, Tail: PipelineSteps, origin: ImmOrigin](Sized):
    """Ordered, read-only access to the three steps of a right-nested pipeline."""

    comptime StepAt[index: Int] = Self.Prefix if index == 0 or index == -3 else (
        Self.Tail.Prefix if index == 1 or index == -2 else Self.Tail.Final
    )

    var _prefix: Pointer[Self.Prefix, origin=Self.origin]
    var _tail: Pointer[Self.Tail, origin=Self.origin]
    var _prefix_name: Pointer[String, origin=Self.origin]

    def __len__(self) -> Int:
        return 3

    def names(self) -> List[String]:
        """Return the three names in execution order."""
        return [self._prefix_name[], self._tail[]._step_name(0), self._tail[]._step_name(1)]

    def step[index: Int](self) -> ref[Self.origin] Self.StepAt[index]:
        """Borrow the step at a compile-time position, with negative indexing."""
        comptime position = index + 3 if index < 0 else index
        comptime assert 0 <= position and position < 3, "pipeline step index out of range"
        comptime if position == 0:
            return rebind[Pointer[Self.StepAt[index], origin=Self.origin]](self._prefix)[]
        else:
            return rebind[Pointer[Self.StepAt[index], origin=Self.origin]](
                Pointer(to=self._tail[].step[position - 1]())
            )[]

    def named_step[Step: BaseEstimator](self, name: StringSpan) raises -> ref[Self.origin] Step:
        """Borrow the last step with the given name, checking its concrete type."""
        if name == self._tail[]._step_name(0) or name == self._tail[]._step_name(1):
            return self._tail[].named_step[Step](name)
        if name != self._prefix_name[]:
            raise Error(t"KeyError: no pipeline step named '{name}'")
        comptime if Self.Prefix == Step:
            return rebind[Pointer[Step, origin=Self.origin]](self._prefix)[]
        else:
            raise Error(t"TypeError: pipeline step '{name}' has a different type")


comptime _SlicePosition[bound: Int, size: Int] = bound + size if bound < 0 else bound
comptime _ClampSlicePosition[position: Int, size: Int] = (
    0 if position < 0 else (size if position > size else position)
)
comptime _SliceBound[bound: Int, size: Int] = _ClampSlicePosition[_SlicePosition[bound, size], size]


trait SliceablePipeline(PipelineSteps):
    """A sequential pipeline whose steps can be borrowed as a range."""

    def slice[origin: ImmOrigin, //, start: Int = 0, stop: Int = 2, stride: Int = 1](
        ref[origin] self,
    ) -> PipelineSlice[Self, origin, _SliceBound[start, 2], _SliceBound[stop, 2]]:
        """Borrow a read-only half-open range of immediate pipeline steps."""
        comptime assert stride == 1, "pipeline slicing only supports a step of 1"
        return PipelineSlice[Self, origin, _SliceBound[start, 2], _SliceBound[stop, 2]](
            Pointer(to=self)
        )


struct PipelineSlice[
    Parent: PipelineSteps,
    parent_origin: ImmOrigin,
    start: Int,
    stop: Int,
](Sized):
    """An immutable view tied to the lifetime of its source pipeline."""

    comptime _size = Self.stop - Self.start if Self.stop > Self.start else 0
    comptime Selected = Self.Parent if Self._size == 2 else Self.Parent.StepAt[Self.start]
    comptime Input where conforms_to(Self.Selected, InputEstimator) = Self.Selected.Input
    comptime Transformed where conforms_to(Self.Selected, TransformerMixin) = Self.Selected.Transformed
    comptime Prediction where conforms_to(Self.Selected, Predictor) = Self.Selected.Prediction
    comptime Probabilities where conforms_to(Self.Selected, ProbabilityPredictor) = Self.Selected.Probabilities
    comptime Decision where conforms_to(Self.Selected, DecisionFunction) = Self.Selected.Decision
    comptime SampleScores where conforms_to(Self.Selected, SampleScorer) = Self.Selected.SampleScores
    comptime Classes where conforms_to(Self.Selected, ClassifierClasses) = Self.Selected.Target
    comptime SupervisedTarget where conforms_to(Self.Selected, SupervisedScorer) = Self.Selected.Target
    comptime SampleWeight = (
        Self.Selected.SampleWeight if conforms_to(Self.Selected, SupervisedScorer) else Int
    )
    comptime OptionalTarget = (
        Self.Selected.Target if conforms_to(Self.Selected, UnsupervisedScorer) else Int
    )
    comptime ScoreWeight = (
        Self.Selected.ScoreWeight if conforms_to(Self.Selected, WeightedUnsupervisedScorer) else Int
    )

    var _parent: Pointer[Self.Parent, origin=Self.parent_origin]

    def __init__(out self, parent: Pointer[Self.Parent, origin=Self.parent_origin]):
        comptime assert 0 <= Self.start and Self.start <= 2, "invalid pipeline slice start"
        comptime assert 0 <= Self.stop and Self.stop <= 2, "invalid pipeline slice stop"
        self._parent = parent

    def __len__(self) -> Int:
        return Self._size

    def step[index: Int](self) -> ref[Self.parent_origin] Self.Parent.StepAt[
        Self.start + (index + Self._size if index < 0 else index)
    ]:
        """Borrow a stored step at a position relative to this slice."""
        comptime position = index + Self._size if index < 0 else index
        comptime assert 0 <= position and position < Self._size, "pipeline slice step index out of range"
        return self._parent[].step[Self.start + position]()

    def named_step[Step: BaseEstimator](self, name: StringSpan) raises -> ref[Self.parent_origin] Step:
        """Borrow a stored step by its original name and type."""
        var index = self._parent[]._step_index(name)
        if index < Self.start or index >= Self.stop:
            raise Error(t"KeyError: no pipeline slice step named '{name}'")
        return self._parent[].named_step[Step](name)

    def estimator(self) -> ref[Self.parent_origin] Self.Selected where Self._size > 0:
        """Borrow the pipeline or single step that executes the selected range."""
        comptime if Self._size == 2:
            return rebind[Pointer[Self.Selected, origin=Self.parent_origin]](self._parent)[]
        else:
            return rebind[Pointer[Self.Selected, origin=Self.parent_origin]](
                Pointer(to=self.step[0]())
            )[]

    def __sklearn_is_fitted__(self) -> Bool:
        comptime if Self._size > 0:
            return self.estimator().__sklearn_is_fitted__()
        else:
            return True

    def transform(
        self, X: Self.Input,
    ) raises -> Self.Transformed where Self._size > 0 and conforms_to(Self.Selected, TransformerMixin):
        return self.estimator().transform(X)

    def inverse_transform(
        self, X: Self.Transformed,
    ) raises -> Self.Input where Self._size > 0 and conforms_to(Self.Selected, InverseTransformer):
        return self.estimator().inverse_transform(X)

    def predict(
        self, X: Self.Input,
    ) raises -> Self.Prediction where Self._size > 0 and conforms_to(Self.Selected, Predictor):
        return self.estimator().predict(X)

    def has_predict_proba(self) raises -> Bool:
        """Query the selected final step's current probability capability."""
        comptime if Self._size > 0 and conforms_to(Self.Selected, ProbabilityAvailability):
            return self.estimator().has_predict_proba()
        else:
            return Self._size > 0 and conforms_to(Self.Selected, ProbabilityPredictor)

    def predict_proba(
        self, X: Self.Input,
    ) raises -> Self.Probabilities where Self._size > 0 and conforms_to(Self.Selected, ProbabilityPredictor):
        return self.estimator().predict_proba(X)

    def predict_log_proba(
        self, X: Self.Input,
    ) raises -> Self.Probabilities where Self._size > 0 and conforms_to(Self.Selected, LogProbabilityPredictor):
        return self.estimator().predict_log_proba(X)

    def decision_function(
        self, X: Self.Input,
    ) raises -> Self.Decision where Self._size > 0 and conforms_to(Self.Selected, DecisionFunction):
        return self.estimator().decision_function(X)

    def score_samples(
        self, X: Self.Input,
    ) raises -> Self.SampleScores where Self._size > 0 and conforms_to(Self.Selected, SampleScorer):
        return self.estimator().score_samples(X)

    def classes_(self) raises -> Self.Classes where Self._size > 0 and conforms_to(Self.Selected, ClassifierClasses):
        """Return the fitted classes of the last selected classifier."""
        return self.estimator().get_classes()

    def get_classes(self) raises -> Self.Classes where Self._size > 0 and conforms_to(Self.Selected, ClassifierClasses):
        return self.classes_()

    def score(
        self, X: Self.Input, y: Self.SupervisedTarget,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64 where Self._size > 0 and conforms_to(Self.Selected, SupervisedScorer):
        ref weights = rebind[Optional[Self.Selected.SampleWeight]](sample_weight)
        return self.estimator().score(X, y, sample_weight=weights)

    def score(
        self, X: Self.Input, y: Optional[Self.OptionalTarget] = None,
    ) raises -> Float64 where Self._size > 0 and conforms_to(Self.Selected, UnsupervisedScorer):
        ref target = rebind[Optional[Self.Selected.Target]](y)
        return self.estimator().score(X, target)

    def score(
        self, X: Self.Input, y: Optional[Self.OptionalTarget] = None,
        *, sample_weight: Optional[Self.ScoreWeight],
    ) raises -> Float64 where Self._size > 0 and conforms_to(Self.Selected, WeightedUnsupervisedScorer):
        ref target = rebind[Optional[Self.Selected.Target]](y)
        ref weights = rebind[Optional[Self.Selected.ScoreWeight]](sample_weight)
        return self.estimator().score(X, target, sample_weight=weights)

    def get_feature_names_out(
        self, input_features: Optional[List[String]] = None,
    ) raises -> List[String] where Self._size > 0 and conforms_to(Self.Selected, FeatureNamesOut):
        return self.estimator().get_feature_names_out(input_features)


struct FlatPipelineSlice[
    Parent: PipelineSteps,
    Prefix: TransformerMixin,
    Tail: PipelineSteps,
    origin: ImmOrigin,
    start: Int,
    stop: Int,
    stride: Int,
](Sized):
    """Read-only slice across the three steps of a right-nested pipeline."""

    comptime _start = _SliceBound[Self.start, 3]
    comptime _stop = _SliceBound[Self.stop, 3]
    comptime _size = Self._stop - Self._start if Self._stop > Self._start else 0
    comptime _prefix_pair = Self._start == 0 and Self._stop == 2
    comptime _tail_only = Self._start == 1 and Self._stop == 3
    comptime _full = Self._size == 3
    comptime _Leaf[index: Int] = Self.Prefix if index == 0 else Self.Tail.StepAt[index - 1]
    comptime _Selected = Self.Parent if Self._full else (
        Self.Tail if Self._tail_only else Self._Leaf[1 if Self._prefix_pair else Self._start]
    )
    comptime Input where conforms_to(Self._Selected, InputEstimator) = (
        Self.Prefix.Input if Self._prefix_pair else Self._Selected.Input
    )
    comptime Transformed where conforms_to(Self._Selected, TransformerMixin) = Self._Selected.Transformed
    comptime Prediction where conforms_to(Self._Selected, Predictor) = Self._Selected.Prediction
    comptime Probabilities where conforms_to(Self._Selected, ProbabilityPredictor) = Self._Selected.Probabilities
    comptime Decision where conforms_to(Self._Selected, DecisionFunction) = Self._Selected.Decision
    comptime SampleScores where conforms_to(Self._Selected, SampleScorer) = Self._Selected.SampleScores
    comptime Classes where conforms_to(Self._Selected, ClassifierClasses) = Self._Selected.Target
    comptime SupervisedTarget where conforms_to(Self._Selected, SupervisedScorer) = Self._Selected.Target
    comptime SampleWeight = (
        Self._Selected.SampleWeight if conforms_to(Self._Selected, SupervisedScorer) else Int
    )
    comptime OptionalTarget = (
        Self._Selected.Target if conforms_to(Self._Selected, UnsupervisedScorer) else Int
    )
    comptime ScoreWeight = (
        Self._Selected.ScoreWeight if conforms_to(Self._Selected, WeightedUnsupervisedScorer) else Int
    )

    var _parent: Pointer[Self.Parent, origin=Self.origin]

    def __init__(out self, parent: Pointer[Self.Parent, origin=Self.origin]):
        comptime assert Self.stride == 1, "pipeline slicing only supports a step of 1"
        comptime assert Self.Parent.Prefix == Self.Prefix, "pipeline slice requires the parent's prefix type"
        comptime assert Self.Parent.Final == Self.Tail, "pipeline slice requires the parent's tail type"
        self._parent = parent

    def __len__(self) -> Int:
        return Self._size

    def _prefix(self) -> ref[Self.origin] Self.Prefix:
        return rebind[Pointer[Self.Prefix, origin=Self.origin]](Pointer(to=self._parent[]._prefix_step()))[]

    def _tail(self) -> ref[Self.origin] Self.Tail:
        return rebind[Pointer[Self.Tail, origin=Self.origin]](Pointer(to=self._parent[]._final_step()))[]

    def step[index: Int](self) -> ref[Self.origin] Self._Leaf[Self._start + _SlicePosition[index, Self._size]]:
        """Borrow a step at a position relative to this slice."""
        comptime position = _SlicePosition[index, Self._size]
        comptime assert 0 <= position < Self._size, "pipeline slice step index out of range"
        comptime absolute = Self._start + position
        comptime StepPointer = Pointer[Self._Leaf[absolute], origin=Self.origin]
        comptime if absolute == 0:
            return rebind[StepPointer](Pointer(to=self._prefix()))[]
        else:
            return rebind[StepPointer](Pointer(to=self._tail().step[absolute - 1]()))[]

    def named_step[Step: BaseEstimator](self, name: StringSpan) raises -> ref[Self.origin] Step:
        """Borrow the last matching step in this slice, checking its concrete type."""
        comptime for offset in range(Self._size):
            comptime position = Self._size - 1 - offset
            comptime absolute = Self._start + position
            var step_name: String
            comptime if absolute == 0:
                step_name = self._parent[]._step_name(0)
            else:
                step_name = self._tail()._step_name(absolute - 1)
            if name == step_name:
                comptime if type_of(self.step[position]()) == Step:
                    return rebind[Pointer[Step, origin=Self.origin]](Pointer(to=self.step[position]()))[]
                else:
                    raise Error(t"TypeError: pipeline step '{name}' has a different type")
        raise Error(t"KeyError: no pipeline slice step named '{name}'")

    def _selected(self) -> ref[Self.origin] Self._Selected where Self._size > 0:
        comptime SelectedPointer = Pointer[Self._Selected, origin=Self.origin]
        comptime if Self._full:
            return rebind[SelectedPointer](self._parent)[]
        elif Self._tail_only:
            return rebind[SelectedPointer](Pointer(to=self._tail()))[]
        elif Self._prefix_pair:
            return rebind[SelectedPointer](Pointer(to=self.step[1]()))[]
        else:
            return rebind[SelectedPointer](Pointer(to=self.step[0]()))[]

    def __sklearn_is_fitted__(self) -> Bool:
        comptime for offset in range(Self._size):
            comptime position = Self._size - 1 - offset
            comptime if not conforms_to(Self._Leaf[Self._start + position], _PassthroughStep):
                return self.step[position]().__sklearn_is_fitted__()
        return True

    def transform(
        self, X: Self.Input,
    ) raises -> Self.Transformed where Self._size > 0 and conforms_to(Self._Selected, TransformerMixin):
        comptime if Self._prefix_pair:
            comptime if conforms_to(Self.Prefix.Transformed, Deinitable):
                var transformed = self._prefix().transform(rebind[Self.Prefix.Input](X))
                return self._selected().transform(rebind[Self._Selected.Input](transformed))
            else:
                comptime assert False, "pipeline needs destructible intermediate values"
        else:
            return self._selected().transform(rebind[Self._Selected.Input](X))

    def inverse_transform(
        self, X: Self.Transformed,
    ) raises -> Self.Prefix.Input where Self._size > 0 and Self._prefix_pair and conforms_to(
        Self._Selected, InverseTransformer
    ) and conforms_to(Self.Prefix, InverseTransformer):
        comptime if conforms_to(Self._Selected.Input, Deinitable):
            var intermediate = self._selected().inverse_transform(X)
            return self._prefix().inverse_transform(rebind[Self.Prefix.Transformed](intermediate))
        else:
            comptime assert False, "pipeline needs destructible intermediate values"

    def inverse_transform(
        self, X: Self.Transformed,
    ) raises -> Self.Input where Self._size > 0 and not Self._prefix_pair and conforms_to(
        Self._Selected, InverseTransformer
    ):
        return rebind_var[Self.Input](self._selected().inverse_transform(X))

    def predict(
        self, X: Self.Input,
    ) raises -> Self.Prediction where Self._size > 0 and conforms_to(Self._Selected, Predictor):
        comptime if Self._prefix_pair:
            comptime if conforms_to(Self.Prefix.Transformed, Deinitable):
                var transformed = self._prefix().transform(rebind[Self.Prefix.Input](X))
                return self._selected().predict(rebind[Self._Selected.Input](transformed))
            else:
                comptime assert False, "pipeline needs destructible intermediate values"
        else:
            return self._selected().predict(rebind[Self._Selected.Input](X))

    def has_predict_proba(self) raises -> Bool:
        """Query the selected final step's current probability capability."""
        comptime if Self._size > 0 and conforms_to(Self._Selected, ProbabilityAvailability):
            return self._selected().has_predict_proba()
        else:
            return Self._size > 0 and conforms_to(Self._Selected, ProbabilityPredictor)

    def predict_proba(
        self, X: Self.Input,
    ) raises -> Self.Probabilities where Self._size > 0 and conforms_to(Self._Selected, ProbabilityPredictor):
        comptime if Self._prefix_pair:
            comptime if conforms_to(Self.Prefix.Transformed, Deinitable):
                var transformed = self._prefix().transform(rebind[Self.Prefix.Input](X))
                return self._selected().predict_proba(rebind[Self._Selected.Input](transformed))
            else:
                comptime assert False, "pipeline needs destructible intermediate values"
        else:
            return self._selected().predict_proba(rebind[Self._Selected.Input](X))

    def predict_log_proba(
        self, X: Self.Input,
    ) raises -> Self.Probabilities where Self._size > 0 and conforms_to(Self._Selected, LogProbabilityPredictor):
        comptime if Self._prefix_pair:
            comptime if conforms_to(Self.Prefix.Transformed, Deinitable):
                var transformed = self._prefix().transform(rebind[Self.Prefix.Input](X))
                return self._selected().predict_log_proba(rebind[Self._Selected.Input](transformed))
            else:
                comptime assert False, "pipeline needs destructible intermediate values"
        else:
            return self._selected().predict_log_proba(rebind[Self._Selected.Input](X))

    def decision_function(
        self, X: Self.Input,
    ) raises -> Self.Decision where Self._size > 0 and conforms_to(Self._Selected, DecisionFunction):
        comptime if Self._prefix_pair:
            comptime if conforms_to(Self.Prefix.Transformed, Deinitable):
                var transformed = self._prefix().transform(rebind[Self.Prefix.Input](X))
                return self._selected().decision_function(rebind[Self._Selected.Input](transformed))
            else:
                comptime assert False, "pipeline needs destructible intermediate values"
        else:
            return self._selected().decision_function(rebind[Self._Selected.Input](X))

    def score_samples(
        self, X: Self.Input,
    ) raises -> Self.SampleScores where Self._size > 0 and conforms_to(Self._Selected, SampleScorer):
        comptime if Self._prefix_pair:
            comptime if conforms_to(Self.Prefix.Transformed, Deinitable):
                var transformed = self._prefix().transform(rebind[Self.Prefix.Input](X))
                return self._selected().score_samples(rebind[Self._Selected.Input](transformed))
            else:
                comptime assert False, "pipeline needs destructible intermediate values"
        else:
            return self._selected().score_samples(rebind[Self._Selected.Input](X))

    def classes_(self) raises -> Self.Classes where Self._size > 0 and conforms_to(Self._Selected, ClassifierClasses):
        """Return the fitted classes of the last selected classifier."""
        return self._selected().get_classes()

    def get_classes(self) raises -> Self.Classes where Self._size > 0 and conforms_to(Self._Selected, ClassifierClasses):
        return self.classes_()

    def score(
        self, X: Self.Input, y: Self.SupervisedTarget,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64 where Self._size > 0 and conforms_to(Self._Selected, SupervisedScorer):
        ref weights = rebind[Optional[Self._Selected.SampleWeight]](sample_weight)
        comptime if Self._prefix_pair:
            check_is_fitted(self._selected())
            comptime if conforms_to(Self.Prefix.Transformed, Deinitable):
                var transformed = self._prefix().transform(rebind[Self.Prefix.Input](X))
                return self._selected().score(
                    rebind[Self._Selected.Input](transformed), y, sample_weight=weights,
                )
            else:
                comptime assert False, "pipeline needs destructible intermediate values"
        return self._selected().score(rebind[Self._Selected.Input](X), y, sample_weight=weights)

    def score(
        self, X: Self.Input, y: Optional[Self.OptionalTarget] = None,
    ) raises -> Float64 where Self._size > 0 and conforms_to(Self._Selected, UnsupervisedScorer):
        ref target = rebind[Optional[Self._Selected.Target]](y)
        comptime if Self._prefix_pair:
            check_is_fitted(self._selected())
            comptime if conforms_to(Self.Prefix.Transformed, Deinitable):
                var transformed = self._prefix().transform(rebind[Self.Prefix.Input](X))
                return self._selected().score(
                    rebind[Self._Selected.Input](transformed), target,
                )
            else:
                comptime assert False, "pipeline needs destructible intermediate values"
        return self._selected().score(rebind[Self._Selected.Input](X), target)

    def score(
        self, X: Self.Input, y: Optional[Self.OptionalTarget] = None,
        *, sample_weight: Optional[Self.ScoreWeight],
    ) raises -> Float64 where Self._size > 0 and conforms_to(Self._Selected, WeightedUnsupervisedScorer):
        ref target = rebind[Optional[Self._Selected.Target]](y)
        ref weights = rebind[Optional[Self._Selected.ScoreWeight]](sample_weight)
        comptime if Self._prefix_pair:
            check_is_fitted(self._selected())
            comptime if conforms_to(Self.Prefix.Transformed, Deinitable):
                var transformed = self._prefix().transform(rebind[Self.Prefix.Input](X))
                return self._selected().score(
                    rebind[Self._Selected.Input](transformed), target, sample_weight=weights,
                )
            else:
                comptime assert False, "pipeline needs destructible intermediate values"
        return self._selected().score(rebind[Self._Selected.Input](X), target, sample_weight=weights)

    def get_feature_names_out(
        self, input_features: Optional[List[String]] = None,
    ) raises -> List[String] where Self._size > 0 and Self._prefix_pair and conforms_to(Self._Selected, FeatureNamesOut) and conforms_to(
        Self.Prefix, FeatureNamesOut
    ):
        var names = self._prefix().get_feature_names_out(input_features)
        return self._selected().get_feature_names_out(names^)

    def get_feature_names_out(
        self, input_features: Optional[List[String]] = None,
    ) raises -> List[String] where Self._size > 0 and not Self._prefix_pair and conforms_to(Self._Selected, FeatureNamesOut):
        return self._selected().get_feature_names_out(input_features)
