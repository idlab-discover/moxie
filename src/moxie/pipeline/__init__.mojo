"""Pipeline and FeatureUnion composition (sklearn.pipeline). See docs/pipeline.md."""

from moxie.pipeline._api import make_pipeline, make_union
from moxie.pipeline._contracts import (
    FlatPipelineSlice,
    FlatPipelineSteps,
    NamedPipelineSteps,
    PipelineEstimator,
    PipelineSlice,
    PredictivePipeline,
    TransformingPipeline,
)
from moxie.pipeline._sequential import (
    Passthrough,
    Pipeline,
    PipelineParams,
    TransformerPipeline,
    UnsupervisedPipeline,
)
from moxie.pipeline._union import (
    FeatureUnion,
    FeatureUnionParams,
    UnionFeatureNames,
    UnionInputFeatures,
    UnionPair,
    UnionSentinel,
    UnionStep,
    union_step,
)
