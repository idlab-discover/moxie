"""Dense feature extraction and explicit deferred declarations."""

from moxie.feature_extraction._api import (
    FeatureHasher,
)
from moxie.feature_extraction._base import (
    FeatureExtractor,
)
from moxie.feature_extraction._dict_vectorizer import (
    DictVectorizer,
)
from moxie.feature_extraction.image import (
    grid_to_graph,
    img_to_graph,
)
