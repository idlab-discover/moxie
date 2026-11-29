# SPDX-License-Identifier: BSD-3-Clause
"""Compare weighted dense text pipelines against pinned scikit-learn."""

from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context
from sklearn.utils import _metadata_requests

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import compose_parity_io as io

NB = "sklearn/naive_bayes.py"
TEXT = "sklearn/feature_extraction/text.py"
PIPELINE = "sklearn/pipeline.py"
ROUTING = "sklearn/utils/_metadata_requests.py"
io.verify_reference([NB, TEXT, PIPELINE, ROUTING])
assert Path(_metadata_requests.__file__).read_bytes() == (io.REFERENCE / ROUTING).read_bytes()
nb, text, pipeline = map(io.load_pinned, (NB, TEXT, PIPELINE))
for method, source in (
    (nb.MultinomialNB.fit, NB),
    (nb.ComplementNB.predict_proba, NB),
    (text.CountVectorizer.fit_transform, TEXT),
    (text.TfidfTransformer.fit, TEXT),
    (pipeline.Pipeline.fit, PIPELINE),
):
    io.pinned_code(method, source)

train = [
    "Green tea tea mint", "Roasted coffee bean", "green tea leaf",
    "coffee bean roast", "ginger tea leaf", "black coffee roast",
]
query = ["green tea", "coffee coffee", "unseen", "tea coffee"]
labels = np.array([9, -3, 9, -3, 9, -3], dtype=np.int64)
weights = [1.0, 2.0, 1.0, 1.0, 3.0, 1.0]

counts = pipeline.make_pipeline(text.CountVectorizer(), nb.MultinomialNB())
counts.fit(train, labels, multinomialnb__sample_weight=weights)
with config_context(enable_metadata_routing=True):
    tfidf = pipeline.make_pipeline(
        text.CountVectorizer(), text.TfidfTransformer(),
        nb.ComplementNB().set_fit_request(sample_weight="training"),
    )
    tfidf.fit(train, labels, training=weights)

native = io.parse_results(subprocess.check_output([sys.argv[1]], text=True))
assert set(native) == {"multinomial_counts", "complement_tfidf"}
for name, model in (("multinomial_counts", counts), ("complement_tfidf", tfidf)):
    actual = native[name]
    io.close(actual["classes"], model.classes_, 0, 0, f"{name} classes")
    io.close(actual["predictions"], model.predict(query), 0, 0, f"{name} predictions")
    io.close(actual["feature_count"], model.steps[-1][1].feature_count_,
             0, 1e-14, f"{name} weighted feature counts")
    error = io.close(actual["probabilities"], model.predict_proba(query),
                     0, 1e-13, f"{name} probabilities")
    if "log_probabilities" in actual:
        io.close(actual["log_probabilities"], model.predict_log_proba(query),
                 0, 1e-13, f"{name} log probabilities")
    print(f"PASS {name}, exact classes and predictions, maximum probability error {error:.3g}")
