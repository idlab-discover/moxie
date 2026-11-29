from moxie.cluster import KMeans
from moxie.naive_bayes import GaussianNB
from moxie.pipeline import make_pipeline


def main() raises:
    _ = make_pipeline(KMeans[DType.float32](10, n_init=4, random_state=0), GaussianNB())
