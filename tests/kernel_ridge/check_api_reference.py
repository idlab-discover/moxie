"""scikit-learn wheel reference checks for the behaviors asserted in test_api.mojo.

Feature names are checked through `_check_feature_names` on pandas frames whose
columns carry the native API's explicit string-name list.
"""
from types import SimpleNamespace
import pandas as pd
from sklearn.utils import get_tags
from sklearn.utils._metadata_requests import MethodMetadataRequest as Request, UnsetMetadataPassedError
from sklearn.utils.validation import _check_feature_names
from reference import *


def check_names(estimator, names, *, reset):
    frame = None if names is None else pd.DataFrame(np.zeros((1, len(names))), columns=names)
    _check_feature_names(estimator, frame, reset=reset)


estimator = SimpleNamespace()
names = np.array(['height', 'width'], dtype=object)
check_names(estimator, names, reset=True)
check_names(estimator, names.copy(), reset=False)
for wrong in (names[::-1], np.array(['height', 'renamed']),
              np.array(['height']), np.array(['height', 'width', 'extra'])):
    try:
        check_names(estimator, wrong, reset=False)
    except ValueError:
        pass
    else:
        raise AssertionError('reference accepted mismatched names')
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    check_names(estimator, None, reset=False)
    check_names(estimator, None, reset=True)
    assert not hasattr(estimator, 'feature_names_in_')
    check_names(estimator, names, reset=False)

metadata = {'sample_weight': 2., 'weights': 3.}
for setting, expected in [(True, {'sample_weight': 2.}), (False, {}),
                          ('weights', {'sample_weight': 3.})]:
    request = Request(owner='KernelRidge', method='fit')
    request.add_request(param='sample_weight', alias=setting)
    assert request._route_params(params=metadata, parent='Parent', caller='fit') == expected
request.add_request(param='sample_weight', alias=None)
try:
    request._route_params(params=metadata, parent='Parent', caller='fit')
except UnsetMetadataPassedError:
    pass
else:
    raise AssertionError('reference accepted unset metadata')

model = KR(alpha=0.0, kernel='precomputed')
tags = get_tags(model)
assert not tags.input_tags.one_d_array
assert tags.input_tags.two_d_array
assert tags.input_tags.sparse and tags.input_tags.pairwise
assert not tags._skip_test
assert tags.target_tags.required
assert tags.target_tags.single_output and tags.target_tags.multi_output
with warnings.catch_warnings(record=True) as captured:
    warnings.simplefilter('always')
    model.fit(np.zeros((2, 2)), np.ones((2, 2)))
assert [(item.category, str(item.message)) for item in captured] == [
    (UserWarning, 'Singular matrix in solving dual problem. Using least-squares solution instead.')
]
print('scikit-learn feature-name, metadata, tag and singular-fit reference checks passed')
