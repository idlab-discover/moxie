"""Compare MLP _init_coef/_pack with the scikit-learn wheel's implementation."""
from pathlib import Path
import subprocess
from types import SimpleNamespace
import numpy as np
from sklearn.neural_network._multilayer_perceptron import BaseMultilayerPerceptron, _pack

ROOT = Path(__file__).resolve().parent
actual = np.fromstring(subprocess.check_output([str(ROOT/'builds/parameter_dump')],text=True),sep='\n')
k = 0
for activation in ['identity','logistic','tanh','relu']:
    for seed in [0,42]:
        for widths in [[2,3,1],[1,1]]:
            for dtype in [np.float32,np.float64]:
                model = SimpleNamespace(activation=activation,_random_state=np.random.RandomState(seed))
                tensors = [BaseMultilayerPerceptron._init_coef(model,a,b,dtype) for a,b in zip(widths,widths[1:])]
                expected = _pack([x[0] for x in tensors],[x[1] for x in tensors]).astype(np.float64)
                expected = np.append(expected,model._random_state.random_sample())
                # Native Float64 printing preserves enough decimal digits for this tolerance.
                np.testing.assert_allclose(actual[k:k+len(expected)],expected,rtol=1e-14,atol=1e-15)
                k += len(expected)
assert k == len(actual)
print('PASS 32 initialization/packing cases and subsequent RNG draws against the scikit-learn wheel')
