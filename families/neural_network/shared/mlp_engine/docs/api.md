# Private dense MLP engine

Import helpers from `moxie.neural_network._mlp_engine`. They use the family's
`LayerLayout` and `LayerTensors` with NuMojo Float32 or Float64 arrays.

- `allocate[dtype](layout)` creates independent zeroed layer tensors.
- `initialize(params, rng, activation)` applies scikit-learn's Glorot
  initialization and advances the borrowed RNG. It visits logical C order
  even with negative strides.
- `parameter_count(params)` returns the total coefficient and bias count.
- `pack(params)` returns an owned Float64 vector with coefficients in layer
  and C order followed by intercepts in layer order.
- `unpack(vector, params)` validates size, finiteness and dtype overflow before
  copying into existing tensors. The tensors retain their layout and own
  their storage independently of the solver vector.
- `forward(X, params, hidden_activation, output_activation)` takes a nonempty
  finite samples-by-features matrix and returns an owned samples-by-outputs
  matrix in its dtype. Hidden activations are `identity`, `logistic`, `tanh`
  and `relu`. Output activations are `identity`, `exp`, `logistic` and
  `softmax`.
- `loss_gradient(X, y, params, hidden_activation, output_activation, loss, alpha=0)`
  returns the batch loss as Float64 and owned gradients in the same layer
  order and dtype as the parameters. The weighted overload takes a borrowed,
  rank-one `sample_weight` after `alpha`. Weights are finite with a nonzero
  finite sum and can have arbitrary valid strides. L2 applies to coefficients
  only and is divided by the sample count or weight sum.

Targets are finite rank-two arrays matching the output shape. The accepted
output/loss pairs are identity with `squared_error`, exp with `poisson`,
logistic with `binary_log_loss` or `boolean_binary_log_loss`, and softmax
with `log_loss`. Use nonnegative Poisson targets, encoded binary targets,
or categorical indicators as appropriate. Wrappers encode targets and use
`boolean_binary_log_loss` for binary and multilabel classification.
For multioutput squared error the pinned implementation averages the reported
loss across outputs while using the unscaled residual in backpropagation.
The engine preserves both behaviors. Cross-entropy clips probabilities in the
loss, propagates NaN, and uses the original activations for the residual.
Each objective averages per output before reducing the output means.
Single-output losses use NumPy's contiguous pairwise order and allocate
one scratch value per sample for batches of at least eight samples.
Multioutput losses use one row-order accumulator per output, then reduce
the contiguous output means in pairwise order. NuMojo's global `sum` folds
SIMD blocks in a different order.

Forward and backward matrix products use NuMojo rank-two `@`, including its
vectorized CPU path. Numax's runtime-shape `numax.linalg.matmul` consumes
`TensorLike` and returns `Dynamic` storage. The engine uses NuMojo directly
to avoid converting these borrowed arrays to a second storage type at each layer.
NuMojo can materialize transposes and strided operands. The batch objective,
SGD, and Adam sum and divide bias gradients in the working dtype. A layer of
width one uses the same contiguous pairwise reduction as the binary loss.
For wider layers, the sample axis is strided, so each column sums in sample
order. L-BFGS uses the same order and retains widened accumulation and
division for multi-unit hidden layers in a Float32 objective.
Gradients and regularization reduce sample weights in the weight dtype with
NumPy's contiguous pairwise order and compact non-unit-stride weight views.
For Float32 inputs, the Boolean binary loss combines Float32 positive terms
and Float64 complement terms and reduces them in Float64. A weighted batch
uses one Float64 scratch value per sample to sum its weights in the loss dtype.
A zero weight sum in either reduction or a nonfinite sum in the weight dtype
raises a Mojo `Error` with a `ValueError` prefix. Regularization accumulates
squared coefficients by layer, sums the layer totals in forward order, and
adds the scaled penalty to the data loss in the loss dtype. Layer norms
traverse logical row-major coefficients in blocks of 32 fused lanes for
Float32 and 16 for Float64, with the pinned OpenBLAS Haswell/Zen fold for each
dtype. Float32 rounds the tail products
to Float32, sums them and the folded block subtotal in Float64, then rounds
the norm to Float32. Float64 adds the tail products to the subtotal in
Float64. Strided views use the same order without copying the matrix.
Other BLAS implementations can round differently.
NuMojo vector `dot` returns elementwise products, and the Numax tensor
`dot` requires a statically sized vector and reassociates the sum.
Softmax sums each contiguous row of exponentials in NumPy's pairwise order
in the working dtype. It reuses the output buffer without allocating scratch.
Activations, residuals and gradient tensors retain the input dtype. Logistic
activation evaluates the reciprocal in the same order as SciPy's `expit` with
the platform libm exponential exposed by [`llvm.exp`](https://llvm.org/docs/LangRef.html#llvm-exp-intrinsic).
Overflow produces zero probability at the reference's cutoff. Numax's Float64
exponential differed by up to two ULPs in the resulting probabilities on the
locked reference grid. The same LLVM exponential is used for softmax and the
Poisson output activation.

Helpers raise Mojo `Error` with `ValueError` prefixes for invalid batch
shapes and settings. Concurrent mutation and manually invalid array metadata
are outside the shared storage contract.

## Full-batch L-BFGS

`moxie.neural_network._mlp_lbfgs.fit_lbfgs(X, y, initial, hidden_activation,
output_activation, loss, alpha=0.0001, options=LBFGSOptions())` takes the same
encoded targets and loss pairs as the objective. The weighted overload takes
`sample_weight` after `alpha`. `initial` supplies initialized coefficients
and biases in the input dtype. The solver reads the inputs and works on an
independent parameter copy.

`LBFGSOptions(max_iter=200, max_fun=15000, tol=1e-4)` configures the
iteration count, soft function-evaluation budget, and projected-gradient
tolerance. The adapter uses the current `mojo_optimize.LBFGSB` dependency
with infinite bounds and SciPy defaults for history, function tolerance and
line search. It evaluates the objective in the input dtype and returns
independent Float64 parameters from the accepted iterate, matching the
pinned scikit-learn and SciPy dtype behavior.

The result includes the loss, iteration and evaluation counts, and an empty
warning string on convergence. On solver termination without convergence, the
result carries the scikit-learn convergence warning text for the caller.
The loss follows SciPy's last evaluated objective, including after an abnormal
line search that restores an earlier parameter vector. Invalid settings,
callback errors and nonfinite output parameters raise Mojo errors.

## Minibatch SGD and Adam

`moxie.neural_network._mlp_stochastic.StochasticTrainer(initial, options)`
copies coefficients and intercepts into independent contiguous arrays and
initializes the optimizer. `OptimizerOptions` accepts `solver="sgd"` or
`"adam"`, SGD's constant, inverse scaling and adaptive learning rates,
momentum and Nesterov momentum, and Adam's moment and epsilon settings.
Call `parameters()` to borrow the current parameters for prediction.

`trainer.train(X, y, rng, hidden_activation, output_activation, loss, alpha,
options)` accepts the same encoded target layouts and loss pairs as the
batch objective. The weighted overload takes `sample_weight` between
`alpha` and `options`. Each minibatch uses its own weight sum in the objective
and requires that sum to be finite and nonzero. The epoch loss weights these
batch losses by sample count, matching sklearn.
The RNG is borrowed explicitly and shuffles the index order from the preceding
epoch. Each call starts with the original row order.

`StochasticOptions` controls the run. `batch_size=None` selects
`min(200, n_samples)` and `n_iter_no_change=None` represents infinite patience.
With `incremental=True`, one call takes one epoch and preserves the optimizer
for the next call. `reset_optimizer(options)` replaces the optimizer state
while preserving the parameters, processed sample count, loss curve and stopping
history, as needed by warm starts. The trainer tracks the current call's epoch
count and fit-time conditions for clipping and iteration-limit warnings.
It stops on training loss using the pinned tolerance and patience comparisons.
The estimator wrapper will own the validation split, scoring, and public warning
records. Train a candidate copy when a caller needs to preserve a previous fit
on error. A failing run may have processed earlier batches and advanced the RNG.

The trainer uses the engine's NuMojo matrix products. The batch gather uses
stride-aware access and allocates only the batch. At NuMojo revision
`515fb2856f0ecf3d2740a34d958fe168183e1129`, advanced integer indexing crashed
on negative-stride fixtures, and `NDArray.take` copies the entire source even
for a single minibatch. Numax's `take` takes `TensorLike` inputs and returns
`Dynamic` storage. SGD and Adam fuse the elementwise operations over contiguous
NuMojo buffers with Mojo SIMD, avoiding intermediate arrays for gradients
scaled by the learning rate, updated moments, and parameter deltas.
Numax's `optimize.minimize` operates on a whole objective and has no SGD or
Adam update step. Adam's moments stay in the parameter dtype. Its bias-corrected
learning rate promotes the update and addition to Float64 before assignment,
matching the locked NumPy behavior.
Learning-rate powers use the Float64 LLVM intrinsic. On the locked toolchain,
`std.math.pow` changed the inverse-scaling rate by 6.6e-11 relative in a
fractional-exponent parity fixture.
