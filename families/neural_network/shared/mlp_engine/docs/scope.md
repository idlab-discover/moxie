# Dense MLP engine scope

The [private engine](api.md) implements Float32 and Float64 parameter
initialization and packing, forward propagation, and batch loss and gradients
for the four dense output/loss pairs. It also provides full-batch L-BFGS and
minibatch SGD and Adam. It has no package-level exports. The public estimator
[wrappers](../../../docs/mlp.md) use these trainers for ordinary fit and
validation-set early stopping with SGD and Adam. Sparse inputs and targets
follow the family's separate sparsity scope.

From the Moxie root, run the focused check in the locked root environment
with NumPy and SciPy installed.

```sh
pixi run python families/neural_network/shared/mlp_engine/tools/check.py parity
```

The runner assembles live sources, precompiles the child's package, builds
the test binaries and runs native contracts. The parity scripts execute
the initialization, forward, loss, backpropagation and training code from local
scikit-learn revision `4358542a1bd39af2e7e1cbace8b9fed067473c5b`.

Parameter parity covers 32 fixtures and subsequent RNG draws with relative
tolerance 1e-14 and absolute tolerance 1e-15. Forward and gradient parity
covers 40 fixtures in both dtypes, each evaluated with and without sample
weights. It uses absolute and relative tolerances of 3e-6 in Float32 and
2e-12 in Float64 to account for reduction order and rounding. Native
central differences cover the four loss pairs in both dtypes on weighted
batches, using steps of 2e-3 or 1e-5 and absolute gradient tolerances of
2e-4 or 1e-8 respectively to allow rounding and truncation error. The
multioutput squared-error fixture compares directly with the reference's
loss and gradient conventions.

The logistic activation matches the reference's zero probability when
`exp(-logit)` overflows in the evaluation dtype. The parity probe uses zero
absolute tolerance to distinguish zero from positive subnormal probabilities.
It uses relative tolerances of 5e-7 in Float32 and 6e-16 in Float64 for nonzero
values, allowing rounding in the exponential and division.
On the locked toolchain, 129 Float32 logits from -8 through 8 in increments
of one eighth compare exactly. The grid includes negative logits that round
differently when the reciprocal is evaluated using a sign split.
All 2,001 Float64 logits from `-1000 / 127` through `1000 / 127`, spaced by
`1 / 127`, also compare exactly on the locked toolchain. The previous
Numax Float64 exponential differed from the oracle at 73 of those logits.

The Float32 tanh activation evaluates NumPy 2.5.3's interval polynomials
with fused multiply-add in the working dtype. It mutates the activation
buffer in place and uses one fixed-size coefficient table. Mojo's standard
tanh and the CPU libm operation round some inputs differently. Numax's
exponential-ratio tanh loses small arguments to cancellation and can
overflow at large positive arguments. The pinned comparison checks 4,001
Float32 logits exactly with NumPy's x86 native-FMA dispatch and allows two
ULPs with other dispatch targets.

The Float64 tanh activation uses the CPU libm operation exposed by
[`llvm.tanh`](https://llvm.org/docs/LangRef.html#llvm-tanh-intrinsic).
The pinned scikit-learn comparison allows two ULPs for differences
between libm and NumPy's dispatched implementation on 2,001 sampled
logits. It also checks the signs of both zeros, saturation at infinities,
and NaN propagation in both dtypes.

Float32 Poisson and softmax activations use the range reduction and fused
rational approximation from [NumPy 2.5.3's x86 FMA exponential](https://github.com/numpy/numpy/blob/dd88c0c19b54ad9ed3533224221285bf0873249a/numpy/_core/src/umath/loops_exponent_log.dispatch.c.src).
The engine evaluates it in the existing activation buffer. The LLVM
exponential and the standard-library operation used by Numax and NuMojo
can round Float32 logits differently. The Poisson activation probe compares
4,001 ordinary logits and 11 boundary values against pinned scikit-learn.
It requires exact agreement with NumPy's x86 FMA dispatch and allows three
ULPs on finite results with other dispatch targets. It also checks exact
zero, infinity, and NaN classification around underflow and overflow.
Three 17-class softmax rows check every probability exactly with the same
dispatch and allow relative tolerance `8e-7` for other dispatch targets.
The logistic activation continues to follow SciPy's expit arithmetic.

Hidden logistic backpropagation multiplies the incoming gradient by the
activation and then by its complement, rounding each product in the working
dtype. ReLU propagates NaN in the forward pass and assigns a positive zero
gradient at zero activations, even when the incoming gradient is nonfinite.
Both dtypes are checked exactly against the pinned activation functions.

The Poisson objective evaluates `xlogy(y, y / prediction) - y + prediction`
in the working dtype. The gradient still uses `prediction - y`. Exact
Float32 and Float64 probes compare the loss and residual against the pinned
reference for adjacent large values, zero targets, and zero or infinite
predictions. Another 40 exact probes cover weighted and unweighted Poisson
and squared-error reductions in both dtypes. They cover
single and multiple outputs, including batches on both sides of the
contiguous reduction boundaries at eight and 128 samples. Eight exact L2
objectives in both dtypes check weighted and unweighted batches. They place
small coefficients in one layer or distribute them across layers to expose
rounding from per-layer grouping and forward layer order.
Fourteen Float64 and 36 Float32 L2 checks isolate the dot product across
the 16- and 32-element block boundaries and scalar tails on dense and
reversed, offset coefficient layouts. The checks require exact agreement
with the locked, single-threaded OpenBLAS Haswell/Zen oracle. Alternate
BLAS reductions use a relative tolerance based on the number of rounded
operations.
Twenty exact weighted-objective probes compare loss, coefficient gradient,
and bias gradient against pinned sklearn in both dtypes. They use signed
weights and offset views with unit and reversed strides around the pairwise
reduction boundaries. Tests also check rejection when cancellation makes the
weight total zero in the working dtype.

Cross-entropy probes compare the loss and residual exactly against the
pinned reference in both dtypes for clipped binary probabilities, NaN,
fractional binary targets, and weighted categorical and multilabel losses.
Single-output binary loss also has exact weighted and unweighted probes
around NumPy's pairwise reduction boundaries. Ten additional comparisons
exercise the Float32 classifier's encoded boolean targets against the
pinned binary loss exactly. They cover binary and multilabel widths,
probability clipping, weighted and unweighted loss, and reversed weight
views with a sum that differs between Float32 and Float64. The weighted
residual is checked exactly in Float32. Broader batch fixtures allow for
differences in floating-point reduction order elsewhere in the objective.

Softmax checks 24 maximum-class probabilities exactly against the pinned
reference in both dtypes. The probes vary the maximum's column and the row
offset and cover widths on both sides of the eight-element and 128-element
reduction boundaries. The chosen numerator is one, isolating denominator
rounding from differences in the exponential implementations.

The batch objective used by all three solvers sums and normalizes bias gradients in
the working dtype. A layer of width one uses NumPy's contiguous pairwise order,
and wider layers accumulate each column in sample order. The 144 exact
comparisons with pinned sklearn cover cancellation, pairwise block boundaries,
widths one through three, and weighted and unweighted batches in both dtypes.
The hidden-layer fixtures backpropagate through an identity output matrix to
isolate the sum. A native test also checks Float32 cancellation through the
L-BFGS objective adapter and its packed gradient.

L-BFGS parity compares 76 fixtures using SciPy 1.18.1 from the root lock.
Absolute and relative tolerances for loss and predictions are 3e-6 in
Float32 and 2e-12 in Float64. The accepted parameters use 1e-5 and 5e-12,
respectively, because rounding in the batch objective and gradient
accumulates across optimizer steps. The full-budget unweighted Float32
binary tanh fixture amplifies rounding into maximum parameter and prediction
differences of about 1.83e-4 and 7.52e-6. Its absolute tolerances are 2e-4
for parameters and 8e-6 for predictions. Relative and loss tolerances follow
the other Float32 cases. The pinned objective also checks the native endpoint's
gradient infinity norm against the solver tolerance of 0.001.
Iteration counts, evaluation counts and warning text agree exactly. Cases
exercise strided inputs and weights, gradient convergence, immediate
convergence, and both solver budgets. Native contracts also exercise invalid
inputs and verify that fitting leaves the supplied parameters intact.

Stochastic parity covers 200 snapshots for SGD and Adam in both dtypes,
including weighted and unweighted losses, shuffled and original row order,
a short final batch, automatic and clipped batch sizes, patience and
adaptive-rate reduction, an optimizer restart, and repeated one-epoch updates.
It compares the epoch and update counts, samples processed, warning conditions,
and next RNG draw exactly. Learning-rate tolerances are relative 1e-13 and
absolute 1e-16. Loss histories, fitted parameters and raw predictions use
absolute and relative tolerances of 3e-6 for Float32 and 2e-12 for Float64
to allow rounding from batch loss and gradient reductions. Native contracts
also exercise invalid options, zero-weight batches and independent ownership
of strided starting parameters and trainer copies.

Four additional fixtures compare epoch loss, loss history and best loss
exactly for a squared-error setup with unequal batches. Automatic and
explicit batch sizing select the same rows. A tolerance below half a
Float32 ULP at the loss exposes the reference's different stopping
decisions for the two batch-size settings in Float32. Two more snapshots
compare a warm refit that switches from explicit to automatic batch sizing
while retaining the earlier best loss.
