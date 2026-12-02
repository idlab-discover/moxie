# Special functions scope

Implemented: scalar CPU special functions on Float64 (and Float32 for
`gammainc`): regularized incomplete gamma P and Q and their inverses, digamma,
gammaln, betaln and the modified Bessel function K_nu with its exp-scaled form.
They are private numerical operations, not a public estimator or a general
`scipy.special` replacement.

Not supplied: log-space incomplete gamma, complex arguments, derivatives, SIMD
lanes, GPU kernels and array broadcasting. Existing NuMojo operation
exclusions remain applicable.
