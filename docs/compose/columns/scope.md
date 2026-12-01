# Scope

Dense rank-2 `NDArray[float32/float64]` or native `ColumnTable` input, dense
output of the same dtype. Explicit labeled output methods return an owned
numeric `ColumnTable`. The configurable output methods can select either
container at runtime. Named tables support name/list/slice selection,
dtype selectors, feature names and name-aligned transform. `n_jobs` uses
MAX CPU workers with declaration-order output and transactional failed fits.
Components accept numeric `NDArray[dtype]` selections, lists of native
categorical columns that share one domain, or scalar raw text columns as
`List[String]`. Targets and results are `NDArray[dtype]`. Up to
8 entries per constructor call (more through explicit `ColumnCons` lists).

`transform`, `transform_table`, and `transform_output` route typed copy
metadata to components and nested transformer pipelines. `fit`,
`fit_transform`, `fit_transform_table` and `fit_transform_output` route typed
sample weights and typed copy requests to compatible components and nested
transformer pipelines. An enclosing pipeline can route training copy requests
through both the positional and named-table column transformers. Named-table
training also accepts typed row groups. Groups can coexist with weights and
copy requests routed to separate branches.

Not provided: sparse inputs, sparse component outputs and `sparse_threshold`
density decisions (`_hstack` sparse branch), regex patterns and HTML display. Pandas/polars
inputs and outputs are intentionally excluded. Components with other target/output types (e.g. boolean masks) are
rejected at compile time.

Dependencies: compose family `_base` and `_plumbing` (live; `ColumnSelection`
for the remainder, `BlockLayout`/`OutputSpan` for output slices,
`DenseBlockAssembler` implemented by `DenseHStack`), and the live
foundation and pipeline dependencies in Moxie’s `DEPENDENCIES.json`.

Validation: `pixi run test` and `pixi run parity`; named-column parity covers
14 Float32/Float64 cases using pandas solely as a reference input adapter.
Mixed-table parity checks string and Int64 one-hot encoding alongside median
imputation and scaling, including output names and spans.
The string case also checks native labeled output against scikit-learn's
pandas output, comparing the dense values and ordered column names.
A separate case checks raw text routed into CountVectorizer alongside one-hot
encoding and the numeric pipeline.
Native contracts cover ownership, missing/duplicate names, selectors, refits,
parallel equivalence and worker failure without publishing partial state.
