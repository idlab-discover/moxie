# Compiler cost for mixed column transforms

The [scoped probe](../../../tests/compose/columns/mixed_compiler_cost.mojo)
fits a native `ColumnTable` with Int64 and Float64 numeric columns and a
string category. One entry runs median imputation and scaling. The other
runs dense one-hot encoding. Each compiled case checks labeled training and
inference output, including inference on reordered columns and an unseen
category.

| Case | Entry-list types exercised |
| --- | --- |
| 0 | One two-entry `ColumnCons` chain |
| 1 | The same two-entry type used by two independent instances |
| 2 | The original two-entry type plus a four-entry type built from the same component types |

The four-entry type repeats both branches with distinct entry names. This
keeps the estimator types, input dtype, and fit and transform calls fixed
across the cases. It exercises both the longer recursive list and the
specialization of ColumnTransformer that owns it.

## Observed compiler cost

On a Ryzen 9 5950X with Mojo 1.0.0 (`ed45d567`), the scoped builds at
`-O3 -j2` measured the following.

| Case | Peak RSS, first build | Peak RSS, cached rebuild | User CPU seconds, first / cached | Text symbols, ColumnCons / ColumnEntry / ColumnTransformer |
| --- | ---: | ---: | ---: | ---: |
| 0 | 751 MiB | 412 MiB | 45.7 / 6.5 | 2 / 15 / 12 |
| 1 | 741 MiB | 410 MiB | 40.7 / 6.6 | 2 / 15 / 12 |
| 2 | 1,039 MiB | 528 MiB | 46.0 / 6.8 | 7 / 19 / 25 |

Reusing the two-entry type produced the same symbol counts and similar peak
memory. Adding the four-entry type raised peak memory by about 38% on the
first build and 28% on the cached rebuild compared with case 0. The first
build CPU times varied across cases. The measurements cover the complete
compile and link, so the symbol counts show where code was emitted while the
memory measurements apply to the whole build.

## Reproduce

From the repository root, activate the locked Mojo environment and assemble
the worktree's live dependencies. GNU Time measures maximum resident memory
and `perf stat` records compiler user CPU time and page faults. Each case
gets an empty Mojo compilation cache for its first build and reuses that cache
for its second. The executable's assertions run outside the measured build.

```sh
probe_root=profiling/compose/mixed-column-compiler
mkdir -p "$probe_root" builds
probe=$(mktemp -d "$probe_root/series.XXXXXX")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
flock --exclusive --no-fork builds/compiler.lock python shared/assembly/tools/assemble_family.py \
  --consumer "$PWD" --lock "$PWD/DEPENDENCIES.json" --output "$PWD/builds/deps"
cp builds/deps/ASSEMBLY.json "$probe/ASSEMBLY.json"
{
  git rev-parse HEAD
  git -C ../scikit-learn rev-parse HEAD
  mojo --version
  perf version
  lscpu
} > "$probe/environment.txt"
for sample in 1:0 1:1 1:2 2:2 2:1 2:0; do
  run=${sample%:*}
  case_id=${sample#*:}
  target="$probe/$run-$case_id"
  MODULAR_CACHE_DIR="$PWD/$probe/cache-$case_id" \
    flock --exclusive --no-fork builds/compiler.lock perf stat \
    -e task-clock,page-faults -o "$target.perf" -- \
    env time -v -o "$target.time" \
    prlimit --as=8589934592 --core=0:0 -- timeout --kill-after=5s 4m \
    mojo build -O3 -j2 --fp-mode=contract=off -I builds/deps \
    -DMOXIE_COLUMN_COST_CASE="$case_id" tests/compose/columns/mixed_compiler_cost.mojo \
    -o "$target" > "$target.build.log" 2>&1 || exit $?
  "$target" || exit $?
  nm --defined-only "$target" > "$target.symbols"
done
```

Count emitted text symbols for the entry-list, entry, and transformer types.
These are counts after optimization and linking.

```sh
for type_name in ColumnCons ColumnEntry ColumnTransformer; do
  rg -c " [tT] moxie::compose::_column_transformer::$type_name::" "$probe"/*.symbols
done
```
