# Native model files (experimental)

`moxie.serialization` saves fitted or unfitted estimators to a native binary
format and restores them without refitting. Format version 1 is
**experimental**: files are not promised to load in later versions. It is not
pickle, joblib or safetensors, and it cannot load scikit-learn models.

```mojo
from moxie.serialization import save_model, load_model
from moxie.dummy_serialization import DummyRegressorSchema

save_model[DummyRegressorSchema](model, "baseline.moxie")
var restored = load_model[DummyRegressorSchema]("baseline.moxie")
var predictions = restored.predict(X)
```

The caller chooses the schema at compile time. A file cannot name a type,
module or function to load, and there is no registry of estimators.

## Schema contract

Persistence is opt-in per estimator. A family implements `ModelSchema`:

```mojo
trait ModelSchema:
    comptime Model: Movable
    @staticmethod
    def encode(model: Self.Model) raises -> ModelArchive: ...
    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Model: ...
```

- `encode` writes the constructor configuration and, when fitted, the learned
  state, under a stable estimator identifier and a positive schema version.
- `decode` calls `archive.expect(type_id, schema_version)`, validates every
  field and array (shapes, dtypes, ranges, consistency), and builds an
  independent estimator without calling `fit`. Configuration and learned state
  are restored separately; configuration changed after fitting must not
  overwrite the learned state.
- Unknown fields or arrays are rejected unless the family defines forward
  compatibility. Changing a schema means a new version and an explicit
  migration in the family.
- Families test fitted and unfitted round trips and rejection of invalid
  state.

Shared building blocks:

- `ModelArchive(type_id, schema_version)`: an opaque `manifest` byte string plus
  named arrays. `add_array[dtype](name, shape, values)` takes values in logical
  C order (adapters walk strided storage); `archive.array(name).values[dtype]()`
  returns an independent `List` after checking the dtype; `validate()` checks
  structure and unique names.
- `BinaryWriter` / `BinaryReader` encode the manifest: `uint`, `integer`,
  `boolean`, `bytes`, `string` (length-prefixed UTF-8) and bit-exact
  `scalar[dtype]`. Reader methods check bounds; call `reader.finish()` to
  reject trailing fields.
- `dumps` / `loads` work in memory, `save` / `load` on one file, and
  `save_model[Schema]` / `load_model[Schema]` add the schema step. All take
  optional `LoadLimits`.

Array dtypes: Float32, Float64, Int32, Int64, UInt32, UInt64. Every bit is
preserved, including signed zero and NaN payloads; strings keep their UTF-8
bytes. Labels, optional values and nested configuration are encoded in the
family manifest.

## Estimators with schemas

| Module | Schemas |
| --- | --- |
| `moxie.dummy_serialization` (also `moxie`) | `DummyClassifierSchema`, `DummyRegressorSchema` |
| `moxie.covariance` | `EmpiricalCovarianceSchema`, `ShrunkCovarianceSchema`, `LedoitWolfSchema`, `OASSchema`, `MinCovDetSchema`, `EllipticEnvelopeSchema`, `GraphicalLassoSchema`, `GraphicalLassoCVSchema` |
| `moxie.cross_decomposition` | `PLSRegressionSchema`, `PLSCanonicalSchema`, `CCASchema`, `PLSSVDSchema` |
| `moxie.cluster` | `KMeansSchema`, `MiniBatchKMeansSchema` |
| `moxie.decomposition_serialization` | `PCASchema`, `IncrementalPCASchema`, `TruncatedSVDSchema`, `SparsePCASchema`, `MiniBatchSparsePCASchema`, `FactorAnalysisSchema`, `FastICASchema`, `KernelPCASchema`, `NMFSchema`, `MiniBatchNMFSchema`, `SparseCoderSchema`, `DictionaryLearningSchema`, `MiniBatchDictionaryLearningSchema`, `LatentDirichletAllocationSchema` |
| `moxie.discriminant_analysis_serialization` | `LinearDiscriminantAnalysisSchema`, `QuadraticDiscriminantAnalysisSchema` |
| `moxie.naive_bayes_serialization` | `GaussianNBSchema`, `MultinomialNBSchema`, `ComplementNBSchema`, `BernoulliNBSchema`, `CategoricalNBSchema` |
| `moxie.isotonic_serialization` | `IsotonicRegressionSchema` |
| `moxie.kernel_ridge_serialization` | `KernelRidgeSchema` |
| `moxie.random_projection_serialization` | `GaussianRandomProjectionSchema`, `SparseRandomProjectionSchema` |
| `moxie.mixture_serialization` | `GaussianMixtureSchema`, `BayesianGaussianMixtureSchema` |
| `moxie.gaussian_process.serialization` | `GaussianProcessRegressorSchema`, `KernelSchema` |
| `moxie.multiclass_serialization` | `OneVsRestClassifierSchema`, `OneVsOneClassifierSchema`, `OutputCodeClassifierSchema`, `BinaryAdapterSchema` |
| `moxie.multioutput_serialization` | `MultiOutputClassifierSchema`, `MultiOutputRegressorSchema`, `ClassifierChainSchema`, `RegressorChainSchema` |
| `moxie.calibration_serialization` | `Calibrated...Schema` aliases for `CalibratedClassifierCV` over LinearSVC, SVC, NuSVC, LDA, QDA and the naive Bayes classifiers, plain or frozen, with numeric, string or list labels |
| `moxie.svm.linear_serialization` | `LinearSVCSchema`, `LinearSVRSchema` |
| `moxie.svm.kernel_serialization` | `SVCSchema`, `NuSVCSchema`, `SVRSchema`, `NuSVRSchema`, `OneClassSVMSchema` |
| `moxie.neural_network.rbm_serialization` | `BernoulliRBMSchema` |

Most schemas take the feature dtype (`[dtype: DType = DType.float64]`);
meta-estimator schemas are parameterized by their child schemas. Pipeline,
FeatureUnion, ColumnTransformer, linear models, trees, ensembles and neighbors
have no schema. Tree models export to text, DOT, SVG and Treelite instead (see
[tree.md](tree.md)). External RNG streams are not saved.

## Optional Snappy compression

`moxie.serialization_snappy.SnappyCodec` compresses arrays with mojo-snappy
(the `third_party/mojo-snappy` submodule, precompiled into `builds/pkgs` with
the other dependencies; see [../README.md](../README.md)). Pass it as the
codec parameter: `save_model[Schema, SnappyCodec]`,
`load_model[Schema, SnappyCodec]`, or the first parameter of `save`, `load`,
`dumps`, `loads`. Each array is compressed only if that makes it smaller; the
manifest stays raw. A Snappy loader also reads raw files; the default
`RawCodec` loader rejects compressed arrays. No size or speed benefit is
promised. License notices:
`third_party/mojo-snappy/LICENSE` and `THIRD_PARTY_NOTICES.md`.

## Wire format, version 1

Little-endian throughout; lengths, counts, versions and flags are UInt64.
No pointers, compiler dtype ordinals or process-dependent hashes are stored.

- 32-byte header: magic `MOXIEMDL`, container version `1`, body length, and
  the CRC-32 (IEEE) of the body.
- Body: estimator ID (UTF-8), schema version, manifest bytes, array count;
  then per array: name, dtype code, rank, dimensions, decoded byte length,
  codec ID, stored length and stored bytes.
- Dtype codes: 1 Float32, 2 Float64, 3 Int32, 4 Int64, 5 UInt32, 6 UInt64.
  Codec IDs: 0 raw, 1 Snappy raw block.
- Rank-zero arrays hold one scalar; any zero dimension gives an empty array.
  Dimensions are at most 2^31-1; names and IDs at most 4096 bytes; array
  names are nonempty and unique. Trailing data, unknown versions, dtypes and
  codecs are rejected.

## Limits and safety

Default `LoadLimits(file_bytes=256 MiB, decoded_bytes=256 MiB,
manifest_bytes=8 MiB, payloads=1024, rank=32)`; pass smaller limits for
untrusted input. The checksum is verified before parsing, and shape products
and decoded sizes are checked before any payload allocation. These limit data
size, not total process memory.

Malformed, truncated or over-limit input raises an `Error` prefixed
`ModelFormatError:`. The CRC detects accidental corruption only; it does not authenticate the
file. Semantic validation is the schema's job. Saving encodes before opening
the destination, but a failed write can leave a partial file (no atomic
replace). Not supported: memory mapping, streaming access, sparse arrays,
arbitrary object graphs and shared object identity.
