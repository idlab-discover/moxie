# Public API

`moxie.calibration` exports implemented `CalibratedClassifierCV`,
`calibration_curve`, and `CalibrationDisplay`.

Native estimator and split types are `CalibratedClassifier`,
`CalibrationEstimator`, `CalibrationFitParams`, `CalibratedClassifierParams`,
`CalibrationCV` and `CalibrationSplit`. `CalibratedNumericClassifierCV` and
`CalibratedStringClassifierCV` accept base classifiers directly. The numeric
calibrator preserves native numeric arrays and lists. The string calibrator
uses `StringTarget` and supports bases that fit on `StringTarget` or
`List[String]`. `adapt_classifier` builds a
`ClassifierCalibrationAdapter` for supported production classifiers, dense
classifiers with ordered numeric array classes, and frozen dense classifiers
that expose ordered numeric classes. `FrozenCalibrationEstimator` bridges
frozen handles whose child already implements `CalibrationEstimator`. Native
display types are `CalibrationDisplayEstimator`, `CalibrationAxes`,
`CalibrationFigure` and `CalibrationLine`.

`moxie.calibration_matplotlib.plot_matplotlib` renders a native display on
Matplotlib axes and accepts a Python dictionary of line properties.

`CalibratedClassifierCV.fit(..., metadata=...)` routes typed sample weights to
the calibrator and to a requesting base classifier. All three calibrators
also support `set_fit_request` for the calibration weights in a Pipeline.
Use `get_estimator_fit_request()` to inspect the base fit request.
`CalibratedClassifierCV.fit(..., fit_params=...)` forwards a typed argument
record to each base fit.

The model-selection adapters are `CalibratedCVAdapter`,
`CalibratedNumericCVAdapter` and `CalibratedStringCVAdapter`. They preserve
label dtype and route fit and score weights through cross-validation and both
parameter searches. The corresponding `GroupedCalibratedCVAdapter`,
`GroupedCalibratedNumericCVAdapter`, and `GroupedCalibratedStringCVAdapter`
use `GroupedCalibrationMetadata` to route inner groups and weights through
cross-validation, both searches, and validation and learning curves.

See [the family guide](family.md) for supported inputs, examples and explicit
differences from Python scikit-learn. No public operation uses an opaque
placeholder result type.
