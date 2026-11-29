"""Native probability calibration. See docs/calibration/family.md for supported inputs."""
from ._calibration_cv import (
    CalibratedClassifier,
    CalibratedClassifierCV,
    CalibratedNumericClassifierCV,
    CalibratedStringClassifierCV,
    CalibrationEstimator,
    CalibrationFitParams,
    CalibratedClassifierParams,
    make_numeric_calibrator,
)
from ._calibration_curve import calibration_curve
from ._calibration_display import (
    CalibrationDisplay,
    CalibrationAxes,
    CalibrationFigure,
    CalibrationLine,
    CalibrationDisplayEstimator,
)

from ._calibration_splits import CalibrationCV, CalibrationSplit

from ._calibration_frozen import FrozenCalibrationEstimator
from ._calibration_model_selection import (
    CalibrationSearchValue,
    CalibratedCVAdapter,
    CalibratedNumericCVAdapter,
    CalibratedStringCVAdapter,
    GroupedCalibratedCVAdapter,
    GroupedCalibratedNumericCVAdapter,
    GroupedCalibratedStringCVAdapter,
    GroupedCalibrationMetadata,
)

from ._calibration_adapter import ClassifierCalibrationAdapter, adapt_classifier
