"""Data shared by camera analysis, reporting, and calibration."""
from dataclasses import dataclass, field

import numpy as np

BeamID = tuple[int, int]  # Target array row and column.
Point = tuple[float, float]  # Image row and column in pixels.
ROI = tuple[slice, slice]


@dataclass
class ProcessingConfig:
    """Parameters on the camera grid after the caller's registration."""

    expected_centers: dict[BeamID, Point]  # Same IDs as the optimization layout.
    match_radius: float  # Maximum detection-to-expected-center distance in pixels.
    roi: ROI | None = None  # Apply the same crop to every input and reference.
    sigma: float = 0.  # Optional preprocessing; GUI compatibility uses sigma=1.
    min_modulation: float = 0.  # No experimental rejection threshold assumed.
    min_signal: float = 0.  # Minimum linear signal for usable phase.
    local_intensity_fraction: float = .6  # Legacy offline local circular statistics.
    feedback_half_width: int = 10  # Amplitude feedback keeps the 20×20 camera pixel window.
    phase_feedback_half_width: int = 2  # Phase feedback uses a 4×4 window at the fitted center.
    grid_shape: tuple[int, int] | None = None
    segmentation: dict = field(default_factory=dict)  # Overrides for segment_beam_array.


@dataclass
class MeasurementData:
    """Linear signal and the optional ordered 0°, 120°, 240° interference frames."""

    intensity: np.ndarray | None
    phase_frames: np.ndarray | None = None  # Shape (3, rows, cols).
    measurement_id: str = ''
    run_id: str = ''
    target_version: str = ''
    metadata: dict = field(default_factory=dict)  # Exposure, acquisition settings, and registration.


@dataclass
class BeamFit:
    """Intensity fit for one detected lobe, with an explicit failure status."""

    beam_id: BeamID | None
    center: Point  # Fitted center, or detection center when the fit fails.
    waist_px: Point | None  # (wy, wx), 1/e² intensity radii of the Gaussian fit.
    amplitude: float | None  # Fitted peak intensity above the fitted offset.
    peak_intensity: float  # Maximum measured pixel intensity inside the component box.
    offset: float | None
    bbox: ROI
    success: bool
    error: str = ''


@dataclass
class AnalysisResult:
    """Processed camera arrays and per-beam evaluation for one measurement."""

    intensity: np.ndarray
    wrapped_phase: np.ndarray | None
    modulation: np.ndarray | None
    valid: np.ndarray | None
    field: np.ndarray | None
    beams: list[BeamFit]
    beam_stats: dict[BeamID, dict]
    metrics: dict
    measurement_id: str
    run_id: str
    target_version: str
    target: np.ndarray | None = None  # Registered fixed evaluation target.
    working_target: np.ndarray | None = None  # Registered target used in the measured optimization.
    masks: dict[str, np.ndarray] | None = None  # Registered evaluation regions.
