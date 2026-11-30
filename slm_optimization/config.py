"""File presets and run configuration; shapes and positions use (row, col), and phases use radians."""
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
import json
import math
import sys
from .result_paths import OPTIMIZATION_ROOT

PRESET_DIR = Path(__file__).resolve().parent.parent / 'presets'


@dataclass
class RunConfig:
    """All numerical parameters for a reproducible run; experimental corrections are disabled by default."""
    name: str = 'custom'
    description: str = ''
    hardware_shape: tuple[int, int] = (1024, 1272)  # SLM (rows, cols) in pixels.
    pad_factor: int = 2  # The ratio of FFT grid to SLM pixels grid. Default (2*rows, 2*cols)
    pixel_pitch_m: tuple[float, float] = (12.5e-6, 12.5e-6)  # SLM pixel physical size (m).
    wavelength_m: float = 411e-9  # Optical wavelength (m).
    focal_length_m: float | None = None  # Optional lens focal length (m).
    output_spacing_m: tuple[float, float] | None = None  # Optional image-plane (row, col) sample spacing (m).
    array_shape: tuple[int, int] = (11, 11)  # Regular beam rows and columns.
    mode: str = 'tem00'  # Transverse mode used for each target beam.
    hg_order: tuple[int, int] = field(default=(0, 0), kw_only=True)  # Local (u, v) orders for mode='hg'.
    pitch: float = 0.0055 * math.sqrt(2)  # Regular beam spacing as a fraction of each grid axis.
    pitch_x: float | None = field(default=None, kw_only=True)  # Column-axis fraction, defaults to pitch.
    pitch_y: float | None = field(default=None, kw_only=True)  # Row-axis fraction, defaults to pitch.
    positions: list | None = None  # Normalized (row, col) center offsets relative to the image center.
    angles_deg: list | None = None  # Per-mode angles in degrees.
    input_width: float = 0.45  # Normalized incident Gaussian amplitude width before padding.
    waist_scale: float = 0.55 / 0.62  # Multiplier in the empirical target beam width formula.
    waist_reference_rows: int = 1024  # Reference row count in the empirical target beam width formula.
    waist_reference_beam: float = 0.55  # Reference beam factor in the empirical target beam width formula.
    curvature: float = 0.575  # Scale of quadratic phase.
    mask_radii: tuple[float, float, float, float] = (10., 45., 50., 2.)  # Efficiency, ion, smooth, and small radii in short-axis pixels.
    mask_edge: float = 4.  # Full cosine-transition width for smooth mask, in the same units as mask_radii.
    box_half_fraction: float = 0.2  # Box half-width as a fraction of each full grid axis.
    patch_threshold: float = 4e-2  # Keep local pixels above this fraction of their lobe's sampled intensity.
    seed: int = 42  # Random seed for phase initialization.
    seed_strategy: str = 'mixed'  # Initialition recipes.
    seed_curve: float = 0.005  # Reference scale for curvature noise.
    first_round: bool = True  # Used by the historical iteration-based optimizers.
    target_overlap: float = field(default=.001, kw_only=True)  # Stage 2 applies at or below this loss.
    stage2_overlap_weight: float = field(default=1., kw_only=True)
    stage2_local_weight: float = field(default=500., kw_only=True)
    stage2_amplitude_weight: float = field(default=200., kw_only=True)
    stage2_phase_weight: float = field(default=10000., kw_only=True)
    learning_rate: float = 0.002  # Adam learning rate.
    max_steps: int = 6000  # Requested upper bound on Adam updates.
    target_loss: float = 0.001  # Overlap stop threshold for the historical optimizers.
    patience: int = 6000  # Secondary step cap for the historical optimizers.
    record_every: int = 100  # Interval between regular loss records in steps.
    device: str = 'auto'  # Torch device. Auto selects CUDA when available and CPU otherwise.
    dtype: str = 'float32'  # Torch floating-point precision for optimization.
    repeats: int = 1  # Preset repetition count.
    crop_size: int = 720  # Side length of the export patch in SLM pixels.
    steering_deg: tuple[float, float] = (0.20, -0.27)  # (Row, col) steering angles in degrees.
    phase_offsets_deg: tuple[float, ...] = (0., 120., 240.)  # Global phase offsets for exported frames in degrees.
    lut_levels: int = 102  # Grayscale scale factor for linear encoding.
    display_offset_deg: float = 0.  # Exported frame offset selected for SLM display.
    corrections: dict = field(default_factory=dict)  # Optional correction sources and unit declarations.
    output_root: str = str(OPTIMIZATION_ROOT)  # Parent directory for saved optimization runs.
    preset_dir: str = ''  # Base directory for resolving relative correction paths.
    evaluation_target: dict | None = field(default=None, kw_only=True)  # Fixed target geometry and corrections.

    @property
    def shape(self) -> tuple[int, int]:
        """Return the computational-plane shape; padding does not change the hardware shape."""
        return tuple(n * self.pad_factor for n in self.hardware_shape)

    @property
    def pitch_rc(self) -> tuple[float, float]:
        """Effective row and column pitch, with one scalar fallback for old presets."""
        return (self.pitch if self.pitch_y is None else self.pitch_y,
                self.pitch if self.pitch_x is None else self.pitch_x)

    @property
    def waist_row_px_per_scale(self) -> float:
        """TEM00-equivalent 1/e² intensity radius in FFT rows for unit waist_scale."""
        return 2*math.sqrt(2)*self.shape[0]/(math.pi*self.waist_reference_beam*self.waist_reference_rows)

    @property
    def spot_count(self) -> int:
        """Return the number of mode centers before expanding each beam into lobes."""
        return len(self.positions) if self.positions is not None else math.prod(self.array_shape)

    @property
    def mode_orders(self) -> tuple[int, int]:
        """Resolve the TEM aliases and return the local horizontal and vertical HG orders."""
        return {'tem00': (0, 0), 'tem01': (1, 0), 'hg': tuple(self.hg_order)}[self.mode]

    @property
    def lobes_per_beam(self) -> int:
        """Return the number of analytic intensity peaks in one beam."""
        m, n = self.mode_orders
        return (m+1)*(n+1)

    def snapshot(self) -> dict:
        """Return the complete configuration for saving, including values omitted by the preset."""
        return asdict(self)


def load_preset(name_or_path, *, overrides=None) -> RunConfig:
    """Load a JSON preset by name or path, then apply explicit overrides.

    Args:
        name_or_path: Name in presets (optional .json suffix), or a JSON file path.
        overrides: Optional dictionary keyed by RunConfig fields. Replace each
            field as a whole; nested dictionaries such as corrections are not merged.

    Returns:
        Validated RunConfig; preset_dir resolves relative correction paths from the preset directory.
    """
    path = Path(name_or_path)
    if not path.is_file():
        path = PRESET_DIR / (str(name_or_path) + ('' if path.suffix else '.json'))
        if not path.is_file():
            path = Path(sys.prefix)/'share/slm-optimization/presets'/path.name
    values = json.loads(path.read_text(encoding='utf-8'))
    values.pop('gui', None)  # Optional presentation and simulation settings written by the GUI.
    values.pop('curvature_factors', None)  # Discard the retired field when reading historical presets.
    values.pop('stage2_start_iteration', None)
    values.update(overrides or {})
    unknown = values.keys() - {f.name for f in fields(RunConfig)}
    if unknown:
        raise ValueError(f'unknown configuration fields: {sorted(unknown)}')
    for key in ('hardware_shape', 'pixel_pitch_m', 'array_shape',
                'mask_radii', 'steering_deg', 'phase_offsets_deg', 'output_spacing_m'):
        if values.get(key) is not None:
            values[key] = tuple(values[key])
    if isinstance(values.get('hg_order'), list):
        values['hg_order'] = tuple(values['hg_order'])
    values['preset_dir'] = str(path.resolve().parent)
    config = RunConfig(**values)
    validate_config(config)
    return config


def validate_config(config: RunConfig) -> None:
    """Validate dimensions, physical quantities, and iteration parameters before allocating large arrays."""
    for name in ('hardware_shape', 'array_shape'):
        value = getattr(config, name)
        if len(value) != 2 or any(not isinstance(n, int) or n <= 0 for n in value):
            raise ValueError(f'{name} must contain two positive integers')
    for name in ('pad_factor', 'max_steps', 'record_every', 'patience', 'repeats', 'waist_reference_rows'):
        n = getattr(config, name)
        if not isinstance(n, int) or n <= 0:
            raise ValueError(f'{name} must be a positive integer')
    if (type(config.target_overlap) not in (int, float) or not math.isfinite(config.target_overlap)
            or config.target_overlap < 0):
        raise ValueError('target_overlap must be finite and nonnegative')
    for name in ('stage2_overlap_weight', 'stage2_local_weight', 'stage2_amplitude_weight', 'stage2_phase_weight'):
        value = getattr(config, name)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    if config.mode not in ('tem00', 'tem01', 'hg') or config.dtype not in ('float32', 'float64'):
        raise ValueError('unsupported mode or dtype')
    if (not isinstance(config.hg_order, (tuple, list)) or len(config.hg_order) != 2
            or any(type(order) is not int or order < 0 for order in config.hg_order)):
        raise ValueError('hg_order must contain two nonnegative integers')
    for name in ('pixel_pitch_m', 'output_spacing_m'):
        value = getattr(config, name)
        if value is not None and (len(value) != 2 or any(not math.isfinite(x) or x <= 0 for x in value)):
            raise ValueError(f'{name} must contain positive finite values')
    for name in ('pitch_x', 'pitch_y'):
        pitch = getattr(config, name)
        if pitch is not None and (type(pitch) not in (int, float) or not math.isfinite(pitch) or pitch < 0):
            raise ValueError(f'{name} must be a finite nonnegative grid fraction')
    if len(config.mask_radii) != 4 or any(x <= 0 or not math.isfinite(x) for x in config.mask_radii):
        raise ValueError('mask_radii must contain four positive radii')
    if not 0 < config.mask_edge < 2 * config.mask_radii[2]:
        raise ValueError('invalid smooth mask edge')
    if not 0 < config.box_half_fraction <= .5:
        raise ValueError('invalid ROI dimensions')
    if not math.isfinite(config.patch_threshold) or not 0 < config.patch_threshold < 1:
        raise ValueError('patch_threshold must be finite and strictly between 0 and 1')
    if len(config.steering_deg) != 2 or not all(math.isfinite(v) for v in config.steering_deg):
        raise ValueError('steering_deg must contain two finite values')
    if any(abs(v) >= 90 for v in config.steering_deg):
        raise ValueError('steering_deg must lie strictly between -90 and 90')
    if not config.phase_offsets_deg or not all(math.isfinite(v) for v in config.phase_offsets_deg):
        raise ValueError('phase_offsets_deg must contain finite values')
    if not all(math.isfinite(v) for v in (config.curvature, config.seed_curve, config.target_loss)):
        raise ValueError('curvature, seed_curve and target_loss must be finite')
    for name in ('input_width', 'waist_scale', 'waist_reference_beam', 'learning_rate', 'wavelength_m'):
        if not math.isfinite(getattr(config, name)) or getattr(config, name) <= 0:
            raise ValueError(f'{name} must be positive and finite')
    if config.focal_length_m is not None and (not math.isfinite(config.focal_length_m) or config.focal_length_m <= 0):
        raise ValueError('focal_length_m must be positive')
    if not 0 < config.crop_size <= min(config.hardware_shape) or config.crop_size % 2:
        raise ValueError('crop_size must be positive, even, and fit hardware')
    if not 1 <= config.lut_levels <= 255:
        raise ValueError('lut_levels must fit uint8')
    if config.display_offset_deg not in config.phase_offsets_deg:
        raise ValueError('display_offset_deg must be an exported variant')
