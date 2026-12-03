"""Coordinate optimization, hardware acquisition and manual measurement feedback."""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2, copytree
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from uuid import uuid4

import numpy as np
from PIL import Image
from scipy.ndimage import affine_transform, map_coordinates

from data_processing.calibration import calibrate_target, process_slm_scan, reference_scan_from_data
from data_processing.layout import fit_camera_layout
from data_processing.models import MeasurementData, ProcessingConfig
from data_processing.postprocessing import analyze_beams, calculate_average_image, analyze_measurement
from data_processing.report import load_measurement, save_measurement, save_report
from hardware_control.fake_devices import FakeCamController
from slm_optimization.config import RunConfig, load_preset
from slm_optimization.interfaces import CorrectionData, load_corrections
from slm_optimization.optics import OpticalProblem
from slm_optimization.optics import (_input_gaussian, _mode_spots, _mode_widths, _spot_layout,
                                     build_problem, propagate_ortho, steering_frequency)
from slm_optimization.result_paths import CALIBRATION_ROOT, create_task_directory
from slm_optimization.workflow import _encode_phase, _retain_phase_circle, load_exported_phase, run_once


class TaskCancelled(Exception):
    """An operator stopped a task at a cooperative boundary."""


def _ignore(*args):
    """Discard progress in standalone scripts."""


@dataclass
class TaskContext:
    """Callbacks shared by the Qt worker and standalone scripts."""

    cancelled: Event
    progress: object = _ignore

    def check(self):
        """Stop at the next safe task boundary."""
        if self.cancelled.is_set():
            raise TaskCancelled('Task cancelled')

    def wait(self, seconds):
        """Wait for optical settling, interruptible by task cancellation."""
        self.cancelled.wait(seconds)
        self.check()


@dataclass(frozen=True)
class CaptureSettings:
    """Repeat and settle settings shared by measurements and scans."""

    repeats: int = 1
    settle_s: float = 0.
    discard_frames: int = 1  # Discard buffered frames after changing the displayed pattern.

    def __post_init__(self):
        """Validate settings before modifying device state."""
        if (type(self.repeats) is not int or self.repeats < 1 or
                type(self.discard_frames) is not int or self.discard_frames < 0 or
                not np.isfinite(self.settle_s) or self.settle_s < 0):
            raise ValueError('Invalid frame repeat count, discard count, or settling time')


def write_json(path, data):
    """Save explicit configuration and experiment provenance."""
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def _radians(phase, shape):
    """Require a finite real phase array on the requested SLM grid."""
    phase = np.asarray(phase)
    if phase.shape != shape or not np.isrealobj(phase) or not np.isfinite(phase).all():
        raise ValueError(f'Expected a finite phase in radians of shape {shape}')
    return phase


def _encoded(frames, shape, count):
    """Check an explicitly ordered stack of hardware-ready grayscale frames."""
    frames = np.asarray(frames)
    if frames.shape != (count, *shape) or frames.dtype != np.uint8:
        raise ValueError(f'Expected {count} encoded uint8 SLM frames of shape {shape}')
    return frames


def _save_camera_bmp(path, image):
    """Archive an unaveraged camera frame; pack Mono16 counts losslessly into RGB bytes."""
    frame = np.asarray(image)
    if frame.dtype == np.uint8:
        Image.fromarray(frame).save(path)
        return 'Mono8'
    if frame.dtype == np.uint16:
        # BMP has no portable 16-bit grayscale mode. R and G hold high and low bytes.
        packed = np.stack((frame >> 8, frame & 255, frame >> 8), axis=-1).astype(np.uint8)
        Image.fromarray(packed, 'RGB').save(path)
        return 'Mono16-RG-packed'
    if np.issubdtype(frame.dtype, np.floating):
        # Optical simulation has no physical raw counts; retain its exact mean in NPY.
        Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8)).save(path)
        return 'simulated-float-preview'
    raise ValueError(f'Cannot archive {frame.dtype} camera frames as BMP')


def load_pattern(path):
    """Read radians from NPY/TXT or encoded grayscale from a BMP/PNG file."""
    path = Path(path)
    if path.suffix.lower() == '.npy':
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() == '.txt':
        return np.loadtxt(path)
    with Image.open(path) as image:
        frame = np.array(image)
    if frame.ndim != 2 or frame.dtype != np.uint8:
        raise ValueError('Select a grayscale 8-bit image or a radians NPY/TXT file')
    return frame


def load_npz(path):
    """Read an explicit experiment bundle without pickle or implicit key ordering."""
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def read_settings(path):
    """Read a configuration or manifest as a JSON object."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Settings must be a JSON object')
    return data


def _slm_rectangle(center, size, shape):
    """Return half-open slices for a hardware rectangle with an integer center."""
    point, size = np.asarray(center), np.asarray(size)
    if point.shape != (2,) or point.dtype.kind not in 'iu':
        raise ValueError('SLM centers must be integer [row, col] pairs')
    if size.shape != (2,) or size.dtype.kind not in 'iu' or np.any(size < 1):
        raise ValueError('SLM block sizes must be positive integer pairs')
    lo = point-size//2
    hi = lo+size
    if np.any(lo < 0) or np.any(hi > shape):
        raise ValueError('Scan patch lies outside the SLM')
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def block_scan_patterns(config, fixed_center, moving_centers, half_size=None, *,
                        lut=None, block_size=None, slope=None, phase_correction=None):
    """Encode legacy two-patch interferograms; offset the moving patch only.

    Centers and half sizes are explicitly supplied (row, col) hardware pixels.
    The legacy half-size gives 2*half_size+1 samples. The fixed patch takes
    precedence wherever the patches overlap. Only moving pixels outside the
    fixed patch receive the phase step. An existing correction in radians is
    applied within both patches before LUT encoding. Elsewhere the phase is zero.
    """
    if slope is None:
        slope = 2*np.pi*steering_frequency(config, config.steering_deg)
    y, x = np.ogrid[:config.hardware_shape[0], :config.hardware_shape[1]]
    ramp = slope[0]*y+slope[1]*x
    if phase_correction is not None:
        ramp = ramp+_radians(phase_correction, config.hardware_shape)
    if block_size is None:
        half = np.asarray(half_size)
        if half.shape != (2,) or half.dtype.kind not in 'iu' or np.any(half < 0):
            raise ValueError('Patch half sizes must be nonnegative integer (row, col) values')
        block_size = 2*half+1
    size = np.asarray(block_size)
    if size.shape != (2,) or size.dtype.kind not in 'iu' or np.any(size < 1):
        raise ValueError('Block sizes must be positive integer (row, col) values')

    fixed = _slm_rectangle(fixed_center, size, config.hardware_shape)
    for center in moving_centers:
        moving = _slm_rectangle(center, size, config.hardware_shape)
        for angle in (0, 120, 240):
            stepped = np.zeros(config.hardware_shape)
            stepped[moving] = ramp[moving]+np.deg2rad(angle)
            stepped[fixed] = ramp[fixed]
            yield _encode_phase(stepped, config, lut)


def simulation_amplitude(config, widths=None):
    """Return the default or explicitly specified normalized incident Gaussian."""
    if widths is None:
        return _input_gaussian(config)
    sy, sx = np.asarray(widths, dtype=float)/config.pad_factor
    if not np.all(np.isfinite((sy, sx))) or min(sy, sx) <= 0:
        raise ValueError('Both incident beam widths must be positive and finite')
    rows, cols = config.shape
    y = np.linspace(-1, 1, rows)[:, None]/sy
    x = np.linspace(-1, 1, cols)[None, :]/sx
    amplitude = np.exp(-y*y-x*x)
    return amplitude/np.linalg.norm(amplitude)


def simulation_region(config):
    """Return the centered hardware footprint on the FFT grid."""
    rows, cols = config.hardware_shape
    y, x = np.asarray(config.shape)//2-np.asarray(config.hardware_shape)//2
    return np.s_[y:y+rows, x:x+cols]


def simulation_phase(config, phase, correction=None):
    """Build the FFT-grid phase, applying correction only to the centered SLM region."""
    full = np.zeros(config.shape)
    region = simulation_region(config)
    if phase is not None:
        if np.shape(phase) == config.shape:
            full = _radians(phase, config.shape).astype(float, copy=True)
        else:
            full[region] = _radians(phase, config.hardware_shape)
    if correction is not None:
        full[region] += _radians(correction, config.hardware_shape)
    return full


def simulate(config, phase=None, *, widths=None, correction=None):
    """Propagate the configured incident field with a hardware or full FFT phase."""
    amplitude = simulation_amplitude(config, widths)
    full = simulation_phase(config, phase, correction)
    return amplitude, full, propagate_ortho(amplitude*np.exp(1j*full))


def simulation_beam_metrics(field, target_config, shift, *, spots=None, include_beams=False):
    """Evaluate configured lobe peaks and mask power fractions on the steered FFT grid."""
    if spots is None:
        spots, angles = _spot_layout(target_config)
        if target_config.lobes_per_beam > 1:
            sources = {k: v for k, v in target_config.corrections.items() if k == 'beam_width'}
            corrections = load_corrections(replace(target_config, corrections=sources))
            widths = _mode_widths(target_config, len(spots), corrections.beam_width)
            spots = np.concatenate([_mode_spots(target_config, center, angle, width)
                                    for center, angle, width in zip(spots, angles, widths)])
    intensity = abs(field)**2
    power = intensity.sum()
    if not np.isfinite(power) or power <= 0:
        raise ValueError('The propagated field has no finite optical power')
    rows, cols = field.shape
    axes = np.arange(rows), np.arange(cols)
    sizes = np.array(field.shape)
    efficiency = np.zeros(field.shape, dtype=bool)
    ion = np.zeros_like(efficiency)
    peaks = []
    locations = []
    for center in spots+np.asarray(shift):
        # FFT coordinates wrap, including masks for steered spots near the grid boundary.
        offsets = [((axis-c+n/2) % n-n/2)/n for axis, c, n in zip(axes, center, sizes)]
        for mask, radius in zip((efficiency, ion), target_config.mask_radii):
            r = radius/min(sizes)
            dy, dx = offsets
            ys, xs = np.flatnonzero(abs(dy) <= r), np.flatnonzero(abs(dx) <= r)
            yy, xx = np.nonzero(dy[ys, None]**2+dx[None, xs]**2 <= r*r)
            indices = ys[yy], xs[xx]
            mask[indices] = True
            if mask is efficiency:
                if len(yy):
                    samples = intensity[indices]
                    peak = int(samples.argmax())
                    peaks.append(float(samples[peak]/power))
                    locations.append(tuple(int(axis[peak]) for axis in indices))
                else:
                    peaks.append(None)
                    locations.append(None)
    valid_peaks = [value for value in peaks if value is not None]
    if not valid_peaks and not include_beams:
        raise ValueError('The efficiency mask contains no sampled pixels')
    metrics = {'spot_count': len(valid_peaks), 'average_peak': float(np.mean(valid_peaks)) if valid_peaks else None,
               'max_peak': max(valid_peaks, default=None), 'power_efficiency': float(intensity[efficiency].sum()/power),
               'power_ion': float(intensity[ion].sum()/power)}
    if include_beams:
        metrics['lobe_peaks'] = list(zip(peaks, locations))
    return metrics


def zernike_phase(shape, terms, radius):
    """Sum real Zernike terms in radians on a centered circular hardware aperture."""
    from scipy.special import eval_jacobi

    if radius <= 0 or not np.isfinite(radius):
        raise ValueError('Zernike aperture radius must be positive')
    y, x = np.ogrid[:shape[0], :shape[1]]
    x, y = (x-shape[1]//2)/radius, (y-shape[0]//2)/radius
    r, theta = np.hypot(x, y), np.arctan2(y, x)
    aperture = r <= 1
    r, theta = r[aperture], theta[aperture]
    output = np.zeros(shape)
    values = np.zeros_like(r)
    for n, m, weight in terms:
        if type(n) is not int or type(m) is not int or n < abs(m) or (n-abs(m)) % 2 or not np.isfinite(weight):
            raise ValueError('Invalid Zernike term (n, m, weight in radians)')
        order = (n-abs(m))//2
        radial = r**abs(m)*eval_jacobi(order, 0, abs(m), 2*r*r-1)
        angular = np.sin(abs(m)*theta) if m < 0 else np.cos(m*theta)
        values += weight*radial*angular
    output[aperture] = values
    return output


def analytic_pattern(config, kind, parameters):
    """Generate a standalone SLM-plane phase in radians for display or simulation."""
    from scipy.special import eval_hermite, eval_genlaguerre

    rows, cols = config.hardware_shape
    y, x = np.ogrid[:rows, :cols]
    yy, xx = (y-rows//2)/(rows/2), (x-cols//2)/(cols/2)
    match kind:
        case 'Flat':
            return np.full(config.hardware_shape, float(parameters[0]))
        case 'Steering':
            delta = 2*np.pi*steering_frequency(config, parameters)
            return y*delta[0]+x*delta[1]
        case 'Random':
            return np.random.default_rng(config.seed).uniform(0., 2*np.pi, config.hardware_shape)*float(parameters[0])
        case 'HG':
            m, n = parameters
            if any(type(k) is not int or k < 0 for k in parameters):
                raise ValueError('HG orders must be nonnegative integers')
            return np.where(eval_hermite(m, xx/config.input_width)*
                            eval_hermite(n, yy/config.input_width) < 0, np.pi, 0.)
        case 'LG':
            l, p = parameters
            if type(l) is not int or type(p) is not int or p < 0:
                raise ValueError('LG requires integer l and nonnegative integer p')
            r2 = (xx*xx+yy*yy)/config.input_width**2
            return np.mod(l*np.arctan2(yy, xx)+np.pi*(eval_genlaguerre(p, abs(l), r2) < 0), 2*np.pi)
        case _:
            raise ValueError(f'Unknown pattern {kind}')


@dataclass(frozen=True)
class MeasurementRun:
    """Saved optimization inputs used for capture and evaluation independently of Optimize."""

    directory: Path
    config: RunConfig
    phase: np.ndarray
    version: str
    corrections: CorrectionData
    problem: OpticalProblem
    desired: np.ndarray
    preset_slm_phase_applied: bool = False


_TARGET_CORRECTIONS = ('spot_amplitude', 'spot_phase', 'target_phase', 'beam_width')


def resolved_correction_sources(corrections, preset_dir):
    """Copy correction declarations with paths independent of the preset's destination."""
    return {
        key: {**entry, 'path': str((Path(preset_dir)/entry['path']).resolve())}
        if entry and entry.get('path') else entry
        for key, entry in corrections.items()
    }


def _archive_correction_sources(config, directory, *, effective=None):
    """Persist file-backed corrections so a saved task can be opened on its own."""
    sources = resolved_correction_sources(config.corrections, config.preset_dir)
    for name, entry in sources.items():
        if not entry or entry.get('enabled') is False or not entry.get('path'):
            continue
        source = Path(entry['path'])
        values = getattr(effective, name, None) if name != 'slm_phase' else None
        if values is not None:
            relative = Path('corrections')/(name+'.npy')
            target = directory/relative
            target.parent.mkdir(exist_ok=True)
            np.save(target, values, allow_pickle=False)
            unit = 'rad' if 'phase' in name else 'gray' if name == 'lut' else 'factor'
            sources[name] = {'path': relative.as_posix(), 'unit': unit}
            continue
        relative = Path('corrections')/(name+source.suffix.lower())
        target = directory/relative
        target.parent.mkdir(exist_ok=True)
        copy2(source, target)
        entry['path'] = relative.as_posix()
    return sources


def evaluation_target_from(config):
    """Describe current target geometry and corrections as a fixed evaluation baseline."""
    geometry = {key: getattr(config, key) for key in (
        'hardware_shape', 'pad_factor', 'positions', 'angles_deg', 'mode_orders',
        'waist_scale', 'waist_reference_rows', 'waist_reference_beam')}
    if config.positions is None:
        geometry.update(array_shape=config.array_shape, pitch_rc=config.pitch_rc)
    sources = {key: config.corrections[key] for key in _TARGET_CORRECTIONS if key in config.corrections}
    return {'geometry': json.loads(json.dumps(geometry)), 'curvature': config.curvature,
            'corrections': resolved_correction_sources(sources, config.preset_dir)}


def _evaluation_config(config):
    """Pair the current physical model with the explicitly saved desired corrections."""
    target = config.evaluation_target
    if target is None:
        return None
    if not isinstance(target, dict) or target.get('geometry') != evaluation_target_from(config)['geometry']:
        raise ValueError('Target geometry differs from the saved evaluation baseline. '
                         'Load a standard preset and configure a new optimization for the new geometry.')
    corrections = target.get('corrections')
    if not isinstance(corrections, dict) or corrections.keys() - set(_TARGET_CORRECTIONS):
        raise ValueError('Invalid evaluation target corrections')
    curvature = target.get('curvature', config.curvature)
    if type(curvature) not in (int, float) or not np.isfinite(curvature):
        raise ValueError('Invalid evaluation target curvature')
    return replace(config, curvature=curvature, corrections=corrections)


def _same_target_corrections(left, right):
    """Check whether the desired and working configurations produce the same target."""
    return all(np.array_equal(getattr(left, name), getattr(right, name)) for name in _TARGET_CORRECTIONS)


def _archive_evaluation_target(config, data, directory):
    """Store the desired correction values alongside the config that refers to them."""
    target = evaluation_target_from(config)
    target['corrections'] = {}
    for name in _TARGET_CORRECTIONS:
        values = getattr(data, name)
        if values is None:
            continue
        unit = 'rad' if 'phase' in name else 'factor'
        if name == 'target_phase':
            path = 'evaluation_target_phase.npy'
            np.save(directory/path, values, allow_pickle=False)
            target['corrections'][name] = {'unit': unit, 'path': path}
        else:
            target['corrections'][name] = {'unit': unit, 'values': values.tolist()}
    return target


class ExperimentWorkflow:
    """Track one experimental session independently of Qt and its worker thread."""

    def __init__(self, camera=None, slm=None):
        """Accept device objects or leave them disconnected for offline use."""
        self.camera, self.slm = camera, slm
        self.run = self.config = self.corrections = None
        self.measurement_run = self.measurement = self.analysis = self.scan = None
        self._capture_signature = None
        self.measurement_transform = None
        self.measurement_capture_folder = None
        self._measurement_workspace = None
        self.slm_calibration = self.slm_calibration_source = None
        self.reference_phase = None
        self.last_calibration_dir = None

    def clear_measurement(self):
        """Release the current result and any temporary camera files owned by this session."""
        self.measurement = self.analysis = self._capture_signature = self.measurement_transform = None
        self.measurement_capture_folder = None
        if self._measurement_workspace is not None:
            self._measurement_workspace.cleanup()
            self._measurement_workspace = None

    @staticmethod
    def optimization_corrections(config):
        """Load optimizer inputs from the selected config; apply SLM calibration at capture."""
        return load_corrections(replace(config, corrections={
            key: entry for key, entry in config.corrections.items() if key != 'slm_phase'}))

    def preview_target(self, config, *, task):
        """Build the same working target as Optimize, without running Adam or sending a frame."""
        task.check()
        _evaluation_config(config)
        data = self.optimization_corrections(config)
        problem = build_problem(config, corrections=data)
        task.check()
        # Crop around the focal array so individual lobes are visible at normal window size.
        rows, cols = config.shape
        margin = config.mask_radii[2]*np.array([rows, cols])/min(rows, cols)
        lo = np.maximum(0, np.floor(problem.spots.min(axis=0)-margin)).astype(int)
        hi = np.minimum(config.shape, np.ceil(problem.spots.max(axis=0)+margin).astype(int)+1)
        patch = problem.target[lo[0]:hi[0], lo[1]:hi[1]]
        phase = np.where(abs(patch) > 0, np.angle(patch), np.nan)
        return abs(patch), phase, (lo[1]-.5, hi[1]-.5, hi[0]-.5, lo[0]-.5)

    def optimize(self, config, *, task_name=None, zernike=(), aperture_radius=None, curvature_source=None, compact=False, task):
        """Optimize and archive a working target with its fixed measurement baseline."""
        task.check()
        evaluation = _evaluation_config(config)
        data = self.optimization_corrections(config)
        desired_data = data if evaluation is None else load_corrections(evaluation)
        desired = None
        if not compact and evaluation is not None and (evaluation.curvature != config.curvature
                                       or not _same_target_corrections(data, desired_data)):
            desired = build_problem(evaluation, corrections=desired_data).target
        if zernike:
            z = zernike_phase(config.hardware_shape, zernike, aperture_radius or config.crop_size/2)
            data = replace(data, slm_phase=z if data.slm_phase is None else data.slm_phase+z)

        def observe(step, losses):
            """Report the current step and check cancellation between optimizer updates."""
            task.check()
            task.progress(step, config.max_steps, f'Loss {losses["total"]:.5g}')

        result = run_once(config, corrections=data, observer=observe, cancel_check=task.check, task_name=task_name, compact=compact)
        metadata = {'run_id': result.run_dir.name, 'target_version': uuid4().hex,
                    'zernike': zernike,
                    'zernike_radius_px': (aperture_radius or config.crop_size/2) if zernike else None}
        if curvature_source:
            metadata['curvature_calibration_source'] = curvature_source
        try:
            if desired is not None:
                np.save(result.run_dir/'evaluation_field.npy', desired.astype(np.complex64, copy=False),
                        allow_pickle=False)
            config = replace(config, preset_dir=str(result.run_dir),
                             corrections=_archive_correction_sources(config, result.run_dir, effective=data),
                             evaluation_target=_archive_evaluation_target(
                                 config if evaluation is None else evaluation, desired_data, result.run_dir))
            snapshot = config.snapshot()
            snapshot.pop('preset_dir')
            write_json(result.run_dir/'config.json', snapshot)
            write_json(result.run_dir/'experiment.json', metadata)
        except OSError as error:
            write_json(result.run_dir/'failure.json', {'type': type(error).__name__, 'message': str(error)})
            raise
        self.run, self.config, self.corrections = result, config, data
        return result

    def load_measurement_run(self, directory, *, task):
        """Select a saved run after validating its exported phase and rebuilding its target masks."""
        task.check()
        directory = Path(directory).resolve()
        if (directory/'failure.json').exists():
            raise ValueError('The selected optimization task did not finish successfully')
        config_path = directory/'config.json'
        phase_path = directory/'phase_export.npy'
        if not config_path.is_file() or not phase_path.is_file():
            raise ValueError('Select a run folder containing config.json and phase_export.npy')
        snapshot = read_settings(config_path)
        config = load_preset(config_path)
        config = replace(config, preset_dir=snapshot.get('preset_dir', config.preset_dir))
        evaluation = _evaluation_config(config)
        phase = _radians(load_exported_phase(phase_path)[0], config.hardware_shape)
        metadata = directory/'experiment.json'
        version = read_settings(metadata).get('target_version') if metadata.is_file() else None
        data = self.optimization_corrections(config)
        vectors = directory/'target_corrections.npz'
        if vectors.is_file():
            with np.load(vectors, allow_pickle=False) as saved:
                data = replace(data, **{key: saved[key] for key in ('spot_amplitude', 'spot_phase') if key in saved})
        problem = build_problem(config, corrections=data)

        def read_field(name, fallback):
            path = directory/name
            if not path.is_file():
                return fallback
            field = np.load(path, allow_pickle=False)
            if field.shape != config.shape or not np.iscomplexobj(field) or not np.isfinite(field).all():
                raise ValueError(f'{name} does not match the configured complex target grid')
            return field

        problem.target = read_field('target_field.npy', problem.target)
        desired = read_field('evaluation_field.npy', problem.target)
        if desired is problem.target and evaluation is not None:
            desired_data = load_corrections(evaluation)
            if evaluation.curvature != config.curvature or not _same_target_corrections(data, desired_data):
                desired = build_problem(evaluation, corrections=desired_data).target
        task.check()
        metrics = directory/'metrics.json'
        baked = bool(read_settings(metrics).get('preset_slm_phase_applied')) if metrics.is_file() else False
        source = MeasurementRun(directory, config, phase, version or directory.name, data, problem, desired, baked)
        self.clear_measurement()
        self.measurement_run = source
        return source

    def require_measurement_run(self):
        """Return the selected archive or prompt the operator to choose one."""
        if self.measurement_run is None:
            raise RuntimeError('Select an optimization run folder in Measurement first')
        return self.measurement_run

    @property
    def uses_optical_camera(self):
        """Identify the simulated camera that renders a field instead of replaying frames."""
        return isinstance(self.camera, FakeCamController) and self.camera.optical

    def optical_camera_field(self, phase, config):
        """Propagate the selected SLM phase with a reproducible Gaussian phase screen for simulation."""
        if not self.uses_optical_camera:
            return None
        noise = np.random.default_rng(0).normal(0., .05, config.hardware_shape)
        return simulate(config, phase, correction=noise)[2]

    def preview_camera(self, *, task):
        """Acquire one raw frame from a connected physical camera, then leave it idle."""
        if self.camera is None or not self.camera.connected:
            raise RuntimeError('Connect the camera first')
        if getattr(self.camera, 'simulated', False):
            raise RuntimeError('Camera preview requires a physical camera')
        task.check()
        self.camera.start_continue()
        try:
            return self.camera.acquire_continue()
        finally:
            self.camera.stop_continue()

    def _capture(self, patterns, settings, directory, task, *, provenance=None, archive_means=False, dwell_s=0.,
                 optical_field=None, phase_steps=None, measurement=False, buffered_frames=None):
        """Display and archive each group; mark interrupted captures incomplete."""
        task.check()
        if not (self.camera and self.camera.connected and self.slm and self.slm.connected):
            raise RuntimeError('Connect both camera and SLM before acquiring')
        if self.camera.simulated != self.slm.simulated:
            raise RuntimeError('Use a matching real or simulated camera and SLM')
        if self.uses_optical_camera and optical_field is None:
            raise RuntimeError('This capture needs a Camera replay NPY. Optical simulation supports Measurement and parameter scans.')
        if buffered_frames is None:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=False)
        index = {**(provenance or {}), 'complete': False, 'simulated': self.camera.simulated, 'groups': []}
        if buffered_frames is None:
            write_json(directory/'capture.json', index)
        images = []
        try:
            self.camera.start_continue()
            for i, (role, frame) in enumerate(patterns):
                task.check()
                if isinstance(frame, Path):
                    frame = _encoded(np.load(frame, allow_pickle=False)[None], self.slm.shape, 1)[0]
                elif buffered_frames is None:
                    if measurement:
                        Image.fromarray(frame).save(directory/f'pattern_{i:04}.bmp')
                    else:
                        np.save(directory/f'pattern_{i:04}.npy', frame)
                self.slm.display(frame)
                displayed = monotonic()
                if self.uses_optical_camera:
                    self.camera.set_optical_field(optical_field,
                                                  phase_step_deg=None if phase_steps is None else phase_steps[i])
                task.wait(settings.settle_s)
                for _ in range(settings.discard_frames):
                    task.check()
                    self.camera.acquire_continue()
                acquired, metadata = [], []
                group = {'role': role, 'frames': metadata}
                index['groups'].append(group)
                for sample in range(settings.repeats):
                    task.check()
                    result = self.camera.acquire_continue()
                    path = f'raw_{i:04}_{sample:03}.{ "bmp" if measurement else "npy"}'
                    encoding = (_save_camera_bmp(directory/path, result.image)
                                if buffered_frames is None and measurement else None)
                    if buffered_frames is None and not measurement:
                        np.save(directory/path, result.image)
                    acquired.append(result.image)
                    metadata.append({**result.metadata, 'file': path, **({'bmp_encoding': encoding} if encoding else {})})
                    if buffered_frames is None:
                        write_json(directory/'capture.json', index)
                mean = calculate_average_image(acquired)
                if buffered_frames is not None:
                    buffered_frames.append(acquired)
                    images.append(mean)
                    group['mean'] = f'mean_{i:04}.npy'
                elif archive_means:
                    path = directory/f'mean_{i:04}.npy'
                    np.save(path, mean)
                    group['mean'] = path.name
                    write_json(directory/'capture.json', index)
                    images.append(path)
                else:
                    images.append(mean)
                if dwell_s:
                    task.wait(max(0., dwell_s-(monotonic()-displayed)))
                task.progress(i+1, len(patterns), role)
            task.check()
        finally:
            self.camera.stop_continue()
        index['complete'] = True
        if buffered_frames is None:
            write_json(directory/'capture.json', index)
        return images, index

    def capture_measurement(self, frames, settings, directory, *, task, provenance=None):
        """Acquire a signal frame and, when configured, a three-step interference sequence."""
        source = self.require_measurement_run()
        if self.slm is None:
            raise RuntimeError('Connect the SLM before acquiring a measurement')
        count = len(frames)
        if count not in (1, 4):
            raise ValueError('Provide Signal alone or Signal and all three interference patterns')
        frames = _encoded(frames, self.slm.shape, count)
        roles = ('Signal', 'I0', 'I120', 'I240')[:count]
        self.measurement = self.analysis = None
        self._capture_signature = None
        provenance = {**(provenance or {}), 'run_id': source.directory.name, 'target_version': source.version,
                      'measurement_id': Path(directory).name, 'stepped_arm': 'signal' if count == 4 else None}
        images, metadata = self._capture(list(zip(roles, frames)), settings, directory, task,
                                         provenance=provenance, measurement=True)
        for i, image in enumerate(images):
            np.save(Path(directory)/f'mean_{i:04}.npy', image)
        data = MeasurementData(images[0], np.stack(images[1:]) if count == 4 else None, Path(directory).name,
                               source.directory.name, source.version, metadata)
        save_measurement(data, directory)
        self.measurement, self.analysis = data, None
        return data

    def _measurement_input(self):
        """Resolve the current signal and its optional capture-only SLM correction."""
        source = self.require_measurement_run()
        return self.correct_capture_phase(source.phase, source.config,
                                          preset_applied=source.preset_slm_phase_applied)

    def correct_capture_phase(self, phase, config, *, preset_applied=False):
        """Apply the capture-only hardware correction within the exported aperture."""
        correction = self.slm_calibration
        if correction is None and not preset_applied and config.corrections.get('slm_phase'):
            correction = load_corrections(replace(config, corrections={
                'slm_phase': config.corrections['slm_phase']})).slm_phase
        if correction is not None:
            correction = _radians(correction, config.hardware_shape)
            phase = _retain_phase_circle(phase+correction, config)
        return phase

    def current_measurement_patterns(self, *, interference=False):
        """Encode Signal and optional global SLM steps against an independent reference."""
        source = self.require_measurement_run()
        return self._encode_measurement_patterns(self._measurement_input(), source, interference)

    @staticmethod
    def _encode_measurement_patterns(phase, source, interference):
        """Encode the same optical phase used for the simulated signal."""
        config, lut = source.config, source.corrections.lut
        signal_frame = _encode_phase(phase, config, lut)
        if not interference:
            return signal_frame[None]
        return np.stack([signal_frame, signal_frame, *(
            _encode_phase(phase+np.deg2rad(angle), config, lut) for angle in (120, 240))])

    def capture_signal(self, settings, directory=None, *, task, provenance=None):
        """Capture the signal with the external reference blocked."""
        return self._capture_measurement_group('intensity', settings, directory, task, provenance)

    def capture_interference(self, settings=None, *, task, provenance=None):
        """Capture the three phase frames with the external reference unblocked."""
        if settings is None:
            settings = self._capture_signature[0] if self._capture_signature else CaptureSettings()
        return self._capture_measurement_group('phase', settings, None, task, provenance)

    def _capture_measurement_group(self, group, settings, directory, task, provenance):
        """Freeze common inputs across both groups and publish each completed capture."""
        task.check()
        source = self.require_measurement_run()
        if self.slm is None:
            raise RuntimeError('Connect the SLM before acquiring a measurement')
        phase = self._measurement_input()
        frames = _encoded(self._encode_measurement_patterns(phase, source, True), self.slm.shape, 4)
        signature = (settings, sha256(phase.tobytes()).hexdigest(), sha256(frames.tobytes()).hexdigest())
        other = 'phase' if group == 'intensity' else 'intensity'
        root = self.measurement_capture_folder
        joining = (directory is None and self._capture_signature is not None and root is not None
                   and not (root/group).exists() and (root/other).is_dir())
        if joining:
            if signature != self._capture_signature:
                raise ValueError('Use the same capture settings and SLM correction for both measurements.')
            measurement_id = self.measurement.measurement_id
        else:
            self.clear_measurement()
            if directory is None:
                self._measurement_workspace = TemporaryDirectory(prefix='slm_')
                directory = self._measurement_workspace.name
                measurement_id = uuid4().hex
            else:
                measurement_id = Path(directory).resolve().name
            root = Path(directory).resolve()
        stepped = group == 'phase'
        patterns = list(zip(('I0', 'I120', 'I240'), frames[1:])) if stepped else [('Signal', frames[0])]
        provenance = {**(provenance or {}), 'run_id': source.directory.name, 'target_version': source.version,
                      'measurement_id': measurement_id, 'reference_arm': 'external',
                      'stepped_arm': 'signal' if stepped else None, 'capture_settings': asdict(settings),
                      'phase_sha256': signature[1]}
        attempt = root/f'{group}_attempt_{uuid4().hex[:8]}'
        _, index = self._capture(patterns, settings, attempt, task, provenance=provenance, archive_means=True,
                                 optical_field=self.optical_camera_field(phase, source.config),
                                 phase_steps=(0, 120, 240) if stepped else None, measurement=True)
        if joining:
            first = self.measurement.metadata['groups'][0]['frames'][0]
            keys = ('serial', 'pixel_format', 'exposure_us', 'gain_db')
            if any(any(frame.get(k) != first.get(k) for k in keys)
                   or tuple(frame.get('roi') or ()) != tuple(first.get('roi') or ())
                   or tuple(frame.get('optical_sensor_shape') or ()) != tuple(first.get('optical_sensor_shape') or ())
                   for item in index['groups'] for frame in item['frames']):
                raise ValueError('Both captures must use the same camera ROI, exposure, gain, and pixel format.')
        attempt.rename(root/group)
        self.measurement = load_measurement(root)
        self.measurement_capture_folder = root
        self._capture_signature = signature
        self.analysis = self.measurement_transform = None
        return self.measurement

    def make_measurement_patterns(self, base_phase, signal_mask):
        """Encode a signal-only run and three frames with a spatially separate fixed reference.

        base_phase contains both signal and reference patterns in radians.
        signal_mask marks only the SLM pixels whose phase is stepped.
        """
        source = self.require_measurement_run()
        phase = _radians(base_phase, source.config.hardware_shape)
        mask = np.asarray(signal_mask)
        if mask.shape != phase.shape or mask.dtype != bool or not mask.any() or mask.all():
            raise ValueError('Supply a boolean SLM signal mask with both signal and reference regions')
        shifted = [_encode_phase(phase+np.deg2rad(deg)*mask, source.config, source.corrections.lut)
                   for deg in (0, 120, 240)]
        signal = self._measurement_input()
        signal_frame = _encode_phase(signal, source.config, source.corrections.lut)
        return np.stack([signal_frame, *shifted])

    def open_measurement_folder(self, directory, *, task):
        """Restore a full or partial archive without analyzing it."""
        task.check()
        directory = Path(directory).resolve()
        data = load_measurement(directory)
        capture_folder = (directory/data.metadata.get('capture_subdirectory', '')).resolve()
        if not capture_folder.is_relative_to(directory):
            raise ValueError('The raw capture path lies outside the selected measurement directory')
        if self.measurement_capture_folder != capture_folder:
            self.clear_measurement()
        self.measurement = data
        self.measurement_capture_folder = capture_folder
        return data

    def analyze_measurement_folder(self, directory, match_radius, *, curvature=None, task):
        """Evaluate a complete acquisition using its intensity and phase frames."""
        task.check()
        if directory is not None:
            self.open_measurement_folder(directory, task=task)
        if self.measurement is None or self.measurement.intensity is None or self.measurement.phase_frames is None:
            raise ValueError('Capture both intensity and phase frames before analyzing.')
        return self.analyze_current_measurement(match_radius, curvature=curvature, task=task)

    def analyze(self, config: ProcessingConfig, *, target=None, masks=None, working_target=None,
                background=0., fitted_beams=None, curvature=None, task):
        """Evaluate the loaded acquisition against an explicitly registered fixed target."""
        if self.measurement is None:
            raise RuntimeError('Capture or import a measurement first')
        if self.measurement.metadata.get('complete') is False:
            raise ValueError('The acquisition is incomplete')
        self.analysis = None
        task.check()
        if curvature is not None and not np.isfinite(curvature):
            raise ValueError('Enter a finite curvature number')
        offset = None
        if curvature and self.measurement.phase_frames is not None:
            offset = self.measurement_display_curvature(curvature)
            if offset is None:
                raise ValueError('Curvature subtraction needs a fitted target layout or simulated camera geometry')
        result = analyze_measurement(self.measurement, config, target, masks=masks,
                                     working_target=working_target, background=background,
                                     reference_phase=self.reference_phase, phase_offset=offset, fitted_beams=fitted_beams)
        task.check()
        result.metrics['curvature_subtraction'] = {'enabled': curvature is not None, 'curvature_number': curvature,
                                                  'applied': offset is not None}
        self.analysis = result
        return result

    def analyze_current_measurement(self, match_radius, *, curvature=None, task):
        """Fit the saved target geometry to the camera peaks and evaluate the registered result."""
        if self.measurement is None:
            raise RuntimeError('Capture or select a measurement first')
        if not np.isfinite(match_radius) or match_radius <= 0:
            raise ValueError('Match radius must be positive')
        self.measurement_transform = None
        source = self.measurement_run
        if source is None:
            return self.analyze(ProcessingConfig({}, match_radius), curvature=curvature, task=task), None
        if (self.measurement.run_id not in ('', source.directory.name)
                or self.measurement.target_version not in ('', source.version)):
            raise ValueError('Choose the optimization run associated with this measurement')
        task.check()
        problem, config = source.problem, source.config
        fft_shape = np.asarray(config.shape)
        origin = fft_shape/2
        size = self.measurement.intensity.shape
        tem00 = config.mode_orders == (0, 0)
        locations = problem.centers if tem00 else problem.spots
        layout = (locations-origin)/fft_shape
        beams = analyze_beams(np.maximum(self.measurement.intensity, 0.))
        peaks = sorted((beam for beam in beams if beam.success), key=lambda beam: -beam.peak_intensity)
        # Scattered-light peaks outside the array can otherwise dominate the registration baselines.
        # Keep the complete detection list for matching after the geometry is established.
        fit_peaks = [beam.center for beam in peaks[:len(layout)]]
        task.check()
        try:
            pose, center, count, rms = fit_camera_layout(layout, fit_peaks, match_radius)
        except ValueError as error:
            result = self.analyze(ProcessingConfig({}, match_radius), fitted_beams=beams,
                                  curvature=curvature, task=task)
            result.metrics['layout_fit'] = {'status': 'unfitted', 'reason': str(error)}
            return result, None
        centers = layout@pose.T+center
        matrix = fft_shape[:, None]*np.linalg.inv(pose)
        offset = -matrix@center
        grid = config.array_shape if tem00 and config.positions is None else None
        if tem00:
            ids = list(np.ndindex(*grid)) if grid else [(0, i) for i in range(len(centers))]
        else:
            ids = list(np.ndindex(len(problem.centers), len(locations)//len(problem.centers)))
        processing = ProcessingConfig(dict(zip(ids, centers)), match_radius, grid_shape=grid)

        def camera_grid(image, *, order=1):
            return affine_transform(image, matrix, origin+offset, output_shape=size, order=order)

        desired = source.desired
        target = camera_grid(desired)
        working = target if desired is problem.target else camera_grid(problem.target)
        masks = {key: camera_grid(mask, order=0) for key, mask in problem.masks.items()}
        self.measurement_transform = np.column_stack((matrix, offset))
        result = self.analyze(processing, target=target, working_target=working, masks=masks,
                              fitted_beams=beams, curvature=curvature, task=task)
        scale = float(np.linalg.norm(pose[:, 0]))
        result.metrics['layout_fit'] = {
            'status': 'fitted', 'center_camera_rc_px': center.tolist(),
            'side_lengths_rc_px': (np.ptp(problem.centers/fft_shape, axis=0)*scale).tolist(),
            'rotation_ccw_deg': float(np.rad2deg(np.arctan2(pose[1, 0], pose[0, 0]))),
            'scale_px_per_normalized_unit': scale, 'matched_peaks': count, 'rms_px': rms,
        }
        phases = None
        if tem00 and self.measurement.phase_frames is not None:
            desired_samples = map_coordinates(desired, problem.centers.T, order=1)
            if curvature:
                desired_samples *= np.exp(-1j*curvature*np.pi*np.sum(layout**2, axis=1))
            phases = np.angle(desired_samples)
        return result, phases

    def measurement_display_curvature(self, curvature):
        """Evaluate the requested quadratic phase on the measured camera grid."""
        source, data = self.measurement_run, self.measurement
        if (source is None or data is None or data.run_id not in ('', source.directory.name)
                or data.target_version not in ('', source.version)):
            return None
        fft_shape = np.asarray(source.config.shape)
        camera_to_fft = self.measurement_transform
        if camera_to_fft is None:
            # Optical captures record their sensor size and ROI so saved measurements use the same mapping.
            groups = data.metadata.get('groups')
            frame = groups[0]['frames'][0] if groups else {}
            if 'optical_sensor_shape' not in frame:
                return None
            sensor = np.asarray(frame['optical_sensor_shape'])
            x, y, _, _ = frame['roi']
            scale = fft_shape/sensor[1]
            shift = fft_shape*steering_frequency(source.config, source.config.steering_deg)
            camera_to_fft = np.column_stack((np.diag(scale), (np.array([y, x])-sensor//2)*scale-shift))
        affine = np.asarray(camera_to_fft)
        row, col = np.ogrid[:data.intensity.shape[0], :data.intensity.shape[1]]
        y, x = (affine[i, 0]*row+affine[i, 1]*col+affine[i, 2] for i in range(2))
        return curvature*np.pi*((y/fft_shape[0])**2+(x/fft_shape[1])**2)

    def export_target_config(self, desired_phases, reference_id, name):
        """Save a complete next-round preset while leaving the original run and baseline intact."""
        source = self.require_measurement_run()
        if self.analysis is None:
            raise RuntimeError('Analyze a measurement from the selected run first')
        config = source.config
        if config.mode_orders != (0, 0):
            raise ValueError('Target feedback currently supports TEM00; multi-lobe feedback requires a validated mapping')
        ids = (list(np.ndindex(*config.array_shape)) if config.positions is None
               else [(0, i) for i in range(config.spot_count)])
        old = source.corrections
        baseline = config.evaluation_target or evaluation_target_from(config)
        baseline_config = _evaluation_config(replace(config, evaluation_target=baseline))
        desired_data = load_corrections(baseline_config)
        feedback = calibrate_target(
            self.analysis, ids,
            previous_amplitude=np.ones(len(ids)) if old.spot_amplitude is None else old.spot_amplitude,
            previous_phase=np.zeros(len(ids)) if old.spot_phase is None else old.spot_phase,
            target_amplitude=desired_data.spot_amplitude, target_phase=desired_phases, reference_id=reference_id,
            expected_run_id=source.directory.name, expected_target_version=source.version)
        folder = create_task_directory(source.directory/'feedback', name, timestamp=False)
        corrections = _archive_correction_sources(config, folder)
        corrections.update(spot_amplitude={'unit': 'factor', 'values': feedback.spot_amplitude.tolist()},
                           spot_phase={'unit': 'rad', 'values': feedback.spot_phase.tolist()})
        experiment = source.directory/'experiment.json'
        metadata = read_settings(experiment) if experiment.is_file() else {}
        target = _archive_evaluation_target(baseline_config, desired_data, folder)
        values = replace(config, corrections=corrections, evaluation_target=target).snapshot()
        values.pop('preset_dir')
        values['gui'] = {
            'zernike': metadata.get('zernike', []),
            'feedback_source': {'run_id': source.directory.name, 'target_version': source.version,
                                'measurement_id': self.analysis.measurement_id},
        }
        path = folder/'config.json'
        write_json(path, values)
        return path

    def save_named_measurement(self, name):
        """Archive the active camera data under its selected run using an exclusive name."""
        if self.measurement is None:
            raise RuntimeError('There is no measurement to save')
        source = self.require_measurement_run()
        path = create_task_directory(source.directory/'measurements', name, timestamp=False)
        self.save_analysis(path)
        return path

    def save_analysis(self, directory):
        """Write raw measurement and its already computed evaluation together."""
        if self.measurement is None:
            raise RuntimeError('There is no measurement to save')
        output = Path(directory).resolve()
        data = self.measurement
        source = self.measurement_capture_folder
        if source is not None and source != output and any((source/group).is_dir() for group in ('intensity', 'phase')):
            raw_archive = Path('capture')
            destination = (output/raw_archive).resolve()
            if not destination.is_relative_to(output) or destination.is_relative_to(source) or source.is_relative_to(destination):
                raise ValueError('Choose a report directory outside the raw camera capture')
            for group in ('intensity', 'phase'):
                if (source/group).is_dir():
                    copytree(source/group, destination/group, dirs_exist_ok=True)
            data = replace(data, metadata={**data.metadata, 'capture_subdirectory': raw_archive.as_posix()})
        save_measurement(data, output)
        if self.analysis is not None:
            save_report(self.analysis, output)

    def capture_scan(self, frames, settings, directory, *, task):
        """Acquire explicit three-frame pattern groups for a block or reference scan."""
        if self.slm is None:
            raise RuntimeError('Connect the SLM before scanning')
        frames = np.asarray(frames)
        if frames.ndim != 4 or frames.shape[1] != 3 or not len(frames):
            raise ValueError('Scan patterns must be (points, 3, rows, cols)')
        stack = _encoded(frames.reshape(-1, *frames.shape[-2:]), self.slm.shape, 3*len(frames))
        roles = [f'Point {i+1} / {angle}°' for i in range(len(frames)) for angle in (0, 120, 240)]
        images, _ = self._capture(list(zip(roles, stack)), settings, directory, task)
        captures = np.asarray(images).reshape(len(frames), 3, *images[0].shape)
        np.savez_compressed(Path(directory)/'scan_frames.npz', frames=captures)
        return captures

    def analyze_scan(self, frames, *, grid_shape=None, cells=None, roi=None,
                     commanded_phase=None, reference_center=None, radius=100, task):
        """Process a block scan with explicit SLM cell IDs or a reference scan on camera pixels."""
        task.check()
        frames = np.asarray(frames)
        if frames.ndim != 4 or frames.shape[1] != 3 or not len(frames):
            raise ValueError('Camera scan frames must be (points, 3, rows, cols)')
        if reference_center is None:
            cells = [tuple(cell) for cell in cells]
            if len(cells) != len(set(cells)) or len(cells) != len(frames):
                raise ValueError('Each scan triplet requires one distinct SLM cell ID')
            result = process_slm_scan(dict(zip(cells, frames)), grid_shape, roi,
                                      commanded_phase=commanded_phase)
        else:
            result = reference_scan_from_data(frames, reference_center, radius=radius)
        task.check()
        self.scan = result
        return result

    def select_block_calibration(self, config, regions, sign, *, apply=True):
        """Map usable residuals to explicit hardware regions with a user-supplied correction sign.

        Each entry is [scan_row, scan_col, y_start, y_stop, x_start, x_stop].
        Regions are half-open, within the hardware raster, and may not overlap.
        Unmapped pixels receive zero correction.
        """
        residual = getattr(self.scan, 'phase_residual', None)
        if residual is None or not regions or sign not in (-1, 1):
            raise ValueError('A command-subtracted block scan, SLM regions, and correction sign ±1 are required')
        phase = np.zeros(config.hardware_shape)
        covered = np.zeros(config.hardware_shape, dtype=bool)
        rows, cols = config.hardware_shape
        for cell_row, cell_col, y0, y1, x0, x1 in regions:
            if not (0 <= cell_row < residual.shape[0] and 0 <= cell_col < residual.shape[1]
                    and 0 <= y0 < y1 <= rows and 0 <= x0 < x1 <= cols):
                raise ValueError('Scan cell or SLM region outside its grid')
            value = residual[cell_row, cell_col]
            region = np.s_[y0:y1, x0:x1]
            if not np.isfinite(value) or covered[region].any():
                raise ValueError('Each SLM region requires a valid cell and cannot overlap another region')
            phase[region] = sign*value
            covered[region] = True
        directory = create_task_directory(CALIBRATION_ROOT, 'slm_block')
        path = directory/'slm_phase_correction.npy'
        np.save(path, phase)
        write_json(path.with_suffix('.json'), {'regions': regions, 'correction_sign': sign})
        source = str(path.resolve())
        if apply:
            self.slm_calibration, self.slm_calibration_source = phase, source
        return source
