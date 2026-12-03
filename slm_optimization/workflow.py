"""Single and batch workflows with saved outputs; experimental devices connect only through explicit interfaces."""
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
import json
import numpy as np
from PIL import Image
from .config import validate_config
from .interfaces import load_corrections, validate_corrections, CorrectionData, SLMDevice
from .optics import build_problem, propagate_ortho, steering_frequency
from .optimization import optimize_phase, OptimizationResult, evaluate
from .result_paths import create_task_directory


@dataclass
class RunResult:
    """One optimization result, intermediate phases, encoded frames, and the saved run directory."""
    optimization: OptimizationResult
    products: dict
    frames: dict
    run_dir: Path
    problem: object


@dataclass
class RunSummary:
    """Keep only paths and scalars in batch summaries to avoid accumulating full fields in host memory."""
    run_dir: Path
    steps: int
    seed: int
    metrics: dict


def postprocess_phase(phase, config, *, corrections=None):
    """Crop, add steering/correction, and retain central-circle phase in the original order.

    Args:
        phase: 2D real NumPy phase on the computational grid, in radians, usually optimized.
        config: RunConfig providing hardware shape, steering angles, wavelength, and region size.
        corrections: Optional CorrectionData; only hardware_shape slm_phase in radians is used here.
            Apply other corrections at their respective stages.

    Returns:
        NumPy dictionary: cropped_phase is the hardware-centered crop of optimized phase;
        hardware_phase adds steering; export_phase adds correction and region processing.
        All have hardware_shape, before global offsets or grayscale encoding; no amplitude aperture is applied.
    """
    rows, cols = config.hardware_shape  # note here is the shape of SLM hardware, not the earlier FFT grid
    y, x = np.array(phase.shape)//2-np.array(config.hardware_shape)//2
    cropped = np.array(phase[y:y+rows, x:x+cols], copy=True)
    yy, xx = np.indices(config.hardware_shape)
    gradients = []
    for axis, (angle, pitch) in enumerate(zip(config.steering_deg, config.pixel_pitch_m)):
        delta = 2*np.pi*pitch/config.wavelength_m*np.tan(np.deg2rad(angle))
        ramp = (yy if axis == 0 else xx)*delta
        gradients.append(np.mod(ramp+np.pi*((yy+xx) % 2), 2*np.pi))
    # Original ArrayModulator.add wrapped after each phase addition; preserve the checkerboard cancellation order.
    hardware = np.mod(np.mod(gradients[0]+gradients[1], 2*np.pi)+cropped, 2*np.pi)
    corrected = hardware
    if corrections is not None and corrections.slm_phase is not None:
        corrected = hardware+corrections.slm_phase
    return {'cropped_phase': cropped, 'hardware_phase': hardware,
            'export_phase': _retain_phase_circle(corrected, config)}


def _retain_phase_circle(phase, config):
    """Retain the same hardware pixels in exported and measured signal phases."""
    rows, cols = config.hardware_shape
    size = config.crop_size
    cy, cx = rows//2, cols//2
    y1, x1 = cy-size//2, cx-size//2
    export = np.zeros(config.hardware_shape, dtype=phase.dtype)
    patch = phase[y1:y1+size, x1:x1+size].copy()
    py, px = np.indices((size, size))
    patch[(py-size//2)**2+(px-size//2)**2 > (size//2)**2] = 0
    export[y1:y1+size, x1:x1+size] = patch
    return export


def _encode_phase(phase, config, lut):
    """Encode grayscale once so saved files and SLM display use the same frame.

    Args:
        phase: Finite real NumPy phase in radians, including the chosen global offset.
        config: RunConfig; use linear lut_levels encoding when lut is None.
        lut: Optional 1D grayscale table sampled uniformly over [0, 2*pi]; interpolate here,
            without reapplying the LUT during saving or device display.

    Returns:
        uint8 grayscale array with the same shape as phase.
    """
    if not np.isrealobj(phase) or not np.all(np.isfinite(phase)):
        raise ValueError('phase frame must contain finite real radians')
    fraction = np.mod(phase+2*np.pi, 2*np.pi)/(2*np.pi)
    if lut is None:
        return (fraction*config.lut_levels).astype(np.uint8)
    return np.interp(fraction, np.linspace(0, 1, len(lut)), lut).astype(np.uint8)


def _reconstruct_exported_field(exported_phase, problem, config):
    """Propagate the exported phase on image coordinates aligned with the steered target.

    Args:
        exported_phase: Hardware-sized phase in radians, after correction and circle
            processing and before global display offsets or grayscale quantization.
        problem: OpticalProblem supplying the original full-grid incident amplitude.
        config: Matching RunConfig providing steering angles, pixel pitch, and wavelength.

    Returns:
        Unit-power complex image-plane field on the FFT grid. The hardware phase is
        centered and padded with phase zero. Incident amplitude is retained everywhere.
        Removing the known steering ramp aligns this field with the target and masks.
    """
    rows, cols = problem.amplitude.shape
    y, x = (np.array(problem.amplitude.shape)-np.array(exported_phase.shape))//2
    height, width = exported_phase.shape
    phase = np.zeros((rows, cols), dtype=np.float64)
    phase[y:y+height, x:x+width] = exported_phase
    delta_y, delta_x = (2*np.pi*np.asarray(config.pixel_pitch_m)/config.wavelength_m
                        * np.tan(np.deg2rad(config.steering_deg)))
    # Shift the evaluation coordinates by the prescribed tilt, including the outer field.
    phase -= delta_y*(np.arange(rows)-y)[:, None]
    phase -= delta_x*(np.arange(cols)-x)[None, :]
    field = propagate_ortho(problem.amplitude*np.exp(1j*phase))
    return field/np.sqrt(np.sum(abs(field)**2))


_STEERING_DTYPE = np.dtype([
    ('steering_deg', '<f8', (2,)),
    ('steering_cycles_per_pixel', '<f8', (2,)),
])


def load_exported_phase(path):
    """Read the radians array and optional steering record from an NPY export.

    The record stores (row, col) angles in degrees and ramp frequencies in
    cycles per SLM pixel. Missing or unreadable steering returns None.
    """
    with Path(path).open('rb') as stream:
        phase = np.load(stream, allow_pickle=False)
        offset = stream.tell()
        prefix = np.lib.format.MAGIC_PREFIX
        if stream.read(len(prefix)) != prefix:
            return phase, None
        stream.seek(offset)
        try:
            steering = np.load(stream, allow_pickle=False)
        except (ValueError, EOFError, OSError):
            return phase, None
    if (steering.shape != () or steering.dtype != _STEERING_DTYPE
            or not all(np.isfinite(steering[name]).all() for name in _STEERING_DTYPE.names)):
        return phase, None
    return phase, steering


def save_run(result, run_dir, config, *, created_at=None, preset_slm_phase_applied=False, compact=False):
    """Save complete parameters, initial phase, outputs, and explicitly timed metrics.

    Args:
        result: RunResult with NumPy optimization results, stage phases, frames, and optical problem.
        run_dir: Already-created run directory; fixed filenames are overwritten on repeated calls.
        config: Actual RunConfig, including preset defaults and user overrides.
        created_at: Optional creation timestamp with the local UTC offset.
        preset_slm_phase_applied: Whether the configured SLM correction is baked into the phase export.

    Returns:
        None; write NPY, BMP, JSON, and JSONL. Cropped PNGs and exported-phase
        metrics use the pre-quantization exported phase after steering alignment.
        The phase PNG removes design curvature and uses the range [-pi, pi].
    """
    run_dir = Path(run_dir)
    opt = result.optimization
    arrays = {'initial_phase': opt.initial_phase, 'target_field': result.problem.target,
              'phase_fft': opt.phase, 'reported_field': opt.reported_field,
              'reconstructed_field': opt.reconstructed_field,
              'phase_hardware': result.products['hardware_phase'],
              'spots': result.problem.spots}
    for name, array in ({} if compact else arrays).items():
        if name == 'target_field':
            array = array.astype(np.complex64, copy=False)
        np.save(run_dir/f'{name}.npy', array, allow_pickle=False)
    frequency = steering_frequency(config, config.steering_deg)
    steering = np.array((config.steering_deg, frequency), dtype=_STEERING_DTYPE)
    # Keep the phase first so a single np.load still returns the radians array.
    with (run_dir/'phase_export.npy').open('wb') as stream:
        np.save(stream, result.products['export_phase'], allow_pickle=False)
        np.save(stream, steering, allow_pickle=False)
    if not compact:
        for angle, frame in result.frames.items():
            Image.fromarray(frame).save(run_dir/f'phase_mask0_{angle:g}.bmp')
    exported_field = _reconstruct_exported_field(result.products['export_phase'], result.problem, config)
    spots = result.problem.spots
    rows, cols = result.problem.amplitude.shape
    # Expand around all spots with the same normalized margin on both axes.
    margin_y = 50
    margin_x = margin_y*cols/rows
    crop_ymin = max(0, int(np.floor(spots[:, 0].min()-margin_y)))
    crop_ymax = min(rows, int(np.ceil(spots[:, 0].max()+margin_y)))
    crop_xmin = max(0, int(np.floor(spots[:, 1].min()-margin_x)))
    crop_xmax = min(cols, int(np.ceil(spots[:, 1].max()+margin_x)))
    reconstructed_crop = exported_field[crop_ymin:crop_ymax, crop_xmin:crop_xmax]
    if not compact and reconstructed_crop.size:
        from matplotlib import colormaps

        rows, cols = exported_field.shape
        height, width = reconstructed_crop.shape
        # Only the PNG preview is resampled; numeric FFT pixels remain available unchanged.
        pixel_aspect = (cols*config.pixel_pitch_m[1])/(rows*config.pixel_pitch_m[0])
        display_size = (width, max(1, round(height*pixel_aspect)))
        intensity = np.abs(reconstructed_crop)**2
        np.save(run_dir/'reconstructed_intensity.npy', intensity, allow_pickle=False)
        peak = intensity.max()
        # Linear intensity uses the crop peak and the viridis color scale.
        intensity_display = intensity/peak if peak > 0 else intensity
        # Smooth preview scaling avoids repeated rows; the NPY retains exact samples.
        intensity_rgb = colormaps['viridis'](intensity_display, bytes=True)[..., :3]
        Image.fromarray(intensity_rgb).resize(
            display_size, Image.Resampling.BILINEAR).save(run_dir/'reconstructed_intensity.png')
        # Remove only the design curvature, retaining any intrinsic TEM mode phase.
        compensation = result.problem.compensation[crop_ymin:crop_ymax, crop_xmin:crop_xmax]
        residual_phase = np.angle(reconstructed_crop*np.exp(-1j*compensation))
        np.save(run_dir/'reconstructed_phase.npy', residual_phase, allow_pickle=False)
        phase_rgb = colormaps['coolwarm']((residual_phase+np.pi)/(2*np.pi), bytes=True)[..., :3]
        Image.fromarray(phase_rgb).resize(
            display_size, Image.Resampling.BILINEAR).save(run_dir/'reconstructed_phase.png')
    metadata = {'steps': opt.steps, 'phase_iteration': opt.steps,
                'reported_field_iteration': opt.steps-1, 'seed': opt.seed_metadata,
                'mask_geometry': 'physical_circle_original_major_axis',
                'reported': opt.metrics['reported'], 'reconstructed': opt.metrics['reconstructed'],
                'exported_phase_metrics': evaluate(exported_field, result.problem)}
    if created_at is not None:
        metadata['created_at'] = created_at.isoformat(timespec='seconds')
    metadata['preset_slm_phase_applied'] = preset_slm_phase_applied
    (run_dir/'metrics.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    (run_dir/'config.json').write_text(json.dumps(config.snapshot(), indent=2), encoding='utf-8')
    (run_dir/'history.json').write_text(''.join(json.dumps(row)+'\n' for row in opt.history), encoding='utf-8')


def run_once(config, *, corrections=None, observer=None, slm: SLMDevice | None = None, cancel_check=None,
             task_name=None, run_name=None, compact=False):
    """Execute and save a complete run with no experimental files or hardware by default.

    Args:
        config: RunConfig defining one numerical workflow and its output_root.
        corrections: Optional CorrectionData arrays, taking priority over config.corrections.
            If None, load enabled correction paths from the config;
            an empty path configuration means no corrections.
        observer: Optional observer(completed_steps, metrics), with the optimize_phase contract;
            receives only detached scalars.
        slm: Optional SLMDevice with hardware_shape; display one configured uint8 frame.
            None avoids device access; the caller manages connection and shutdown.
        cancel_check: Optional callback that raises to cancel at task boundaries.
        task_name: Label for a result directory suffixed with its local creation minute.
        run_name: Exact directory name for a run nested in a named batch, scan, or calibration.

    Returns:
        RunResult with optimization results, stage phases, encoded frames, and a unique run_dir.
        Save automatically; failures after directory creation write failure.json and reraise.
    """
    validate_config(config)
    if slm is not None and tuple(slm.shape) != config.hardware_shape:
        raise ValueError('SLM device shape does not match hardware_shape')
    started = datetime.now().astimezone()
    if run_name is None:
        run_dir = create_task_directory(config.output_root, config.name if task_name is None else task_name,
                                        created_at=started)
    else:
        run_dir = create_task_directory(config.output_root, run_name, timestamp=False)
    try:
        data = load_corrections(config) if corrections is None else CorrectionData(**vars(corrections))
        validate_corrections(data, config)
        problem = build_problem(config, corrections=data)
        if cancel_check is None:
            opt = optimize_phase(problem, config, observer=observer)
        else:
            opt = optimize_phase(problem, config, observer=observer, cancel_check=cancel_check)
            cancel_check()
        products = postprocess_phase(opt.phase, config, corrections=data)
        frames = {angle: _encode_phase(products['export_phase']+np.deg2rad(angle), config, data.lut)
                  for angle in config.phase_offsets_deg}
        result = RunResult(opt, products, frames, run_dir, problem)
        save_run(result, run_dir, config, created_at=started,
                 preset_slm_phase_applied=corrections is None and data.slm_phase is not None, compact=compact)
        if slm is not None:
            slm.display(frames[config.display_offset_deg].copy())
        return result
    except Exception as error:
        (run_dir/'failure.json').write_text(json.dumps({'type': type(error).__name__,
            'message': str(error), 'created_at': started.isoformat(timespec='seconds'),
            'config': config.snapshot()}, indent=2), encoding='utf-8')
        raise


def run_batch(configs, *, output_root, repeats, observer=None, task_name=None):
    """Call the single-run entry point serially with independent NumPy random substreams.

    Args:
        configs: Iterable of RunConfig objects; run each configuration repeats times.
        output_root: Batch output root overriding each configuration output_root.
        repeats: Positive repetition count; individual configuration repeats values are ignored.
        observer: Optional callback forwarded to run_once; do not retain graphs across runs.
        task_name: Label for the batch directory. Defaults to the configuration name for a single run.

    Returns:
        RunSummary list in configuration/repetition order, containing paths, steps, child seeds,
        and metrics without full fields; failures propagate as in run_once.
    """
    if repeats <= 0:
        raise ValueError('repeats must be positive')
    configs = list(configs)
    if not configs:
        return []
    single = len(configs) == repeats == 1
    root = output_root if single else create_task_directory(output_root, 'batch' if task_name is None else task_name)
    results = []
    for config in configs:
        children = np.random.SeedSequence(config.seed).spawn(repeats)
        for child in children:
            cfg = replace(config, output_root=str(root), seed=int(child.generate_state(1)[0]))
            name = None if single else f'run_{len(results)+1:04}'
            result = run_once(cfg, observer=observer, task_name=task_name, run_name=name)
            results.append(RunSummary(result.run_dir, result.optimization.steps, cfg.seed,
                                      result.optimization.metrics))
            del result
    # Return simpler batch summaries to avoid retaining 20 full-size targets and fields.
    return results
