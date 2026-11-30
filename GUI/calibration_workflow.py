"""Plan, acquire, and archive automatic calibration scans without applying their results."""
from dataclasses import asdict, replace
from datetime import datetime
from hashlib import file_digest
from itertools import count
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from data_processing.calibration import (fit_scan_curvature, process_slm_scan, reference_scan_patches,
                                         stitch_scan_patches)
from slm_optimization.interfaces import load_corrections
from slm_optimization.optics import _spot_layout, steering_frequency
from slm_optimization.result_paths import CALIBRATION_ROOT, create_task_directory
from slm_optimization.workflow import _encode_phase, run_once

from .experiment_workflow import _radians, block_scan_patterns, write_json, zernike_phase
from .experiment_workflow import CaptureSettings, read_settings
from slm_optimization.config import RunConfig


ANGLES = (0, 120, 240)


def _dimensions(values):
    pair = np.asarray(values)
    if pair.shape != (2,) or pair.dtype.kind not in 'iu' or np.any(pair <= 0):
        raise ValueError('Enter two positive integers for each scan dimension')
    return pair


def block_grid(shape, area, counts, block):
    """Return hardware-space rectangles and midpoint cells with stable row-major IDs."""
    shape, area, counts, block = map(_dimensions, (shape, area, counts, block))
    if np.any(area > shape) or np.any(block > area) or np.prod(counts) < 2:
        raise ValueError('The block and scan region must fit the SLM and include a moving point')
    if np.any(block*counts >= 2*area):
        raise ValueError('Each block side must be smaller than twice the scan spacing on that axis')
    start = (shape-area)//2
    spacing = area/counts
    axes, boundaries = [], []
    for lo, width, n, step, limit in zip(start, block, counts, spacing, shape):
        edges = lo+np.arange(n+1)*step
        starts = np.floor((edges[:-1]+edges[1:])/2-width/2+.5).astype(int)
        if starts[0] < 0 or starts[-1]+width > limit:
            raise ValueError('The scan blocks extend beyond the SLM. Reduce the region or block size.')
        centers = starts+width//2
        if len(np.unique(centers)) != n:
            raise ValueError('The scan grid contains repeated block centers')
        axes.append(centers)
        boundaries.append(np.floor(edges+.5).astype(int))
    reference = tuple((counts//2).tolist())
    fixed = np.array([axis[idx] for axis, idx in zip(axes, reference)])
    points = []
    for index in np.ndindex(*counts):
        center = np.array([axis[i] for axis, i in zip(axes, index)])
        corner = center-block//2
        region = [[int(edges[i]), int(edges[i+1])] for edges, i in zip(boundaries, index)]
        is_reference = index == reference
        point = {'cell': list(index), 'center': center.tolist(),
                 'block': np.column_stack((corner, corner+block)).tolist(), 'region': region}
        if is_reference:
            reference_block = point
        else:
            points.append(point)
    return {'kind': 'slm', 'shape': counts.tolist(), 'block_size': block.tolist(), 'spacing': spacing.tolist(),
            'reference': fixed.tolist(), 'reference_block': reference_block, 'points': points}


def manual_block_grid(hardware_shape, options):
    """Use explicit SLM centers, including overlapping rectangles, in scan order."""
    required = ('fixed_center', 'moving_centers', 'manual_block_size')
    missing = [name for name in required if not options.get(name)]
    if missing:
        raise ValueError(f'Complete the Advanced Settings geometry: {", ".join(missing)}')
    block = _dimensions(options['manual_block_size'])[::-1]
    fixed = np.asarray(options['fixed_center'])
    moving = np.asarray(options['moving_centers'])
    if (fixed.shape != (2,) or moving.ndim != 2 or moving.shape[1:] != (2,)
            or any(a.dtype.kind not in 'iu' for a in (fixed, moving))):
        raise ValueError('Enter integer [row, col] pairs for the fixed and moving centers')
    centers = np.vstack((moving, fixed))
    if len(np.unique(centers, axis=0)) != len(centers):
        raise ValueError('Use distinct SLM centers and keep the fixed center out of Moving block centers')
    spacing = []
    for axis in centers.T:
        gaps = np.diff(np.unique(axis))
        spacing.append(int(gaps.min()) if gaps.size else None)
    points = []
    for index, center in enumerate(centers):
        lo = center-block//2
        hi = lo+block
        if np.any(lo < 0) or np.any(hi > hardware_shape):
            raise ValueError('Scan block lies outside the SLM')
        bounds = np.column_stack((lo, hi)).tolist()
        points.append({'cell': [0, index], 'center': center.tolist(), 'block': bounds, 'region': bounds})
    fixed_block = points.pop()
    return {'kind': 'slm', 'mapping': 'moving rectangles', 'shape': [1, len(centers)],
            'block_size': block.tolist(), 'spacing': spacing,
            'reference': fixed.tolist(), 'reference_block': fixed_block, 'points': points}


def reference_grid(shape, area, waist, *, output_spacing=None):
    """Place TEM00 probes at cell centers at no more than sqrt(2) waists per axis."""
    shape, area = map(_dimensions, (shape, area))
    if not np.isfinite(waist) or waist <= 0 or np.any(area > shape):
        raise ValueError('The reference scan needs a positive waist and a region within the FFT grid')
    spacing_ratio = shape[1]/shape[0] if output_spacing is None else output_spacing[0]/output_spacing[1]
    waists = waist*np.array([1., spacing_ratio])
    counts = np.ceil(area/(np.sqrt(2.)*waists)).astype(int)
    if np.prod(counts) == 1:
        raise ValueError('The center is reserved for the fixed beam. Enlarge the area or reduce the waist.')
    spacing = area/counts
    axes = [(np.arange(n)-(n-1)/2)*s for n, s in zip(counts, spacing)]
    center = tuple(counts//2) if np.all(counts % 2) else None
    points = [{'cell': list(index), 'center': [float(axis[i]) for axis, i in zip(axes, index)],
               'reference': index == center}
              for index in np.ndindex(*counts)]
    return {'kind': 'ref', 'shape': counts.tolist(), 'waist': waists.tolist(),
            'spacing': spacing.tolist(), 'reference': [0., 0.], 'points': points}


def _moving_points(grid):
    return [point for point in grid['points'] if not point.get('reference', False)]


def _roi(values, shape):
    if values is None:
        return np.s_[:, :]
    y0, y1, x0, x1 = values
    if not (0 <= y0 < y1 <= shape[0] and 0 <= x0 < x1 <= shape[1]):
        raise ValueError('Camera ROI is outside the captured frame')
    return np.s_[y0:y1, x0:x1]


def block_steering_slope(config, options):
    """Resolve the SLM ramp in radians per hardware pixel."""
    slope = options.get('block_slope')
    if slope is None:
        return 2*np.pi*steering_frequency(config, config.steering_deg)
    slope = np.asarray(slope, dtype=float)
    if slope.shape != (2,) or not np.all(np.isfinite(slope)):
        raise ValueError('SLM phase slope needs two finite values in [row, col] order')
    return slope


def block_camera_center(config, options):
    """Convert the commanded spatial frequency to a camera row and column."""
    affine = _camera_map(options, key='block_camera_to_fft')
    frequency = (block_steering_slope(config, options)/(2*np.pi)+.5) % 1.-.5
    return np.linalg.solve(affine[:, :2], np.asarray(config.shape)*frequency-affine[:, 2])


def _block_roi(config, options, shape):
    size = options.get('roi_size')
    if size is None:
        if options.get('roi') is None:
            raise ValueError('Enter Camera ROI width and height in Advanced Settings')
        return _roi(options['roi'], shape)
    size = _dimensions(size)[::-1]
    center = np.floor(block_camera_center(config, options)+.5).astype(int)
    lo = center-size//2
    hi = lo+size
    return _roi([lo[0], hi[0], lo[1], hi[1]], shape)


def _prepare_patterns(config, data, grid, points, root, task, *, zernike, signal_mask, block_slope=None):
    """Prepare each triplet on disk so acquisition never holds a full scan in memory."""
    directory = root/'slm_phase'
    if grid['kind'] == 'slm':
        patterns = block_scan_patterns(config, grid['reference'], [point['center'] for point in points],
                                       lut=data.lut, block_size=grid['block_size'], slope=block_slope,
                                       phase_correction=data.slm_phase)
    else:
        if zernike:
            correction = zernike_phase(config.hardware_shape, zernike, config.crop_size/2)
            data = replace(data, slm_phase=data.slm_phase+correction)
        scale = grid['waist'][0]/config.waist_row_px_per_scale
        normalized_waists = np.asarray(grid['waist'])/config.shape
        width_ratio = normalized_waists[1]/normalized_waists[0]
        if not np.isclose(width_ratio, 1.):
            data = replace(data, beam_width=np.tile([width_ratio, 1.], (2, 1)))
        geometry = replace(config, mode='tem00', array_shape=(1, 2), angles_deg=None, waist_scale=scale,
                           output_root=str(directory/'optimization'), evaluation_target=None)

    for index, point in enumerate(points):
        task.check()
        paths = [directory/f'point_{index:04}_{angle:03}.npy' for angle in ANGLES]
        if grid['kind'] == 'slm':
            frames = [next(patterns) for _ in ANGLES]
        elif not all(path.is_file() for path in paths):
            offset = (np.asarray(point['center'])/config.shape).tolist()
            candidate = replace(geometry, positions=[[0., 0.], offset])
            point_name = f'point_{index:04}'
            phase_path = directory/f'{point_name}_phase.npy'
            if phase_path.is_file():
                phase = np.load(phase_path, allow_pickle=False)
            else:
                # Keep any interrupted run's diagnostics if this point needs a fresh attempt.
                run_name = point_name
                for attempt in count(1):
                    if not (Path(candidate.output_root)/run_name).exists():
                        break
                    run_name = f'{point_name}_retry_{attempt:02}'
                result = run_once(candidate, corrections=data, cancel_check=task.check, run_name=run_name)
                phase = result.products['export_phase']
                temporary = phase_path.with_suffix('.tmp.npy')
                np.save(temporary, phase, allow_pickle=False)
                temporary.replace(phase_path)
            frames = [_encode_phase(phase+np.deg2rad(angle)*signal_mask, candidate, data.lut)
                      for angle in ANGLES]
        else:
            frames = []
        for path, frame in zip(paths, frames):
            if not path.is_file():
                temporary = path.with_suffix('.tmp.npy')
                np.save(temporary, frame, allow_pickle=False)
                temporary.replace(path)
        task.progress(index+1, len(points), 'Prepare scan patterns')


def captured_means(root, *, attempt=None):
    """Index complete camera groups, including those from interrupted capture attempts."""
    means = {}
    paths = (sorted((root/'image').glob('capture_*/capture.json')) if attempt is None
             else [root/'image'/attempt/'capture.json'])
    for path in paths:
        attempt = {}
        for group in json.loads(path.read_text(encoding='utf-8'))['groups']:
            if 'mean' in group:
                attempt[group['role']] = path.parent/group['mean']
        for role in attempt:
            point = role.rsplit(' / ', 1)[0]
            triplet = [f'{point} / {angle}°' for angle in ANGLES]
            if all(key in attempt for key in triplet):
                means.update({key: attempt[key] for key in triplet})
    return means


def _block_result(root, grid, config, options, captures, points, floor):
    """Add the measured block residuals to the correction frozen during generation."""
    cells = [tuple(point['cell']) for point in points]
    first = np.load(captures[0][0], mmap_mode='r', allow_pickle=False)
    roi = _block_roi(config, options, first.shape)
    commanded = options.get('commanded_phase')
    if commanded is None or (np.isscalar(commanded) and commanded == 0):
        commanded = np.zeros(grid['shape'])
    elif grid.get('mapping') == 'moving rectangles' and np.shape(commanded) == (len(points),):
        commanded = np.array([list(commanded)+[0.]])
    valid = {}
    measured = np.full(grid['shape'], np.nan)
    modulation = measured.copy()
    residual = measured.copy()
    for cell, paths in zip(cells, captures, strict=True):
        frames = np.stack([np.load(path, mmap_mode='r', allow_pickle=False)[roi] for path in paths])
        scan = process_slm_scan({cell: frames}, tuple(grid['shape']), np.s_[:, :],
                                commanded_phase=commanded, min_modulation=floor)
        measured[cell], modulation[cell], residual[cell] = (
            scan.measured_phase[cell], scan.modulation[cell], scan.phase_residual[cell])
        valid[cell] = bool(scan.valid[cell])
    incremental = np.zeros(config.hardware_shape)
    mask = np.zeros(config.hardware_shape, bool)
    invalid = []
    fixed = grid['reference_block']
    residual[tuple(fixed['cell'])] = 0.
    if grid.get('mapping') != 'moving rectangles':
        mask[tuple(slice(*axis) for axis in fixed['region'])] = True
    for index, point in enumerate(points):
        cell = tuple(point['cell'])
        region = tuple(slice(*axis) for axis in point['region'])
        if valid[cell]:
            incremental[region] = options.get('correction_sign', 1)*residual[cell]
            mask[region] = True
        else:
            invalid.append(index)
    correction = incremental
    if options.get('block_slm_calibration'):
        base = np.load(root/'slm_phase'/'base_slm_correction.npy', allow_pickle=False)
        correction = _radians(base, config.hardware_shape)+incremental
    np.savez_compressed(root/'image'/'scan_result.npz', correction=correction, coverage=mask,
                        incremental_correction=np.where(mask, incremental, np.nan),
                        measured_phase=measured, modulation=modulation, residual=residual)
    if not invalid:
        np.save(root/'slm_phase_correction.npy', correction)
    y, x = roi
    return {'missing_points': invalid, 'status': 'incomplete' if invalid else 'complete',
            'camera_roi': [int(bound) for bound in (y.start, y.stop, x.start, x.stop)]}


def _camera_map(options, *, key='camera_to_fft'):
    affine = np.asarray(options.get(key), dtype=float)
    if affine.shape != (2, 3) or not np.all(np.isfinite(affine)) or np.linalg.matrix_rank(affine[:, :2]) != 2:
        raise ValueError('Enter the invertible 2×3 camera-to-FFT affine map in Advanced Settings')
    return affine


def load_reference_camera_map(directory):
    """Read the saved Reference beam registration in steered FFT coordinates."""
    root = Path(directory)
    grid_path, metadata_path = root/'scan_grid.json', root/'calibration.json'
    if (not grid_path.is_file() or not metadata_path.is_file()
            or read_settings(grid_path).get('kind') != 'ref'):
        raise ValueError('Select a Reference beam calibration folder containing scan_grid.json and calibration.json')
    metadata = read_settings(metadata_path)
    options = metadata.get('analysis_options', metadata.get('inputs', {}).get('options', {}))
    if isinstance(options, dict):
        try:
            return _camera_map(options)
        except (ValueError, TypeError):
            pass
    raise ValueError('The selected Reference beam calibration has no valid 2×3 camera-to-FFT matrix')


def _reference_result(root, config, options, captures, points, floor):
    """Save relative phase diagnostics and calibrated products when the input wavefront is known."""
    affine = _camera_map(options)
    offsets = np.asarray([point['center'] for point in points])
    inverse = np.linalg.inv(affine[:, :2])
    centers = (offsets-affine[:, 2]) @ inverse.T
    radius = options.get('radius', 100)
    min_overlap = options.get('min_overlap', 8)
    def triplets():
        for paths in captures:
            yield np.stack([np.load(path, allow_pickle=False) for path in paths])

    shape, patches = reference_scan_patches(triplets(), centers, radius, floor)
    missing = []
    for index, (bounds, phasor, local_weight) in enumerate(patches):
        valid = local_weight > 0
        if not valid.any():
            missing.append(index)
        np.savez_compressed(root/'image'/f'patch_{index:04}.npz',
                            bounds=[[axis.start, axis.stop] for axis in bounds],
                            phase=np.where(valid, np.angle(phasor), np.nan), modulation=local_weight, valid=valid)
    phase, weight, components, edges = stitch_scan_patches(shape, patches, min_overlap=min_overlap)
    del patches
    roi = _roi(options.get('fit_roi'), shape)
    finite = np.isfinite(phase)
    reference = options.get('known_reference')
    probe = options.get('known_probe')
    result = {'overlaps': edges, 'missing_points': missing, 'status': 'diagnostic'}
    diagnostics = {'relative_phase': phase, 'modulation': weight, 'components': components, 'coverage': finite}
    connected = np.unique(components[finite]).size == 1
    if connected:
        fit_phase = phase
        if reference:
            known = np.load(reference, allow_pickle=False)
            if known.shape != shape or not np.isrealobj(known):
                raise ValueError('Known reference phase must be in radians on the full camera raster')
            fit_phase = np.angle(np.exp(1j*(phase-known)))
        try:
            fit = fit_scan_curvature(fit_phase, weight, affine, config.shape, roi=roi)
        except ValueError as exc:
            result['fit_error'] = str(exc)
        else:
            diagnostics.update(quadratic=fit.pop('quadratic'), residual=fit.pop('residual'))
            result['fit'] = fit
            response = options.get('curvature_response')
            max_rms = options.get('max_curvature_rms')
            passes_rms = max_rms is None or fit['rms_rad'] <= max_rms
            if reference and response is not None and not missing and passes_rms:
                increment = fit['phase_coefficient']/(np.pi*response)
                write_json(root/'curvature_correction.json', {'original': config.curvature, 'increment': increment,
                           'curvature': config.curvature+increment, 'known_reference': reference,
                           'response': response, 'fit': fit, 'camera_to_fft': affine.tolist()})
            if not passes_rms:
                result['fit_error'] = 'The circular fit exceeds the configured phase RMS'
    if probe and not missing:
        known_probe = np.load(probe, mmap_mode='r', allow_pickle=False)
        if not np.isrealobj(known_probe):
            raise ValueError('Known probe phase must be a real radians array')
        _, patches = reference_scan_patches(triplets(), centers, radius, floor, probe_phase=known_probe)
        reconstructed, _, labels, _ = stitch_scan_patches(shape, patches, min_overlap=min_overlap)
        if np.unique(labels[labels >= 0]).size == 1:
            anchor = tuple(options.get('reference_center', np.rint(inverse @ -affine[:, 2]).astype(int)))
            anchor_value = (reconstructed[anchor] if all(0 <= p < n for p, n in zip(anchor, shape)) else np.nan)
            if not np.isfinite(anchor_value):
                anchor_value = reconstructed[np.isfinite(reconstructed)][0]
            reconstructed = np.angle(np.exp(1j*(reconstructed-anchor_value)))
            np.save(root/'reference_phase.npy', reconstructed)
            diagnostics['reference_phase'] = reconstructed
            diagnostics['coverage'] = np.isfinite(reconstructed)
    diagnostics['camera_centers'] = centers
    target_offsets = _spot_layout(config)[0] - np.asarray(config.shape)/2
    target_camera = (target_offsets-affine[:, 2]) @ inverse.T
    target_indices = np.rint(target_camera).astype(int)
    coverage = diagnostics['coverage']
    result['target_coverage'] = [bool(coverage[y, x]) if 0 <= y < shape[0] and 0 <= x < shape[1] else False
                                 for y, x in target_indices]
    diagnostics['target_camera_centers'] = target_camera
    np.savez_compressed(root/'image'/'scan_result.npz', **diagnostics)
    produced = sum((root/name).is_file() for name in ('reference_phase.npy', 'curvature_correction.json'))
    if produced:
        result['status'] = 'complete' if produced == 2 else 'partial'
    return result


def prepare_calibration(workflow, config, grid, settings, options, *, task, zernike=(),
                        runs=CALIBRATION_ROOT, resume=None, task_name=None):
    """Generate the scan patterns and freeze the configuration for later stages."""
    signal_mask = None
    sources = {key: value for key, value in config.corrections.items() if key in ('lut', 'target_phase')}
    if grid['kind'] == 'slm':
        sources.pop('target_phase', None)
        data = load_corrections(replace(config, corrections=sources))
        if options.get('block_slm_calibration'):
            prior_phase = np.load(options['block_slm_calibration'], allow_pickle=False)
            data = replace(data, slm_phase=_radians(prior_phase, config.hardware_shape))
    else:
        if not options.get('slm_calibration'):
            raise ValueError('Select the SLM block correction used to prepare the probe figures')
        if options.get('signal_mask'):
            signal_mask = np.load(options['signal_mask'], allow_pickle=False)
            if (signal_mask.shape != config.hardware_shape or signal_mask.dtype != np.bool_
                    or not signal_mask.any()):
                raise ValueError('Signal phase-step mask must be a nonempty boolean hardware-sized NPY')
        elif options.get('external_reference') is True:
            signal_mask = 1.
        else:
            raise ValueError('Select an independent external reference or a signal phase-step mask')
        correction = _radians(np.load(options['slm_calibration'], allow_pickle=False), config.hardware_shape)
        data = replace(load_corrections(replace(config, corrections=sources)), slm_phase=correction)

    points = _moving_points(grid)
    digests = {}
    keys = ('slm_calibration', 'signal_mask') if grid['kind'] == 'ref' else ('block_slm_calibration',)
    paths = {key: options[key] for key in keys if options.get(key)}
    paths.update({key: Path(config.preset_dir)/entry['path'] for key, entry in sources.items()
                  if entry and entry.get('enabled', True) and entry.get('path')})
    for key, path in paths.items():
        with Path(path).open('rb') as stream:
            digests[key] = file_digest(stream, 'sha256').hexdigest()
    params = json.loads(json.dumps({'config': config.snapshot(), 'options': options,
                                    'capture': asdict(settings) if settings is not None else None,
                                    'zernike': zernike, 'source_digests': digests}))
    if resume:
        root = Path(resume)
        previous = json.loads((root/'calibration.json').read_text(encoding='utf-8'))
        saved_grid = json.loads((root/'scan_grid.json').read_text(encoding='utf-8'))
        if saved_grid['kind'] == 'slm' and 'reference_block' not in saved_grid:
            moving = []
            for point in saved_grid['points']:
                if point.pop('reference', False):
                    saved_grid['reference_block'] = point
                else:
                    moving.append(point)
            saved_grid['points'] = moving
        if previous['inputs'] != params or saved_grid != grid:
            raise ValueError('Resume requires the same grid, calibration files, and acquisition settings')
        if previous['status'] in ('complete', 'partial', 'diagnostic') and not previous.get('missing_points'):
            return root
    else:
        task.check()
        started = datetime.now().astimezone()
        name = f'cali_{grid["kind"]}' if task_name is None else task_name
        root = create_task_directory(runs, name, created_at=started)
        (root/'slm_phase').mkdir()
        (root/'image').mkdir()
        write_json(root/'scan_grid.json', grid)
        if grid['kind'] == 'slm' and options.get('block_slm_calibration'):
            np.save(root/'slm_phase'/'base_slm_correction.npy', data.slm_phase, allow_pickle=False)
        previous = {'created_at': started.isoformat(timespec='seconds')}
    workflow.last_calibration_dir = root
    metadata = {'status': 'preparing', 'created_at': previous.get('created_at'),
                'inputs': params, 'missing_points': previous.get('missing_points', [])}
    write_json(root/'calibration.json', metadata)
    try:
        _prepare_patterns(config, data, grid, points, root, task, zernike=zernike, signal_mask=signal_mask,
                          block_slope=block_steering_slope(config, options) if grid['kind'] == 'slm' else None)
        metadata['status'] = 'patterns ready'
    except Exception as error:
        metadata.update(status='interrupted', error=str(error))
        raise
    finally:
        write_json(root/'calibration.json', metadata)
    return root


def _read_scan(root):
    grid = read_settings(root/'scan_grid.json')
    metadata = read_settings(root/'calibration.json')
    values = metadata['inputs']['config'].copy()
    values.pop('curvature_factors', None)
    values.pop('stage2_start_iteration', None)
    for key, default in RunConfig().snapshot().items():
        if isinstance(default, tuple) and isinstance(values.get(key), list):
            values[key] = tuple(values[key])
    if isinstance(values.get('output_spacing_m'), list):
        values['output_spacing_m'] = tuple(values['output_spacing_m'])
    return RunConfig(**values), grid, metadata


def _phase_groups(grid):
    return [[f'Point {i+1} / {angle}°' for angle in ANGLES] for i in range(len(_moving_points(grid)))]


def capture_calibration(workflow, path, *, task, settings=None, missing_only=False):
    """Capture prepared triplets with the archived hardware geometry."""
    root = Path(path)
    config, grid, metadata = _read_scan(root)
    workflow.last_calibration_dir = root
    if not (workflow.camera and workflow.camera.connected and workflow.slm and workflow.slm.connected):
        raise RuntimeError('Connect the camera and SLM before scanning')
    if workflow.camera.simulated != workflow.slm.simulated or tuple(workflow.slm.shape) != config.hardware_shape:
        raise ValueError('Camera and SLM must use matching backends and the saved SLM raster')
    if settings is None:
        saved_settings = metadata['inputs'].get('capture')
        if saved_settings is None and not workflow.camera.simulated:
            raise ValueError('Set the optical settling time before scanning')
        settings = CaptureSettings(**(saved_settings or {}))
    means = captured_means(root)
    missing = set(metadata.get('missing_points', []))
    pending = [(role, root/'slm_phase'/f'point_{i:04}_{angle:03}.npy')
               for i, group in enumerate(_phase_groups(grid))
               if not missing_only or i in missing or any(role not in means for role in group)
               for role, angle in zip(group, ANGLES)]
    if any(not pattern.is_file() for _, pattern in pending):
        raise ValueError('The selected folder is missing SLM patterns. Generate SLM phase first.')
    attempt = root/'image'/f'capture_{len(list((root/"image").glob("capture_*"))):04}' if pending else None
    metadata.update(status='capturing', capture_settings=asdict(settings),
                    capture_attempt=attempt.name if attempt and not missing_only else None)
    metadata.pop('error', None)
    write_json(root/'calibration.json', metadata)
    try:
        if attempt:
            workflow._capture(pending, settings, attempt, task, archive_means=True)
        metadata['status'] = 'camera scan complete'
    except Exception as error:
        metadata.update(status='interrupted', error=str(error))
        raise
    finally:
        write_json(root/'calibration.json', metadata)
    return root


def analyze_calibration(path, *, task, overrides=None):
    """Analyze a saved camera scan without opening either device."""
    root = Path(path)
    config, grid, metadata = _read_scan(root)
    options = metadata['inputs']['options'].copy()
    if overrides is not None:
        editable = {'roi', 'roi_size', 'block_camera_to_fft', 'commanded_phase', 'correction_sign'} if grid['kind'] == 'slm' else {
            'camera_to_fft', 'fit_roi', 'min_overlap', 'radius', 'known_reference', 'known_probe',
            'curvature_response', 'max_curvature_rms', 'reference_center'
        }
        for key in editable | {'min_modulation'}:
            if key in overrides:
                options[key] = overrides[key]
            else:
                options.pop(key, None)
    floor = options.get('min_modulation', 0.)
    if not np.isfinite(floor) or floor < 0:
        raise ValueError('Minimum modulation must be finite and nonnegative')
    if grid['kind'] == 'slm' and options.get('correction_sign', 1) not in (-1, 1):
        raise ValueError('Correction sign must be +1 or -1')
    if grid['kind'] == 'ref':
        _camera_map(options)
        response = options.get('curvature_response')
        if response is not None and (not np.isfinite(response) or response == 0):
            raise ValueError('The measured curvature response must be finite and nonzero')
    means = captured_means(root, attempt=metadata.get('capture_attempt'))
    groups = _phase_groups(grid)
    missing = [i+1 for i, group in enumerate(groups) if any(role not in means for role in group)]
    if missing:
        raise ValueError(f'Camera triplets missing for {len(missing)} scan points, starting with point {missing[0]}')
    captures = [[means[role] for role in group] for group in groups]
    task.check()
    outputs = [root/'slm_phase_correction.npy', root/'curvature_correction.json',
               root/'reference_phase.npy', root/'image'/'scan_result.npz']
    outputs = [file for file in outputs if file.is_file()]
    if outputs:
        prior = root/'image'/f'analysis_{uuid4().hex[:8]}'
        prior.mkdir()
        write_json(prior/'calibration.json', metadata)
        for file in outputs:
            file.rename(prior/file.name)
    for key in ('fit', 'fit_error', 'target_coverage', 'overlaps'):
        metadata.pop(key, None)
    metadata['status'] = 'analyzing'
    metadata['analysis_options'] = options
    metadata.pop('error', None)
    write_json(root/'calibration.json', metadata)
    try:
        points = _moving_points(grid)
        if grid['kind'] == 'slm':
            result = _block_result(root, grid, config, options, captures, points, floor)
        else:
            result = _reference_result(root, config, options, captures, points, floor)
        metadata.update(result)
    except Exception as error:
        metadata.update(status='interrupted', error=str(error))
        raise
    finally:
        write_json(root/'calibration.json', metadata)
    return root


def run_calibration(workflow, config, grid, settings, options, *, task, zernike=(),
                    runs=CALIBRATION_ROOT, resume=None, task_name=None):
    """Run the same preparation, capture, and analysis stages in succession."""
    root = prepare_calibration(workflow, config, grid, settings, options, task=task, zernike=zernike,
                               runs=runs, resume=resume, task_name=task_name)
    capture_calibration(workflow, root, task=task, missing_only=resume is not None)
    return analyze_calibration(root, task=task)
