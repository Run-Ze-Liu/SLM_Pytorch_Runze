"""Generate and play parameter scans with the existing optimizer and device workflow."""

from collections import Counter
import csv
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from hashlib import sha256
from shutil import copyfile
from statistics import median
from time import time_ns
from uuid import UUID, uuid4

import numpy as np
from matplotlib import colormaps
from PIL import Image

from hardware_control.slm import SLM_ACTIVE_SHAPE, SLM_DISPLAY_SHAPE
from slm_optimization.config import RunConfig, load_preset, validate_config
from slm_optimization.interfaces import CorrectionData, validate_corrections
from slm_optimization.optics import _spot_layout
from slm_optimization.result_paths import SCAN_ROOT, create_task_directory
from slm_optimization.workflow import (_encode_phase, _reconstruct_exported_field,
                                      load_exported_phase, run_once)

from .experiment_workflow import (TaskCancelled, _radians, read_settings,
                                  simulation_beam_metrics, write_json, zernike_phase)


@dataclass(frozen=True)
class ScanPoint:
    config: RunConfig
    corrections: CorrectionData
    request: dict


def build_scan_points(config, corrections, kind, *, start, count, step, beam_id=None):
    """Validate the complete sequence and return ordered configurations and targets."""
    validate_config(config)
    config = replace(config, phase_offsets_deg=(0.,), display_offset_deg=0., evaluation_target=None)
    if kind == 'position':
        if len(count) != 2 or any(type(n) is not int or n < 1 for n in count):
            raise ValueError('Nx and Ny must be positive integers')
        nx, ny = count
        start, spacing = np.asarray(start, dtype=float), np.asarray(step, dtype=float)
        if start.shape != (2,) or spacing.shape != (2,) or not np.isfinite([start, spacing]).all():
            raise ValueError('Enter a finite [row, col] start and finite X/Y increments')
        dx, dy = spacing/100
        if (nx > 1 and dx == 0) or (ny > 1 and dy == 0):
            raise ValueError('A scanned axis needs a nonzero increment')
        sources = {k: v for k, v in config.corrections.items() if k not in ('spot_amplitude', 'spot_phase', 'beam_width')}
        config = replace(config, mode='tem00', hg_order=(0, 0), array_shape=(1, 1),
                         angles_deg=None, corrections=sources)
        corrections = replace(corrections, spot_amplitude=None, spot_phase=None, beam_width=None)
        points = []
        for iy, ix in np.ndindex(ny, nx):
            center = (start+[iy*dy, ix*dx]).tolist()
            # The normal box fidelity still needs to contain the moved probe.
            box = min(.5, max(config.box_half_fraction, max(map(abs, center))+1/min(config.shape)))
            point = replace(config, positions=[center], box_half_fraction=box)
            _spot_layout(point)
            points.append(ScanPoint(point, corrections, {'center_rc': center}))
        return points

    if kind != 'amplitude':
        raise ValueError('Choose a position or amplitude scan')
    if type(count) is not int or count < 1:
        raise ValueError('Number of amplitude steps must be a positive integer')
    centers, _ = _spot_layout(config)
    if type(beam_id) is not int or not 0 <= beam_id < len(centers):
        raise ValueError('Select a valid beam ID')
    factors = np.ones(len(centers)) if corrections.spot_amplitude is None else corrections.spot_amplitude
    grouped = np.asarray(factors, dtype=float).reshape(len(centers), -1)
    if not np.isfinite([start, step]).all():
        raise ValueError('Amplitude start and increment must be finite')
    sources = {k: v for k, v in config.corrections.items() if k != 'spot_amplitude'}
    points = []
    for k in range(count):
        value = start+k*step
        amplitudes = grouped.copy()
        amplitudes[beam_id] = value
        if not np.isfinite(amplitudes).all() or np.any(amplitudes < 0) or not np.any(amplitudes > 0):
            raise ValueError(f'Step {k} needs finite nonnegative amplitudes and positive target power')
        target = replace(corrections, spot_amplitude=amplitudes.ravel())
        effective = {**sources, 'spot_amplitude': {'unit': 'factor', 'values': amplitudes.ravel().tolist()}}
        points.append(ScanPoint(replace(config, corrections=effective), target,
                                {'beam_id': beam_id, 'amplitude_factor': float(value)}))
    return points


def _save_manifest(root, manifest):
    temporary = root/'scan.tmp.json'
    write_json(temporary, manifest)
    temporary.replace(root/'scan.json')


def _save_summary(root, manifest):
    """Write the ordered scan table with optional brightness factors."""
    columns = ['step', 'generation_status', 'row', 'col', 'beam_id', 'amplitude_factor',
               'scanned_peak', 'average_peak', 'max_peak', 'power_efficiency', 'power_ion',
               'fidelity_ion', 'fidelity_smooth', 'power_multiplier', 'normalized_input_intensity']
    temp = root/'results.tmp.csv'
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        for entry in manifest['steps']:
            row, col = entry['request'].get('center_rc', (None, None))
            data = {**entry, **entry['request'], **entry.get('metrics', {}), 'row': row, 'col': col}
            beams = entry.get('beams', [])
            if beams:
                data['scanned_peak'] = beams[entry['request'].get('beam_id', 0)]['peak']
            writer.writerow({key: data.get(key) for key in columns})
    temp.replace(root/'results.csv')


def _beam_peaks(result, cfg):
    """Measure the actual exported phase and retain one peak record per beam."""
    field = _reconstruct_exported_field(result.products['export_phase'], result.problem, cfg)
    metrics = simulation_beam_metrics(field, cfg, (0, 0), spots=result.problem.spots, include_beams=True)
    lobes = metrics.pop('lobe_peaks')
    centers, _ = _spot_layout(cfg)
    width = cfg.lobes_per_beam
    repeats = Counter(location for _, location in lobes if location is not None)
    beams = []
    for i, center in enumerate(centers):
        options = [(peak, location) for peak, location in lobes[i*width:(i+1)*width] if peak is not None]
        peak, location = max(options, key=lambda pair: pair[0], default=(None, None))
        issue = ('missing or zero peak' if not peak else
                 'peak shared by multiple target windows' if repeats[location] > 1 else None)
        beams.append({'beam_id': i, 'center_rc': center.tolist(), 'peak': peak,
                      'peak_rc': list(location) if location is not None else None, 'issue': issue})
    saved = read_settings(result.run_dir/'metrics.json')['exported_phase_metrics']
    metrics.update({name: saved[name] for name in ('fidelity_ion', 'fidelity_smooth')})
    return metrics, beams


def _equalize(root, manifest):
    """Compute power estimates from already full-frame-normalized peaks."""
    steps = manifest['steps']
    ready = [entry for entry in steps if entry['generation_status'] == 'ready']
    if not ready:
        return
    reference = steps[0].get('beams', [])
    for entry in ready:
        beam_id = entry['request'].get('beam_id')
        monitors = [(a, b) for a, b in zip(reference, entry['beams']) if b['beam_id'] != beam_id]
        usable = [(a, b, a['peak']/b['peak']) for a, b in monitors if not a['issue'] and not b['issue']]
        usable = [(a, b, ratio) for a, b, ratio in usable if np.isfinite(ratio) and ratio > 0]
        multiplier = median([ratio for _, _, ratio in usable]) if usable else None
        entry['power_multiplier'] = multiplier
        valid_ids = {beam['beam_id'] for _, beam, _ in usable}
        entry['unavailable_reference_beams'] = [b['beam_id'] for _, b in monitors if b['beam_id'] not in valid_ids]
        for beam in entry['beams']:
            beam['brightness_residual'] = None
        for _, beam, ratio in usable:
            beam['brightness_residual'] = multiplier/ratio-1
    maximum = max((entry['power_multiplier'] for entry in ready if entry['power_multiplier'] is not None),
                  default=None)
    for entry in ready:
        value = entry['power_multiplier']
        entry['normalized_input_intensity'] = value/maximum if value is not None else None
        write_json(root/f'step_{entry["step"]}'/'beam_metrics.json', {
            'beams': entry['beams'], 'unavailable_reference_beams': entry['unavailable_reference_beams'],
            'power_multiplier': value, 'normalized_input_intensity': entry['normalized_input_intensity'],
        })


def generate_scan(kind, points, *, task, root=SCAN_ROOT, inputs=None, base_config=None, zernike=(),
                  task_name=None):
    """Run the frozen point list offline and checkpoint each successful export."""
    if not points:
        raise ValueError('The scan has no points')
    for point in points:
        validate_corrections(replace(point.corrections), point.config)
    task.check()
    started = datetime.now().astimezone()
    folder = create_task_directory(root, f'scan_{kind}' if task_name is None else task_name,
                                   created_at=started)
    exports = folder/'SLM_phase'
    exports.mkdir()
    initial = points[0]
    manifest = {'schema': 1, 'kind': kind, 'created_at': started.isoformat(timespec='seconds'),
                'status': 'generating', 'inputs': inputs or {}, 'minimal_output': True,
                'base_config': (base_config or initial.config).snapshot(), 'zernike': zernike,
                'peak_normalization': 'full FFT power', 'steps': [
                    {'step': k, 'request': point.request, 'generation_status': 'pending', 'acquired': False}
                    for k, point in enumerate(points)]}
    lut = initial.corrections.lut
    if lut is not None:
        np.save(exports/'lut.npy', lut, allow_pickle=False)
        manifest['lut'] = 'SLM_phase/lut.npy'
    _save_manifest(folder, manifest)
    _save_summary(folder, manifest)
    try:
        hardware_phase = (zernike_phase(initial.config.hardware_shape, zernike, initial.config.crop_size/2)
                          if zernike else None)
        for entry, point in zip(manifest['steps'], points):
            task.check()
            k = entry['step']
            entry['generation_status'] = 'generating'
            _save_manifest(folder, manifest)
            cfg = replace(point.config, output_root=str(folder/f'step_{k}'))
            corrections = replace(point.corrections, slm_phase=hardware_phase)

            def observe(iteration, losses):
                task.progress(k, len(points), f'Point {k+1}/{len(points)} · iteration {iteration}/{cfg.max_steps}')

            run = run_once(cfg, corrections=corrections, observer=observe, cancel_check=task.check,
                           run_name='optimization', compact=True)
            archive = exports/f'step_{k}.npy'
            copyfile(run.run_dir/'phase_export.npy', archive)
            metrics, beams = _beam_peaks(run, cfg)
            if corrections.spot_amplitude is not None:
                factors = corrections.spot_amplitude.reshape(len(beams), -1)
                for beam, values in zip(beams, factors):
                    if not np.any(values):
                        beam['issue'] = 'target amplitude is zero'
            vectors = {name: getattr(corrections, name) for name in ('spot_amplitude', 'spot_phase', 'beam_width')
                       if getattr(corrections, name) is not None}
            if vectors:
                np.savez_compressed(run.run_dir/'target_corrections.npz', **vectors)
            write_json(folder/f'step_{k}'/'beam_metrics.json', {'beams': beams})
            entry.update(generation_status='ready', phase=archive.relative_to(folder).as_posix(),
                         config=(run.run_dir/'config.json').relative_to(folder).as_posix(),
                         metrics=metrics, beams=beams, seed=run.optimization.seed_metadata)
            _save_manifest(folder, manifest)
            _save_summary(folder, manifest)
            task.progress(k+1, len(points), f'Point {k+1}/{len(points)} ready')
            del run
        manifest['status'] = 'ready'
    except Exception as error:
        manifest['status'] = 'cancelled' if isinstance(error, TaskCancelled) else 'failed'
        manifest['error'] = str(error)
        for entry in manifest['steps']:
            if entry['generation_status'] == 'generating':
                entry['generation_status'] = manifest['status']
        if isinstance(error, TaskCancelled):
            raise TaskCancelled(f'{error} · {folder}') from error
        error.add_note(f'Scan output folder — {folder}')
        raise
    finally:
        _equalize(folder, manifest)
        _save_manifest(folder, manifest)
        _save_summary(folder, manifest)
    return folder


def _scan_file(root, relative):
    path = (root/relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f'Missing or invalid scan file {relative}')
    return path


def _read_scan_manifest(root):
    manifest = read_settings(root/'scan.json')
    if manifest.get('schema') != 1 or manifest.get('kind') not in ('position', 'amplitude'):
        raise ValueError('This folder does not contain a supported parameter scan')
    return manifest


def scan_phase_config(path):
    """Resolve a phase in SLM_phase to its completed scan point's configuration."""
    phase = Path(path).resolve()
    root = phase.parent.parent
    if phase.parent.name != 'SLM_phase' or not (root/'scan.json').is_file():
        return None
    manifest = _read_scan_manifest(root)
    for entry in manifest['steps']:
        if entry['generation_status'] == 'ready' and (root/entry['phase']).resolve() == phase:
            return _scan_file(root, entry['config'])
    raise ValueError(f'No completed scan point references {phase.name}')


def load_scan(folder):
    """Load ordered scan metadata and validate files for all playback candidates."""
    root = Path(folder).resolve()
    manifest = _read_scan_manifest(root)
    for k, entry in enumerate(manifest['steps']):
        if entry['step'] != k:
            raise ValueError('Scan step IDs do not match the recorded order')
        if entry['generation_status'] == 'ready':
            _scan_file(root, entry['config'])
            _scan_file(root, entry['phase'])
    if manifest.get('lut'):
        _scan_file(root, manifest['lut'])
    return manifest


def describe_scan_point(entry):
    """Summarize the requested scan point and its advisory input intensity."""
    request = entry['request']
    if 'center_rc' in request:
        target = f'center {request["center_rc"]}'
    else:
        target = f'beam {request["beam_id"]} · amplitude {request["amplitude_factor"]:.6g}'
    factor = entry.get('normalized_input_intensity')
    power = 'unavailable' if factor is None else f'{factor:.4g}'
    return f'step {entry["step"]} · {target} · suggested intensity {power}'


def _intensity_png(mean_path):
    """Render an intensity image while keeping the numerical mean in its original NPY."""
    image = (mean_path if isinstance(mean_path, np.ndarray)
             else np.load(mean_path, allow_pickle=False, mmap_mode='r'))
    peak = float(np.max(image, initial=0.))
    if not np.isfinite(peak):
        raise ValueError('The scan image contains non-finite intensity')
    scaled = np.clip(image*(255./peak if peak > 0. else 0.), 0., 255.)
    return Image.fromarray(np.rint(scaled).astype(np.uint8)), peak


def scan_capture_previews(folder, manifest, *, task, playback_id=None):
    """Read one thumbnail for the latest completed intensity acquisition per scan point."""
    previews = []
    count = sum(scan_point_acquired(entry, playback_id) for entry in manifest['steps'])
    size = (1000, 800) if count <= 4 else (600, 480) if count <= 16 else (360, 280)
    for entry in manifest['steps']:
        task.check()
        for attempt in reversed(entry.get('playback', ())):
            if (attempt['status'] != 'complete' or not attempt.get('capture_settings')
                    or (playback_id is not None and attempt.get('playback_id') != playback_id)):
                continue
            directory = Path(folder)/attempt['path']
            png, mean = directory/'intensity.png', directory/'mean_0000.npy'
            if png.is_file() and 'intensity_peak' in attempt:
                with Image.open(png) as file:
                    file.thumbnail(size, Image.Resampling.BOX)
                    thumbnail = np.array(file)
                peak = attempt['intensity_peak']
            elif mean.is_file():
                image, peak = _intensity_png(mean)
                image.thumbnail(size, Image.Resampling.BOX)
                thumbnail = np.array(image)
            else:
                continue
            previews.append((entry['step'], directory, thumbnail, peak))
            break
    return previews


def scan_point_acquired(entry, playback_id):
    """Determine progress for one playback, independently of earlier sessions."""
    if playback_id is None:
        return entry['acquired']
    return any(attempt.get('playback_id') == playback_id and attempt['status'] == 'complete'
               and attempt.get('capture_settings') for attempt in entry.get('playback', ()))


def _scan_display_frame(workflow, root, manifest, entry, lut):
    """Apply the same capture correction and LUT for live and offline playback."""
    config = load_preset(_scan_file(root, entry['config']))
    config = replace(config, preset_dir=manifest['base_config']['preset_dir'])
    phase, _ = load_exported_phase(_scan_file(root, entry['phase']))
    phase = workflow.correct_capture_phase(_radians(phase, config.hardware_shape), config)
    return config, phase, _encode_phase(phase, config, lut)


def _save_scan_bmp(directory, index, frame, display_shape):
    """Archive the encoded zero-degree pattern in the output raster."""
    if frame.shape == SLM_ACTIVE_SHAPE and display_shape == SLM_DISPLAY_SHAPE:
        frame = np.pad(frame, ((0, 0), (0, SLM_DISPLAY_SHAPE[1]-SLM_ACTIVE_SHAPE[1])))
    directory.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(directory/f'step_{index:04d}.bmp')


def export_scan_patterns(workflow, folder, *, task):
    """Prepare all ready zero-degree patterns without opening hardware."""
    root = Path(folder).resolve()
    manifest = load_scan(root)
    lut = np.load(_scan_file(root, manifest['lut']), allow_pickle=False) if manifest.get('lut') else None
    directory = create_task_directory(root/'pattern_exports', 'patterns_'+uuid4().hex[:8], timestamp=False)
    for entry in manifest['steps']:
        task.check()
        if entry['generation_status'] == 'ready':
            _, _, frame = _scan_display_frame(workflow, root, manifest, entry, lut)
            _save_scan_bmp(directory, entry['step'], frame, SLM_DISPLAY_SHAPE)
    return directory


@dataclass
class ScanMeasurementBuffer:
    """Completed scan points retained in memory until a named archive is saved."""

    folder: Path
    settings: dict = field(default_factory=dict)
    points: dict = field(default_factory=dict)
    saved_count: int = 0

    def previews(self):
        """Render the completed points using the same intensity scale as playback."""
        count = len(self.points)
        size = (1000, 800) if count <= 4 else (600, 480) if count <= 16 else (360, 280)
        previews = []
        for index, (_, _, _, mean, _) in sorted(self.points.items()):
            image, peak = _intensity_png(mean)
            image.thumbnail(size, Image.Resampling.BOX)
            previews.append((index, None, np.array(image), peak))
        return previews

    def save(self, name, *, task):
        """Write the completed points without modifying the generating scan manifest."""
        if not self.points:
            raise ValueError('Capture at least one scan point before saving')
        task.check()
        output = create_task_directory(self.folder/'measurements', name, timestamp=False)
        summary = {'scan': self.folder.name, 'complete': False, 'steps': [], **self.settings}
        write_json(output/'measurement.json', summary)
        for index, (frame, shape, raw, mean, log) in sorted(self.points.items()):
            task.check()
            attempt = output/f'step_{index}'/'image'
            attempt.mkdir(parents=True)
            _save_scan_bmp(output/'SLM_bmp_0deg', index, frame, shape)
            for image, meta in zip(raw, log['groups'][0]['frames'], strict=True):
                np.save(attempt/meta['file'], image, allow_pickle=False)
            np.save(attempt/'mean_0000.npy', mean, allow_pickle=False)
            write_json(attempt/'capture.json', log)
            image, peak = _intensity_png(mean)
            image.save(attempt/'intensity.png')
            image.putpalette(colormaps['viridis'](np.arange(256), bytes=True)[:, :3].ravel())
            overview = output/'intensity_images'
            overview.mkdir(exist_ok=True)
            image.save(overview/f'step_{index:04d}.png')
            summary['steps'].append({'step': index, 'path': attempt.relative_to(output).as_posix(),
                                     'intensity_peak': peak})
        summary['complete'] = True
        write_json(output/'measurement.json', summary)
        self.saved_count = len(self.points)
        return output


def _check_camera_profile(session, log):
    """Keep camera settings consistent within one scan measurement."""
    for raw in log['groups'][0]['frames']:
        profile = {key: raw.get(key) for key in ('serial', 'pixel_format', 'exposure_us', 'gain_db', 'roi')}
        if profile['roi'] is not None:
            profile['roi'] = list(profile['roi'])
        if profile != session.setdefault('camera_profile', profile):
            raise ValueError('Camera settings changed. Clear Measurement and reopen the scan.')


def play_scan(workflow, folder, indices, *, task, dwell_s=0., capture=None, input_intensity=None, playback_id=None,
              output_folder=None, buffer=None):
    """Display ready phases in order, optionally archiving intensity-only captures."""
    if not np.isfinite(dwell_s) or dwell_s < 0:
        raise ValueError('Dwell must be finite and nonnegative')
    if input_intensity is not None and (not np.isfinite(input_intensity) or input_intensity < 0):
        raise ValueError('Recorded input power must be finite and nonnegative')
    if not (workflow.slm and workflow.slm.connected):
        raise RuntimeError('Connect the SLM before playing a parameter scan')
    root = Path(folder).resolve()
    output = Path(output_folder).resolve() if capture is not None and output_folder is not None else root
    capture_root = root if output == root else (output/root.name).resolve()
    if not capture_root.is_relative_to(output):
        raise ValueError('Scan capture directory lies outside the chosen output folder')
    manifest = load_scan(root)
    lut = np.load(_scan_file(root, manifest['lut']), allow_pickle=False) if manifest.get('lut') else None
    session = manifest
    if buffer is not None:
        if capture is None or buffer.folder.resolve() != root:
            raise ValueError('The scan buffer requires matching capture settings and scan folder')
        session = buffer.settings
    elif playback_id is not None:
        playback_id = str(UUID(playback_id).hex)
        capture_root = capture_root/'measurements'/f'playback_{playback_id}'
        session = manifest.setdefault('measurement_sessions', {}).setdefault(playback_id, {})
    if buffer is not None or playback_id is not None:
        correction = workflow.slm_calibration
        settings = {'capture': None if capture is None else vars(capture),
                    'slm_correction': None if correction is None else sha256(correction.tobytes()).hexdigest()}
        if settings != session.setdefault('settings', settings):
            raise ValueError('Capture settings or SLM correction changed. Clear Measurement and reopen the scan.')
    for number, index in enumerate(indices):
        task.check()
        if not 0 <= index < len(manifest['steps']):
            raise ValueError(f'Unknown scan step {index}')
        entry = manifest['steps'][index]
        if entry['generation_status'] != 'ready':
            raise ValueError(f'Scan step {index} is not ready')
        cfg, phase, frame = _scan_display_frame(workflow, root, manifest, entry, lut)
        if tuple(workflow.slm.shape) != cfg.hardware_shape:
            raise ValueError('The connected SLM does not match the saved phase raster')
        device = getattr(workflow.slm, 'device', workflow.slm)
        monitor = getattr(device, 'monitor', None)
        display_shape = (monitor.height, monitor.width) if monitor is not None else None
        attempt = capture_root/f'step_{index}'/'image'/f'playback_{uuid4().hex[:8]}'
        if not attempt.resolve().is_relative_to(capture_root):
            raise ValueError('Playback output directory lies outside the scan capture folder')
        declared = input_intensity if len(indices) == 1 else None
        provenance = {'step': index, 'requested': entry['request'], 'started_ns': time_ns(),
                      'playback_id': playback_id,
                      'suggested_input_intensity': entry.get('normalized_input_intensity'),
                      'operator_input_intensity': declared, 'simulated': workflow.slm.simulated,
                      'slm_calibration_source': workflow.slm_calibration_source, 'dwell_s': dwell_s,
                      'capture_settings': None if capture is None else {
                          'repeats': capture.repeats, 'settle_s': capture.settle_s,
                          'discard_frames': capture.discard_frames}}
        if buffer is not None:
            task.progress(number, len(indices), f'Playing scan {describe_scan_point(entry)}')
            raw = []
            means, log = workflow._capture([(f'Step {index}', frame)], capture, None, task,
                                           provenance=provenance, dwell_s=dwell_s, buffered_frames=raw,
                                           optical_field=workflow.optical_camera_field(phase, cfg))
            _check_camera_profile(session, log)
            buffer.points[index] = frame, display_shape, raw[0], means[0], log
            task.progress(number+1, len(indices), f'Played scan step {index}')
            continue
        archive = attempt.relative_to(root) if attempt.is_relative_to(root) else attempt
        playback = {'path': archive.as_posix(), 'status': 'running', **provenance}
        entry.setdefault('playback', []).append(playback)
        _save_manifest(root, manifest)
        try:
            _save_scan_bmp(capture_root/'SLM_bmp_0deg', index, frame, display_shape)
            task.progress(number, len(indices), f'Playing scan {describe_scan_point(entry)}')
            if capture is None:
                attempt.mkdir(parents=True)
                np.save(attempt/'pattern_0000.npy', frame, allow_pickle=False)
                workflow.slm.display(frame)
                task.wait(dwell_s)
            else:
                images, log = workflow._capture([(f'Step {index}', frame)], capture, attempt, task,
                                                provenance=provenance, archive_means=True, dwell_s=dwell_s,
                                                optical_field=workflow.optical_camera_field(phase, cfg))
                _check_camera_profile(session, log)
                image, peak = _intensity_png(images[0])
                image.save(attempt/'intensity.png')
                image.putpalette(colormaps['viridis'](np.arange(256), bytes=True)[:, :3].ravel())
                overview = ((root if playback_id is None else capture_root)/'intensity_images').resolve()
                if not overview.is_relative_to(root if playback_id is None else capture_root):
                    raise ValueError('Scan intensity directory lies outside the scan folder')
                overview.mkdir(parents=True, exist_ok=True)
                pending_image = overview/f'.{attempt.name}.png'
                image.save(pending_image)
                pending_image.replace(overview/f'step_{index:04d}.png')
                playback['intensity_peak'] = peak
                if playback_id is None:
                    entry['acquired'] = True
            playback['status'] = 'complete'
        except Exception as error:
            playback['status'] = 'cancelled' if isinstance(error, TaskCancelled) else 'failed'
            playback['error'] = str(error)
            raise
        finally:
            playback['finished_ns'] = time_ns()
            if attempt.is_dir():
                write_json(attempt/'playback.json', playback)
            _save_manifest(root, manifest)
        task.progress(number+1, len(indices), f'Played scan step {index}')
    return manifest
