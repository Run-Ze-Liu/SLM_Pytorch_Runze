"""Read and archive measurements, export evaluation, and render computed results."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import circmean, circstd

from .models import MeasurementData
from .phase_extraction import phasemap_3step


def _read_image(path):
    """Read the legacy camera image formats as two-dimensional arrays."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.npy':
        image = np.load(path, allow_pickle=False)
    elif suffix in ('.txt', '.csv'):
        image = np.loadtxt(path, delimiter=',' if suffix == '.csv' else None)
    elif suffix == '.npz':
        with np.load(path, allow_pickle=False) as bundle:
            if len(bundle.files) != 1:
                raise ValueError('a single-frame NPZ must contain exactly one array')
            image = bundle[bundle.files[0]]
    else:
        with Image.open(path) as file:
            image = np.array(file, dtype=float)
        if image.ndim == 3:
            image = image.mean(axis=2)  # Legacy BMPToAmp channel average.
    if image.ndim != 2:
        raise ValueError(f'{path} must contain a two-dimensional frame')
    return image


def _load_measurement_folders(root):
    """Load completed capture groups and rebuild their root-relative provenance."""
    def capture(name):
        folder = root/name
        log = json.loads((folder/'capture.json').read_text(encoding='utf-8'))
        for group in log['groups']:
            if 'mean' in group:
                group['mean'] = (Path(name)/Path(group['mean']).name).as_posix()
            for frame in group['frames']:
                frame['file'] = (Path(name)/Path(frame['file']).name).as_posix()
        return log

    intensity = phase = None
    logs = []
    for name, roles in (('intensity', ['Signal']), ('phase', ['I0', 'I120', 'I240'])):
        if not (root/name/'capture.json').is_file():
            continue
        log = capture(name)
        if not log['complete'] or [group['role'] for group in log['groups']] != roles:
            raise ValueError(f'The {name} capture is incomplete or out of order')
        frames = [_read_image(root/group['mean']) for group in log['groups']]
        if name == 'intensity':
            intensity = frames[0]
        else:
            phase = np.stack(frames)
        logs.append(log)
    metadata = logs[0]
    if len(logs) == 2:
        if (phase.shape[1:] != intensity.shape or any(logs[1].get(key) != metadata.get(key)
                for key in ('run_id', 'target_version', 'measurement_id'))):
            raise ValueError('The phase capture does not match the intensity capture')
        metadata['groups'].extend(logs[1]['groups'])
        metadata['stepped_arm'] = logs[1]['stepped_arm']
    return MeasurementData(intensity, phase, metadata['measurement_id'], metadata['run_id'],
                           metadata['target_version'], metadata)


def load_measurement(path, *, phase_paths=None, metadata=None) -> MeasurementData:
    """Read a saved measurement NPZ, a legacy capture directory, or explicit image paths.

    Legacy directories use intensity and phase offset_0/120/240 stems. Prefer
    text counts to display images when both are present. A directory or explicit
    triplet must contain all three frames in phase order. Pass acquisition IDs
    and settings in metadata for imports that lack an archive.
    """
    path = Path(path)
    if any((path/name/'capture.json').is_file() for name in ('intensity', 'phase')):
        return _load_measurement_folders(path)
    if path.is_dir():
        path = next((path/name for name in ('data.npz', 'measurement.npz') if (path/name).is_file()), path)
    if phase_paths is None and path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as bundle:
            if 'metadata' in bundle and ('intensity' in bundle or 'phase_frames' in bundle):
                recorded = json.loads(bundle['metadata'].item())
                recorded.update(metadata or {})
                return MeasurementData(bundle.get('intensity'), bundle['phase_frames'] if 'phase_frames' in bundle else None,
                                       **recorded)
    if path.is_dir():
        def locate(stem):
            """Prefer stored numeric arrays to display images for each legacy stem."""
            return next((path/(stem+ext) for ext in ('.npy', '.txt', '.bmp', '.png')
                         if (path/(stem+ext)).is_file()), None)
        if phase_paths is None:
            phase_paths = [locate(f'phase offset_{step}') for step in (0, 120, 240)]
            if not any(phase_paths):
                phase_paths = None
        path = locate('intensity')
        if path is None:
            raise ValueError('legacy directory has no signal-only intensity frame')
    intensity = _read_image(path)
    phase_frames = None
    if phase_paths is not None:
        phase_paths = tuple(phase_paths)
        if len(phase_paths) != 3 or any(p is None for p in phase_paths):
            raise ValueError('supply all three phase frames in 0°, 120°, 240° order')
        phase_frames = np.stack([_read_image(p) for p in phase_paths])
        if phase_frames.shape[1:] != intensity.shape:
            raise ValueError('signal and phase frame sizes differ')
    return MeasurementData(intensity, phase_frames, **(metadata or {}))


def save_measurement(data: MeasurementData, directory) -> Path:
    """Save raw signal, optional ordered phase frames, and provenance without rescaling."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'data.npz'
    metadata = {key: getattr(data, key) for key in ('measurement_id', 'run_id', 'target_version', 'metadata')}
    arrays = {'metadata': json.dumps(metadata, allow_nan=False)}
    if data.intensity is not None:
        arrays['intensity'] = data.intensity
    if data.phase_frames is not None:
        arrays['phase_frames'] = data.phase_frames
        raw_phase, _, _ = phasemap_3step(data.phase_frames)
        arrays['extracted_relative_phase'] = -raw_phase
    np.savez_compressed(path, **arrays)
    return path


def plot_measurement(result, *, figure=None, display_phase_offset=0., log_intensity=False):
    """Plot computed intensity, wrapped phase and phase-gradient magnitude on camera pixels.

    Return a Matplotlib Figure suitable for saving or passing to a GUI canvas.
    The display-only phase offset is in radians and can be a registered image.
    Preserve the underlying result and the raw quantitative intensity.
    """
    from matplotlib.figure import Figure
    from matplotlib.colors import LogNorm

    fig = Figure(figsize=(10, 4), layout='constrained') if figure is None else figure
    fig.clear()
    axes = fig.subplots(1, 1 if result.wrapped_phase is None else 3, squeeze=False)[0]
    positive = result.intensity[result.intensity > 0]
    norm = LogNorm(vmin=positive.min(), vmax=positive.max()) if log_intensity and positive.size else None
    panels = [('Signal intensity', result.intensity, 'viridis', {'norm': norm})]
    if result.wrapped_phase is not None:
        phase = np.angle(np.exp(1j*(result.wrapped_phase-display_phase_offset)))
        dy = np.diff(phase, axis=0, append=np.nan)
        dx = np.diff(phase, axis=1, append=np.nan)
        gradient = np.hypot(np.angle(np.exp(1j*dy)), np.angle(np.exp(1j*dx)))
        title = 'Phase (rad)'
        if result.metrics.get('curvature_subtraction', {}).get('applied'):
            title += ' · curvature subtracted'
        panels += [(title, phase, 'coolwarm', {'vmin': -np.pi, 'vmax': np.pi}),
                   ('Phase gradient (rad/px)', gradient, 'viridis', {})]
    for ax, (title, image, cmap, options) in zip(axes, panels, strict=True):
        fig.colorbar(ax.imshow(image, cmap=cmap, **options), ax=ax)
        ax.set_title(title)
        ax.set_xlabel('Column (px)')
    fits = {beam.beam_id: beam.center for beam in result.beams
            if beam.success and beam.beam_id is not None}
    if fits and result.metrics.get('layout_fit', {}).get('status') == 'fitted':
        rows, cols = zip(*fits.values())
        axes[0].scatter(cols, rows, s=9, marker='+', color='white', linewidths=.65, alpha=.65)
        # Label the ID corners so the direction is visible even for a dense array.
        row_ids, col_ids = zip(*fits)
        for key in {(r, c) for r in (min(row_ids), max(row_ids)) for c in (min(col_ids), max(col_ids))}:
            if key in fits:
                row, col = fits[key]
                axes[0].annotate(str(key), (col, row), xytext=(4, -6), textcoords='offset points',
                                 fontsize=8, color='white',
                                 bbox={'facecolor': 'black', 'edgecolor': 'none', 'alpha': .55, 'pad': 1})
    axes[0].set_ylabel('Row (px)')
    return fig


def load_measuredlist(paths, *, beam_ids=None):
    """Read selected NPZ rounds in caller order and enforce a common explicit beam ID order.

    Legacy files without IDs require beam_ids to describe their stored order.
    Return the common IDs, peak intensity matrix, and phase matrix in radians.
    """
    ids = None if beam_ids is None else np.asarray(beam_ids, dtype=int)
    if ids is not None and (ids.ndim != 2 or ids.shape[1] != 2 or len(np.unique(ids, axis=0)) != len(ids)):
        raise ValueError('measuredlist IDs must be distinct (row, col) pairs')
    intensity, phase = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as bundle:
            has_ids = 'beam_ids' in bundle
            if ids is None and not has_ids:
                raise ValueError('legacy measuredlist requires explicit beam IDs')
            saved = np.asarray(bundle['beam_ids']) if has_ids else ids
            if saved.ndim != 2 or saved.shape[1] != 2 or len(np.unique(saved, axis=0)) != len(saved):
                raise ValueError('measuredlist IDs must be distinct (row, col) pairs')
            if ids is None:
                ids = saved
            if not np.array_equal(saved, ids):
                raise ValueError('measuredlist beam IDs or their order differ across rounds')
            a, p = bundle['intensity'], bundle['phase']
            if a.shape != (len(ids),) or p.shape != a.shape:
                raise ValueError('each round requires one intensity and phase per beam ID')
            intensity.append(a)
            phase.append(p)
    if not intensity:
        raise ValueError('select at least one measuredlist round')
    return ids, np.stack(intensity), np.stack(phase)


def measuredlistTrends(paths, *, beam_ids=None) -> dict:
    """Return per-round intensity and circular phase summaries in the selected file order."""
    ids, intensity, phase = load_measuredlist(paths, beam_ids=beam_ids)
    mean = np.mean(intensity, axis=1)
    std = np.std(intensity, axis=1)
    return {'beam_ids': ids, 'intensity': intensity, 'phase': phase, 'mean_intensity': mean,
            'std_intensity': std, 'intensity_cv': np.divide(std, mean, out=np.full_like(mean, np.nan, dtype=float),
                                                           where=mean > 0),
            'phase_mean_rad': circmean(phase, axis=1, nan_policy='omit'),
            'phase_std_rad': circstd(phase, axis=1, nan_policy='omit')}


def save_report(result, directory, *, plots=True, display_phase_offset=0.) -> Path:
    """Save existing camera arrays, provenance, metrics and beam tables without repeating fits.

    measuredlist.npz contains fitted IDs, measured pixel peaks and local phase
    means in radians. Pass the selected archive paths to load_measuredlist for
    feedback, with the desired ID order supplied by the caller.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    provenance = {key: getattr(result, key) for key in ('measurement_id', 'run_id', 'target_version')}
    (directory/'metrics.json').write_text(json.dumps({**provenance, 'metrics': result.metrics},
                                                    indent=2, allow_nan=False), encoding='utf-8')
    arrays = {key: getattr(result, key) for key in ('intensity', 'wrapped_phase', 'modulation', 'valid',
                                                    'field', 'target', 'working_target')
              if getattr(result, key) is not None}
    arrays.update({f'mask_{name}': array for name, array in (result.masks or {}).items()})
    np.savez_compressed(directory/'analysis.npz', **arrays)
    ids = sorted(result.beam_stats)
    np.savez_compressed(directory/'measuredlist.npz', beam_ids=np.asarray(ids, dtype=int).reshape(-1, 2),
                        intensity=[result.beam_stats[key]['peak_intensity'] for key in ids],
                        phase=[result.beam_stats[key].get('local_phase_mean', np.nan) for key in ids])
    with (directory/'beams.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        fields = ('mean_intensity', 'feedback_phase', 'local_phase_mean', 'local_phase_std', 'peak_phase_error')
        writer.writerow(('beam_row', 'beam_col', 'row_px', 'col_px', 'waist_y_px', 'waist_x_px',
                         'peak_intensity', 'fit_amplitude', 'offset', 'fit_ok', 'fit_error', *fields))
        for beam in result.beams:
            stats = result.beam_stats.get(beam.beam_id, {})
            writer.writerow((*(beam.beam_id or (None, None)), *beam.center, *(beam.waist_px or (None, None)),
                             beam.peak_intensity, beam.amplitude, beam.offset, beam.success, beam.error,
                             *(stats.get(key) for key in fields)))
    if plots:
        plot_measurement(result, display_phase_offset=display_phase_offset).savefig(directory/'measurement.png', dpi=150)
    return directory
