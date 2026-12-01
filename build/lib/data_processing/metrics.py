"""Quantitative camera evaluation on registered arrays in linear intensity units."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import find_peaks
from scipy.stats import circmean, circstd


def _ratio(numerator, denominator):
    """Use None for a ratio with no positive reference power."""
    return float(numerator/denominator) if denominator > 0 else None


def compute_metrics(intensity, *, field=None, target=None, valid=None, masks=None,
                    beam_stats=None, expected_ids=()) -> dict:
    """Compute beam uniformity, camera power fractions and regional field fidelity.

    The fixed target and measurement must share a registered camera grid. Masks
    are explicit weights in [0,1]; use a separate name for each experimental
    mask definition. Camera power fractions use linear signal before phase
    masking. Fidelity uses common valid support. RMS follows the legacy
    full-image denominator after region masking, unit-power normalization,
    and global phase alignment. Phase RMS uses the wrapped phase difference.
    """
    intensity = np.asarray(intensity, dtype=float)
    if intensity.ndim != 2 or not np.all(np.isfinite(intensity) & (intensity >= 0)):
        raise ValueError('intensity must be a finite nonnegative 2D image')
    stats = tuple((beam_stats or {}).values())
    peaks = np.asarray([s['peak_intensity'] for s in stats])
    local = [s['local_phase_std'] for s in stats if 'local_phase_std' in s]
    means = [s['local_phase_mean'] for s in stats if 'local_phase_mean' in s]
    phase_errors = np.asarray([s['peak_phase_error'] for s in stats if 'peak_phase_error' in s])
    residual = np.angle(np.exp(1j*(phase_errors-circmean(phase_errors)))) if phase_errors.size else phase_errors
    out = {'valid_beam_count': len(stats), 'expected_beam_count': len(expected_ids),
           'peak_intensity_cv': _ratio(peaks.std(), peaks.mean()) if len(peaks) else None,
           'mean_local_phase_std_rad': float(np.mean(local)) if local else None,
           'between_beam_phase_std_rad': float(circstd(means)) if means else None,
           'beam_phase_rms_rad': float(np.sqrt(np.mean(residual**2))) if residual.size else None}
    field = None if field is None else np.asarray(field)
    target = None if target is None else np.asarray(target)
    valid = np.ones_like(intensity, bool) if valid is None else np.asarray(valid, dtype=bool)
    if any(value is not None and value.shape != intensity.shape for value in (field, target, valid)):
        raise ValueError('registered intensity, field, validity, and target must share a shape')
    regions = {'full': np.ones_like(intensity)} if masks is None else masks
    total = intensity.sum()
    for name, mask in regions.items():
        weight = np.asarray(mask, dtype=float)
        if weight.shape != intensity.shape or not np.all((weight >= 0) & (weight <= 1)):
            raise ValueError(f'{name} must be a matching weight image in [0,1]')
        out[f'power_{name}'] = _ratio(np.sum(intensity*weight), total)
        if field is None or target is None:
            continue
        support = valid & (weight > 0)
        a, b = field[support], target[support]
        if not np.all(np.isfinite(a) & np.isfinite(b)):
            raise ValueError('fields must be finite on the common support')
        root = np.sqrt(weight[support])
        a, b = a*root, b*root
        norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
        if not norm_a or not norm_b:
            out[f'fidelity_{name}'] = None
            out[f'field_rms_full_grid_{name}'] = None
            out[f'amplitude_rms_full_grid_{name}'] = None
            out[f'phase_rms_full_grid_rad_{name}'] = None
            continue
        a, b = a/norm_a, b/norm_b
        overlap = np.vdot(a, b)
        b *= np.exp(-1j*np.angle(overlap))
        out[f'fidelity_{name}'] = float(abs(overlap)**2)
        out[f'field_rms_full_grid_{name}'] = float(np.sqrt(np.sum(abs(a-b)**2)/intensity.size))
        out[f'amplitude_rms_full_grid_{name}'] = float(np.sqrt(np.sum((abs(a)-abs(b))**2)/intensity.size))
        phase_error = np.angle(np.exp(1j*(np.angle(a)-np.angle(b))))
        out[f'phase_rms_full_grid_rad_{name}'] = float(np.sqrt(np.sum(phase_error**2)/intensity.size))
    return out


def background_efficiency(image, background, roi, *, exposure_factor=1.):
    """Subtract mean background, clip negative counts, and divide ROI power by frame power."""
    signal = (np.asarray(image, dtype=float)-np.mean(background)*exposure_factor).clip(min=0)
    return _ratio(signal[roi].sum(), signal.sum())


def comparative_efficiency(image, reference, roi, reference_roi, *, exposure_factor=1.):
    """Compare diffraction and single-beam ROI power, with caller-supplied matched ROIs."""
    return _ratio(np.sum(np.asarray(image)[roi]), np.sum(np.asarray(reference)[reference_roi])*exposure_factor)


def efficiency_from_exposure_time(image, reference, background, reference_background, *,
                                  exposure_time, reference_exposure_time):
    """Compare background-subtracted counts per unit exposure to the reference counts rate."""
    if not np.all(np.isfinite([exposure_time, reference_exposure_time])) or min(
            exposure_time, reference_exposure_time) <= 0:
        raise ValueError('exposures must be positive and finite')
    return _ratio((np.sum(image, dtype=float)-np.sum(background, dtype=float))/exposure_time,
                  (np.sum(reference, dtype=float)-np.sum(reference_background, dtype=float))/reference_exposure_time)


def crosstalk_calc(intensity, centers, grid_shape) -> dict:
    """Bilinearly sample the midpoints of valid horizontal and vertical grid edges.

    centers maps target (row_id, col_id) to fitted camera (row, col) pixels.
    Normalize by the whole linear intensity image's peak. Each direct edge is
    visited once; missing or invalid centers reduce the valid edge count.
    """
    image = np.asarray(intensity, dtype=float)
    if image.ndim != 2 or not image.size or not np.all(np.isfinite(image) & (image >= 0)):
        raise ValueError('crosstalk requires finite nonnegative linear intensity')
    rows, cols = grid_shape
    if min(rows, cols) < 1:
        raise ValueError('grid dimensions must be positive')
    points = {}
    for key, point in centers.items():
        if point is None:
            continue
        point = np.asarray(point, dtype=float)
        if (point.shape == (2,) and np.all(np.isfinite(point) & (point >= 0)
                                          & (point <= np.asarray(image.shape)-1))):
            points[key] = point
    peak = image.max()
    edges = []
    for r in range(rows):
        for c in range(cols):
            for name, other in [('row', (r, c+1)), ('col', (r+1, c))]:
                if other[0] < rows and other[1] < cols and (r, c) in points and other in points:
                    middle = (points[r, c]+points[other])/2
                    value = map_coordinates(image, middle[:, None], order=1, prefilter=False)[0]
                    edges.append({'beam_ids': ((r, c), other), 'direction': name,
                                  'midpoint': tuple(map(float, middle)), 'intensity': _ratio(value, peak)})
    values = [edge for edge in edges if edge['intensity'] is not None]
    by_axis = {axis: [e['intensity'] for e in values if e['direction'] == axis] for axis in ('row', 'col')}
    return {'edges': edges, 'valid_edge_count': len(values),
            'expected_edge_count': rows*(cols-1)+(rows-1)*cols,
            'mean': float(np.mean([e['intensity'] for e in values])) if values else None,
            **{f'{axis}_mean': float(np.mean(v)) if v else None for axis, v in by_axis.items()}}


def analyze_scaled_midpoints(row_data, *, pixel_scale, distance_um, prominence=.05):
    """Find peaks on a log10 profile, then sample integer midpoints on the linear profile."""
    profile = np.asarray(row_data, dtype=float)
    if profile.ndim != 1 or not np.all(np.isfinite(profile) & (profile > 0)):
        raise ValueError('logarithmic peak detection requires a positive linear profile')
    if not np.all(np.isfinite([pixel_scale, distance_um])) or min(pixel_scale, distance_um) <= 0:
        raise ValueError('physical scales must be positive and finite')
    peaks, _ = find_peaks(np.log10(profile), distance=int(np.ceil(distance_um/pixel_scale)),
                          prominence=prominence)
    if len(peaks) < 2:
        raise ValueError('at least two peaks are required')
    middle = (peaks[1:]+peaks[:-1])//2
    return float(np.mean(profile[middle])), middle*pixel_scale


def waist_and_spacing(beams, grid_shape) -> dict:
    """Summarize fitted 1/e² radii and direct neighbor spacings in camera pixels."""
    beams = [beam for beam in beams if beam.success and beam.beam_id is not None]
    rows, cols = grid_shape
    centers = {b.beam_id: np.asarray(b.center) for b in beams
               if 0 <= b.beam_id[0] < rows and 0 <= b.beam_id[1] < cols}
    result = {'waist_mean_px': np.mean([b.waist_px for b in beams], axis=0).tolist() if beams else None,
              'waist_std_px': np.std([b.waist_px for b in beams], axis=0).tolist() if beams else None,
              'expected_edge_count': rows*(cols-1)+(rows-1)*cols}
    for axis, step in [('row', (0, 1)), ('col', (1, 0))]:
        values = [float(np.linalg.norm(p-centers[r+step[0], c+step[1]]))
                  for (r, c), p in centers.items() if (r+step[0], c+step[1]) in centers]
        result[f'{axis}_spacing_mean_px'] = float(np.mean(values)) if values else None
        result[f'{axis}_spacing_std_px'] = float(np.std(values)) if values else None
    return result
