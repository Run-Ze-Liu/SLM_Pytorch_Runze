"""Offline scan reconstruction and manual feedback for the next work target."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit, least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr

from slm_optimization.interfaces import CorrectionData, validate_corrections
from .phase_extraction import phasemap_3step, unwrap_phase
from .postprocessing import reference_scan_analyse


@dataclass
class ScanResult:
    """Measured scan phase, mean modulation, and optional command-subtracted residual."""

    measured_phase: np.ndarray
    modulation: np.ndarray
    valid: np.ndarray
    phase_residual: np.ndarray | None = None


def process_slm_scan(captures, grid_shape, roi, *, commanded_phase=None, min_modulation=0.) -> ScanResult:
    """Average unwrapped interferograms on the camera ROI for each SLM scan cell.

    captures maps coarse SLM (row, col) cell IDs to ordered stacks of three
    camera frames. Missing or unmodulated cells are NaN with validity False.
    Measured phase is the raw arg(Z) in radians, spatially unwrapped inside
    the ROI and arithmetically averaged, as in the legacy dataprocess path.
    commanded_phase, if supplied, is the expected reference-minus-moving
    phase in the same raw convention for each cell. Its subtraction is
    returned separately so acquisition geometry and phase sign stay explicit.
    """
    rows, cols = grid_shape
    if min(rows, cols) <= 0:
        raise ValueError('scan grid dimensions must be positive')
    phase = np.full(grid_shape, np.nan)
    modulation = np.full(grid_shape, np.nan)
    for (row, col), frames in captures.items():
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError('scan cell outside the supplied SLM grid')
        frames = np.asarray(frames)
        if frames.ndim != 3:
            raise ValueError('each scan cell must supply three 2D frames')
        wrapped, amplitude, valid = phasemap_3step(frames[(slice(None), *roi)], min_modulation=min_modulation)
        if valid.any():
            phase[row, col] = np.nanmean(unwrap_phase(wrapped, valid))
            modulation[row, col] = np.mean(amplitude[valid])
    valid = np.isfinite(phase)
    residual = None
    if commanded_phase is not None:
        commanded = np.asarray(commanded_phase, dtype=float)
        if commanded.shape != phase.shape or not np.all(np.isfinite(commanded[valid])):
            raise ValueError('commanded phase must cover every valid scan cell')
        residual = np.where(valid, phase-np.where(valid, commanded, 0.), np.nan)
    return ScanResult(phase, modulation, valid, residual)


def reference_scan_from_data(captures, center, *, radius=100, sigma=10., min_modulation=0.):
    """Stitch reference-scan phase patches in acquisition order on the camera grid.

    Each capture is an ordered triplet; use Z/3 for modulation as in the offline
    reference scan. Locate the moved beam from the sum of the frames after
    excluding the fixed reference ROI, then use the legacy Gaussian-smoothed
    phase at the fixed reference center as the phase origin. Later valid
    samples overwrite earlier samples in overlaps. Return the raw-convention
    wrapped mosaic and, per capture, the local plane slope and fit R².
    """
    mosaic = None
    fits = []
    for frames in captures:
        wrapped, _, valid = phasemap_3step(frames, normalization=3., min_modulation=min_modulation)
        if mosaic is None:
            mosaic = np.full(wrapped.shape, np.nan)
        if wrapped.shape != mosaic.shape or not valid[center]:
            raise ValueError('reference captures must align and have a valid fixed center')
        summed = np.sum(frames, axis=0, dtype=float)
        # Exclude the fixed beam before smoothing, as in the original reference-scan script.
        fixed = tuple(slice(max(0, c-2*radius), min(n, c+2*radius)) for c, n in zip(center, summed.shape))
        summed[fixed] = 0
        moved, patch = reference_scan_analyse(
            gaussian_filter(summed, sigma, mode='mirror'), radius=radius, excluded_center=center)
        good = valid[patch]
        weights = gaussian_filter(valid.astype(float), sigma, mode='mirror')
        origin = gaussian_filter(np.where(valid, wrapped, 0.), sigma, mode='mirror')[center]/weights[center]
        patch_phase = np.mod(wrapped[patch]-origin, 2*np.pi)
        destination = mosaic[patch]
        destination[good] = patch_phase[good]
        yy, xx = np.indices(good.shape)
        values = patch_phase[good]
        slope = r_squared = None
        if len(values) >= 3:
            design = np.column_stack((yy[good], xx[good], np.ones(len(values))))
            params, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
            if rank == 3:
                error = np.sum((values-design@params)**2)
                variance = np.sum((values-values.mean())**2)
                slope = tuple(map(float, params[:2]))
                r_squared = float(1-error/variance) if variance else None
        fits.append({'center': moved, 'slope_rad_per_px': slope, 'r_squared': r_squared})
    if mosaic is None:
        raise ValueError('at least one reference capture is required')
    return mosaic, fits


def reference_scan_patches(captures, centers, radius, min_modulation, *, probe_phase=None):
    """Extract weighted interference phasors on registered camera windows."""
    patches = []
    shape = None
    for index, (frames, center) in enumerate(zip(captures, centers, strict=True)):
        if frames.ndim != 3 or frames.shape[0] != 3:
            raise ValueError('Each scan point must contain a camera triplet')
        if shape is None:
            shape = frames.shape[1:]
            expected_probe_shapes = (shape, (len(centers), *shape))
            if probe_phase is not None and probe_phase.shape not in expected_probe_shapes:
                raise ValueError('Probe phase must match the camera frame or contain one map per scan point')
        if frames.shape[1:] != shape:
            raise ValueError('All scan points must use one camera raster')
        bounds = tuple(slice(max(0, int(np.floor(c-radius))), min(n, int(np.ceil(c+radius))))
                       for c, n in zip(center, shape))
        if any(s.stop <= s.start for s in bounds):
            raise ValueError(f'Registered scan point {index+1} lies outside the camera frame')
        local_phase, modulation, local_valid = phasemap_3step(
            frames[(slice(None), *bounds)], normalization=3., min_modulation=min_modulation)
        if probe_phase is not None:
            probe = (probe_phase if probe_phase.ndim == 2 else probe_phase[index])[bounds]
            local_valid = local_valid & np.isfinite(probe)
            local_phase = local_phase + probe
        phasor = np.exp(1j*np.where(local_valid, local_phase, 0.))
        weight = np.where(local_valid, modulation, 0.)
        patches.append((bounds, phasor, weight))
    if shape is None:
        raise ValueError('At least one reference capture is required')
    return shape, patches


def stitch_scan_patches(shape, patches, *, min_overlap=8, min_coherence=.5):
    """Align connected patches with circular overlap offsets and modulation-weighted averaging."""
    neighbors = [[] for _ in patches]
    edges = []
    for i, (left, z_i, w_i) in enumerate(patches):
        for j in range(i):
            right, z_j, w_j = patches[j]
            lo = [max(a.start, b.start) for a, b in zip(left, right)]
            hi = [min(a.stop, b.stop) for a, b in zip(left, right)]
            if any(a >= b for a, b in zip(lo, hi)):
                continue
            first, second = (
                tuple(slice(a-s.start, b-s.start) for a, b, s in zip(lo, hi, bounds))
                for bounds in (left, right)
            )
            w = np.minimum(w_i[first], w_j[second])
            if np.count_nonzero(w) < min_overlap:
                continue
            z = np.sum(w*z_i[first]*z_j[second].conj())
            coherence = abs(z) / np.sum(w)
            if coherence < min_coherence:
                continue
            angle = float(np.angle(z))
            neighbors[i].append((j, -angle))
            neighbors[j].append((i, angle))
            edges.append((i, j, angle, float(coherence), float(np.sqrt(w.sum()))))

    offsets = np.zeros(len(patches))
    components = np.full(len(patches), -1, dtype=int)
    anchors = []
    for first, (_, _, weight) in enumerate(patches):
        if components[first] >= 0 or not weight.any():
            continue
        component = len(anchors)
        anchors.append(first)
        components[first] = component
        queue = [first]
        for i in queue:
            for j, delta in neighbors[i]:
                if components[j] == -1:
                    components[j] = component
                    offsets[j] = offsets[i] + delta
                    queue.append(j)
    if edges:
        i, j, angle, _, weight = np.asarray(edges).T
        i, j = i.astype(int), j.astype(int)
        residual = np.angle(np.exp(1j*(angle - offsets[i] + offsets[j])))
        n = len(edges)
        indices = np.arange(n)
        design = coo_matrix((np.r_[weight, -weight, np.ones(len(anchors))],
                             (np.r_[indices, indices, n+np.arange(len(anchors))], np.r_[i, j, anchors])),
                            shape=(n+len(anchors), len(patches))).tocsr()
        offsets += lsqr(design, np.r_[weight*residual, np.zeros(len(anchors))])[0]

    mosaic = np.full(shape, np.nan)
    total = np.zeros(shape)
    component_map = np.full(shape, -1, dtype=np.int32)
    for component in range(len(anchors)):
        merged = np.zeros(shape, dtype=np.complex128)
        support = np.zeros(shape)
        for idx in np.flatnonzero(components == component):
            bounds, z, w = patches[idx]
            merged[bounds] += w*z*np.exp(-1j*offsets[idx])
            support[bounds] += w
        valid = (support > total) & (abs(merged) > np.finfo(float).eps*support)
        mosaic[valid] = np.angle(merged[valid])
        total[valid] = support[valid]
        component_map[valid] = component
    edge_data = [[i, j, coherence, float(np.angle(np.exp(1j*(angle-offsets[i]+offsets[j]))))]
                 for i, j, angle, coherence, _ in edges]
    return mosaic, total, component_map, edge_data


def fit_scan_curvature(phase, weight, camera_to_fft, fft_shape, *, roi=None):
    """Fit a circular quadratic phase and retain the full second-order fit as diagnostics."""
    valid = np.isfinite(phase) & (weight > 0)
    if roi is not None:
        fit_mask = np.zeros(phase.shape, dtype=bool)
        fit_mask[roi] = True
        valid &= fit_mask
    q = np.asarray(camera_to_fft, dtype=float)
    if q.shape != (2, 3) or not np.all(np.isfinite(q)) or np.linalg.matrix_rank(q[:, :2]) != 2:
        raise ValueError('Camera-to-FFT registration must be an invertible 2×3 affine map')
    yy, xx = np.nonzero(valid)
    if len(yy) < 6:
        raise ValueError('Too few valid scan pixels for a quadratic fit')
    sample = slice(None, None, max(1, len(yy)//50000))
    y, x = (q[:, :2] @ np.vstack((yy, xx)) + q[:, 2, None]) / np.asarray(fft_shape)[:, None]
    full = np.column_stack((np.ones(x.size), y, x, y*y, x*y, x*x))
    circular = np.column_stack((full[:, :3], full[:, 3]+full[:, 5]))
    unwrapped = unwrap_phase(phase, valid)[valid]
    w = np.sqrt(weight[valid][sample] / weight[valid].max())
    measured = phase[valid][sample]

    def fit(design):
        matrix = design[sample]
        weighted = matrix*w[:, None]
        initial, _, rank, _ = np.linalg.lstsq(weighted, w*unwrapped[sample], rcond=None)
        if rank < matrix.shape[1]:
            raise ValueError('Valid scan pixels do not constrain the quadratic fit')
        return least_squares(lambda c: 2*w*np.sin((matrix @ c-measured)/2), initial, loss='soft_l1').x

    coeffs = fit(full)
    constrained = fit(circular)
    quadratic = np.full(phase.shape, np.nan)
    residual = np.full(phase.shape, np.nan)
    quadratic[valid] = circular[:, -1]*constrained[-1]
    error = np.angle(np.exp(1j*(phase[valid]-circular @ constrained)))
    residual[valid] = np.angle(np.exp(1j*(phase[valid]-quadratic[valid])))
    return {'quadratic': quadratic, 'residual': residual, 'phase_coefficient': float(constrained[-1]),
            'quadratic_coefficients': coeffs[-3:].tolist(),
            'rms_rad': float(np.sqrt(np.average(error**2, weights=weight[valid])))}


def ref_curvefit1D(coordinates, phase, *, p0=None):
    """Fit the legacy linear reference phase model a*(x-center)+offset.

    Linear center and offset are redundant; retain the historical model for
    numerical comparison and interpret the slope and intercept together.
    """
    return curve_fit(lambda x, a, center, offset: a*(x-center)+offset,
                     coordinates, phase, p0=p0)


def ref_curvefit2D(phase, valid, *, p0=None):
    """Unwrap an explicit camera ROI and fit legacy quadratic profiles along row and column.

    Compute each profile from the mean of valid pixels across the other axis.
    Return row and column (parameters, covariance) for a*(x-center)^2+offset.
    """
    unwrapped = unwrap_phase(phase, valid)
    result = []
    for axis in (0, 1):
        count = np.isfinite(unwrapped).sum(axis=1-axis)
        keep = count > 0
        profile = np.nansum(unwrapped, axis=1-axis)[keep]/count[keep]
        result.append(curve_fit(lambda x, a, center, offset: a*(x-center)**2+offset,
                                np.flatnonzero(keep), profile, p0=p0))
    return tuple(result)


def fit_semicircle(coordinates, phase, *, p0):
    """Fit the lower semicircle reference model with an explicit (x0,y0,r) initial guess."""
    x = np.asarray(coordinates, dtype=float)
    if x.ndim != 1 or len(x) < 3 or np.ptp(x) <= 0:
        raise ValueError('semicircle needs at least three samples over a positive span')
    def lower(x, x0, y0, radius):
        """Evaluate the legacy lower semicircle."""
        return y0-np.sqrt(radius**2-(x-x0)**2)
    x0, y0, radius = p0
    if radius <= np.max(abs(x-x0)) or not np.all(np.isfinite([x0, y0, radius])):
        raise ValueError('initial semicircle must cover the full sampled interval')
    with np.errstate(invalid='ignore'):
        params, _ = curve_fit(lower, x, phase, p0=p0)
        fitted = lower(x, *params)
    if not np.isfinite(fitted).all():
        raise ValueError('fitted semicircle does not cover the sampled interval')
    return fitted, params


def _positive(values, *, ndim, label):
    """Validate inputs to multiplicative intensity feedback."""
    values = np.asarray(values, dtype=float)
    if values.ndim != ndim or not values.size or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f'{label} must contain positive finite values')
    return values


def calibrate_target(result, beam_ids, *, previous_amplitude, previous_phase, target_phase,
                     reference_id, expected_run_id, expected_target_version,
                     target_amplitude=None) -> CorrectionData:
    """Build the next target's correction vectors from one matching camera analysis.

    beam_ids is the explicit optimization order; all requested beams must have
    valid fits and a feedback-phase measurement. Keep the legacy amplitude rule
    old amplitude divided by fitted-center window mean, normalized by its mean.
    For a nonuniform target, multiply by the desired relative intensity
    (target_amplitude squared) before normalizing.
    For phase, align measured and desired phases to the same reference beam.
    Because the signal was stepped, analysis already converts raw arg(Z) to the
    signal phase; subtract its wrapped error from the previous correction.
    target_phase is the fixed desired phase in radians, including any intrinsic
    mode phase at the measured points. No optimization or device I/O is invoked.
    """
    if (not expected_run_id or not expected_target_version or result.run_id != expected_run_id
            or result.target_version != expected_target_version):
        raise ValueError('measurement does not match the current run and target version')
    ids = tuple(beam_ids)
    if len(ids) != len(set(ids)) or reference_id not in ids:
        raise ValueError('feedback requires distinct beam IDs and one of them as reference')
    try:
        stats = [result.beam_stats[key] for key in ids]
        intensities = _positive([s['mean_intensity'] for s in stats], ndim=1, label='local mean intensities')
        measured = np.array([s['feedback_phase'] for s in stats])
    except KeyError as error:
        raise ValueError('missing beam or valid phase for target feedback') from error
    old_amp = _positive(previous_amplitude, ndim=1, label='previous amplitudes')
    previous, desired = np.asarray(previous_phase, dtype=float), np.asarray(target_phase, dtype=float)
    if any(v.shape != (len(ids),) or not np.isfinite(v).all() for v in (old_amp, previous, desired, measured)):
        raise ValueError('feedback vectors must contain one finite value per beam ID')
    updated = old_amp/intensities
    if target_amplitude is not None:
        amplitude = _positive(target_amplitude, ndim=1, label='desired amplitudes')
        if amplitude.shape != updated.shape:
            raise ValueError('desired amplitudes must contain one value per beam ID')
        updated *= (amplitude/amplitude.max())**2
    error = measured-desired
    error = np.angle(np.exp(1j*(error-error[ids.index(reference_id)])))
    return CorrectionData(spot_amplitude=updated/updated.mean(),
                          spot_phase=np.mod(previous-error, 2*np.pi))


def measuredlist_feedback(peak_intensities, previous_amplitude) -> np.ndarray:
    """Apply the legacy inverse fourth-root update to explicitly selected, ID-aligned rounds.

    peak_intensities has shape (rounds, beams); each round is divided by its
    own mean before multiplying the fourth roots. Normalize the updated
    amplitudes by their maximum, exactly as in ArrayModulator_v1.
    """
    peaks = _positive(peak_intensities, ndim=2, label='peak intensities')
    old = _positive(previous_amplitude, ndim=1, label='previous amplitudes')
    if peaks.shape[1] != len(old):
        raise ValueError('intensity and amplitude beam orders must match')
    relative = peaks/peaks.mean(axis=1, keepdims=True)
    updated = old/np.prod(relative**.25, axis=0)
    return updated/updated.max()


def build_corrections(config, *, beam_ids=None, measured_ids=None, spot_amplitude=None,
                      spot_phase=None, **planes) -> CorrectionData:
    """Reorder feedback by explicit IDs and validate corrections in the existing optimizer contract.

    All phases are radians. Pass a validated full hardware-sized SLM correction
    as slm_phase. Scan residuals need the experiment's mapping to hardware
    pixels before being supplied to this function.
    """
    if (beam_ids is None) != (measured_ids is None):
        raise ValueError('supply both requested and measured beam ID orders')
    if beam_ids is not None:
        expected, measured = tuple(beam_ids), tuple(measured_ids)
        if set(expected) != set(measured) or len(set(expected)) != len(expected) or len(measured) != len(expected):
            raise ValueError('beam ID orders must cover the same distinct beams')
        lookup = {key: i for i, key in enumerate(measured)}
        order = [lookup[key] for key in expected]
        for value in (spot_amplitude, spot_phase):
            if value is not None and np.shape(value) != (len(measured),):
                raise ValueError('spot corrections must match the supplied beam IDs')
        spot_amplitude = None if spot_amplitude is None else np.asarray(spot_amplitude)[order]
        spot_phase = None if spot_phase is None else np.asarray(spot_phase)[order]
    data = CorrectionData(spot_amplitude=spot_amplitude, spot_phase=spot_phase, **planes)
    validate_corrections(data, config)
    return data
