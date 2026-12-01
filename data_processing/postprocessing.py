"""Camera preprocessing, exposure merging, and two-dimensional beam fitting."""
import warnings

import numpy as np
from scipy import ndimage
from scipy.optimize import OptimizeWarning, curve_fit, linear_sum_assignment
from scipy.stats import circmean, circstd
from skimage.filters import threshold_local

from .metrics import compute_metrics, crosstalk_calc, waist_and_spacing
from .models import AnalysisResult, BeamFit, MeasurementData, ProcessingConfig
from .phase_extraction import phasemap_3step, reconstruct_field, unwrap_phase


def preprocess_image(image, *, background=0., roi=None, sigma=0.) -> np.ndarray:
    """Subtract a scalar or same-grid background, crop, and optionally smooth in camera pixels.

    Preserve linear intensity units. Sigma zero preserves the unsmoothed offline
    path. For sigma=1 the mirror boundary and four-sigma kernel match the old GUI.
    Cropping uses half-open row/column slices after any caller-side registration.
    """
    image = np.asarray(image, dtype=float)
    background = np.asarray(background, dtype=float)
    if (image.ndim != 2 or not image.size or background.shape not in ((), image.shape)
            or not np.isfinite(sigma) or sigma < 0):
        raise ValueError('expected a 2D frame, matching background, and nonnegative sigma')
    image = image-background
    if roi is not None:
        image = image[roi]
    if not image.size or not np.isfinite(image).all():
        raise ValueError('processed camera frame must be finite and nonempty')
    return ndimage.gaussian_filter(image, sigma, mode='mirror') if sigma else image


def calculate_average_image(images, *, quantize=False) -> np.ndarray:
    """Average same-sized repeat frames in float; optionally truncate to legacy uint8 counts."""
    images = np.asarray(images, dtype=float)
    if images.ndim != 3 or not images.size or not np.isfinite(images).all():
        raise ValueError('images must be a nonempty stack of finite 2D frames')
    average = images.mean(axis=0)
    if quantize and np.any((average < 0) | (average > 255)):
        raise ValueError('uint8 average requires values from 0 to 255')
    return average.astype(np.uint8) if quantize else average


def _hdr(images, exposure_times, *, epsilon):
    """Merge 8-bit camera counts using the legacy triangular exposure weights."""
    times = np.asarray(exposure_times, dtype=float)
    if times.ndim != 1 or not len(times) or not np.all(np.isfinite(times) & (times > 0)):
        raise ValueError('exposure times must be positive and finite')
    numerator = denominator = None
    for image, time in zip(images, times, strict=True):
        frame = np.asarray(image, dtype=np.float32)
        if frame.ndim != 2 or not frame.size or not np.all((frame >= 0) & (frame <= 255)):
            raise ValueError('HDR expects 2D frames with values from 0 to 255')
        if numerator is None:
            numerator = np.zeros_like(frame)
            denominator = np.zeros_like(frame)
        if frame.shape != numerator.shape:
            raise ValueError('HDR frame shapes must match')
        weight = np.minimum(frame, 255-frame)+epsilon
        numerator += weight*(frame/time)
        denominator += weight
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def create_linear_hdr_intensity(images, exposure_times):
    """Return peak-normalized linear float32 HDR and raw exposure-normalized intensity."""
    raw = _hdr(images, exposure_times, epsilon=1e-5)
    return raw/raw.max() if raw.max() else raw.copy(), raw


def create_log_hdr_intensity(images, exposure_times):
    """Return the legacy min-max uint8 log display and raw linear HDR."""
    raw = _hdr(images, exposure_times, epsilon=1e-5)
    display = np.log(raw+1e-6)
    span = np.ptp(display)
    display = (display-display.min())/span*255 if span else np.zeros_like(display)
    return display.astype(np.uint8), raw


def create_hdr_intensity_10e5(images, exposure_times, min_floor=1e-5):
    """Peak-normalize linear HDR with 0/255 samples excluded, then apply the requested floor."""
    if not 0 < min_floor <= 1:
        raise ValueError('HDR floor must lie in (0, 1]')
    raw = _hdr(images, exposure_times, epsilon=0.)
    return (raw/raw.max() if raw.max() else raw).clip(min_floor, 1.)


def segment_beam_array(image, *, block_size=61, offset=-.02, min_global_rel_thresh=.05,
                       border_margin_px=0, expected_centers=(), recovery_radius=None,
                       rel_threshold_per_spot=.15):
    """Segment a linear camera image using the legacy adaptive threshold and opening.

    The image is peak-normalized for segmentation only. Optionally retry a local
    threshold at expected camera centers that have no nearby component. Supply
    the matching radius in camera pixels and omit setup-specific border cuts by
    leaving border_margin_px at zero. Return mask, labels, and component count.
    """
    image = preprocess_image(image).clip(min=0)
    if block_size < 3 or block_size % 2 == 0 or border_margin_px < 0:
        raise ValueError('block_size must be odd and at least three, and border margin nonnegative')
    if image.max() == 0:
        return np.zeros_like(image, dtype=bool), np.zeros_like(image, dtype=int), 0
    image /= image.max()
    mask = (image > threshold_local(image, block_size, offset=offset)) & (image > min_global_rel_thresh)
    if border_margin_px:
        m = border_margin_px
        mask[:m] = mask[-m:] = False
        mask[:, :m] = mask[:, -m:] = False
    mask = ndimage.binary_opening(mask, iterations=2)
    labels, count = ndimage.label(mask)
    if recovery_radius is None or not len(expected_centers):
        return mask, labels, count
    if not np.isfinite(recovery_radius) or recovery_radius <= 0:
        raise ValueError('recovery radius must be positive and finite')
    ids = np.arange(1, count+1)
    centers = np.asarray(ndimage.center_of_mass(mask, labels, ids)).reshape(-1, 2)
    radius = max(2, int(np.ceil(recovery_radius)))
    for center in expected_centers:
        if np.any(np.linalg.norm(centers-center, axis=1) <= recovery_radius):
            continue
        region = _center_window(center, radius, image.shape)
        patch = image[region]
        if patch.size:
            size = min(block_size, min(patch.shape) | 1)
            retry = (patch > threshold_local(patch, size, offset=offset-.05))
            mask[region] |= ndimage.binary_opening(retry & (patch > rel_threshold_per_spot*.35))
    if border_margin_px:
        mask[:m] = mask[-m:] = False
        mask[:, :m] = mask[:, -m:] = False
    labels, count = ndimage.label(mask)
    return mask, labels, count


def tem00_model(coords, amp, x0, y0, wx, wy, offset):
    """Legacy elliptical Gaussian intensity, with 1/e² radii wx and wy."""
    x, y = coords
    return amp*np.exp(-2*((x-x0)**2/wx**2+(y-y0)**2/wy**2))+offset


def tem01_model(coords, amp, x0, y0, wx, wy, offset):
    """Legacy horizontal two-lobe intensity model for a joint TEM01 ROI."""
    x, _ = coords
    return (x-x0)**2*tem00_model(coords, amp, x0, y0, wx, wy, 0.)+offset


def _center_window(center, radius, shape):
    """Return a clipped square window around the nearest integer camera pixel."""
    return tuple(slice(max(0, min(n, round(c)-radius)), max(0, min(n, round(c)+radius)))
                 for c, n in zip(center, shape))


def analyze_beams(image, *, expected_centers=None, match_radius=None,
                  segmentation=None, joint_tem01=False) -> list[BeamFit]:
    """Fit each connected component's full bounding box with the legacy curve_fit.

    Gaussian initial widths are (wx, wy)=(3, 6) pixels, with maxfev=1000.
    The default fits individual lobes as TEM00, as in the active offline path.
    Enable joint_tem01 only for images whose components contain both lobes.
    Expected centers must already be registered to this camera image. Use a
    one-to-one distance match with the supplied pixel radius to assign stable IDs.
    Extra detections and failed fits remain visible; failed fits have no widths.
    """
    image = preprocess_image(image)
    expected_centers = expected_centers or {}
    if expected_centers and (match_radius is None or not np.isfinite(match_radius) or match_radius <= 0):
        raise ValueError('expected centers require a positive match radius')
    points = np.asarray(list(expected_centers.values()), dtype=float).reshape(-1, 2)
    if not np.all(np.isfinite(points) & (points >= 0) & (points < np.asarray(image.shape))):
        raise ValueError('expected centers must lie on the processed camera grid')
    settings = dict(segmentation or {})
    settings.setdefault('recovery_radius', match_radius)
    _, labels, _ = segment_beam_array(image, expected_centers=points, **settings)
    results = []
    model = tem01_model if joint_tem01 else tem00_model
    for box in ndimage.find_objects(labels):
        roi = image[box]
        y, x = np.mgrid[box[0].start:box[0].stop, box[1].start:box[1].stop]
        center = tuple((s.start+s.stop)/2 for s in box)
        peak = float(roi.max())
        p0 = (peak, center[1], center[0], 3., 6., 0.)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', OptimizeWarning)
                amp, cx, cy, wx, wy, offset = curve_fit(
                    model, (x.ravel(), y.ravel()), roi.ravel(), p0=p0, maxfev=1000)[0]
            if (not np.isfinite([amp, cx, cy, wx, wy, offset]).all() or amp <= 0
                    or min(abs(wx), abs(wy)) <= 0
                    or not all(s.start <= c < s.stop for s, c in zip(box, (cy, cx)))):
                raise ValueError('fit parameters outside the component')
        except (ValueError, RuntimeError, TypeError) as error:
            results.append(BeamFit(None, center, None, None, peak, None, box, False, str(error)))
        else:
            results.append(BeamFit(None, (float(cy), float(cx)), (abs(float(wy)), abs(float(wx))),
                                   float(amp), peak, float(offset), box, True))
    return _assign_beam_ids(results, expected_centers, match_radius)


def _assign_beam_ids(beams, expected_centers, match_radius):
    """Match fitted peaks to predicted centers without fitting the images twice."""
    if not expected_centers or not beams:
        return beams
    points = np.asarray(list(expected_centers.values()))
    detected = np.asarray([beam.center for beam in beams])
    distances = np.linalg.norm(points[:, None]-detected, axis=2)
    penalty = (len(points)+1)*match_radius
    failed = np.asarray([not beam.success for beam in beams])
    cost = np.where(distances <= match_radius, distances+penalty*failed, 3*penalty)
    ids = list(expected_centers)
    for target, detection in zip(*linear_sum_assignment(
            np.column_stack((cost, np.full((len(points), len(points)), 2*penalty))))):
        if detection < len(beams) and distances[target, detection] <= match_radius:
            beams[detection].beam_id = ids[target]
    return beams


def group_and_average_lobes(beams, lobe_to_beam):
    """Group successful fitted lobes with an explicit ID map and average their geometry."""
    groups = {}
    for lobe in beams:
        if lobe.success and lobe.beam_id in lobe_to_beam:
            groups.setdefault(lobe_to_beam[lobe.beam_id], []).append(lobe)
    return {key: {'center': np.mean([l.center for l in group], axis=0),
                  'waist_px': np.mean([l.waist_px for l in group], axis=0),
                  'lobes': group} for key, group in groups.items()}


def reference_scan_analyse(image, *, radius=100, excluded_center=None):
    """Locate the brightest reference-beam pixel and a clipped square camera ROI."""
    image = preprocess_image(image)
    if radius <= 0:
        raise ValueError('radius must be positive')
    if excluded_center is not None:
        image[_center_window(excluded_center, radius, image.shape)] = -np.inf
    if not np.any(image > 0):
        raise ValueError('no positive reference signal outside the excluded region')
    center = np.unravel_index(image.argmax(), image.shape)
    return center, _center_window(center, radius, image.shape)


def analyze_measurement(data: MeasurementData, config: ProcessingConfig, target=None, *,
                        working_target=None, masks=None, background=0.,
                        reference_phase=None, phase_offset=None, fitted_beams=None) -> AnalysisResult:
    """Analyze one acquisition without changing the work target or triggering optimization.

    Target, masks, and expected centers must be registered to the camera before
    calling. Apply config.roi to full-frame arrays; expected centers use the
    cropped camera coordinates. Evaluation uses the fixed desired field.
    working_target is the field actually supplied to optimization and is
    retained for the report, with the same registration and crop.
    Phase frames shift the signal by positive 0/120/240 degrees, so arg(Z) is
    reference minus signal. Negate it and reconstruct from the signal-only frame.
    Supply reference_phase in radians on the full camera grid to recover the
    signal in that phase convention. Subtract phase_offset on the same grid
    from both measured and target fields before computing phase statistics.
    """
    if (not 0 < config.local_intensity_fraction < 1 or config.feedback_half_width < 1
            or config.phase_feedback_half_width < 1
            or not np.isfinite(config.min_signal) or config.min_signal < 0):
        raise ValueError('invalid local intensity fraction, signal floor, or feedback width')
    intensity = preprocess_image(data.intensity, background=background, roi=config.roi, sigma=config.sigma)
    intensity = intensity.clip(min=0)
    full_shape = np.shape(data.intensity)
    for name, array in [('target', target), ('working_target', working_target), *(masks or {}).items()]:
        if array is not None and np.shape(array) != full_shape:
            raise ValueError(f'{name} must match the full camera frame')
    target = None if target is None else np.asarray(target)
    working_target = None if working_target is None else np.asarray(working_target)
    if masks is not None and any(mask is None for mask in masks.values()):
        raise ValueError('each named metric mask must be an array')
    if config.roi is not None:
        target = None if target is None else target[config.roi]
        working_target = None if working_target is None else working_target[config.roi]
        masks = None if masks is None else {key: np.asarray(mask)[config.roi] for key, mask in masks.items()}
    wrapped = modulation = valid = field = None
    if data.phase_frames is not None:
        if np.shape(data.phase_frames) != (3, *np.shape(data.intensity)):
            raise ValueError('three phase frames must match the signal frame shape')
        frames = [preprocess_image(frame, roi=config.roi, sigma=config.sigma)
                  for frame in data.phase_frames]
        raw, modulation, valid = phasemap_3step(frames, min_modulation=config.min_modulation,
                                               mask=intensity > config.min_signal)
        wrapped = -raw
        if reference_phase is not None:
            reference = np.asarray(reference_phase, dtype=float)
            if reference.shape != np.shape(data.intensity):
                raise ValueError('reference phase must match the full camera frame')
            if config.roi is not None:
                reference = reference[config.roi]
            valid &= np.isfinite(reference)
            wrapped = np.where(valid, np.angle(np.exp(1j*(wrapped+reference))), np.nan)
        if phase_offset is not None:
            offset = np.asarray(phase_offset)
            if offset.shape != full_shape or not np.isfinite(offset).all():
                raise ValueError('Phase offset must be finite on the full camera grid')
            if config.roi is not None:
                offset = offset[config.roi]
            wrapped = (wrapped-offset+np.pi) % (2*np.pi)-np.pi
            rotation = np.exp(-1j*offset)
            rotated_target = None if target is None else target*rotation
            if working_target is target:
                working_target = rotated_target
            elif working_target is not None:
                working_target = working_target*rotation
            target = rotated_target
        field = reconstruct_field(intensity, wrapped, valid)
    if fitted_beams is None:
        beams = analyze_beams(intensity, expected_centers=config.expected_centers,
                              match_radius=config.match_radius, segmentation=config.segmentation)
    else:
        beams = _assign_beam_ids(fitted_beams, config.expected_centers, config.match_radius)
    stats = {}
    for beam in beams:
        if not beam.success or beam.beam_id is None:
            continue
        region = _center_window(beam.center, config.feedback_half_width, intensity.shape)
        values = {'peak_intensity': beam.peak_intensity}
        if intensity[region].shape == (2*config.feedback_half_width,)*2:
            values['mean_intensity'] = float(intensity[region].mean())
        if wrapped is not None:
            phase_region = _center_window(beam.center, config.phase_feedback_half_width, intensity.shape)
            if (intensity[phase_region].shape == (2*config.phase_feedback_half_width,)*2
                    and valid[phase_region].any()):
                values['feedback_phase'] = float(np.nanmean(
                    unwrap_phase(wrapped[phase_region], valid[phase_region])))
            wy = beam.waist_px[0]  # Offline local statistics use wy for both ROI axes.
            local = tuple(slice(max(0, int(c-wy)), min(n, int(c+wy)))
                          for c, n in zip(beam.center, intensity.shape))
            patch = intensity[local]
            if patch.size:
                selected = valid[local] & (patch > config.local_intensity_fraction*patch.max())
                if selected.any():
                    samples = wrapped[local][selected]
                    values['local_phase_mean'] = float(circmean(samples, low=-np.pi, high=np.pi))
                    values['local_phase_std'] = float(circstd(samples, low=-np.pi, high=np.pi))
            if target is not None:
                row, col = (min(round(value), size-1) for value, size in zip(beam.center, intensity.shape))
                expected = target[row, col]
                if valid[row, col] and np.isfinite(expected) and abs(expected) > 0:
                    values['peak_phase_error'] = float(np.angle(np.exp(1j*(wrapped[row, col]-np.angle(expected)))))
        stats[beam.beam_id] = values
    metrics = compute_metrics(intensity, field=field, target=target, valid=valid, masks=masks,
                              beam_stats=stats, expected_ids=config.expected_centers)
    if config.grid_shape is not None:
        centers = {b.beam_id: b.center for b in beams if b.success and b.beam_id is not None}
        metrics['crosstalk'] = crosstalk_calc(intensity, centers, config.grid_shape)
        metrics['waist_and_spacing'] = waist_and_spacing(beams, config.grid_shape)
    return AnalysisResult(intensity, wrapped, modulation, valid, field, beams, stats, metrics,
                          data.measurement_id, data.run_id, data.target_version,
                          target, working_target, masks)
