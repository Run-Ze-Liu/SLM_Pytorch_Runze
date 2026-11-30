"""NumPy optical preparation: input, target, empirical curvature, and normalized circular regions."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from numpy.polynomial.hermite import Hermite
from .config import RunConfig, validate_config
from .interfaces import CorrectionData, validate_corrections


@dataclass
class OpticalProblem:
    """Fixed optical data on the CPU; spots and centers use (row, col) order."""
    amplitude: np.ndarray  # Incident SLM-plane amplitude on the FFT grid.
    target: np.ndarray  # Complex image-plane target.
    centers: np.ndarray  # Center of each beam in pixel coordinate (float).
    spots: np.ndarray  # (Row, col) peaks, grouped by beam, then ordered by local v and u.
    compensation: np.ndarray  # Curvature phase (rad).
    masks: dict[str, np.ndarray]  # Mask on the image grid.
    config: RunConfig  # Configuration used to build this optical problem.
    spot_peak_amplitudes: np.ndarray | None = None  # Intrinsic peak factors if the lobe heights differ.
    lobe_owners: np.ndarray | None = None  # Optional image grid of peak indices; -1 outside active lobes.


def propagate_ortho(field: np.ndarray, *, inverse=False) -> np.ndarray:
    """Preserve original orthonormal propagation and shift order for odd dimensions.

    Args:
        field: 2D NumPy complex amplitude of shape (rows, cols), not intensity.
        inverse: False propagates from SLM to image plane; True applies the inverse.

    Returns:
        Same-shaped complex amplitude with discrete power conserved by orthonormal FFT normalization.
    """
    if inverse:
        return np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(field), norm='ortho'))
    return np.fft.fftshift(np.fft.fft2(np.fft.fftshift(field), norm='ortho'))


def _input_gaussian(config: RunConfig) -> np.ndarray:
    """Generate the original Gaussian amplitude on the full grid without strict zero-padding outside a hardware aperture."""
    rows, cols = config.shape #(2048, 2544)
    width = config.input_width/config.pad_factor
    a = np.exp(-np.linspace(-1, 1, rows)**2/width**2)[:, None]
    a = a * np.exp(-np.linspace(-1, 1, cols)**2/(width*rows/cols)**2)[None, :]
    return a / np.sqrt(np.sum(a*a))


def _spot_layout(config: RunConfig) -> tuple[np.ndarray, np.ndarray]:
    """Construct regular or arbitrary subpixel centers; angles use the legacy image-coordinate convention in degrees."""
    if config.positions is None:
        ny, nx = config.array_shape
        py, px = config.pitch_rc
        y, x = np.meshgrid(np.linspace(-(ny-1)/2, (ny-1)/2, ny)*py,
                           np.linspace(-(nx-1)/2, (nx-1)/2, nx)*px, indexing='ij')
        offsets = np.column_stack((y.ravel(), x.ravel()))
    else:
        offsets = np.asarray(config.positions, dtype=float)
    if offsets.shape != (config.spot_count, 2) or not np.all(np.isfinite(offsets)):
        raise ValueError('positions must be finite (count,2) normalized offsets')
    if np.any((offsets < -.5) | (offsets >= .5)):
        raise ValueError('positions outside image grid')
    angles = np.full(len(offsets), 90.) if config.angles_deg is None else np.asarray(config.angles_deg)
    if angles.shape != (len(offsets),) or not np.all(np.isfinite(angles)):
        raise ValueError('angles_deg must contain one finite angle per mode')
    return (offsets + .5)*np.array(config.shape), angles


@lru_cache(maxsize=32)
def _hg_axis(order: int) -> tuple[Hermite, np.ndarray, np.ndarray, np.ndarray]:
    """Return the Hermite polynomial, nodes, peak positions, and peak amplitudes for one axis."""
    poly = Hermite.basis(order)
    nodes = np.sort(poly.roots())
    peaks = np.sort((poly.deriv()-poly*Hermite([0., .5])).roots())
    if np.iscomplexobj(nodes) or np.iscomplexobj(peaks):
        raise ValueError(f'HG order {order} exceeds the numerical range')
    amplitudes = abs(poly(peaks))*np.exp(-.5*peaks**2)
    if not np.all(np.isfinite(amplitudes) & (amplitudes > 0)):
        raise ValueError(f'HG order {order} exceeds the numerical range')
    return poly, nodes, peaks, amplitudes


def _target_window(config, center, widths, *, angle=90.):
    """Return a beam-centered window using NumPy half-open indexing.

    Args:
        config: RunConfig providing shape and mode.
        center: Beam center (row, col), allowing subpixel coordinates.
        widths: Normalized local-axis widths (sx, sy), not pixels or meters.
        angle: Beam rotation in degrees in the same convention as generate_mode.

    Returns:
        (y1, y2, x1, x2), including all global samples inside the symmetric continuous
        bounds and clipped to the grid. Use at least five widths from the center
        and four widths beyond the rotated peak extent for every HG order.
    """
    peak_u, peak_v = (width*abs(_hg_axis(order)[2]).max()
                      for width, order in zip(widths, config.mode_orders))
    theta = np.deg2rad(angle-90.)
    c, s = abs(np.cos(theta)), abs(np.sin(theta))
    extent = max(c*peak_u+s*peak_v, s*peak_u+c*peak_v)
    widest = max(widths)
    half = max(5*widest, extent+4*widest)
    shape = np.asarray(config.shape)
    center = np.asarray(center)
    # Allow floating-point roundoff so mathematically integral window boundaries are not omitted.
    roundoff = 4*np.finfo(float).eps*shape
    lower = center-half*shape-roundoff
    upper = center+half*shape+roundoff
    start = np.maximum(0, np.ceil(lower)).astype(int)
    stop = np.minimum(shape, np.floor(upper).astype(int)+1)
    return start[0], stop[0], start[1], stop[1]


def _mode_coordinates(shape, center, angle, window):
    """Transform global samples in a window to normalized local coordinates (u, v)."""
    rows, cols = shape
    row, col = center
    y1, y2, x1, x2 = window
    x = (np.arange(x1, x2)/cols-col/cols)[None, :]
    y = (np.arange(y1, y2)/rows-row/rows)[:, None]
    theta = np.deg2rad(angle-90.)
    c, s = np.cos(theta), np.sin(theta)
    return c*x+s*y, -s*x+c*y


def generate_mode(config: RunConfig, *, center: tuple[float, float] | np.ndarray,
                  angle: float, widths: tuple[float, float] | np.ndarray,
                  window: tuple[int, int, int, int]) -> np.ndarray:
    """Sample one signed, peak-normalized HG field before any phase or amplitude correction.

    Args:
        config: RunConfig supplying the grid shape and common HG orders.
        center: Fractional center (row, col) on the global image grid.
        angle: Degrees in the existing convention; u points right at 90 degrees.
        widths: TEM00-convention normalized local widths (sx, sy).
        window: Global half-open bounds (y1, y2, x1, x2).
    """
    u, v = _mode_coordinates(config.shape, center, angle, window)
    sx, sy = widths
    beam = np.exp(-u*u/(2*sx*sx)-v*v/(2*sy*sy))
    for order, coordinate, width in zip(config.mode_orders, (u, v), widths):
        if order:
            poly, _, _, amplitudes = _hg_axis(order)
            beam *= poly(coordinate/width)/amplitudes.max()
    return beam


def _mode_spots(config, center, angle, widths):
    """Rotate and scale analytic HG lobe peaks into (row, col) image pixels."""
    m, n = config.mode_orders
    sx, sy = widths
    v, u = np.meshgrid(sy*_hg_axis(n)[2], sx*_hg_axis(m)[2], indexing='ij')
    theta = np.deg2rad(angle-90.)
    c, s = np.cos(theta), np.sin(theta)
    offsets = np.column_stack(((s*u+c*v).ravel(), (c*u-s*v).ravel()))
    return np.asarray(center)+offsets*np.asarray(config.shape)


def _mode_widths(config, count, beam_width):
    """Convert the common waist and optional per-beam multipliers to local widths."""
    scale = 2/(np.pi*config.waist_reference_beam*config.waist_reference_rows)*config.waist_scale
    return np.full((count, 2), scale) if beam_width is None else scale*beam_width


def _target_array(config, centers, angles, corrections):
    """Accumulate corrected HG beams and record the analytic sampling geometry.

    Args:
        config: RunConfig defining the grid shape, HG mode, and empirical widths.
        centers: NumPy array (M, 2) for M mode centers in image-plane (row, col)
            pixel coordinates; fractional values are allowed, not normalized offsets.
        angles: M angles in degrees; at 90 degrees the local u axis points right.
            Increasing angles rotate clockwise when image rows increase downward.
        corrections: Validated CorrectionData. beam_width (M, 2) contains local u/v
            width multipliers; spot_amplitude and spot_phase contain one factor or
            phase offset (radians) per beam. Legacy vectors can supply one entry per
            lobe in (v, u) order; legacy TEM01 pairs share the first phase.
            None uses unit factors or zero phase.

    Returns:
        Unit-power complex field before curvature or target_phase, pixel peak positions,
        optional intrinsic peak amplitudes, and optional per-pixel lobe ownership.
    """
    rows, cols = config.shape
    target = np.zeros(config.shape, np.complex128)
    widths = _mode_widths(config, len(centers), corrections.beam_width)
    m, n = config.mode_orders
    _, u_nodes, _, u_peaks = _hg_axis(m)
    _, v_nodes, _, v_peaks = _hg_axis(n)
    peak_amplitudes = np.multiply.outer(v_peaks/v_peaks.max(), u_peaks/u_peaks.max()).ravel()
    lobes = len(peak_amplitudes)
    dims = (len(centers), lobes)
    amps = (np.ones(dims) if corrections.spot_amplitude is None
            else np.broadcast_to(corrections.spot_amplitude.reshape(len(centers), -1), dims))
    phases = (np.zeros(dims) if corrections.spot_phase is None
              else corrections.spot_phase.reshape(len(centers), -1))
    phase_factors = np.exp(1j*(phases[:, :1] if config.mode == 'tem01' else phases))
    weights = amps*phase_factors
    spots = np.empty((*dims, 2))
    owners = nearest = None
    if lobes > 1:
        owners = np.full(config.shape, -1, dtype=np.int32)
        nearest = np.full(config.shape, np.inf)
    for k, (center, angle, width) in enumerate(zip(centers, angles, widths)):
        window = _target_window(config, center, width, angle=angle)
        y1, y2, x1, x2 = window
        if x1 >= x2 or y1 >= y2:
            raise ValueError('beam has empty support on this grid')
        region = np.s_[y1:y2, x1:x2]
        beam = generate_mode(config, center=center, angle=angle, widths=width, window=window)
        if not np.any(beam):
            raise ValueError('beam is undersampled or has no nonzero samples')
        spots[k] = _mode_spots(config, center, angle, width)
        if lobes == 1:
            target[region] += beam*weights[k, 0]
            continue
        u, v = _mode_coordinates(config.shape, center, angle, window)
        # Hermite nodes define the lobe boundary even when adjacent peaks have different heights.
        lobe = (m+1)*np.searchsorted(v_nodes, v/width[1], side='right')
        lobe += np.searchsorted(u_nodes, u/width[0], side='right')
        target[region] += beam*weights[k, lobe]
        if owners is not None:
            # Overlapping windows compete by distance to their own active lobe peak.
            peak_y, peak_x = spots[k, lobe].transpose(2, 0, 1)
            distance = ((np.arange(y1, y2)[:, None]-peak_y)/rows)**2
            distance += ((np.arange(x1, x2)[None, :]-peak_x)/cols)**2
            nearest_window, owner_window = nearest[region], owners[region]
            closer = (amps[k, lobe] > 0) & (distance < nearest_window)
            nearest_window[closer] = distance[closer]
            owner_window[closer] = k*lobes+lobe[closer]
    power = np.sum(abs(target)**2)
    if not np.isfinite(power) or power <= 0:
        raise ValueError('target must have positive finite power')
    unequal_peaks = not np.allclose(peak_amplitudes, 1., rtol=1e-12, atol=0.)
    return (target/np.sqrt(power), spots.reshape(-1, 2),
            np.tile(peak_amplitudes, len(centers)) if unequal_peaks else None, owners)


def _radial_mask(shape, spots, radius, *, edge=None):
    """Build circular regions in normalized image coordinates using local bounding boxes.

    Args:
        shape: Image-plane sample counts (rows, cols).
        spots: Pixel centers (row, col), shape (N, 2), allowing subpixel positions.
        radius: Pixel-valued radius divided by min(rows, cols) for normalization;
            its pixel value applies to the shorter axis, independent of physical pitch.
        edge: Positive full cosine-transition width in radius units; None gives hard edges.

    Returns:
        Mask of the requested shape: Boolean union for hard edges, or float32
        weights in [0, 1] for smooth edges, taking the maximum in overlaps.
    """
    rows, cols = shape
    size = min(rows, cols)
    r_norm = radius/size
    edge_norm = edge/size if edge is not None else None
    outer_norm = r_norm + (edge_norm/2 if edge_norm is not None else 0)
    mask = np.zeros(shape, np.float32 if edge is not None else bool)
    for row, col in np.asarray(spots, dtype=np.float32):
        y1, y2 = max(0, int(np.ceil(row-outer_norm*rows))), min(rows, int(np.floor(row+outer_norm*rows))+1)
        x1, x2 = max(0, int(np.ceil(col-outer_norm*cols))), min(cols, int(np.floor(col+outer_norm*cols))+1)
        y = (np.arange(y1, y2)[:, None]-row)/rows
        x = (np.arange(x1, x2)[None, :]-col)/cols
        distance = np.hypot(y, x)
        weight = distance <= r_norm if edge is None else .5*(1-np.cos(np.pi*np.clip((outer_norm-distance)/edge_norm, 0, 1)))
        np.maximum(mask[y1:y2, x1:x2], weight, out=mask[y1:y2, x1:x2])
    return mask

def steering_frequency(config, angles):
    """Convert a (row, col) steering angle pair to cycles per SLM pixel."""
    return np.asarray(config.pixel_pitch_m)/config.wavelength_m*np.tan(np.deg2rad(angles))


def _curvature_phase(config, *, shift=(0., 0.)):
    """Return the circular quadratic phase centered at shape/2 plus the (row, col) pixel shift."""
    rows, cols = config.shape
    y = np.arange(rows)-(rows/2+shift[0])
    x = np.arange(cols)-(cols/2+shift[1])
    return config.curvature*np.pi*((y[:, None]/rows)**2 + (x[None, :]/cols)**2)

def build_problem(config: RunConfig, *, corrections=None) -> OpticalProblem:
    """Build the complete numerical problem without file or hardware dependencies.

    Args:
        config: RunConfig defining the grid, input, array, curvature, and regions.
        corrections: CorrectionData arrays or None; no paths are read. None means
            no experimental correction. Arrays are validated and copied, not modified.

    Returns:
        CPU NumPy OpticalProblem with normalized input amplitude, complex target
        including design curvature and optional target_phase, pixel positions, and masks.
        compensation is wrapped design curvature in radians, excluding extra target_phase.
    """
    validate_config(config)
    corrections = corrections or CorrectionData()
    # Copy the record so validation cannot replace or modify caller-provided arrays.
    corrections = CorrectionData(**vars(corrections))
    validate_corrections(corrections, config)
    amplitude = _input_gaussian(config)
    centers, angles = _spot_layout(config)
    target, spots, peak_amplitudes, lobe_owners = _target_array(config, centers, angles, corrections)
    curve = _curvature_phase(config)
    factor = np.exp(1j*curve)
    target *= factor
    if corrections.target_phase is not None:
        target *= np.exp(1j*corrections.target_phase)
    rows, cols = config.shape
    if np.any(spots < 0) or np.any(spots > np.array(config.shape)-1):
        raise ValueError('spot sampling point would leave image grid')
    r_eff, r_ion, r_smooth, r_small = config.mask_radii
    masks = {'efficiency': _radial_mask(config.shape, spots, r_eff),
             'ion': _radial_mask(config.shape, spots, r_ion),
             'smooth': _radial_mask(config.shape, spots, r_smooth, edge=config.mask_edge),
             'small': _radial_mask(config.shape, centers, r_small)}
    box = np.zeros(config.shape, bool)
    h = config.box_half_fraction
    box[int(rows/2-rows*h):int(rows/2+rows*h), int(cols/2-cols*h):int(cols/2+cols*h)] = True
    masks['box'] = box
    if not np.any(abs(target[box]) > 0):
        raise ValueError('box ROI has no target power')
    return OpticalProblem(amplitude, target, centers, spots, np.angle(factor), masks, config,
                          peak_amplitudes, lobe_owners)
