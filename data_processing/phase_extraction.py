"""Three-step interferometry on camera pixels."""
import numpy as np
from skimage.restoration import unwrap_phase as _unwrap


def phasemap_3step(frames, *, normalization: float = 1., min_modulation: float = 0.,
                  mask=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return raw wrapped arg(Z), |Z|, and validity for ordered 0°, 120°, 240° frames.

    Frames have shape (3, rows, cols). Form Z = (2 I0 - I120 - I240) +
    i sqrt(3) (I120 - I240) after conversion to float. The positive
    normalization is 1 for the legacy GUI and 3 for offline reference scans.
    Exclude nonfinite pixels, modulation at or below the floor, and pixels
    outside the optional same-shaped mask. Invalid phase values are NaN.
    The raw sign is fixed by the frame order; which field it represents depends
    on which arm received the phase steps.
    """
    frames = np.asarray(frames, dtype=float)
    if frames.ndim != 3 or frames.shape[0] != 3 or not frames[0].size:
        raise ValueError('phase frames must have shape (3, rows, cols)')
    if not np.isfinite(normalization) or normalization <= 0 or not np.isfinite(min_modulation) or min_modulation < 0:
        raise ValueError('normalization must be positive and modulation floor nonnegative')
    i0, i120, i240 = frames
    z = ((2*i0-i120-i240)+1j*np.sqrt(3.)*(i120-i240))/normalization
    modulation = abs(z)
    valid = np.isfinite(modulation) & (modulation > min_modulation)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != valid.shape:
            raise ValueError('phase mask must match the camera frame')
        valid &= mask
    return np.where(valid, np.angle(z), np.nan), modulation, valid


def unwrap_phase(wrapped, valid) -> np.ndarray:
    """Run the legacy skimage spatial unwrap on valid pixels; return NaN elsewhere."""
    wrapped = np.asarray(wrapped, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if wrapped.ndim != 2 or wrapped.shape != valid.shape:
        raise ValueError('unwrap expects a two-dimensional phase and matching validity mask')
    valid = valid & np.isfinite(wrapped)
    if not valid.any():
        return np.full(wrapped.shape, np.nan)
    if min(wrapped.shape) == 1:
        result = wrapped.ravel().copy()
        indices = np.flatnonzero(valid)
        for group in np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1):
            result[group] = np.unwrap(result[group])
        return np.where(valid, result.reshape(wrapped.shape), np.nan)
    return _unwrap(np.ma.array(np.where(valid, wrapped, 0.), mask=~valid), rng=0).filled(np.nan)


def reconstruct_field(intensity, phase, valid) -> np.ndarray:
    """Return sqrt(linear signal-only intensity) times exp(i*phase) on valid pixels.

    Inputs are aligned on the camera grid. Negative background-subtracted signal
    is clipped to zero. The returned complex field is zero outside valid pixels;
    pass the validity mask separately when computing field metrics.
    """
    intensity = np.asarray(intensity, dtype=float)
    phase = np.asarray(phase, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if intensity.shape != phase.shape or phase.shape != valid.shape:
        raise ValueError('signal, phase, and validity must have matching shapes')
    if not np.all(np.isfinite(intensity[valid]) & np.isfinite(phase[valid])):
        raise ValueError('valid intensity and phase must be finite')
    field = np.zeros(phase.shape, dtype=complex)
    field[valid] = np.sqrt(intensity[valid].clip(min=0))*np.exp(1j*phase[valid])
    return field
