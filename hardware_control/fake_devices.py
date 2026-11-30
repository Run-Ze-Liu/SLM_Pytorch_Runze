"""Opt-in in-memory devices for offline acquisition and display tests."""
from math import isfinite
from time import time_ns

import numpy as np
from PIL import Image
from scipy.ndimage import affine_transform

from .camera import CameraConfig, CameraFrame, _roi
from .slm import _encoded_frame, _shape

LEGACY_SENSOR_SHAPE = (3000, 4000)  # Rows, columns used by the original camera GUI.


class FakeCamController:
    """Replay saved frames or sample a propagated field on the simulated camera grid."""

    simulated = True

    def __init__(self, frames=None, config: CameraConfig | None = None):
        """Use optical mode when no replay frames are supplied."""
        if isinstance(frames, np.ndarray) and frames.ndim == 2:
            frames = (frames,)
        self.config = config or CameraConfig()
        self._sources = None if frames is None else tuple(frames)
        if self._sources == ():
            raise ValueError('The simulated camera requires at least one source frame')
        self.optical = self._sources is None
        self._optical_image = None
        self.connected = self.acquiring = False

    def initialize(self) -> None:
        """Connect and rewind replay to the first frame."""
        if self.connected:
            return
        frames = []
        for source in self._sources or ():
            if isinstance(source, np.ndarray):
                frames.append(np.array(source, copy=True))
            else:
                with Image.open(source) as image:
                    frames.append(np.array(image))
        shape = LEGACY_SENSOR_SHAPE if self.optical else frames[0].shape
        if len(shape) != 2 or not all(shape) or any(
                frame.shape != shape or frame.dtype != frames[0].dtype for frame in frames):
            raise ValueError('Simulated camera frames must have one common 2D shape and dtype')
        self.sensor_shape = shape
        self._frames, self._index = frames, 0
        self._exposure, self._gain = self.config.exposure_us, self.config.gain_db
        self._region = (0, 0, shape[1], shape[0])
        self.connected = True
        try:
            if self.config.roi is not None:
                self.setSize(*self.config.roi)
        except ValueError:
            self.close()
            raise

    def _require_camera(self, *, idle=False):
        """Match the hardware controller's connection and idle preconditions."""
        if not self.connected:
            raise RuntimeError('Camera is disconnected')
        if idle and self.acquiring:
            raise RuntimeError('Stop camera acquisition before changing settings')

    def close(self) -> None:
        """Disconnect and discard loaded replay buffers."""
        self.connected = self.acquiring = False
        self._frames = []
        self._optical_image = None

    def start_continue(self) -> None:
        """Enable acquisition without rewinding the source sequence."""
        self._require_camera()
        self.acquiring = True

    def stop_continue(self) -> None:
        """Pause acquisition."""
        self.acquiring = False

    def acquire_continue(self) -> CameraFrame:
        """Return the current optical ROI or the next prerecorded ROI."""
        self._require_camera()
        if not self.acquiring:
            raise RuntimeError('Start camera acquisition first')
        if self.optical:
            if self._optical_image is None:
                raise RuntimeError('No simulated optical signal. Select an optimization run in Measurement first.')
            frame = self._optical_image.copy()
        else:
            if self._index == len(self._frames):
                raise EOFError('Simulated camera replay is exhausted')
            x, y, width, height = self._region
            frame = self._frames[self._index][y:y+height, x:x+width].copy()
        self._index += 1
        optics = {'optical_sensor_shape': self.sensor_shape} if self.optical else {}
        return CameraFrame(frame, {'simulated': True, 'serial': self.config.serial,
                                   'frame_id': self._index, 'host_received_ns': time_ns(),
                                   'camera_timestamp_ns': None,
                                   'pixel_format': 'Float32' if self.optical else self.config.pixel_format,
                                   'roi': self._region, 'exposure_us': self._exposure, 'gain_db': self._gain,
                                   'exposure_us_source': 'simulated_setting', 'gain_db_source': 'simulated_setting',
                                   **optics})

    def set_optical_field(self, field, *, phase_step_deg=None):
        """Sample signal or interference intensity over the configured sensor ROI."""
        self._require_camera()
        signal = field
        if phase_step_deg is not None:
            # A flat external reference shares the same intensity scale across all three exposures.
            signal = field * np.exp(1j*np.deg2rad(phase_step_deg)) + .5*np.max(np.abs(field))
        intensity = np.asarray(1e4*np.abs(signal)**2, dtype=np.float32)
        x, y, width, height = self._region
        # Match the square FFT field to the sensor width and crop the centered rows.
        fft_shape = np.asarray(field.shape)
        sensor_shape = np.asarray(self.sensor_shape)
        scale = fft_shape/sensor_shape[1]
        offset = fft_shape//2 + (np.array([y, x])-sensor_shape//2)*scale
        self._optical_image = affine_transform(intensity, np.diag(scale), offset=offset,
                                               output_shape=(height, width), order=1, mode='constant')

    def configure_exposure(self, exposure_us: float) -> None:
        """Record simulated exposure in microseconds without changing the replay pixels."""
        self._require_camera(idle=True)
        self._exposure = CameraConfig(exposure_us=exposure_us).exposure_us

    def reset_exposure(self) -> None:
        """Clear the manual simulated exposure."""
        self._require_camera(idle=True)
        self._exposure = None

    def configure_gain(self, gain_db: float) -> None:
        """Record simulated gain in dB."""
        self._require_camera(idle=True)
        if not isfinite(gain_db):
            raise ValueError('Gain must be finite')
        self._gain = float(gain_db)

    def get_exposure(self) -> float | None:
        """Return the recorded simulated exposure."""
        self._require_camera()
        return self._exposure

    def get_temperature(self) -> None:
        """Return no temperature because replay has no sensor."""
        self._require_camera()
        return None

    def setSize(self, xoffset: int, yoffset: int, width: int, height: int) -> None:
        """Crop future frames to a valid sensor-space ROI while idle."""
        self._require_camera(idle=True)
        region = _roi(xoffset, yoffset, width, height)
        rows, cols = self.sensor_shape
        if xoffset+width > cols or yoffset+height > rows:
            raise ValueError('ROI exceeds simulated camera frame')
        self._region = region
        self._optical_image = None


class FakeSLMController:
    """Record independent copies of submitted grayscale frames without creating a window."""

    simulated = True

    def __init__(self, shape):
        """Accept the same hardware shape as SLMController."""
        self.shape = _shape(shape)
        self.connected = False
        self.frames: list[np.ndarray] = []

    def initialize(self) -> None:
        """Enable frame recording."""
        self.connected = True

    def display(self, frame: np.ndarray) -> None:
        """Validate and record the encoded frame in display order."""
        if not self.connected:
            raise RuntimeError('SLM display is disconnected')
        self.frames.append(_encoded_frame(frame, self.shape).copy())

    def close(self) -> None:
        """Disconnect, retaining frame history for inspection."""
        self.connected = False
