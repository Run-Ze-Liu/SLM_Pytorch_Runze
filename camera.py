"""FLIR Spinnaker camera control and raw, owned NumPy frames."""
from dataclasses import dataclass
from importlib import import_module
from math import isfinite
from threading import get_ident
from time import time_ns
from typing import Callable

import numpy as np


def list_cameras() -> tuple[str, ...]:
    """Enumerate FLIR serial numbers without initializing a camera; release SDK handles."""
    try:
        sdk = import_module('PySpin')
    except (ImportError, OSError) as error:
        raise RuntimeError('Install the FLIR Spinnaker PySpin package for this Python environment') from error
    system = sdk.System.GetInstance()
    try:
        cameras = system.GetCameras()
        try:
            return tuple(str(cameras.GetByIndex(i).TLDevice.DeviceSerialNumber.GetValue())
                         for i in range(cameras.GetSize()))
        finally:
            cameras.Clear()
    finally:
        system.ReleaseInstance()


def _roi(xoffset, yoffset, width, height):
    """Validate a GenICam ROI in (x offset, y offset, width, height) sensor pixels."""
    values = (xoffset, yoffset, width, height)
    if any(type(value) is not int for value in values) or min(values[:2]) < 0 or min(values[2:]) <= 0:
        raise ValueError('ROI requires nonnegative integer offsets and positive integer dimensions')
    return values


def nearest_camera_roi(roi):
    """Round [x, y, width, height] to the nearest supported pixel increments."""
    values = _roi(*roi)
    increments = (4, 2, 4, 2)
    return tuple(max(step if i >= 2 else 0, ((value + step//2)//step)*step)
                 for i, (value, step) in enumerate(zip(values, increments)))


@dataclass(frozen=True)
class CameraConfig:
    """Settings applied on connection; None preserves the camera's existing setting."""

    serial: str | None = None  # Omit only when exactly one camera is present.
    exposure_us: float | None = None
    gain_db: float | None = None
    roi: tuple[int, int, int, int] | None = None  # (x offset, y offset, width, height)
    pixel_format: str | None = 'Mono8'
    timeout_ms: int = 1000

    def __post_init__(self):
        """Reject invalid units and dimensions before any hardware access."""
        if type(self.timeout_ms) is not int or self.timeout_ms <= 0:
            raise ValueError('timeout_ms must be a positive integer')
        if self.exposure_us is not None and (not isfinite(self.exposure_us) or self.exposure_us <= 0):
            raise ValueError('exposure_us must be positive and finite')
        if self.gain_db is not None and not isfinite(self.gain_db):
            raise ValueError('gain_db must be finite')
        if self.roi is not None:
            _roi(*self.roi)


@dataclass(frozen=True)
class CameraFrame:
    """One unaveraged frame and acquisition metadata in JSON-compatible units."""

    image: np.ndarray  # Owns its memory and retains the SDK's dtype and channel layout.
    metadata: dict


class FlirCamController:
    """One PySpin camera. Connect, acquire and close from the same caller thread."""

    simulated = False

    def __init__(self, config: CameraConfig | None = None, *, log: Callable[[str], None] | None = None):
        """Store settings and optional log callback without importing PySpin."""
        self.config = config or CameraConfig()
        self._log = log
        self._sdk = self._system = self._cameras = self._camera = None
        self._serial = None
        self._owner = None
        self.acquiring = False

    @property
    def connected(self) -> bool:
        """Whether the controller owns an initialized SDK camera."""
        return self._camera is not None

    def initialize(self) -> None:
        """Load Spinnaker, select a camera by serial, and apply the requested settings.

        Omit the serial for a single attached camera. Failed initialization
        releases acquired resources before surfacing the original error.
        """
        self._check_thread()
        if self.connected:
            return
        try:
            self._sdk = import_module('PySpin')
        except (ImportError, OSError) as error:
            raise RuntimeError('Install the FLIR Spinnaker PySpin package for this Python environment') from error
        try:
            self._owner = get_ident()
            self._system = self._sdk.System.GetInstance()
            self._cameras = self._system.GetCameras()
            serials = [self._cameras.GetByIndex(i).TLDevice.DeviceSerialNumber.GetValue()
                       for i in range(self._cameras.GetSize())]
            if not serials:
                raise RuntimeError('No FLIR camera detected')
            serial = self.config.serial
            if serial is None:
                if len(serials) != 1:
                    raise ValueError(f'Choose a camera serial from {serials}')
                serial = serials[0]
            if serial not in serials:
                raise ValueError(f'Camera {serial!r} was not found; available serials: {serials}')
            self._camera = self._cameras.GetByIndex(serials.index(serial))
            try:
                self._camera.Init()
            except BaseException:
                self._camera = None
                raise
            self._serial = serial
            if self.config.pixel_format is not None:
                self._set_enum(self._camera.GetNodeMap(), 'PixelFormat', self.config.pixel_format)
            if self.config.roi is not None:
                self.setSize(*self.config.roi)
            if self.config.exposure_us is not None:
                self.configure_exposure(self.config.exposure_us)
            if self.config.gain_db is not None:
                self.configure_gain(self.config.gain_db)
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup:
                error.add_note(f'Camera cleanup also failed: {cleanup}')
            raise
        self.update_log(f'FLIR camera {self._serial} connected')

    def close(self) -> None:
        """Stop capture, deinitialize the camera, clear the list, and release the SDK."""
        self._check_thread()
        try:
            if self._camera is not None:
                try:
                    self.stop_continue()
                finally:
                    try:
                        self._camera.DeInit()
                    finally:
                        self._camera = None
        finally:
            self.acquiring = False
            self._serial = None
            try:
                if self._cameras is not None:
                    try:
                        self._cameras.Clear()
                    finally:
                        self._cameras = None
            finally:
                if self._system is not None:
                    try:
                        self._system.ReleaseInstance()
                    finally:
                        self._system = None
                        self._sdk = self._owner = None
                else:
                    self._sdk = self._owner = None

    def _check_thread(self):
        """Keep SDK operations on the thread that established the connection."""
        if self._owner is not None and self._owner != get_ident():
            raise RuntimeError('Use the thread that initialized the FLIR camera')

    def _require_camera(self, *, idle=False):
        """Require a connection and optionally an idle acquisition."""
        self._check_thread()
        if not self.connected:
            raise RuntimeError('Camera is disconnected')
        if idle and self.acquiring:
            raise RuntimeError('Stop camera acquisition before changing settings')
        return self._camera

    def check_available_writable(self, node) -> bool:
        """Return whether the SDK node is available and writable."""
        return self._sdk.IsAvailable(node) and self._sdk.IsWritable(node)

    def update_log(self, message: str) -> None:
        """Forward status text to the caller's logger."""
        if self._log is not None:
            self._log(message)

    def _set_enum(self, nodemap, name, value):
        """Select a symbolic GenICam enumeration entry."""
        node = self._sdk.CEnumerationPtr(nodemap.GetNode(name))
        if not self.check_available_writable(node):
            raise RuntimeError(f'Camera setting {name} is not writable')
        entry = node.GetEntryByName(value)
        if not self._sdk.IsAvailable(entry) or not self._sdk.IsReadable(entry):
            raise ValueError(f'Camera does not support {name}={value}')
        node.SetIntValue(entry.GetValue())

    def _set_number(self, node, name, value):
        """Apply an in-range value aligned to the current integer-node increment."""
        if not self.check_available_writable(node):
            raise RuntimeError(f'Camera setting {name} is not writable')
        minimum, maximum = node.GetMin(), node.GetMax()
        increment = node.GetInc() if isinstance(value, int) else 0
        if not minimum <= value <= maximum or (increment and (value-minimum) % increment):
            raise ValueError(f'{name}={value} is outside [{minimum}, {maximum}] or off increment {increment}')
        node.SetValue(value)

    def start_continue(self) -> None:
        """Begin continuous capture using the newest-only stream buffer policy."""
        camera = self._require_camera()
        if not self.acquiring:
            self._set_enum(camera.GetTLStreamNodeMap(), 'StreamBufferHandlingMode', 'NewestOnly')
            self._set_enum(camera.GetNodeMap(), 'AcquisitionMode', 'Continuous')
            camera.BeginAcquisition()
            self.acquiring = True

    def stop_continue(self) -> None:
        """End acquisition if running, preserving state on an SDK error."""
        self._check_thread()
        if self.acquiring:
            self._camera.EndAcquisition()
            self.acquiring = False

    def acquire_continue(self) -> CameraFrame:
        """Acquire one frame with a bounded wait and always release the SDK image.

        The frame keeps raw counts. Exposure and gain are camera readbacks
        unless per-frame chunk values are available; metadata labels the source.
        """
        camera = self._require_camera()
        if not self.acquiring:
            raise RuntimeError('Start camera acquisition first')
        image = camera.GetNextImage(self.config.timeout_ms)
        try:
            if image.IsIncomplete():
                raise RuntimeError(f'Incomplete camera frame, SDK status {image.GetImageStatus()}')
            frame = np.array(image.GetNDArray(), copy=True, order='C')
            metadata = {'simulated': False, 'serial': self._serial, 'host_received_ns': time_ns(),
                        'frame_id': int(image.GetFrameID()), 'camera_timestamp_ns': int(image.GetTimeStamp()),
                        'pixel_format': str(image.GetPixelFormatName()),
                        'roi': (int(image.GetXOffset()), int(image.GetYOffset()), frame.shape[1], frame.shape[0])}
            for key, chunk_name, node_name in [('exposure_us', 'GetExposureTime', 'ExposureTime'),
                                                ('gain_db', 'GetGain', 'Gain')]:
                try:
                    chunk = image.GetChunkData()
                    value = float(getattr(chunk, chunk_name)())
                    source = 'frame_chunk'
                except (AttributeError, self._sdk.SpinnakerException):
                    value = self._read_number(node_name)
                    source = 'camera_readback' if value is not None else None
                metadata[key] = value
                metadata[f'{key}_source'] = source
            return CameraFrame(frame, metadata)
        finally:
            image.Release()

    def _read_number(self, name):
        """Read an optional numeric camera node, returning None when unavailable."""
        node = getattr(self._require_camera(), name, None)
        if node is not None and self._sdk.IsAvailable(node) and self._sdk.IsReadable(node):
            return float(node.GetValue())
        return None

    def configure_exposure(self, exposure_us: float) -> None:
        """Disable auto exposure and set a manual exposure in microseconds."""
        camera = self._require_camera(idle=True)
        exposure_us = float(exposure_us)
        if not isfinite(exposure_us) or exposure_us <= 0:
            raise ValueError('Exposure must be positive and finite')
        self._set_enum(camera.GetNodeMap(), 'ExposureAuto', 'Off')
        self._set_number(camera.ExposureTime, 'ExposureTime', exposure_us)

    def reset_exposure(self) -> None:
        """Return exposure control to the camera's continuous automatic mode."""
        camera = self._require_camera(idle=True)
        self._set_enum(camera.GetNodeMap(), 'ExposureAuto', 'Continuous')

    def configure_gain(self, gain_db: float) -> None:
        """Disable auto gain and set manual gain in dB."""
        camera = self._require_camera(idle=True)
        gain_db = float(gain_db)
        if not isfinite(gain_db):
            raise ValueError('Gain must be finite')
        self._set_enum(camera.GetNodeMap(), 'GainAuto', 'Off')
        self._set_number(camera.Gain, 'Gain', gain_db)

    def get_exposure(self) -> float | None:
        """Return the current camera exposure readback in microseconds."""
        return self._read_number('ExposureTime')

    def get_temperature(self) -> float | None:
        """Return the device temperature in Celsius when the node is readable."""
        return self._read_number('DeviceTemperature')

    def setSize(self, xoffset: int, yoffset: int, width: int, height: int) -> None:
        """Set a sensor ROI while idle, checking the device's current limits and increments.

        Move offsets to their minima first so width and height can increase.
        Restore the previous ROI if a later write fails.
        """
        requested = nearest_camera_roi((xoffset, yoffset, width, height))
        camera = self._require_camera(idle=True)
        names = ('OffsetX', 'OffsetY', 'Width', 'Height')
        nodes = [getattr(camera, name) for name in names]
        previous = tuple(node.GetValue() for node in nodes)
        if previous == requested:
            return

        def write_roi(values):
            """Write offsets at minimum, then dimensions, then the final offsets."""
            for name, node in zip(names[:2], nodes[:2]):
                self._set_number(node, name, int(node.GetMin()))
            for i in (2, 3, 0, 1):
                self._set_number(nodes[i], names[i], int(values[i]))

        try:
            write_roi(requested)
        except Exception as error:
            try:
                write_roi(previous)
            except Exception as rollback:
                error.add_note(f'Could not restore camera ROI: {rollback}')
            raise
