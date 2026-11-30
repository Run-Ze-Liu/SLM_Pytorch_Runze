"""Display encoded SLM frames through a vendor DLL or an OpenCV window."""
import ctypes
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from threading import get_ident

import numpy as np


SLM_ACTIVE_SHAPE = (1024, 1272)
SLM_DISPLAY_SHAPE = (1024, 1280)


@dataclass(frozen=True)
class SLMConfig:
    """Display settings. Map the physical screen index to a DLL-native ID explicitly."""

    backend: str = 'opencv'
    monitor_index: int | None = None  # Index in list_monitors(), selected explicitly.
    dll_path: str | Path | None = None  # Vendor display DLL.
    control_dll_path: str | Path | None = None  # Optional separate vendor drive-mode library.
    dll_monitor_no: int | None = None  # Native monitor number, independent of monitor_index.
    window_no: int = 0
    offset_xy: tuple[int, int] = (0, 0)  # Vendor window shift (x, y), pixels.
    low_noise: bool = False  # Explicit opt-in to the legacy vendor command.
    slm_id: int = 0

    def __post_init__(self):
        """Validate backend names and integer IDs before loading drivers."""
        if self.backend not in ('dll', 'opencv'):
            raise ValueError('SLM backend must be dll or opencv')
        ids = (self.window_no, self.slm_id, self.monitor_index, self.dll_monitor_no)
        if any(value is not None and (type(value) is not int or value < 0) for value in ids):
            raise ValueError('SLM monitor, window, and device IDs must be nonnegative integers')
        if (self.window_no is None or self.slm_id is None or len(self.offset_xy) != 2
                or any(type(value) is not int for value in self.offset_xy)):
            raise ValueError('SLM requires window and device IDs and two integer offsets')


@dataclass(frozen=True)
class Monitor:
    """OS display geometry and the corresponding index in the current enumeration."""

    index: int
    name: str
    x: int
    y: int
    width: int
    height: int


def list_monitors() -> tuple[Monitor, ...]:
    """Enumerate OS monitors for explicit selection without creating a display window."""
    try:
        screeninfo = import_module('screeninfo')
    except ImportError as error:
        raise RuntimeError('Install the hardware-display extras to enumerate monitors') from error
    return tuple(Monitor(i, m.name or f'Monitor {i}', m.x, m.y, m.width, m.height)
                 for i, m in enumerate(screeninfo.get_monitors()))


def _monitor(index, shape):
    """Resolve the display, allowing the SLM's eight unused rightmost columns."""
    if index is None:
        raise ValueError('Select a physical SLM monitor_index from list_monitors()')
    monitors = list_monitors()
    if index >= len(monitors):
        raise ValueError(f'Monitor index {index} not found; detected displays: {monitors}')
    monitor = monitors[index]
    actual = (monitor.height, monitor.width)
    if actual != shape and not (shape == SLM_ACTIVE_SHAPE and actual == SLM_DISPLAY_SHAPE):
        raise ValueError(f'Monitor {index} resolution {(monitor.height, monitor.width)} does not match SLM {shape}')
    return monitor


def _shape(shape):
    """Validate an SLM raster shape in (rows, columns)."""
    if len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError('SLM shape must contain two positive integers')
    return tuple(shape)


def _encoded_frame(frame, shape):
    """Require encoded uint8 counts and present the same values as contiguous rows."""
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.shape != shape:
        raise ValueError(f'SLM frame must be a uint8 NumPy array of shape {shape}')
    return np.ascontiguousarray(frame)


def _load_dll(path):
    """Load the explicitly configured vendor library using the Windows calling convention."""
    if path is None:
        raise ValueError('Configure dll_path before requesting a vendor DLL operation')
    loader = getattr(ctypes, 'WinDLL', None)
    if loader is None:
        raise RuntimeError('The SLM vendor DLL requires Windows')
    path = Path(path).resolve(strict=True)
    return loader(str(path))


def _bind(dll, name, *arguments):
    """Bind one vendor function to the ABI used by the original Hamamatsu sample."""
    try:
        function = getattr(dll, name)
    except AttributeError as error:
        raise RuntimeError(f'SLM vendor DLL does not export {name}') from error
    function.argtypes = arguments
    function.restype = ctypes.c_int
    return function


def _call(function, name, *args):
    """Check the vendor status and surface operation-specific errors."""
    result = function(*args)
    if result != 0:
        raise RuntimeError(f'SLM {name} returned vendor status {result}')
    return result


class _DLLDisplay:
    """Own a vendor window and keep the most recently submitted byte buffer alive."""

    def __init__(self, config, shape):
        """Configure the vendor window for a separately verified native monitor number."""
        if config.dll_monitor_no is None:
            raise ValueError('Configure dll_monitor_no explicitly for the selected monitor')
        self.monitor = _monitor(config.monitor_index, shape)
        self.dll_monitor_no = config.dll_monitor_no
        self.dll = _load_dll(config.dll_path)
        settings = _bind(self.dll, 'Window_Settings', *([ctypes.c_int]*4))
        self._display = _bind(self.dll, 'Window_Array_to_Display', ctypes.c_void_p, *([ctypes.c_int]*4))
        self._terminate = _bind(self.dll, 'Window_Term', ctypes.c_int)
        self._window = config.window_no
        self._frame = None
        try:
            _call(settings, 'Window_Settings', self.dll_monitor_no, self._window, *config.offset_xy)
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup:
                error.add_note(f'DLL window cleanup also failed: {cleanup}')
            raise

    def display(self, frame):
        """Pass a stable owned buffer in vendor (width, height) order."""
        owned = frame.copy()
        rows, cols = owned.shape
        _call(self._display, 'Window_Array_to_Display', owned.ctypes.data, cols, rows, self._window, owned.size)
        self._frame = owned

    def close(self):
        """Release the configured vendor window."""
        _call(self._terminate, 'Window_Term', self._window)
        self._frame = None


class _OpenCVDisplay:
    """Own one HighGUI fullscreen window on a matching physical screen."""

    def __init__(self, config, shape):
        """Create and place the window, leaving frame submission to display()."""
        if tuple(config.offset_xy) != (0, 0):
            raise ValueError('OpenCV fullscreen requires a zero window offset')
        self.monitor = _monitor(config.monitor_index, shape)
        try:
            self._cv = import_module('cv2')
        except ImportError as error:
            raise RuntimeError('Install the hardware-display extras for OpenCV HighGUI') from error
        self._window = f'SLM {config.window_no}'
        self._cv.namedWindow(self._window, self._cv.WINDOW_NORMAL)
        try:
            self._cv.moveWindow(self._window, self.monitor.x, self.monitor.y)
            self._cv.setWindowProperty(self._window, self._cv.WND_PROP_FULLSCREEN, self._cv.WINDOW_FULLSCREEN)
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup:
                error.add_note(f'OpenCV window cleanup also failed: {cleanup}')
            raise

    def display(self, frame):
        """Submit original bytes, pump window events, and verify the rendered image rectangle."""
        cv, window = self._cv, self._window
        cv.imshow(window, frame)
        cv.waitKey(1)
        monitor = self.monitor
        expected = (monitor.x, monitor.y, monitor.width, monitor.height)
        rect = cv.getWindowImageRect(window)
        if rect != expected:
            raise RuntimeError(f'SLM image rectangle {rect} does not match display {expected}')

    def close(self):
        """Destroy only this controller's window and process the close event."""
        try:
            self._cv.destroyWindow(self._window)
        except self._cv.error:
            # A fullscreen window can also be closed externally.
            try:
                self._cv.getWindowImageRect(self._window)
            except self._cv.error:
                return
            raise
        self._cv.waitKey(1)


class SLMController:
    """Expose one SLMDevice-compatible connection with explicit backend switching.

    Initialize, display, and close on the same caller thread. A Qt caller
    should marshal these operations to its GUI thread. Optical settling and
    the lifetime of multi-frame measurement tasks belong to the caller.
    """

    simulated = False

    def __init__(self, shape: tuple[int, int], config: SLMConfig | None = None):
        """Expose the active optical pixels even when the display has eight extra columns."""
        requested = _shape(shape)
        self.shape = SLM_ACTIVE_SHAPE if requested == SLM_DISPLAY_SHAPE else requested
        self._config = config or SLMConfig()
        self._display = self._owner = self._control_dll = None

    @property
    def config(self) -> SLMConfig:
        """Return the immutable settings for the selected backend."""
        return self._config

    @property
    def connected(self) -> bool:
        """Whether a display backend is open."""
        return self._display is not None

    @property
    def monitor(self) -> Monitor | None:
        """Physical display selected for this connection."""
        return None if self._display is None else self._display.monitor

    def _check_thread(self):
        """Keep all window operations on the thread that created the window."""
        if self._owner is not None and self._owner != get_ident():
            raise RuntimeError('Use the thread that initialized the SLM display')

    def initialize(self) -> None:
        """Open the selected backend and apply low-noise mode only when configured."""
        self._check_thread()
        if self.connected:
            return
        backend = _DLLDisplay if self.config.backend == 'dll' else _OpenCVDisplay
        self._display = backend(self.config, self.shape)
        self._owner = get_ident()
        if self.config.low_noise:
            try:
                self.set_slm_low_noise()
            except BaseException as error:
                try:
                    self.close()
                except Exception as cleanup:
                    error.add_note(f'SLM cleanup also failed: {cleanup}')
                raise

    def display(self, frame: np.ndarray) -> None:
        """Pad only the unused right columns before submitting an encoded frame."""
        self._check_thread()
        if not self.connected:
            raise RuntimeError('SLM display is disconnected')
        encoded = _encoded_frame(frame, self.shape)
        if self.shape == SLM_ACTIVE_SHAPE:
            monitor = self.monitor
            if monitor is not None and (monitor.height, monitor.width) == SLM_DISPLAY_SHAPE:
                padded = np.zeros(SLM_DISPLAY_SHAPE, dtype=np.uint8)
                padded[:, :SLM_ACTIVE_SHAPE[1]] = encoded
                encoded = padded
        self._display.display(encoded)

    def close(self) -> None:
        """Close the display. On error retain the handle so the caller can retry."""
        self._check_thread()
        if self.connected:
            self._display.close()
            self._display = self._owner = self._control_dll = None

    def set_backend(self, name: str) -> None:
        """Choose the next backend while disconnected; the caller must finish any active task."""
        if self.connected:
            raise RuntimeError('Close the SLM display before switching backend')
        self._config = replace(self.config, backend=name)

    def set_slm_low_noise(self, enabled: bool = True) -> int:
        """Send the legacy drive-mode command and return its vendor status.

        OpenCV mode loads the separately configured DLL only on this call.
        A zero status acknowledges the command; verify actual device mode on hardware.
        """
        self._check_thread()
        if not self.connected:
            raise RuntimeError('Initialize the SLM before setting the drive mode')
        if self._control_dll is None:
            path = self.config.control_dll_path
            self._control_dll = (self._display.dll if path is None and self.config.backend == 'dll'
                                 else _load_dll(path or self.config.dll_path))
        function = _bind(self._control_dll, 'LcosSetFunction', *([ctypes.c_int]*3))
        return _call(function, 'LcosSetFunction', self.config.slm_id, 1, int(bool(enabled)))
