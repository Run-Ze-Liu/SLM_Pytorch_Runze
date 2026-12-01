"""Serial background work and main-thread SLM display dispatch."""
from concurrent.futures import Future, TimeoutError
from threading import Event

from PyQt5.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot

from .experiment_workflow import TaskCancelled, TaskContext


class _Worker(QObject):
    """Execute one callable at a time on the persistent acquisition thread."""

    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(str, object, object)

    @pyqtSlot(str, object, object)
    def execute(self, name, operation, stop):
        """Run the callable and report either its value or the exception."""
        try:
            value = operation(TaskContext(stop, self.progress.emit))
        except Exception as error:
            self.finished.emit(name, None, error)
        else:
            self.finished.emit(name, value, None)


class QtTaskRunner(QObject):
    """Keep hardware acquisition and long numerical work off the GUI thread."""

    _submit = pyqtSignal(str, object, object)
    progress = pyqtSignal(int, int, str)
    done = pyqtSignal(str, object)
    failed = pyqtSignal(str, str)
    idle = pyqtSignal()
    stopped = pyqtSignal()

    def __init__(self, parent=None):
        """Start the shared Qt worker thread."""
        super().__init__(parent)
        self.busy = False
        self._stop = Event()
        self._thread = QThread(self)
        self._worker = _Worker()
        self._worker.moveToThread(self._thread)
        self._submit.connect(self._worker.execute, Qt.QueuedConnection)
        self._worker.progress.connect(self.progress, Qt.QueuedConnection)
        self._worker.finished.connect(self._finished, Qt.QueuedConnection)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self.stopped)
        self._thread.start()

    def submit(self, name, operation):
        """Submit a task from the GUI thread; each operation receives a TaskContext."""
        if self.busy or not self._thread.isRunning():
            raise RuntimeError('Wait for the current experiment task to finish')
        self._stop = Event()
        self.busy = True
        self._submit.emit(name, operation, self._stop)

    def request_stop(self):
        """Signal cancellation directly, including while the worker event loop is busy."""
        self._stop.set()

    def finish_thread(self):
        """Request asynchronous thread shutdown after the final cleanup operation."""
        self._thread.quit()

    @pyqtSlot(str, object, object)
    def _finished(self, name, value, error):
        """Publish completion on the GUI thread and allow the next operation."""
        self.busy = False
        if isinstance(error, TaskCancelled):
            self.failed.emit(name, str(error))
        elif error is not None:
            detail = '\n'.join(getattr(error, '__notes__', ()))
            message = f'{type(error).__name__}: {error}'
            self.failed.emit(name, f'{message}\n{detail}' if detail else message)
        else:
            self.done.emit(name, value)
        self.idle.emit()


class SLMDisplayBridge(QObject):
    """Dispatch SLM device methods on the GUI thread with per-request acknowledgement."""

    _command = pyqtSignal(str, object, object)

    def __init__(self, parent=None, *, timeout_s=10.):
        """Create the GUI-owned bridge and set the maximum wait for a display command."""
        super().__init__(parent)
        self.device = None
        self.timeout_s = timeout_s
        self._command.connect(self._execute, Qt.QueuedConnection)

    @pyqtSlot(str, object, object)
    def _execute(self, name, args, response):
        """Complete the future for this specific request on the GUI thread."""
        if not response.set_running_or_notify_cancel():
            return
        try:
            if self.device is None:
                raise RuntimeError('Configure the SLM first')
            result = getattr(self.device, name)(*args)
        except Exception as error:
            response.set_exception(error)
        else:
            response.set_result(result)

    def _call(self, name, *args):
        """Allow same-thread calls and queue background calls without blocking Qt."""
        response = Future()
        if QThread.currentThread() == self.thread():
            self._execute(name, args, response)
        else:
            self._command.emit(name, args, response)
        try:
            return response.result(self.timeout_s)
        except TimeoutError as error:
            if response.done():
                return response.result()
            response.cancel()
            raise RuntimeError(f'SLM {name} did not acknowledge within {self.timeout_s:g} s') from error

    @property
    def connected(self):
        """Return the current backend connection state."""
        return self.device is not None and self.device.connected

    @property
    def simulated(self):
        """Identify an explicitly simulated backend."""
        return self.device is not None and self.device.simulated

    @property
    def shape(self):
        """Expose the encoded raster contract for the configured device."""
        return None if self.device is None else self.device.shape

    def initialize(self):
        """Open the currently configured display on the GUI thread."""
        self._call('initialize')

    def display(self, frame):
        """Wait until the GUI thread has submitted this frame to the display API."""
        self._call('display', frame)

    def close(self):
        """Close the backend on its owning GUI thread."""
        if self.device is not None:
            self._call('close')

    def set_backend(self, name):
        """Select the next backend after the current display has closed."""
        self._call('set_backend', name)

    def set_slm_low_noise(self):
        """Send the optional vendor command from the display's owning thread."""
        return self._call('set_slm_low_noise')
