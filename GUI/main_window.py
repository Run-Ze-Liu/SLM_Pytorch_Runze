"""Build the SLM window and translate operator actions into experiment tasks."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path
from threading import Event
from uuid import uuid4

import numpy as np
from PIL import Image
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import QLocale, QSettings, Qt, QTimer
from PyQt5.QtGui import QDoubleValidator
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from usb_scan.core import TriggerServer, USBScan, bmp_files

from data_processing.phase_extraction import phasemap_3step
from data_processing.report import plot_measurement
from hardware_control.camera import CameraConfig, FlirCamController, list_cameras, nearest_camera_roi
from hardware_control.fake_devices import FakeCamController, FakeSLMController
from hardware_control.slm import SLMConfig, SLMController, list_monitors
from slm_optimization.config import RunConfig, load_preset, validate_config
from slm_optimization.interfaces import load_corrections
from slm_optimization.optics import _curvature_phase, _spot_layout, steering_frequency
from slm_optimization.result_paths import CALIBRATION_ROOT, OPTIMIZATION_ROOT, SCAN_ROOT, validate_task_name
from slm_optimization.workflow import _encode_phase, _reconstruct_exported_field, load_exported_phase
from .calibration_workflow import (ANGLES, analyze_calibration, block_camera_center, block_grid,
                                   block_steering_slope, capture_calibration,
                                   captured_means, manual_block_grid,
                                   prepare_calibration, reference_grid)
from .experiment_workflow import (CaptureSettings, _radians, analytic_pattern,
                                  load_npz, load_pattern, read_settings, resolved_correction_sources,
                                  simulate, simulation_amplitude,
                                  simulation_beam_metrics, simulation_phase, simulation_region, write_json,
                                  zernike_phase)
from .parameter_scan import (ScanMeasurementBuffer, build_scan_points, describe_scan_point, export_scan_patterns, generate_scan,
                             load_scan, play_scan, scan_phase_config)


UI_FONT_PT = 12
PLOT_TITLE_PT = 13
PLOT_TEXT_PT = 11
DEFAULT_CAMERA_ROI = (960, 1470, 900, 900)  # Centered on the verified 31×31 acquisition region.
TARGET_FIELDS = {
    'array_shape': 'Array [rows, cols]', 'hg_order': 'HG orders',
    'pitch_x': 'Pitch X', 'pitch_y': 'Pitch Y',
    'waist_row_px': 'Target waist (FFT row px)',
    'positions': 'Cust. centers [[row, col],]', 'angles_deg': 'Angles [°,…]',
    'curvature': 'Design curvature', 'max_steps': 'Max steps',
}
VECTOR_FIELDS = {'spot_amplitude': ('Amplitude factors', 'factor'),
                 'spot_phase': ('Phase offsets (rad)', 'rad')}


class _StatusLine(W.QLabel):
    """Keep status at one line and expose the full message on hover."""

    def __init__(self, text):
        super().__init__()
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
        self.setText(text)

    def setText(self, text):
        self.setToolTip(text)
        super().setText(' · '.join(text.splitlines()))


class MainWindow(W.QMainWindow):
    """Device controls and independent simulation, optimization, measurement, calibration and USB pages."""

    def __init__(self, workflow, runner, bridge, *, simulated=False):
        super().__init__()
        font = self.font()
        font.setPointSize(max(UI_FONT_PT, font.pointSize()))
        self.setFont(font)
        self.workflow, self.runner, self.bridge = workflow, runner, bridge
        self.simulated = simulated
        self.phase = self._phase_is_encoded = None
        self._sim_phase_preview = None
        self._sim_steering_frequency = (0., 0.)
        self._sim_run_config_path = None
        self._sim_curvature_value = 0.
        self._closing = self._cleanup_started = self._can_close = False
        self._completion = None
        self._desired_phases = None
        self._measurement_result_visible = False
        self._saved_measurement_name = None
        self._measurement_slm_shape = None
        self._controls = []
        self.camera_config, self.slm_config = CameraConfig(roi=DEFAULT_CAMERA_ROI), SLMConfig()
        self._replay_path = ''
        self.setWindowTitle('SLM Experiment' + (' · Simulation' if simulated else ''))
        self.resize(1240, 830)
        central = W.QWidget()
        self.setCentralWidget(central)
        self.layout = W.QVBoxLayout(central)
        self._device_bar()
        self.tabs = W.QTabWidget()
        self.layout.addWidget(self.tabs, 1)
        self._simulation_page()
        self._optimization_page()
        self._measurement_page()
        self._calibration_page()
        self._usb_scan_page()
        self._restore_defaults()
        self._track_defaults()
        self.status = W.QLabel()
        self.status.setWordWrap(True)
        self.layout.addWidget(self.status)
        self.progress = W.QProgressBar()
        self.progress.setVisible(False)
        self.layout.addWidget(self.progress)
        runner.progress.connect(self._progress)
        runner.done.connect(self._done)
        runner.failed.connect(self._failed)
        runner.idle.connect(self._idle)
        runner.stopped.connect(self._closed)
        self._device_status()

    def _button(self, label, slot, layout, *, during_task=False):
        """Add a guarded action and register its busy-state behavior."""
        button = W.QPushButton(label)
        button.clicked.connect(lambda: self._guard(slot))
        layout.addWidget(button)
        if not during_task:
            self._controls.append(button)
        return button

    def _check_usb_connection(self):
        """Release the display backend before opening direct USB control of the SLM."""
        if self.runner.busy:
            raise RuntimeError('Wait for the current experiment task before connecting USB')
        if self.bridge.connected:
            self.bridge.close()
            self._device_status()

    def _guard(self, operation):
        """Show errors from input validation and synchronous device operations."""
        if not self.runner.busy:
            self.status.clear()
        try:
            operation()
        except Exception as error:
            self.status.setText(f'{type(error).__name__}: {error}')
        self._device_status()

    def _page(self, name):
        """Keep the controls at their content height and let the plot use the remaining space."""
        page = W.QWidget()
        grid = W.QVBoxLayout(page)
        pane = W.QWidget()
        pane.setSizePolicy(W.QSizePolicy.Preferred, W.QSizePolicy.Fixed)
        controls = W.QVBoxLayout(pane)
        controls.setContentsMargins(10, 10, 10, 10)
        grid.addWidget(pane)
        figure = Figure(layout='constrained')
        canvas = FigureCanvasQTAgg(figure)
        result = W.QWidget()
        result_layout = W.QVBoxLayout(result)
        result_layout.setContentsMargins(0, 0, 0, 0)
        # Each result canvas supports rectangle zoom, pan, and restoring its original view.
        result_layout.addWidget(NavigationToolbar2QT(canvas, result))
        result_layout.addWidget(canvas, 1)
        grid.addWidget(result, 1)
        self.tabs.addTab(page, name)
        return controls, canvas

    @staticmethod
    def _forms(panel, count, *, stretches=None):
        """Add side-by-side groups of labeled controls at the top of a page."""
        row = W.QHBoxLayout()
        panel.addLayout(row)
        forms = [W.QFormLayout() for _ in range(count)]
        for form, stretch in zip(forms, stretches if stretches is not None else (1,)*count):
            row.addLayout(form, stretch)
        return forms

    @staticmethod
    def _row(panel):
        """Add a horizontal row of related actions."""
        row = W.QHBoxLayout()
        panel.addLayout(row)
        return row

    @staticmethod
    def _line(form, label, default=''):
        """Add a labeled line edit with a selectable text default."""
        entry = W.QLineEdit(str(default))
        form.addRow(label, entry)
        return entry

    def _path(self, form, label, *, directory=False):
        """Add a path field with a browse action."""
        host, entry = self._path_widgets(label, directory=directory)
        form.addRow(label, host)
        return entry

    def _path_widgets(self, label, *, directory=False):
        """Build a path field and its Browse button for a form or grid."""
        host = W.QWidget()
        row = W.QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        entry = W.QLineEdit()
        row.addWidget(entry)

        def browse():
            """Replace the entry when the dialog has a selection."""
            if directory:
                path = W.QFileDialog.getExistingDirectory(self, label, entry.text())
            else:
                path, _ = W.QFileDialog.getOpenFileName(self, label, entry.text())
            if path:
                entry.setText(path)
        self._button('Browse…', browse, row)
        return host, entry

    @staticmethod
    def _choice(form, label, choices):
        """Create a fixed-choice field."""
        entry = W.QComboBox()
        entry.addItems(choices)
        form.addRow(label, entry)
        return entry

    def _device_bar(self):
        """Expose device status and occasional setup controls globally."""
        bar = W.QHBoxLayout()
        self.layout.addLayout(bar)
        self.devices = W.QLabel()
        bar.addWidget(self.devices, 1)
        self._button('Device Settings', self._device_dialog, bar)
        self._button('Preview Camera', self._preview_camera, bar)
        self.stop = self._button('Stop', lambda: self.runner.request_stop(), bar, during_task=True)
        self.stop.setEnabled(False)

    def _device_status(self):
        """Show uniform connection states for real and mock hardware."""
        def state(device):
            """Return a short status for a device or bridge."""
            return ('Simulated' if device.simulated else 'Connected') if device and device.connected else 'Disconnected'
        self.devices.setText(f'Camera  {state(self.workflow.camera)}     SLM  {state(self.bridge)}')

    def _device_dialog(self):
        """Edit device settings and connect one device at a time."""
        dialog = W.QDialog(self)
        dialog.setFont(self.font())
        dialog.setWindowTitle('Device Settings')
        body = W.QVBoxLayout(dialog)
        form = W.QFormLayout()
        body.addLayout(form)
        cam = self.camera_config
        slm = self.slm_config
        serial = W.QComboBox()
        form.addRow('Camera serial', serial)
        exposure = self._line(form, 'Exposure (µs, keep if blank)', cam.exposure_us or '')
        auto = W.QCheckBox()
        auto.setChecked(self._user_settings().value('auto_exposure', False, type=bool) if not self.simulated else False)
        form.addRow('Enable auto exposure', auto)
        gain = self._line(form, 'Gain (dB)', '' if cam.gain_db is None else cam.gain_db)
        roi = self._line(form, 'ROI [x, y, width, height]', json.dumps(cam.roi) if cam.roi else '')
        fmt = self._line(form, 'Pixel format', cam.pixel_format or '')
        timeout = self._line(form, 'Timeout (ms)', cam.timeout_ms)
        backend = self._choice(form, 'SLM backend', ['opencv', 'dll'])
        backend.setCurrentText(slm.backend)
        monitor = W.QComboBox()
        form.addRow('SLM screen', monitor)
        native = self._line(form, 'DLL monitor number', '' if slm.dll_monitor_no is None else slm.dll_monitor_no)
        dll = self._line(form, 'Display DLL', slm.dll_path or '')
        control = self._line(form, 'Drive-control DLL', slm.control_dll_path or '')
        replay = self._path(form, 'Camera replay NPY')
        replay.setText(self._replay_path)
        replay.setPlaceholderText('Blank uses optical simulation')
        if not self.simulated:
            replay.parentWidget().hide()
            form.labelForField(replay.parentWidget()).hide()
        original_controls = len(self._controls)-1  # Exclude the replay file selector.
        message = W.QLabel()
        message.setWordWrap(True)
        body.addWidget(message)

        def refresh_cameras():
            """List attached cameras without changing the saved selection or opening one."""
            selected = serial.currentData() or cam.serial
            serial.clear()
            if self.simulated:
                serial.addItem('Simulated camera', None)
                return
            try:
                detected = list_cameras()
                for number in detected:
                    serial.addItem(number, number)
                if not detected:
                    serial.addItem('No FLIR camera detected', None)
                index = serial.findData(selected)
                if index >= 0:
                    serial.setCurrentIndex(index)
            except RuntimeError as error:
                serial.addItem('Camera detection unavailable', None)
                message.setText(str(error))

        def refresh_screens():
            """List physical displays and retain the selected screen when present."""
            selected = monitor.currentData()
            if selected is None:
                selected = slm.monitor_index
            monitor.clear()
            try:
                screens = list_monitors()
                for screen in screens:
                    monitor.addItem(f'{screen.index}: {screen.name} ({screen.width}×{screen.height})', screen.index)
                if not screens:
                    monitor.addItem('No screens detected', None)
                index = monitor.findData(selected)
                if index >= 0:
                    monitor.setCurrentIndex(index)
            except RuntimeError as error:
                monitor.addItem('Screen detection unavailable', None)
                message.setText(str(error))

        refresh_cameras()
        refresh_screens()

        def save_settings():
            """Freeze the input fields before submitting a worker task."""
            selected_roi = nearest_camera_roi(json.loads(roi.text())) if roi.text().strip() else None
            roi.setText(json.dumps(selected_roi) if selected_roi is not None else '')
            self.camera_config = CameraConfig(
                serial.currentData(), float(exposure.text()) if exposure.text() else None,
                float(gain.text()) if gain.text() else None, selected_roi,
                fmt.text() or None, int(timeout.text()))
            self.slm_config = SLMConfig(
                backend=backend.currentText(), monitor_index=monitor.currentData(),
                dll_path=dll.text() or None, control_dll_path=control.text() or None,
                dll_monitor_no=int(native.text()) if native.text() else None,
                window_no=slm.window_no, offset_xy=slm.offset_xy, low_noise=slm.low_noise, slm_id=slm.slm_id)
            self._replay_path = replay.text()
            self._save_device_defaults()
            if not self.simulated:
                self._user_settings().setValue('auto_exposure', auto.isChecked())

        def camera_connect():
            """Open the selected camera on the acquisition thread."""
            save_settings()
            source = replay.text().strip()
            config = self.camera_config
            auto_exposure = auto.isChecked()
            def connect(task):
                """Instantiate and open the camera on its owning thread."""
                if self.workflow.camera and self.workflow.camera.connected:
                    self.workflow.camera.close()
                if self.simulated:
                    frames = np.load(source, allow_pickle=False) if source else None
                    replay_config = config
                    if frames is not None and tuple(config.roi or ()) == DEFAULT_CAMERA_ROI:
                        x, y, width, height = DEFAULT_CAMERA_ROI
                        if frames.ndim >= 2 and (x+width > frames.shape[-1] or y+height > frames.shape[-2]):
                            replay_config = replace(config, roi=None)
                    camera = FakeCamController(frames, replay_config)
                else:
                    camera = FlirCamController(config)
                camera.initialize()
                if not self.simulated and auto_exposure:
                    try:
                        camera.reset_exposure()
                    except Exception:
                        camera.close()
                        raise
                self.workflow.camera = camera
            self._submit('Connect camera', connect)
            dialog.accept()

        def slm_connect():
            """Open or switch the selected display from the GUI thread."""
            if self.usb_controller.status()['connected']:
                raise RuntimeError('Disconnect USB Scan before connecting the DVI display backend')
            save_settings()
            if self.simulated:
                shape = self._fake_slm_shape()
            else:
                index = self.slm_config.monitor_index
                monitor = next((item for item in list_monitors() if item.index == index), None)
                if monitor is None:
                    raise ValueError('Select a detected SLM screen before connecting')
                shape = monitor.height, monitor.width
            self.bridge.close()
            self.bridge.device = FakeSLMController(shape) if self.simulated else SLMController(shape, self.slm_config)
            self.bridge.initialize()
            dialog.accept()

        def camera_close():
            """Queue camera shutdown and return to the main window."""
            if self.workflow.camera:
                self._submit('Disconnect camera', lambda task: self.workflow.camera.close())
            dialog.accept()

        for name, action in [('Connect / apply camera settings', camera_connect),
                             ('Disconnect camera', camera_close), ('Refresh cameras', refresh_cameras),
                             ('Connect / apply SLM settings', slm_connect), ('Disconnect SLM', self.bridge.close),
                             ('Refresh screens', refresh_screens),
                             ('Request SLM low noise', self.bridge.set_slm_low_noise),
                             ('Save settings', save_settings)]:
            self._button(name, action, body)
        # Dialog widgets are temporary and do not participate in the main window busy state.
        del self._controls[original_controls:]
        dialog.exec_()

    @staticmethod
    def _user_settings():
        """Keep operator defaults outside task archives and bundled presets."""
        return QSettings('SLM Research', 'SLM_Pytorch_clean')

    def _save_device_defaults(self):
        """Remember applied camera and SLM settings for the next launch."""
        if not self.simulated:
            values = {'camera': asdict(self.camera_config), 'slm': asdict(self.slm_config)}
            settings = self._user_settings()
            settings.setValue('devices', json.dumps(values, default=str))
            settings.sync()

    def _save_defaults(self):
        """Remember visible numerical inputs without changing any experiment preset."""
        values = {
            'base_config': self._base_config.snapshot(),
            'zernike': self._zernike,
            'target_fields': {key: entry.text() for key, entry in self.target_fields.items()},
            'target_vectors': {key: entry.text() for key, entry in self.target_vectors.items()},
            'target_mode': self.target_mode.currentText(),
            'task_name': self.optimization_name.text(), 'output': self.output.text(),
            'simulation': {key: entry.text() for key, entry in self._simulation_fields().items()},
            'pattern_kind': self.pattern_kind.currentText(), 'pattern_args': self.pattern_args.text(),
            'sim_correction_file': self.sim_correction_file.text(),
            'sim_correction_enabled': self.sim_correction.isChecked(),
            'sim_subtract_curvature': self.sim_subtract_curvature.isChecked(),
            'sim_curvature': self.sim_curvature.text(),
            'measurement': {key: getattr(self, key).text() for key in
                            ('repeats', 'settle', 'discard', 'match_radius', 'reference_beam',
                             'measure_curvature', 'scan_dwell')},
            'calibration': {key: getattr(self, key).text() for key in
                            ('cal_area', 'cal_waist', 'cal_counts', 'cal_block', 'cal_slm_file',
                             'cal_preset', 'cal_name')},
            'scan_kind': self.scan_kind.currentText(), 'scan_geometry': self._scan_geometry_json,
            'measure_subtract_curvature': self.measure_subtract_curvature.isChecked(),
            'cal_analysis_options': self.cal_analysis_options.isChecked(),
        }
        settings = self._user_settings()
        settings.setValue('simulated_controls' if self.simulated else 'controls', json.dumps(values, default=str))
        settings.sync()

    def _restore_defaults(self):
        """Restore the last edited controls, leaving a fresh install's defaults visible."""
        settings = self._user_settings()
        if not self.simulated:
            try:
                devices = json.loads(settings.value('devices', '{}'))
                self.camera_config = CameraConfig(**devices.get('camera', asdict(self.camera_config)))
                self.slm_config = SLMConfig(**devices.get('slm', asdict(self.slm_config)))
            except (TypeError, ValueError):
                pass  # Device preferences are independent of the Optimize controls.
        try:
            values = json.loads(settings.value('simulated_controls' if self.simulated else 'controls', '{}'))
            if 'base_config' in values:
                base = values['base_config']
                for key in ('hardware_shape', 'pixel_pitch_m', 'array_shape', 'mask_radii',
                            'steering_deg', 'phase_offsets_deg', 'output_spacing_m', 'hg_order'):
                    if base.get(key) is not None:
                        base[key] = tuple(base[key])
                self._set_config(RunConfig(**base))
            self._load_gui_options(values)
            for key, value in values.get('target_fields', {}).items():
                if key in self.target_fields:
                    self.target_fields[key].setText(value)
            for key, value in values.get('target_vectors', {}).items():
                if key in self.target_vectors:
                    self.target_vectors[key].setText(value)
            self.target_mode.setCurrentText(values.get('target_mode', self.target_mode.currentText()))
            self.optimization_name.setText(values.get('task_name', self.optimization_name.text()))
            self.output.setText(values.get('output', self.output.text()))
            for key, value in values.get('simulation', {}).items():
                if key in self._simulation_fields():
                    self._simulation_fields()[key].setText(value)
            self.pattern_kind.setCurrentText(values.get('pattern_kind', self.pattern_kind.currentText()))
            self.pattern_args.setText(values.get('pattern_args', self.pattern_args.text()))
            self.sim_correction_file.setText(values.get('sim_correction_file', ''))
            self.sim_correction.setChecked(values.get('sim_correction_enabled', False))
            self.sim_subtract_curvature.setChecked(values.get('sim_subtract_curvature', False))
            self.sim_curvature.setText(values.get('sim_curvature', self.sim_curvature.text()))
            self._sim_curvature_value = float(self.sim_curvature.text())
            for key, value in values.get('measurement', {}).items():
                if hasattr(self, key):
                    getattr(self, key).setText(value)
            for key, value in values.get('calibration', {}).items():
                if hasattr(self, key):
                    getattr(self, key).setText(value)
            self.scan_kind.setCurrentText(values.get('scan_kind', self.scan_kind.currentText()))
            self._scan_geometry_json = values.get('scan_geometry', self._scan_geometry_json)
            self.measure_subtract_curvature.setChecked(values.get('measure_subtract_curvature', False))
            self.cal_analysis_options.setChecked(values.get('cal_analysis_options', False))
        except (TypeError, ValueError, KeyError, OSError):
            pass  # A damaged local preference must not prevent the GUI opening.

    def _track_defaults(self):
        """Save edits on focus change and after choosing a different mode."""
        fields = [*self.target_fields.values(), *self.target_vectors.values(),
                  self.optimization_name, self.output, *self._simulation_fields().values(),
                  self.sim_curvature, self.pattern_args, self.sim_correction_file]
        fields += [getattr(self, key) for key in
                   ('repeats', 'settle', 'discard', 'match_radius', 'reference_beam',
                    'measure_curvature', 'scan_dwell', 'cal_area', 'cal_waist',
                    'cal_counts', 'cal_block', 'cal_slm_file', 'cal_preset', 'cal_name')]
        for entry in fields:
            entry.editingFinished.connect(self._save_defaults)
        self.target_mode.currentTextChanged.connect(self._save_defaults)
        self.scan_kind.currentTextChanged.connect(self._save_defaults)
        self.pattern_kind.currentTextChanged.connect(self._save_defaults)
        for checkbox in (self.sim_correction, self.sim_subtract_curvature,
                         self.measure_subtract_curvature, self.cal_analysis_options):
            checkbox.toggled.connect(self._save_defaults)

    def _fake_slm_shape(self):
        """Use the selected archive or the active page's own device geometry."""
        page = self.tabs.tabText(self.tabs.currentIndex())
        if page == 'Measurement' and self._measurement_slm_shape is not None:
            return self._measurement_slm_shape
        if page == 'Simulation':
            return self._simulation_settings()[0].hardware_shape
        if page == 'Calibration':
            captured = self.cal_capture_folder.text().strip()
            if captured:
                inputs = read_settings(Path(captured)/'calibration.json')['inputs']
                return tuple(inputs['config']['hardware_shape'])
            options = json.loads(self._scan_geometry_json)
            return self._calibration_config(options=options, block=self.scan_kind.currentText() == 'SLM block')[0].hardware_shape
        return RunConfig().hardware_shape

    def _simulation_page(self):
        """Build controls for standalone SLM patterns, import/export and propagation."""
        panel, self.sim_canvas = self._page('Simulation')
        self.sim_metrics = W.QLabel()
        self.sim_metrics.setWordWrap(True)
        self.sim_canvas.parentWidget().layout().addWidget(self.sim_metrics)
        form, geometry, optics = self._forms(panel, 3)
        pattern = W.QHBoxLayout()
        pattern_kind_form, pattern_args_form = W.QFormLayout(), W.QFormLayout()
        self.pattern_kind = self._choice(pattern_kind_form, 'Pattern', ['Flat', 'Steering', 'Random', 'Zernike'])
        self.pattern_args = self._line(pattern_args_form, 'Parameters (JSON)', '[0]')
        pattern.addLayout(pattern_kind_form, 1)
        pattern.addLayout(pattern_args_form, 1)
        form.addRow(pattern)
        self.sim_pad = self._line(form, 'FFT pad factor')
        file_control = W.QWidget()
        file_row = W.QHBoxLayout(file_control)
        file_row.setContentsMargins(0, 0, 0, 0)
        self.sim_file = W.QLineEdit()
        self.sim_file.setReadOnly(True)
        self.sim_file.setPlaceholderText('Select a phase file')
        file_row.addWidget(self.sim_file)
        self._button('Browse…', self._browse_phase, file_row).setObjectName('browsePhase')
        self.sim_use_phase_file = W.QCheckBox('Phase file')
        self.sim_use_phase_file.setToolTip('Generate pattern reads the selected file and uses the beam settings on this page')
        form.addRow(self.sim_use_phase_file, file_control)
        self.pattern_kind.currentTextChanged.connect(
            lambda kind: self.pattern_args.setText(
                {'Flat': '[0]', 'Steering': '[0, 0]', 'Random': '[1]',
                 'Zernike': '[[2, 0, 1]]'}[kind]))
        self.sim_shape = self._line(geometry, 'SLM [rows, cols]')
        self.sim_width = self._line(geometry, 'Input widths [row, col]')
        self.sim_subtract_curvature = W.QCheckBox('Curvature number')
        self.sim_subtract_curvature.setToolTip('Subtract this curvature from the propagated image phase')
        self.sim_curvature = self._line(geometry, self.sim_subtract_curvature, '0')
        self.sim_curvature.setToolTip('Press Enter to apply the number')
        validator = QDoubleValidator(self.sim_curvature)
        locale = QLocale.c()
        locale.setNumberOptions(QLocale.RejectGroupSeparator)
        validator.setLocale(locale)
        self.sim_curvature.setValidator(validator)
        self.sim_curvature.returnPressed.connect(self._commit_sim_curvature)
        self.sim_subtract_curvature.toggled.connect(self._refresh_sim_phase)
        self.sim_wavelength = self._line(optics, 'Wavelength (nm)')
        self.sim_focal = self._line(optics, 'Focal lengths [row, col] (m)')
        self.sim_focal.setToolTip('null displays image pixels; focal lengths set the image-plane axes in µm')
        self.sim_correction = W.QCheckBox('SLM correction NPY')
        self.sim_correction.setToolTip('Apply the selected SLM phase correction')
        correction_file, self.sim_correction_file = self._path_widgets('SLM correction NPY')
        optics.addRow(self.sim_correction, correction_file)
        self.sim_correction_file.setPlaceholderText('Optional')
        actions = self._row(panel)
        self._button('Generate pattern', self._generate, actions).setObjectName('generatePattern')
        self._button('Save phase', self._save_phase, actions)
        self._button('Propagate', self._simulate, actions).setObjectName('propagatePattern')
        self._button('Display on SLM', self._display_phase, actions)
        actions.setSpacing(8)
        for index in range(actions.count()):
            actions.setStretch(index, 1)
        self._set_simulation(RunConfig())

    def _optimization_page(self):
        """Build single-run optimizer controls and result visualizations."""
        panel, self.opt_canvas = self._page('Optimize')
        setup = self._row(panel)
        self.preset = W.QComboBox()
        self.preset.addItems(['tem00_11x11', 'tem00_31x31', 'tem01_11x11', 'source_start_slm'])
        setup.addWidget(self.preset)
        self._button('Load preset', lambda: self._import_preset(self.preset.currentText()), setup)
        self._button('Import preset…', self._browse_preset, setup)
        self._button('Export preset…', self._export_preset, setup)
        self._button('Advanced Settings…', self._advanced, setup).setObjectName('optimizeAdvancedSettings')
        self._button('Load Curvature…', self._load_curvature_calibration, setup)
        setup.setSpacing(8)
        for index in range(setup.count()):
            setup.setStretch(index, 1)
        run_settings = self._row(panel)
        name_fields, paths, limits = W.QFormLayout(), W.QFormLayout(), W.QFormLayout()
        run_settings.addLayout(name_fields, 2)
        run_settings.addLayout(paths, 3)
        run_settings.addLayout(limits)
        self.optimization_name = self._line(name_fields, 'Task name')
        self.output = self._path(paths, 'Results folder', directory=True)
        self.compact_results = W.QCheckBox('Minimal output')
        self.compact_results.setChecked(True)
        self.compact_results.setToolTip('Save only files needed to load the run and use it in Measurement.')
        run_settings.addWidget(self.compact_results)
        self._controls.append(self.compact_results)
        max_steps = self._line(limits, TARGET_FIELDS['max_steps'])
        max_steps.setMaximumWidth(110)
        geometry, mode, vectors = self._forms(panel, 3, stretches=(3, 2, 4))
        self.target_fields = {'max_steps': max_steps}
        self.target_fields['array_shape'] = self._line(geometry, TARGET_FIELDS['array_shape'])
        pitches = W.QHBoxLayout()
        pitch_x_form, pitch_y_form = W.QFormLayout(), W.QFormLayout()
        self.target_fields['pitch_x'] = self._line(pitch_x_form, TARGET_FIELDS['pitch_x'])
        self.target_fields['pitch_y'] = self._line(pitch_y_form, TARGET_FIELDS['pitch_y'])
        pitches.addLayout(pitch_x_form, 1)
        pitches.addLayout(pitch_y_form, 1)
        geometry.addRow(pitches)
        self.target_fields['waist_row_px'] = self._line(geometry, TARGET_FIELDS['waist_row_px'])
        self.target_fields['positions'] = self._line(vectors, TARGET_FIELDS['positions'])

        mode_row = W.QHBoxLayout()
        mode_form, hg_order_form = W.QFormLayout(), W.QFormLayout()
        self.target_mode = self._choice(mode_form, 'Mode', ['tem00', 'tem01', 'hg'])
        self.target_fields['hg_order'] = self._line(hg_order_form, TARGET_FIELDS['hg_order'])
        mode_row.addLayout(mode_form, 1)
        mode_row.addLayout(hg_order_form, 1)
        mode.addRow(mode_row)
        self.target_fields['angles_deg'] = self._line(mode, TARGET_FIELDS['angles_deg'])
        self.target_fields['curvature'] = self._line(mode, TARGET_FIELDS['curvature'])

        self.target_fields['pitch_x'].setToolTip('Column spacing as a fraction of the FFT column count')
        self.target_fields['pitch_y'].setToolTip('Row spacing as a fraction of the FFT row count')
        self.target_fields['waist_row_px'].setToolTip(
            'TEM00-equivalent 1/e² intensity radius in FFT row pixels, before any per-beam width correction')
        self.target_vectors = {key: self._line(vectors, label) for key, (label, _) in VECTOR_FIELDS.items()}
        self.target_vectors['spot_amplitude'].setPlaceholderText('Default: 1 per beam · or [values]')
        self.target_vectors['spot_phase'].setPlaceholderText('Default: 0 rad per beam · or [values]')
        self.target_fields['positions'].setToolTip('null uses the regular array; coordinates are offsets from center')
        self.target_fields['hg_order'].setToolTip('Hermite–Gaussian orders [m, n]')
        self.target_fields['angles_deg'].setToolTip('null uses 90 degrees; otherwise supply one angle per beam')
        self.target_vectors['spot_amplitude'].setToolTip('One amplitude multiplier for the whole beam, in beam order')
        self.target_vectors['spot_phase'].setToolTip('One phase offset in radians for the whole beam, in beam order')
        self.target_mode.currentTextChanged.connect(
            lambda name: self.target_fields['hg_order'].setEnabled(name == 'hg'))
        actions = self._row(panel)
        self._button('Preview Target', self._preview_target, actions).setObjectName('previewTarget')
        self._button('Optimize', self._optimize, actions).setObjectName('optimize')
        self._button('Use exported phase in Simulation', self._use_export, actions).setObjectName('useExportInSimulation')
        self._button('Start Scan…', self._start_parameter_scan, actions).setObjectName('startParameterScan')
        actions.setSpacing(8)
        for index in range(actions.count()):
            actions.setStretch(index, 1)
        status = self._row(panel)
        self.run_label = _StatusLine('No optimization run')
        self.scan_generation_status = _StatusLine('')
        status.addWidget(self.run_label, 2)
        status.addWidget(self.scan_generation_status, 1)
        self._import_preset(self.preset.currentText())

    def _measurement_page(self):
        """Keep acquisition, evaluation and manual target feedback on one page."""
        panel, self.measure_canvas = self._page('Measurement')
        source = self._row(panel)
        self.measure_run_folder = W.QLineEdit()
        self.measure_run_folder.setReadOnly(True)
        self.measure_run_folder.setPlaceholderText('Choose the folder containing config.json and phase_export.npy')
        label = W.QLabel('Optimization run folder')
        label.setBuddy(self.measure_run_folder)
        source.addWidget(label)
        source.addWidget(self.measure_run_folder, 1)
        self._button('Browse…', self._select_measurement_run, source).setObjectName('selectMeasurementRun')
        self._button('Load SLM correction…', self._apply_slm_calibration, source).setObjectName(
            'loadMeasurementSLMCorrection')
        self._button('Reference Phase…', self._apply_reference_phase, source).setToolTip(
                    'Load the camera reference phase for analysis of the measured interference frames.')
        self._button('Clear Corrections', self._clear_calibration, source)

        
        frames, settling, buffer, match, feedback = self._forms(panel, 5)
        self.repeats = self._line(frames, 'Frames per phase', 1)
        self.settle = self._line(settling, 'Settle (s)', 0 if self.simulated else .3)
        self.discard = self._line(buffer, 'Discard frames', 0 if self.simulated else 1)
        self.discard.setToolTip('Number of buffered camera frames to discard after changing the SLM pattern.')
        self.match_radius = self._line(match, 'Match radius (px)', 8)
        self.match_radius.setToolTip('Maximum distance from a predicted lattice point to a fitted camera peak')
        self.reference_beam = self._line(feedback, 'Feedback beam ID', '[0, 0]')
#        for entry in (self.repeats, self.settle, self.discard, self.match_radius, self.reference_beam):
#            entry.setMaximumWidth(90)
        capture = self._row(panel)
        self._button('Preview patterns', self._preview_measurement_patterns, capture).setObjectName(
            'previewMeasurementPatterns')
        self.measure_signal = self._button('Intensity (Block ref.)', self._capture_measurement, capture)
        self.measure_signal.setObjectName('captureMeasurement')
        self.measure_signal.setToolTip('Block the external reference, if present, before capturing signal intensity.')
        self.measure_interference = self._button('Extracting Phase', self._capture_interference, capture)
        self.measure_interference.setObjectName('captureInterference')
        self.measure_interference.setToolTip('Unblock the external reference before capturing I₀, I₁₂₀ and I₂₄₀.')
        self.measure_slm_status = _StatusLine('SLM capture correction: preset default')
        capture.addWidget(self.measure_slm_status, 1)
        self._scan_measurement_buffer = None
        self._parameter_scan_folder = None
        self._parameter_scan_remaining = []
        self._parameter_playback_id = None
        archives = self._row(panel)
        self.measure_data_folder = W.QLineEdit()
        self.measure_data_folder.setReadOnly(True)
        self.measure_data_folder.setPlaceholderText('Optional · analyze an existing measurement folder')
        label = W.QLabel('Measurement folder')
        label.setBuddy(self.measure_data_folder)
        archives.addWidget(label)
        archives.addWidget(self.measure_data_folder, 1)
        self._button('Browse…', self._select_measurement_folder, archives).setObjectName('selectMeasurementFolder')
        self.measure_subtract_curvature = W.QCheckBox('Subtract curvature')
        self.measure_subtract_curvature.setToolTip('Subtract the entered quadratic phase before computing phase statistics')
        archives.addWidget(self.measure_subtract_curvature)
        self.measure_curvature = W.QLineEdit('0')
        self.measure_curvature.setMaximumWidth(80)
        self.measure_curvature.setToolTip('Curvature number. Press Enter to apply.')
        archives.addWidget(self.measure_curvature)
        self._controls.extend((self.measure_subtract_curvature, self.measure_curvature))
        self.measure_curvature.returnPressed.connect(lambda: self._guard(self._reanalyze_measurement_curvature))
        self.measure_subtract_curvature.toggled.connect(lambda: self._guard(self._reanalyze_measurement_curvature))
        actions = self._row(panel)
        analyze = self._button('Analyze', self._analyze, actions)
        self.measure_analyze = analyze
        analyze.setObjectName('analyzeMeasurement')
        analyze.setToolTip('If the measurement looks wrong or peak matching fails, narrow the camera ROI '
                           'in Device Settings to include only the beam array, then capture again.')
        self._button('Export Target Config…', self._export_target_config, actions).setObjectName('exportTargetConfig')
        save_report = self._button('Save Report…', self._save_measurement, actions)
        self.measure_save = save_report
        save_report.setObjectName('saveMeasurementReport')
        save_report.setToolTip('Save measurement and report under the selected optimization task')
        
        self.measure_status = _StatusLine('No measurement')
        actions.addWidget(self.measure_status, 1)
        playback = self._row(panel)
        self._button('Play Scan…', self._open_parameter_scan, playback).setObjectName('openParameterScan')
        self.scan_next = self._button('Next', lambda: self._play_parameter_scan(False), playback)
        self.scan_auto = self._button('Auto Play', lambda: self._play_parameter_scan(True), playback)
        self.scan_save = self._button('Save Scan…', self._save_parameter_scan, playback)
        self.scan_save.setObjectName('saveParameterScan')
        self.scan_export = self._button('Export Scan BMPs', self._export_scan_bmps, playback)
        self.scan_export.setToolTip('Save corrected zero-degree patterns without displaying them or capturing images.')
        self.scan_next.setObjectName('nextParameterScan')
        self.scan_auto.setObjectName('autoParameterScan')
        playback.addWidget(W.QLabel('Dwell (s)'))
        self.scan_dwell = W.QLineEdit('1')
        self.scan_dwell.setMaximumWidth(70)
        playback.addWidget(self.scan_dwell)
        playback.addWidget(W.QLabel('Input intensity used'))
        self.scan_input_power = W.QLineEdit()
        self.scan_input_power.setPlaceholderText('Optional · Next only')
        self.scan_input_power.setMaximumWidth(190)
        playback.addWidget(self.scan_input_power)
        self._controls.extend((self.scan_dwell, self.scan_input_power))
        self.scan_playback_status = _StatusLine('No parameter scan loaded')
        playback.addWidget(self.scan_playback_status, 1)
        self._update_scan_playback()
        self.metrics = W.QPlainTextEdit()
        self.metrics.setReadOnly(True)
        self.beam_table = W.QTableWidget(0, 5)
        self.beam_table.setHorizontalHeaderLabels(['Beam', 'Row', 'Col', 'Fitted peak', 'Phase (rad)'])
        self.beam_table.horizontalHeaderItem(3).setToolTip('Fitted Gaussian peak intensity above the local background')
        self.beam_table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.beam_table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.measure_result_tabs = W.QTabWidget()
        self.measure_result_tabs.addTab(self.metrics, 'Evaluation')
        self.measure_result_tabs.addTab(self.beam_table, 'Beam fits')
        self._button('Clear Measurement', self._clear_current_measurement, playback).setToolTip(
                    'Discard unsaved measurements and unload the selected run and scan. Saved archives remain available.')
        result_layout = self.measure_canvas.parentWidget().layout()
        result_layout.removeWidget(self.measure_canvas)
        self.measure_splitter = W.QSplitter(Qt.Vertical)
        self.measure_splitter.addWidget(self.measure_canvas)
        self.measure_splitter.addWidget(self.measure_result_tabs)
        self.measure_splitter.setStretchFactor(0, 3)
        self.measure_splitter.setStretchFactor(1, 1)
        self.measure_splitter.setChildrenCollapsible(False)
        result_layout.addWidget(self.measure_splitter)
        self._update_measurement_capture()

    def _calibration_page(self):
        """Lay out the three calibration steps and their inspection controls."""
        panel, self.cal_canvas = self._page('Calibration')
        inputs = W.QGridLayout()
        panel.addLayout(inputs)
        inputs.setColumnStretch(1, 2)
        inputs.setColumnStretch(3, 1)
        inputs.setColumnStretch(5, 3)
        self.scan_kind = W.QComboBox()
        self.scan_kind.addItems(['SLM block', 'Reference beam'])
        scan_label = W.QLabel('Scan')
        scan_label.setBuddy(self.scan_kind)
        region_label = W.QLabel()
        self.cal_area = W.QLineEdit('[360, 360]')
        waist_label = W.QLabel('Beam waist (FFT row px)')
        self.cal_waist = W.QLineEdit('20')
        region_label.setBuddy(self.cal_area)
        waist_label.setBuddy(self.cal_waist)
        inputs.addWidget(scan_label, 0, 0)
        inputs.addWidget(self.scan_kind, 0, 1, 1, 3)
        inputs.addWidget(region_label, 1, 0)
        inputs.addWidget(waist_label, 1, 2)
        inputs.addWidget(self.cal_waist, 1, 3)

        self.cal_counts = W.QLineEdit('[5, 5]')
        self.cal_block = W.QLineEdit('[32, 32]')
        correction, self.cal_slm_file = self._path_widgets('SLM correction NPY')
        preset, self.cal_preset = self._path_widgets('Reference beam optimization preset')
        mode_fields = (
            (0, 'Grid [Nx, Ny]', self.cal_counts, self.cal_counts, False),
            (1, 'Block [width, height] (SLM px)', self.cal_block, self.cal_block, False),
            (0, 'SLM correction NPY', correction, self.cal_slm_file, True),
            (1, 'Optimize preset', preset, self.cal_preset, True),
        )
        mode_widgets = []
        for row, title, field, entry, reference_only in mode_fields:
            label = W.QLabel(title)
            label.setBuddy(entry)
            inputs.addWidget(label, row, 4)
            inputs.addWidget(field, row, 5)
            mode_widgets.append((label, field, reference_only))
        self._cal_run = None
        self._scan_geometry_json = '{}'
        stages = self._row(panel)
        task_name = W.QLabel('Task name')
        self.cal_name = W.QLineEdit()
        task_name.setBuddy(self.cal_name)
        stages.addWidget(task_name)
        stages.addWidget(self.cal_name, 1)
        button = self._button('Advanced Settings…', self._calibration_advanced, stages)
        button.setObjectName('calibrationAdvancedSettings')
        self._button('Preview Scan', self._preview_calibration, stages).setObjectName('previewCalibration')
        stages.addSpacing(12)
        self._button('Generate SLM Phase', self._prepare_calibration, stages).setObjectName('prepareCalibration')
        self._button('Camera Scan', self._capture_calibration, stages).setObjectName('captureCalibration')
        self._button('Analyze Scan', self._analyze_calibration, stages).setObjectName('analyzeCalibration')
        folders, analysis = self._forms(panel, 2)
        self.cal_capture_folder = self._path(folders, 'Camera scan folder', directory=True)
        self.cal_analysis_folder = self._path(analysis, 'Analysis folder', directory=True)
        results = self._row(panel)
        self.cal_analysis_options = W.QCheckBox('Use current analysis settings')
        self.cal_analysis_options.setToolTip(
            'Analyze Scan normally uses the settings saved with the selected run. '
            'Check this to reanalyze the saved camera frames with current Advanced analysis values, '
            'such as ROI size or minimum modulation. Fill all required analysis fields. '
            'The saved scan points and SLM patterns are reused.')
        results.addWidget(self.cal_analysis_options)
        self.cal_status = _StatusLine('No calibration selected')
        results.addWidget(self.cal_status, 1)
        self._button('Open Results…', self._open_calibration_results, results)
        self._button('Inspect Point…', self._inspect_calibration_point, results)

        def update_mode(kind):
            reference = kind == 'Reference beam'
            region_label.setText(
                'Region [width, height] (FFT px)' if reference else 'Region [width, height] (SLM px)')
            waist_label.setVisible(reference)
            self.cal_waist.setVisible(reference)
            inputs.addWidget(self.cal_area, 1, 1, 1, 1 if reference else 3)
            for label, field, reference_only in mode_widgets:
                label.setVisible(reference == reference_only)
                field.setVisible(reference == reference_only)

        self.scan_kind.currentTextChanged.connect(update_mode)
        update_mode(self.scan_kind.currentText())

    def _set_config(self, config):
        """Populate editable fields, including any preset-provided target vectors."""
        vector_sources = {key: value for key, value in config.corrections.items() if key in VECTOR_FIELDS}
        vectors = load_corrections(replace(config, corrections=vector_sources))
        texts = {}
        for key, (label, _) in VECTOR_FIELDS.items():
            values = getattr(vectors, key)
            texts[key] = ''
            if values is not None:
                values = values.reshape(config.spot_count, -1)
                if key == 'spot_phase' and config.mode == 'tem01':
                    values = values[:, :1]  # Legacy TEM01 used only the first phase in each pair.
                if not np.all(values == values[:, :1]):
                    raise ValueError(f'{label} has different values within a beam; supply one value per beam')
                texts[key] = json.dumps(values[:, 0].tolist())
        self._base_config = config
        self._loaded_curvature = None
        self.target_mode.setCurrentText(config.mode)
        self.target_fields['hg_order'].setEnabled(config.mode == 'hg')
        py, px = config.pitch_rc
        displayed = {**config.snapshot(), 'pitch_x': px, 'pitch_y': py,
                     'waist_row_px': config.waist_scale*config.waist_row_px_per_scale}
        for key, entry in self.target_fields.items():
            entry.setText(json.dumps(displayed[key]))
        for key, entry in self.target_vectors.items():
            entry.setText(texts[key])
        self.optimization_name.setText(config.name)
        self.output.setText(config.output_root or str(OPTIMIZATION_ROOT))

    def _import_preset(self, path):
        """Read a preset once and replace the panel state with its values."""
        config = load_preset(path)
        extra = read_settings(path).get('gui', {}) if Path(path).is_file() else {}
        self._set_config(config)
        self._load_gui_options(extra)
        if hasattr(self, 'status'):
            self._save_defaults()

    def _load_gui_options(self, values):
        """Restore the optimization export settings from a preset."""
        self._zernike = values.get('zernike', [])

    def _browse_preset(self):
        """Select a JSON preset using the file browser."""
        path = self._file('Import preset', 'JSON (*.json)')
        if path:
            self._import_preset(path)
            self.status.setText(f'Loaded {path}')

    def _preset_values(self):
        """Serialize current values and preserve correction paths when the JSON moves."""
        config = self._config()
        load_corrections(replace(config, corrections={key: config.corrections[key] for key in VECTOR_FIELDS
                                                       if key in config.corrections}))
        values = config.snapshot()
        values.pop('preset_dir')
        values['corrections'] = resolved_correction_sources(config.corrections, config.preset_dir)
        if config.evaluation_target is not None:
            values['evaluation_target']['corrections'] = resolved_correction_sources(
                config.evaluation_target['corrections'], config.preset_dir)
        return {**values, 'gui': {'zernike': self._zernike}}

    def _export_preset(self):
        """Write the current panel and advanced settings to the selected JSON file."""
        path = self._file('Export preset', 'JSON (*.json)', save=True)
        if path:
            path = Path(path).with_suffix('.json')
            write_json(path, self._preset_values())
            self.status.setText(f'Saved {path}')

    def _config(self, *, base=None):
        """Build the numerical configuration from current controls."""
        base = self._base_config if base is None else base
        parse = {key: float for key in ('pitch_x', 'pitch_y', 'waist_row_px', 'curvature')}
        parse['max_steps'] = int
        fields = {key: parse.get(key, json.loads)(entry.text()) for key, entry in self.target_fields.items()}
        for key in ('array_shape', 'hg_order'):
            fields[key] = tuple(fields[key])
        waist_px = fields.pop('waist_row_px')
        factor = base.waist_row_px_per_scale
        fields['waist_scale'] = base.waist_scale if waist_px == base.waist_scale*factor else waist_px/factor
        if fields['pitch_x'] == fields['pitch_y']:
            fields['pitch'] = fields['pitch_x']
        corrections = {k: v for k, v in base.corrections.items() if k not in VECTOR_FIELDS}
        config = replace(base, mode=self.target_mode.currentText(),
                         output_root=self.output.text().strip() or str(OPTIMIZATION_ROOT),
                         corrections=corrections, **fields)
        validate_config(config)
        for key, entry in self.target_vectors.items():
            if entry.text().strip():
                values = json.loads(entry.text())
                label, unit = VECTOR_FIELDS[key]
                if not isinstance(values, list) or len(values) != config.spot_count:
                    raise ValueError(f'{label} requires {config.spot_count} values, one per beam')
                corrections[key] = {'values': values, 'unit': unit}
        return config

    def _usb_scan_page(self):
        """Build USB preload and trigger controls above the ordered file table."""
        self.usb_controller = USBScan()
        self.usb_listener = TriggerServer(self.usb_controller)
        self.usb_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='usb-scan')
        self.usb_future = None
        self.usb_cancel = Event()
        self.usb_paths = ()
        self.usb_closing = self.usb_shutdown_complete = False
        self.usb_preferences = QSettings('SLM Research', 'USBScan')
        page = W.QWidget()
        layout = W.QVBoxLayout(page)
        self.tabs.addTab(page, 'USB Scan')
        controls = W.QWidget()
        self.usb_controls = controls
        self.usb_browse_buttons = []
        controls.setSizePolicy(W.QSizePolicy.Preferred, W.QSizePolicy.Fixed)
        grid = W.QGridLayout(controls)
        grid.setContentsMargins(10, 10, 10, 10)
        layout.addWidget(controls)

        bundled = Path(__file__).resolve().parents[1]/'usb_scan'/'DLL'
        self.usb_dll_folder = W.QLineEdit(str(bundled))
        self.usb_folder = W.QLineEdit()
        for column, label, entry in ((0, 'USB DLL folder', self.usb_dll_folder),
                                     (3, 'BMP folder', self.usb_folder)):
            grid.addWidget(W.QLabel(label), 0, column)
            grid.addWidget(entry, 0, column+1)
            browse = W.QPushButton('Browse…')
            browse.clicked.connect(lambda checked=False, entry=entry: self._usb_browse(entry))
            grid.addWidget(browse, 0, column+2)
            self.usb_browse_buttons.append(browse)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(4, 1)
        self.usb_count = W.QSpinBox()
        self.usb_count.setRange(1, 255)
        self.usb_index = W.QSpinBox()
        self.usb_index.setRange(0, 254)
        self.usb_start_slot = W.QSpinBox()
        self.usb_start_slot.setRange(0, 818)
        self.usb_mode = W.QComboBox()
        self.usb_mode.addItems(['Manual', 'Host trigger (TCP)'])
        self.usb_repeat = W.QCheckBox('Repeat sequence')
        self.usb_host = W.QLineEdit('0.0.0.0')
        self.usb_port = W.QSpinBox()
        self.usb_port.setRange(1, 65535)
        self.usb_port.setValue(5555)
        settings = W.QHBoxLayout()
        grid.addLayout(settings, 1, 0, 1, 6)
        for label, entry in (('USB controllers', self.usb_count), ('Device index', self.usb_index),
                             ('First slot', self.usb_start_slot), ('Control mode', self.usb_mode),
                             ('Listen address', self.usb_host), ('TCP port', self.usb_port)):
            settings.addWidget(W.QLabel(label))
            settings.addWidget(entry, 1)
        settings.addWidget(self.usb_repeat)
        self.usb_buttons = {}
        actions = W.QHBoxLayout()
        grid.addLayout(actions, 2, 0, 1, 6)
        for text, operation in (
                ('Connect USB', self._usb_connect), ('Enable USB / Reboot', self._usb_enable_usb),
                ('Upload BMPs', self._usb_upload), ('Display selected', self._usb_select),
                ('Next', self._usb_next), ('Arm triggers', self._usb_arm),
                ('Stop triggers', self._usb_stop), ('Disconnect USB', self._usb_disconnect)):
            button = self._button(text, operation, actions, during_task=True)
            actions.setStretchFactor(button, 1)
            self.usb_buttons[text] = button
        self.usb_status = W.QLabel('USB disconnected')
        self.usb_status.setWordWrap(True)
        self.usb_message = W.QLabel('')
        self._usb_displayed_error = ''
        self.usb_message.setWordWrap(True)
        grid.addWidget(self.usb_status, 3, 0, 1, 6)
        grid.addWidget(self.usb_message, 4, 0, 1, 6)
        self.usb_dll_folder.setToolTip('Folder containing hpkSLMda.dll and hpkSLMdaLV.dll.')
        self.usb_folder.setToolTip(
            'BMPs directly in this folder, sorted by filename without case sensitivity. '
            'Use zero-padded names such as 01.bmp, 02.bmp; subfolders are excluded.')
        self.usb_count.setToolTip('Expected number of USB-connected controllers; use 1 for one SLM.')
        self.usb_index.setToolTip('Zero-based index of the USB controller; use 0 for one SLM.')
        self.usb_start_slot.setToolTip('First controller memory slot to overwrite; slots range from 0 to 818.')
        self.usb_mode.setToolTip('Select images manually or accept TCP software triggers from the ARTIQ host.')
        self.usb_host.setToolTip(
            'Local listen address. 0.0.0.0 accepts connections on all interfaces; '
            'the ARTIQ host connects to this computer\'s actual IP address.')
        self.usb_port.setToolTip('TCP listening port; use the same port on the ARTIQ host.')
        self.usb_repeat.setToolTip('Return to the first image when advancing past the last image.')
        for name, tip in {
                'Connect USB': 'Open the USB controller and read its serial and mode; close existing DVI control first.',
                'Enable USB / Reboot': 'Switch from DVI to USB mode and reboot. Reconnect after the controller restarts.',
                'Upload BMPs': 'Upload BMPs in filename order, overwriting consecutive slots. Does not select an image.',
                'Display selected': 'Display the selected table entry from controller memory.',
                'Next': 'Display the next image in filename order. After uploading, the first click selects index 0.',
                'Arm triggers': 'Start the TCP listener. First NEXT after arming selects index 0. '
                                'Send NEXT or SELECT <index>, followed by a newline. '
                                'OK confirms the USB command returned; allow optical settling before exposure.',
                'Stop triggers': 'Close the TCP listener and its client connections; retain the USB connection.',
                'Disconnect USB': 'Stop triggers and release USB. Reconnect and upload again before use.',
        }.items():
            self.usb_buttons[name].setToolTip(tip)
        self.usb_status.setToolTip('Last SDK call measures the USB selection command, not optical settling time.')
        self.usb_table = W.QTableWidget(0, 3)
        self.usb_table.setHorizontalHeaderLabels(['Index (0-based)', 'SLM slot', 'BMP filename'])
        self.usb_table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.usb_table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.usb_table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.usb_table.horizontalHeader().setSectionResizeMode(2, W.QHeaderView.Stretch)
        layout.addWidget(self.usb_table, 1)
        for key, entry in (('dll_folder', self.usb_dll_folder), ('folder', self.usb_folder), ('host', self.usb_host)):
            entry.setText(self.usb_preferences.value(key, entry.text()))
        old_dll_folder = Path(__file__).resolve().parents[2]/'SLM_Pytorch_Runze'/'DLL'
        if Path(self.usb_dll_folder.text()) == old_dll_folder:
            self.usb_dll_folder.setText(str(bundled))
            self.usb_preferences.setValue('dll_folder', str(bundled))
        self.usb_port.setValue(self.usb_preferences.value('port', 5555, type=int))
        for name in ('count', 'index', 'start_slot'):
            entry = getattr(self, 'usb_'+name)
            entry.setValue(self.usb_preferences.value(name, entry.value(), type=int))
        self.usb_mode.setCurrentIndex(self.usb_preferences.value('mode', 0, type=int))
        self.usb_repeat.setChecked(self.usb_preferences.value('repeat', False, type=bool))
        self.usb_folder.editingFinished.connect(lambda: self._guard(self._usb_list_files))
        self.usb_start_slot.valueChanged.connect(self._usb_refresh_table)
        self.usb_start_slot.valueChanged.connect(self._usb_update_buttons)
        self.usb_mode.currentTextChanged.connect(self._usb_update_buttons)
        self.usb_timer = QTimer(self)
        self.usb_timer.timeout.connect(self._usb_poll)
        self.usb_timer.start(100)
        self._usb_update_buttons()

    def _usb_browse(self, entry):
        """Select a USB input folder and refresh its file preview."""
        folder = W.QFileDialog.getExistingDirectory(self, 'Select folder', entry.text())
        if folder:
            entry.setText(folder)
            if entry is self.usb_folder:
                self._guard(self._usb_list_files)

    def _usb_list_files(self):
        """Freeze the preview order; upload rescans before making any SDK writes."""
        self.usb_paths = bmp_files(self.usb_folder.text())
        self._usb_refresh_table()
        self.usb_message.setText(f'{len(self.usb_paths)} BMPs, sorted by filename')
        self._usb_update_buttons()

    def _usb_refresh_table(self):
        """Show the filename order and destination controller slots."""
        self.usb_table.setRowCount(len(self.usb_paths))
        for row, path in enumerate(self.usb_paths):
            for column, value in enumerate((row, self.usb_start_slot.value()+row, path.name)):
                self.usb_table.setItem(row, column, W.QTableWidgetItem(str(value)))

    def _usb_submit(self, operation, message):
        """Run a potentially slow USB operation outside the GUI thread."""
        if self.usb_future is not None:
            raise RuntimeError('Wait for the current USB operation')
        with self.usb_controller.lock:
            self.usb_controller.last_error = ''
        self.usb_message.setText(message)
        self.usb_future = self.usb_executor.submit(operation)
        self._usb_update_buttons()

    def _usb_connect(self):
        """Release DVI control before opening the requested USB controller."""
        self._check_usb_connection()
        folder, count, index = self.usb_dll_folder.text(), self.usb_count.value(), self.usb_index.value()
        self._usb_submit(lambda: self.usb_controller.connect(folder, count, index), 'Connecting USB…')

    def _usb_enable_usb(self):
        """Ask before rebooting the controller into USB mode."""
        answer = W.QMessageBox.question(self, 'Enable USB mode',
                                       'Reboot the controller into USB mode? Reconnect after it restarts.')
        if answer == W.QMessageBox.Yes:
            self._usb_submit(self.usb_controller.enable_usb, 'Rebooting; reconnect after USB re-enumeration…')

    def _usb_upload(self):
        """Validate and preload the current folder in filename order."""
        self._usb_list_files()
        paths, start = self.usb_paths, self.usb_start_slot.value()
        self.usb_cancel.clear()
        def check_cancel():
            if self.usb_cancel.is_set():
                raise RuntimeError('Upload cancelled; upload again before selecting slots')
        self._usb_submit(lambda: self.usb_controller.preload(paths, start, check_cancel=check_cancel),
                     f'Uploading {len(paths)} images into slots {start}–{start+len(paths)-1}…')

    def _usb_select(self):
        """Display the selected preloaded image in manual mode."""
        row = self.usb_table.currentRow()
        if row < 0:
            raise ValueError('Select a file row first')
        self._usb_submit(lambda: self.usb_controller.select(row), 'Selecting stored image…')

    def _usb_next(self):
        """Advance one stored image, optionally repeating the sequence."""
        with self.usb_controller.lock:
            self.usb_controller.wrap = self.usb_repeat.isChecked()
        self._usb_submit(self.usb_controller.advance, 'Selecting next image…')

    def _usb_arm(self):
        """Listen for ARTIQ host commands and reset the sequence index."""
        # Focusing an editor before arming avoided intermittent SDK failures in hardware tests.
        self.usb_port.setFocus()
        self.usb_buttons['Arm triggers'].setFocus()
        address = self.usb_listener.start(self.usb_host.text().strip(), self.usb_port.value(), self.usb_repeat.isChecked())
        self.usb_message.setText(f'Listening on {address[0]}:{address[1]}. NEXT starts at index 0.')
        self._usb_update_buttons()

    def _usb_stop(self):
        """Stop accepting triggers and close host connections."""
        self.usb_listener.stop()
        with self.usb_controller.lock:
            self.usb_controller.last_error = ''
        self.usb_message.setText('Trigger listener stopped')
        self._usb_update_buttons()

    def _usb_disconnect(self):
        """Stop triggers and release USB on the background worker."""
        def disconnect():
            self.usb_listener.stop()
            self.usb_controller.close()
        self._usb_submit(disconnect, 'Disconnecting USB…')

    def _usb_update_buttons(self, *_):
        """Enable USB actions only when connection and upload state permit."""
        # Avoid waiting on the controller lock while a long upload is in progress.
        if self.usb_future is not None or self.usb_closing:
            self.usb_controls.setEnabled(False)
            for button in self.usb_buttons.values():
                button.setEnabled(False)
            return
        self.usb_controls.setEnabled(True)
        state = self.usb_controller.status()
        connected, armed = state['connected'], state['armed']
        ready = (connected and state['mode'] == 1 and state['count'] > 0
                 and self.usb_paths == self.usb_controller.paths
                 and self.usb_start_slot.value() == self.usb_controller.slots[0])
        manual = self.usb_mode.currentIndex() == 0
        enabled = {
            'Connect USB': not connected, 'Disconnect USB': connected,
            'Enable USB / Reboot': connected and state['mode'] == 0,
            'Upload BMPs': connected and state['mode'] == 1 and not armed,
            'Display selected': ready and manual and not armed,
            'Next': ready and manual and not armed,
            'Arm triggers': ready and not manual and not armed,
            'Stop triggers': armed,
        }
        for name, button in self.usb_buttons.items():
            button.setEnabled(enabled[name])
        for entry in (self.usb_folder, self.usb_start_slot, self.usb_mode, self.usb_repeat, self.usb_host, self.usb_port):
            entry.setEnabled(not armed)
        for button in self.usb_browse_buttons:
            button.setEnabled(not armed)

    def _usb_poll(self):
        """Refresh USB status and finish asynchronous operations or shutdown."""
        if self.usb_future is not None:
            if not self.usb_future.done():
                return
            future, self.usb_future = self.usb_future, None
            try:
                future.result()
                if not self.usb_closing:
                    self.usb_message.setText('USB operation completed')
            except Exception as error:
                self.usb_message.setText(f'{type(error).__name__}: {error}')
            if self.usb_closing:
                self.usb_executor.shutdown(wait=False)
                self.usb_timer.stop()
                self.usb_shutdown_complete = True
                if self._closing and self._can_close:
                    self.close()
                return
        state = self.usb_controller.status()
        mode = {0: 'DVI', 1: 'USB'}.get(state['mode'], '--')
        current = state['current_index']
        filename = self.usb_controller.paths[current].name if current is not None else '--'
        self.usb_status.setText(
            f'{state["serial"] or "USB disconnected"}; {mode}; {state["count"]} uploaded; '
            f'Display {current if current is not None else "--"}: {filename}; '
            f'Triggers {state["triggers"]}; Last SDK call {state["command_ns"]/1e6:.3f} ms')
        if state['last_error']:
            self.usb_message.setText(state['last_error'])
        elif self._usb_displayed_error and self.usb_message.text() == self._usb_displayed_error:
            self.usb_message.clear()
        self._usb_displayed_error = state['last_error']
        self._usb_update_buttons()

    def _usb_shutdown(self):
        """Cancel an upload, then stop triggers and close USB on the background worker."""
        if self.usb_closing:
            return
        self.usb_closing = True
        self.usb_cancel.set()
        for key, entry in (('dll_folder', self.usb_dll_folder), ('folder', self.usb_folder), ('host', self.usb_host)):
            self.usb_preferences.setValue(key, entry.text())
        self.usb_preferences.setValue('port', self.usb_port.value())
        for name in ('count', 'index', 'start_slot'):
            self.usb_preferences.setValue(name, getattr(self, 'usb_'+name).value())
        self.usb_preferences.setValue('mode', self.usb_mode.currentIndex())
        self.usb_preferences.setValue('repeat', self.usb_repeat.isChecked())
        def cleanup():
            self.usb_listener.stop()
            self.usb_controller.close()
        # The single executor runs cleanup after any operation already in progress.
        self.usb_future = self.usb_executor.submit(cleanup)
        self._usb_update_buttons()

    def _simulation_fields(self):
        """Map the old propagation controls to their editable replacements."""
        return {'slm_shape': self.sim_shape, 'input_widths': self.sim_width, 'pad_factor': self.sim_pad,
                'wavelength_nm': self.sim_wavelength, 'focal_lengths_m': self.sim_focal}

    def _set_simulation(self, config):
        """Set the simulation controls to reproduce the configured incident Gaussian."""
        self._sim_base_config = config
        rows, cols = config.hardware_shape
        focal = config.focal_length_m
        defaults = (config.hardware_shape, [config.input_width, config.input_width*rows/cols],
                    config.pad_factor, config.wavelength_m*1e9, None if focal is None else [focal, focal])
        for entry, value in zip(self._simulation_fields().values(), defaults):
            entry.setText(json.dumps(value))

    def _simulation_settings(self):
        """Read simulation geometry, widths and physical display scale from the Simulation page."""
        shape = tuple(json.loads(self.sim_shape.text()))
        if len(shape) != 2 or any(type(n) is not int or n < 2 for n in shape):
            raise ValueError('SLM shape requires two integer dimensions of at least two pixels')
        config = replace(self._sim_base_config, hardware_shape=shape, pad_factor=int(self.sim_pad.text()),
                         wavelength_m=float(self.sim_wavelength.text())*1e-9,
                         crop_size=min(self._sim_base_config.crop_size, 2*(min(shape)//2)))
        validate_config(config)
        widths = json.loads(self.sim_width.text())
        focal = json.loads(self.sim_focal.text())
        for name, pair in [('Beam widths', widths), ('Focal lengths', focal)]:
            if pair is not None and (np.shape(pair) != (2,) or not np.all(np.isfinite(pair)) or min(pair) <= 0):
                raise ValueError(f'{name} require positive row and column values')
        return config, widths, focal

    def _simulation_correction(self, config):
        """Load only the optional hardware-plane correction for simulation."""
        if not self.sim_correction.isChecked():
            return None
        path = self.sim_correction_file.text().strip()
        if not path:
            raise ValueError('Select an SLM correction file on the Simulation page')
        return _radians(np.load(path, allow_pickle=False), config.hardware_shape)

    def _advanced(self):
        """Edit infrequently changed settings in a scrollable modal form."""
        dialog = W.QDialog(self)
        dialog.setWindowTitle('Advanced Settings')
        dialog.setFont(self.font())
        dialog.resize(690, 640)
        body = W.QVBoxLayout(dialog)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        body.addWidget(scroll)
        pane = W.QWidget()
        form = W.QFormLayout(pane)
        scroll.setWidget(pane)
        config = self._base_config
        omit = {*TARGET_FIELDS, 'pitch', 'waist_scale', 'mode', 'output_root', 'preset_dir', 'evaluation_target',
                'first_round', 'target_loss', 'patience'}
        advanced = {k: v for k, v in config.snapshot().items() if k not in omit}
        if advanced['corrections']:
            advanced['corrections'] = {k: v for k, v in advanced['corrections'].items() if k not in VECTOR_FIELDS}
        labels = {
            'target_overlap': 'Stage 2 overlap threshold',
            'stage2_overlap_weight': 'Stage 2 overlap weight',
            'stage2_local_weight': 'Stage 2 local phase weight',
            'stage2_amplitude_weight': 'Stage 2 amplitude weight',
            'stage2_phase_weight': 'Stage 2 sampled phase weight',
        }
        entries = {key: self._line(form, labels.get(key, key),
                                   str(value) if isinstance(value, str) else json.dumps(value))
                   for key, value in advanced.items()}
        for key in labels:
            entries[key].setObjectName(key)
        entries['target_overlap'].setToolTip(
            'Use all weighted terms when the current overlap loss is at or below this value.')
        zernike = self._line(form, 'Zernike [[n,m,rad], …]', json.dumps(self._zernike))
        problem = W.QLabel()
        problem.setWordWrap(True)
        body.addWidget(problem)
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)
        body.addWidget(buttons)
        buttons.rejected.connect(dialog.reject)

        def save():
            """Validate without committing a partially edited dialog."""
            try:
                updates = {key: entry.text() if isinstance(advanced[key], str) else json.loads(entry.text())
                           for key, entry in entries.items()}
                for key, value in advanced.items():
                    if isinstance(value, tuple):
                        updates[key] = tuple(updates[key])
                candidate = replace(config, **updates)
                validate_config(candidate)
                self._config(base=candidate)
                terms = json.loads(zernike.text())
                if not isinstance(terms, list):
                    raise ValueError('Zernike terms must be a list')
            except (ValueError, TypeError) as error:
                problem.setText(str(error))
                return
            self._base_config, self._zernike = candidate, terms
            self._save_defaults()
            dialog.accept()

        buttons.accepted.connect(save)
        dialog.exec_()

    def _settings(self):
        """Require an explicit settle time for optical captures."""
        settle = self.settle.text().strip()
        if not settle and not self.simulated:
            raise ValueError('Set the optical settling time in Measurement before capturing')
        return CaptureSettings(int(self.repeats.text()), float(settle or 0), int(self.discard.text()))

    def _folder(self, label):
        """Open archived data near the appropriate results directory."""
        defaults = {
            'Select optimization run folder': OPTIMIZATION_ROOT,
            'Open parameter scan folder': SCAN_ROOT,
            'Open a calibration run': CALIBRATION_ROOT,
        }
        if label == 'Select measurement folder' and self.workflow.measurement_run is not None:
            initial = self.workflow.measurement_run.directory/'measurements'
        else:
            initial = defaults.get(label)
        if initial is not None and not initial.is_dir():
            initial = initial.parent
        return W.QFileDialog.getExistingDirectory(self, label, str(initial) if initial else '') or None

    def _file(self, title, filter='', *, save=False):
        """Pick an explicit input or output file."""
        choose = W.QFileDialog.getSaveFileName if save else W.QFileDialog.getOpenFileName
        return choose(self, title, '', filter)[0] or None

    def _plot(self, canvas, panels):
        """Draw array previews with colorbars and return the image artists in panel order."""
        if canvas is self.sim_canvas:
            self._sim_phase_preview = None
        figure = canvas.figure
        figure.clear()
        if canvas is self.cal_canvas and len(panels) > 4:
            cols = 3
            rows = (len(panels)+cols-1)//cols
        elif canvas is self.measure_canvas:
            self._measurement_result_visible = False
            self.measure_result_tabs.show()
            rows, cols = 1, len(panels)
        else:
            rows, cols = (2, 2) if len(panels) == 4 else (1, len(panels))
        images = []
        for index, (label, array, cmap, *styles) in enumerate(panels, start=1):
            ax = figure.add_subplot(rows, cols, index)
            ax.set_title(label)
            image = ax.imshow(array, cmap=cmap, **(styles[0] if styles else {}))
            figure.colorbar(image, ax=ax, shrink=.7)
            images.append(image)
        self._draw_chart(canvas)
        return images

    @staticmethod
    def _draw_chart(canvas):
        """Apply the preview typography to plot axes, colorbars, and legends."""
        for ax in canvas.figure.axes:
            ax.title.set_fontsize(PLOT_TITLE_PT)
            ax.xaxis.label.set_fontsize(PLOT_TEXT_PT)
            ax.yaxis.label.set_fontsize(PLOT_TEXT_PT)
            ax.tick_params(axis='both', labelsize=PLOT_TEXT_PT)
            ax.xaxis.get_offset_text().set_fontsize(PLOT_TEXT_PT)
            ax.yaxis.get_offset_text().set_fontsize(PLOT_TEXT_PT)
            legend = ax.get_legend()
            if legend is not None:
                for label in legend.get_texts():
                    label.set_fontsize(PLOT_TEXT_PT)
        canvas.draw_idle()

    def _preview_camera(self):
        """Acquire a single frame in the worker and show it on the Measurement tab."""
        self.tabs.setCurrentIndex(2)
        self._submit('Camera preview', lambda task: self.workflow.preview_camera(task=task),
                     lambda frame: self._plot(self.measure_canvas, [('Camera preview', frame.image, 'viridis')]))

    def _generate(self):
        """Preview the configured incident beam with the selected or generated SLM pattern."""
        config, widths, _ = self._simulation_settings()
        run_config_path = None
        encoded = False
        frequency = (0., 0.)
        if self.sim_use_phase_file.isChecked():
            path = self.sim_file.text()
            if not path:
                raise ValueError('Select a phase file with Browse first')
            path = Path(path)
            if path.suffix.lower() == '.npy':
                phase, steering = load_exported_phase(path)
                sibling = path.with_name('config.json')
                if path.name.lower() == 'phase_export.npy' and sibling.is_file():
                    run_config_path = sibling
                else:
                    run_config_path = scan_phase_config(path)
            else:
                phase, steering = load_pattern(path), None
            encoded = path.suffix.lower() in ('.bmp', '.png')
            if encoded and phase.shape != config.hardware_shape:
                raise ValueError(f'Encoded SLM frame must have shape {config.hardware_shape}')
            if not encoded:
                _radians(phase, config.shape if phase.shape == config.shape else config.hardware_shape)
                if steering is not None:
                    frequency = steering['steering_cycles_per_pixel']
        else:
            kind = self.pattern_kind.currentText()
            args = json.loads(self.pattern_args.text())
            phase = (zernike_phase(config.hardware_shape, args, config.crop_size/2)
                     if kind == 'Zernike' else analytic_pattern(config, kind, args))
            if kind == 'Steering':
                frequency = steering_frequency(config, args)
        amplitude = simulation_amplitude(config, widths)
        row_pitch, col_pitch = config.pixel_pitch_m
        view = {'aspect': row_pitch/col_pitch}
        if encoded:
            padded = np.zeros(config.shape, dtype=phase.dtype)
            padded[simulation_region(config)] = phase
            phase_panel = ('Encoded frame', padded, 'gray', view)
        else:
            correction = self._simulation_correction(config)
            preview_phase = simulation_phase(config, phase, correction)
            phase_panel = ('SLM phase (rad)', (preview_phase+np.pi) % (2*np.pi)-np.pi, 'coolwarm', view)
        self._plot(self.sim_canvas, [('Incident intensity', amplitude**2, 'viridis', view), phase_panel])
        self.phase, self._phase_is_encoded = phase, encoded
        self._sim_steering_frequency = frequency
        self._sim_run_config_path = run_config_path
        self.sim_metrics.clear()

    def _browse_phase(self):
        """Select a phase file to load when Generate pattern uses the file source."""
        path = self._file('Select phase file', 'Phase (*.npy *.txt *.bmp *.png)')
        if path:
            self.sim_file.setText(path)

    def _save_phase(self):
        """Save a phase array or a display image encoded with the configured LUT."""
        if self.phase is None:
            raise RuntimeError('Load or generate a phase first')
        path = self._file('Save phase', 'NumPy (*.npy);;Bitmap (*.bmp)', save=True)
        if path:
            if Path(path).suffix.lower() == '.bmp':
                Image.fromarray(self._frame()).save(path)
            elif self._phase_is_encoded:
                raise ValueError('Save an already encoded frame as BMP')
            else:
                np.save(path, self.phase)

    def _frame(self):
        """Prepare one hardware-sized encoded frame for export or display."""
        config, _, _ = self._simulation_settings()
        if self.phase is None:
            raise RuntimeError('Load or generate a phase first')
        if self._phase_is_encoded:
            return self.phase
        phase = _radians(self.phase, config.hardware_shape)
        correction = self._simulation_correction(config)
        lut = load_corrections(replace(config, corrections={
            key: item for key, item in config.corrections.items() if key == 'lut'})).lut
        return _encode_phase(phase if correction is None else phase+correction, config, lut)

    def _display_phase(self):
        """Send the current standalone pattern through the selected SLM backend."""
        self.bridge.display(self._frame())

    def _commit_sim_curvature(self):
        """Commit the curvature number on Enter and redraw the existing result."""
        self._sim_curvature_value = float(self.sim_curvature.text())
        self._refresh_sim_phase()

    def _refresh_sim_phase(self):
        """Update the displayed phase from the last FFT and the Simulation curvature input."""
        if self._sim_phase_preview is None:
            return
        images, raw_phase, config, shift, title = self._sim_phase_preview
        image = images[1]
        phase = raw_phase
        if self.sim_subtract_curvature.isChecked():
            if self._sim_curvature_value:
                curve = _curvature_phase(replace(config, curvature=self._sim_curvature_value), shift=shift)
                phase = (raw_phase-curve+np.pi) % (2*np.pi)-np.pi
            title += ' · curvature subtracted'
        image.set_data(phase)
        image.axes.set_title(title)
        self.sim_canvas.draw_idle()

    def _simulate(self):
        """Propagate an ideal incident beam with the current radians phase."""
        if self._phase_is_encoded:
            raise ValueError('Simulation requires a radians phase array')
        config, widths, focal = self._simulation_settings()
        phase = self.phase
        # The forward FFT shifts by N times the phase-ramp frequency, modulo the FFT grid.
        frequency = (np.asarray(self._sim_steering_frequency)+.5) % 1.-.5
        shape = np.asarray(config.shape)
        # The quadratic helper uses shape/2, while fftshift places DC at shape//2.
        shift = shape*frequency + shape//2 - shape/2
        correction = self._simulation_correction(config)
        path = self._sim_run_config_path
        source = 'run target'
        saved_target_label = ''
        try:
            target = None
            if path is not None:
                target = load_preset(path)
                run_rows, run_cols = target.shape
                waist_x = target.waist_scale*target.waist_row_px_per_scale*run_cols/run_rows
                saved_target_label = (f' · Target waist X {waist_x:.2f} FFT px'
                                      f' · Design curvature {target.curvature:g}')
                target = replace(target, preset_dir=read_settings(path).get('preset_dir', target.preset_dir))
                target = replace(target, hardware_shape=config.hardware_shape, pad_factor=config.pad_factor,
                                 crop_size=config.crop_size)
            error = None
        except (ValueError, TypeError, OSError, KeyError) as problem:
            target, error = None, str(problem)

        def propagate(task):
            _, _, field = simulate(config, phase, widths=widths, correction=correction)
            task.check()
            if target is None:
                return field, None, error
            try:
                return field, simulation_beam_metrics(field, target, shift), None
            except (ValueError, TypeError, OSError, KeyError) as problem:
                return field, None, str(problem)

        def render(result):
            """Display the image-plane amplitude and phase side by side."""
            field, metrics, unavailable = result
            rows, cols = config.shape
            row_pitch, col_pitch = config.pixel_pitch_m
            # Equal focal lengths give an image-plane pixel height/width inverse to the SLM spans.
            units, options = '', {'aspect': (cols*col_pitch)/(rows*row_pitch)}
            if focal is not None:
                dy, dx = config.wavelength_m*np.asarray(focal)/(np.asarray(config.shape)*config.pixel_pitch_m)*1e6
                options['extent'] = ((-.5-cols//2)*dx, (cols-.5-cols//2)*dx,
                                     (rows-.5-rows//2)*dy, (-.5-rows//2)*dy)
                options['aspect'] = 'equal'
                units = ' · axes in µm'
            raw_phase = np.angle(field)
            title = 'Image phase (rad)'+units
            images = self._plot(self.sim_canvas, [
                ('Image amplitude'+units, abs(field), 'viridis', options),
                (title, raw_phase, 'coolwarm', {**options, 'vmin': -np.pi, 'vmax': np.pi})])
            amplitude_axes, phase_axes = (image.axes for image in images)
            for source_axes, target_axes in ((amplitude_axes, phase_axes), (phase_axes, amplitude_axes)):
                source_axes.callbacks.connect('xlim_changed',
                                              lambda axes, target=target_axes: target.set_xlim(axes.get_xlim(), emit=False))
                source_axes.callbacks.connect('ylim_changed',
                                              lambda axes, target=target_axes: target.set_ylim(axes.get_ylim(), emit=False))
            self._sim_phase_preview = images, raw_phase, config, shift, title
            if self.sim_subtract_curvature.isChecked():
                self._refresh_sim_phase()
            if metrics is None:
                self.sim_metrics.setText(f'Beam metrics unavailable · {unavailable}{saved_target_label}'
                                         if unavailable else '')
            else:
                self.sim_metrics.setText(
                    f'{metrics["spot_count"]} spots ({source}) · Average peak intensity {metrics["average_peak"]:.3e}'
                    f' · Max peak {metrics["max_peak"]:.3e} · Efficiency {metrics["power_efficiency"]:.3%}'
                    f' · Ion-region power {metrics["power_ion"]:.3%}{saved_target_label}')
            self.sim_metrics.setToolTip('Peak intensities use total FFT power = 1. '
                                        'Peaks and efficiency use the target efficiency mask radius. '
                                        'Waist X is the saved target’s TEM00-equivalent 1/e² intensity radius '
                                        'in its original FFT columns, before per-beam width corrections. '
                                        'Design curvature is the saved target parameter.')
        self._submit('FFT propagation', propagate, render)

    def _preview_target(self):
        """Show the edited working target before committing an optimization run."""
        config = self._config()
        def render(preview):
            """Use a common camera-independent crop for the target views."""
            amplitude, phase, extent = preview
            axes = {'extent': extent, 'aspect': config.shape[1]/config.shape[0]}
            self._plot(self.opt_canvas, [('Target amplitude', amplitude, 'viridis', axes),
                                        ('Target phase (rad)', phase, 'coolwarm',
                                         {**axes, 'vmin': -np.pi, 'vmax': np.pi})])
        self._submit('Preview Target', lambda task: self.workflow.preview_target(config, task=task), render)

    def _optimize(self):
        """Submit exactly one optimization using the frozen UI configuration."""
        config, terms = self._config(), self._zernike
        name = validate_task_name(self.optimization_name.text())
        loaded = self._loaded_curvature
        curvature_source = loaded[1] if loaded is not None and config.curvature == loaded[0] else None
        compact = self.compact_results.isChecked()
        self._submit('Optimize', lambda task: self.workflow.optimize(
            config, task_name=name, zernike=terms, curvature_source=curvature_source, compact=compact, task=task), self._show_run)

    def _start_parameter_scan(self):
        """Preview and freeze a scan sequence before submitting offline generation."""
        config = self._config()
        corrections = self.workflow.optimization_corrections(config)
        dialog = W.QDialog(self)
        dialog.setWindowTitle('Start Parameter Scan')
        dialog.resize(680, 470)
        layout = W.QVBoxLayout(dialog)
        form = W.QFormLayout()
        layout.addLayout(form)
        task_name = self._line(form, 'Task name', 'parameter_scan')
        kind = self._choice(form, 'Scan type', ['Position', 'Amplitude'])
        kind.setObjectName('parameterScanKind')
        stack = W.QStackedWidget()
        layout.addWidget(stack)
        position, amplitude = W.QWidget(), W.QWidget()
        stack.addWidget(position)
        stack.addWidget(amplitude)
        pform, aform = W.QFormLayout(position), W.QFormLayout(amplitude)
        start_rc = self._line(pform, 'Start [row, col]', '[0, 0]')
        nx = self._line(pform, 'Nx', 3)
        ny = self._line(pform, 'Ny', 1)
        dx = self._line(pform, 'Step X (% of FFT width)', '1.2')
        dy = self._line(pform, 'Step Y (% of FFT height)', '1.2')
        beam = W.QComboBox()
        centers = _spot_layout(config)[0]
        for index, (row, col) in enumerate(centers):
            beam.addItem(f'{index} · [row {row:.2f}, col {col:.2f}] FFT px', index)
        aform.addRow('Beam ID', beam)
        a0 = self._line(aform, 'Start field amplitude factor', 1)
        a0.setToolTip('A field factor of 0.5 requests a target intensity factor of 0.25 before normalization.')
        da = self._line(aform, 'Amplitude increment', '-0.1')
        n = self._line(aform, 'Points', 3)
        preview = W.QPlainTextEdit()
        preview.setReadOnly(True)
        layout.addWidget(preview)
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.Cancel)
        preview_button = buttons.addButton('Preview', W.QDialogButtonBox.ActionRole)
        start_button = buttons.addButton('Generate', W.QDialogButtonBox.AcceptRole)
        buttons.rejected.connect(dialog.reject)
        start_button.clicked.connect(dialog.accept)
        layout.addWidget(buttons)
        pending = None

        def reset():
            nonlocal pending
            pending = None
            preview.clear()
            start_button.setEnabled(False)

        def prepare():
            nonlocal pending
            name = kind.currentText().lower()
            try:
                if name == 'position':
                    values = {'start': json.loads(start_rc.text()), 'count': (int(nx.text()), int(ny.text())),
                              'step': (float(dx.text()), float(dy.text()))}
                else:
                    values = {'start': float(a0.text()), 'count': int(n.text()), 'step': float(da.text()),
                              'beam_id': beam.currentData()}
                points = build_scan_points(config, corrections, name, **values)
            except (TypeError, ValueError) as error:
                reset()
                preview.setPlainText(str(error))
                return
            lines = [f'{len(points)} points · X advances first' if name == 'position' else f'{len(points)} points']
            for i, point in enumerate(points):
                if name == 'position':
                    y, x = point.request['center_rc']
                    rows, cols = point.config.shape
                    detail = f'[{y:.6g}, {x:.6g}] · offsets [{y*rows:.2f}, {x*cols:.2f}] FFT px'
                else:
                    detail = f'Beam {point.request["beam_id"]} · amplitude {point.request["amplitude_factor"]:.6g}'
                lines.append(f'{i} · {detail}')
            pending = name, values, points
            preview.setPlainText('\n'.join(lines))
            start_button.setEnabled(True)

        kind.currentIndexChanged.connect(stack.setCurrentIndex)
        kind.currentIndexChanged.connect(reset)
        beam.currentIndexChanged.connect(reset)
        for entry in (start_rc, nx, ny, dx, dy, a0, da, n):
            entry.textChanged.connect(reset)
        preview_button.clicked.connect(prepare)
        reset()
        if dialog.exec_() == W.QDialog.Accepted and pending:
            name, values, points = pending
            zernike = tuple(self._zernike)
            label = validate_task_name(task_name.text())
            self._submit('Generate parameter scan', lambda task: generate_scan(
                name, points, task=task, root=SCAN_ROOT, inputs=values, base_config=config, zernike=zernike,
                task_name=label),
                lambda path: self.scan_generation_status.setText(f'Scan saved · {path}'))

    def _open_parameter_scan(self):
        path = self._folder('Open parameter scan folder')
        if path:
            self._load_parameter_scan(path)

    def _clear_current_measurement(self):
        """Reset both measurement entry points and discard temporary capture data."""
        self.workflow.clear_measurement()
        self.workflow.measurement_run = None
        self._scan_measurement_buffer = None
        self._parameter_scan_folder = self._parameter_playback_id = None
        self._measurement_slm_shape = None
        self._parameter_scan_remaining = []
        self._measurement_result_visible = False
        self._saved_measurement_name = self._desired_phases = None
        self.measure_run_folder.clear()
        self.measure_run_folder.setToolTip('')
        self.measure_data_folder.clear()
        self.scan_input_power.clear()
        self.measure_status.setText('No measurement')
        self.scan_playback_status.setText('No parameter scan loaded')
        self.metrics.clear()
        self.beam_table.setRowCount(0)
        self.measure_canvas.figure.clear()
        self.measure_canvas.draw_idle()
        self.measure_result_tabs.show()
        self._update_measurement_capture()
        self._update_scan_playback()

    def _load_parameter_scan(self, path):
        """Start a new measurement session for the selected scan."""
        buffer = self._scan_measurement_buffer
        if buffer is not None and len(buffer.points) > buffer.saved_count:
            raise ValueError('Save Scan or Clear Measurement before opening another scan.')
        manifest = load_scan(path)
        self._scan_measurement_buffer = ScanMeasurementBuffer(Path(path).resolve())
        self._measurement_slm_shape = tuple(manifest['base_config']['hardware_shape'])
        self._parameter_scan_folder = Path(path)
        self._parameter_playback_id = uuid4().hex
        self._measurement_result_visible = False
        self.measure_canvas.figure.clear()
        self.measure_canvas.draw_idle()
        self._update_scan_playback(manifest)

    def _export_scan_bmps(self):
        """Write corrected scan patterns without connecting either device."""
        folder = self._parameter_scan_folder
        if folder is None:
            raise ValueError('Load a parameter scan first')
        self._submit('Export scan BMPs', lambda task: export_scan_patterns(self.workflow, folder, task=task),
                     lambda path: self.scan_playback_status.setText(f'BMPs saved · {path}'))

    def _update_scan_playback(self, manifest=None):
        if manifest is not None:
            self._parameter_scan_remaining = [row['step'] for row in manifest['steps']
                                              if row['generation_status'] == 'ready'
                                              and row['step'] not in self._scan_measurement_buffer.points]
        remaining = self._parameter_scan_remaining
        self.scan_next.setEnabled(bool(remaining) and not self.runner.busy)
        self.scan_auto.setEnabled(bool(remaining) and not self.runner.busy)
        self.scan_export.setEnabled(self._parameter_scan_folder is not None and not self.runner.busy)
        buffer = self._scan_measurement_buffer
        self.scan_save.setEnabled(buffer is not None and len(buffer.points) > buffer.saved_count
                                  and not self.runner.busy)
        if manifest is None:
            return
        folder = self._parameter_scan_folder.name
        if not remaining:
            self.scan_playback_status.setText(f'{folder} · No remaining ready points')
            return
        row = manifest['steps'][remaining[0]]
        self.scan_playback_status.setText(f'{folder} · Next {describe_scan_point(row)}')

    def _play_parameter_scan(self, automatic):
        """Submit either one ready point or the remaining automatic sequence."""
        indices = self._parameter_scan_remaining
        if not indices:
            raise ValueError('Load a scan with ready points first')
        indices = tuple(indices if automatic else indices[:1])
        folder = self._parameter_scan_folder
        capture = self._settings()
        dwell = float(self.scan_dwell.text()) if automatic else 0.
        power = self.scan_input_power.text().strip()
        power = float(power) if power and not automatic else None
        playback_id = self._parameter_playback_id
        buffer = self._scan_measurement_buffer

        def play(task):
            manifest = play_scan(self.workflow, folder, indices, task=task, dwell_s=dwell, capture=capture,
                                 input_intensity=power, playback_id=playback_id, buffer=buffer)
            return manifest, buffer.previews()

        def finished(result):
            manifest, previews = result
            self._update_scan_playback(manifest)
            self.scan_input_power.clear()
            if previews:
                self._show_scan_results(previews)

        self._submit('Play parameter scan', play, finished)
        self._parameter_playback_id = playback_id

    def _save_parameter_scan(self):
        """Choose an archive name and write the scan points buffered so far."""
        buffer = self._scan_measurement_buffer
        if buffer is None or not buffer.points:
            raise ValueError('Capture at least one scan point before saving')
        parent = buffer.folder/'measurements'
        index = 1
        while (parent/f'measurement_{index:02d}').exists():
            index += 1
        name, accepted = W.QInputDialog.getText(
            self, 'Save Scan', 'Measurement name', text=f'measurement_{index:02d}')
        if accepted:
            name = validate_task_name(name)
            self._submit('Save Scan', lambda task: buffer.save(name, task=task),
                         lambda path: self.scan_playback_status.setText(f'Scan saved · {path}'))

    def _show_scan_results(self, previews):
        """Plot captured intensities together in the main Measurement canvas."""
        if not previews:
            return
        self._measurement_result_visible = False
        self.measure_result_tabs.hide()
        self.measure_splitter.parentWidget().layout().activate()
        figure = self.measure_canvas.figure
        figure.clear()
        count = len(previews)
        aspect = np.median([image.shape[1]/image.shape[0] for _, _, image, _ in previews])
        width, height = self.measure_canvas.width(), self.measure_canvas.height()
        layouts = [(columns, (count+columns-1)//columns) for columns in range(1, count+1)]
        cols, rows = max(layouts, key=lambda size: (min(width/(size[0]*aspect), height/size[1]),
                                                    count-size[0]*size[1]))
        grid = figure.add_gridspec(rows, cols)
        peak = max(row[3] for row in previews) or 1.
        axes = []
        for index, (step, _, thumbnail, intensity) in enumerate(previews):
            ax = figure.add_subplot(grid[index])
            image = ax.imshow(thumbnail*(intensity/255.), cmap='viridis', vmin=0., vmax=peak)
            ax.set_title(f'Step {step}')
            ax.set_axis_off()
            axes.append(ax)
        figure.colorbar(image, ax=axes, shrink=.8)
        self._draw_chart(self.measure_canvas)
        self.status.setText(f'Showing {count} scan intensity images')

    def _show_run(self, run):
        """Show the saved run, exported phase, simulated intensity, and loss curve."""
        saved = self.workflow.config
        self.run_label.setText(f'Run {run.run_dir.name}\n{run.optimization.steps} steps\n{run.run_dir}')
        path = run.run_dir/'reconstructed_intensity.npy'
        if path.is_file():
            intensity = np.load(path, allow_pickle=False)
        else:
            field = _reconstruct_exported_field(run.products['export_phase'], run.problem, saved)
            rows, cols = field.shape
            lo = np.maximum(0, np.floor(run.problem.spots.min(axis=0) - (50, 50*cols/rows)).astype(int))
            hi = np.minimum(field.shape, np.ceil(run.problem.spots.max(axis=0) + (50, 50*cols/rows)).astype(int))
            intensity = abs(field[lo[0]:hi[0], lo[1]:hi[1]])**2
        figure = self.opt_canvas.figure
        figure.clear()
        axes = figure.subplots(1, 3)
        axes[0].imshow(np.angle(np.exp(1j*run.products['export_phase'])), cmap='coolwarm', vmin=-np.pi, vmax=np.pi)
        axes[0].set_title('Exported SLM phase')
        rows, cols = run.problem.amplitude.shape
        pixel_aspect = (cols*saved.pixel_pitch_m[1])/(rows*saved.pixel_pitch_m[0])
        axes[1].imshow(intensity, cmap='viridis', aspect=pixel_aspect)
        axes[1].set_title('Reconstructed intensity')
        history = run.optimization.history
        steps = [row['step'] for row in history]
        # The optimizer records the individual terms even when only overlap drives the update.
        uniformity = [saved.stage2_local_weight*row['local']
                      + saved.stage2_amplitude_weight*row['amplitude']
                      + saved.stage2_phase_weight*row['phase'] for row in history]
        loss_axis = axes[2]
        loss_axis.set(xlabel='Optimizer step', ylabel='Loss', yscale='log')
        # Nonpositive losses cannot be shown on a log scale.
        overlap = np.ma.masked_less_equal([row['overlap'] for row in history], 0.)
        loss_axis.plot(steps, overlap, '.-', color='tab:blue', label='Overlap')
        loss_axis.plot(steps, np.ma.masked_less_equal(uniformity, 0.), '.-',
                       color='tab:orange', label='Uniformity')
        loss_axis.legend()
        self._draw_chart(self.opt_canvas)

    def _use_export(self):
        """Load the last exported radians phase into Simulation."""
        if self.workflow.run is None:
            raise RuntimeError('Optimize a phase first')
        self.phase, self._phase_is_encoded = self.workflow.run.products['export_phase'], False
        self._set_simulation(self.workflow.config)
        self._sim_steering_frequency = steering_frequency(self.workflow.config, self.workflow.config.steering_deg)
        self._sim_run_config_path = self.workflow.run.run_dir/'config.json'
        self.sim_correction.setChecked(False)
        self.sim_file.setText(str(self.workflow.run.run_dir/'phase_export.npy'))
        self.sim_use_phase_file.setChecked(True)
        self.tabs.setCurrentIndex(0)
        self._simulate()

    def _update_measurement_capture(self):
        """Enable independent capture and gate full analysis on both acquisitions."""
        selected = self.workflow.measurement_run is not None
        data = self.workflow.measurement
        self.measure_signal.setEnabled(selected)
        self.measure_interference.setEnabled(selected)
        self.measure_analyze.setEnabled(data is not None and data.intensity is not None
                                        and data.phase_frames is not None)
        self.measure_save.setEnabled(selected and data is not None)

    def _select_measurement_run(self):
        """Load the archived export without changing the Optimize panel or sending an SLM frame."""
        path = self._folder('Select optimization run folder')
        if path:
            self._submit('Load measurement run', lambda task: self.workflow.load_measurement_run(path, task=task),
                         self._show_measurement_run)

    def _show_measurement_run(self, source):
        """Display the selected archive and clear results belonging to the previous source."""
        self.measure_run_folder.setText(str(source.directory))
        self.measure_run_folder.setToolTip(str(source.directory))
        self._measurement_slm_shape = source.config.hardware_shape
        self.measure_data_folder.clear()
        self.measure_data_folder.setPlaceholderText('Browse for saved data or analyze the current capture')
        self._measurement_result_visible = False
        self._saved_measurement_name = None
        self.measure_status.setText(f'Run {source.directory.name} · Ready for capture')
        self._desired_phases = None
        self.metrics.clear()
        self.beam_table.setRowCount(0)
        self.measure_canvas.figure.clear()
        self.measure_canvas.draw_idle()
        self.measure_result_tabs.show()

    def _preview_measurement_patterns(self):
        """Show the exact encoded frames before sending anything to the hardware."""
        self.workflow.require_measurement_run()
        self._submit('Preview capture patterns',
                     lambda task: self.workflow.current_measurement_patterns(interference=True),
                     lambda frames: self._plot(self.measure_canvas, [
                         (title, frame, 'gray', {'vmin': 0, 'vmax': 255}) for title, frame in
                         zip(('Signal / I₀', 'I₁₂₀', 'I₂₄₀'), frames[1:])]))

    def _capture_measurement(self):
        """Capture Signal before the operator unblocks the external reference."""
        source_run = self.workflow.require_measurement_run()
        settings = self._settings()
        preset_phase = source_run.config.corrections.get('slm_phase') or {}
        source = self.workflow.slm_calibration_source
        if source is None and preset_phase and preset_phase.get('enabled', True):
            source = (str(Path(source_run.config.preset_dir)/preset_phase['path'])
                      if 'path' in preset_phase else 'Optimize preset (inline values)')
        provenance = {'slm_calibration_source': source}

        self._submit('Capture intensity', lambda task: self.workflow.capture_signal(
            settings, task=task, provenance=provenance), self._show_new_capture)

    def _show_new_capture(self, data):
        self.measure_data_folder.clear()
        self.measure_data_folder.setPlaceholderText('Current capture · Save Report… to archive')
        self._saved_measurement_name = None
        self._show_measurement(data)

    def _capture_interference(self):
        """Acquire phase frames and display the automatically extracted phase."""
        settings = self._settings()
        self._submit('Extracting phase', lambda task: self.workflow.capture_interference(
            settings, task=task, provenance={'slm_calibration_source': self.workflow.slm_calibration_source}),
            self._show_new_capture)

    def _select_measurement_folder(self):
        """Load the saved capture so actions can reflect the available data."""
        path = self._folder('Select measurement folder')
        if path and Path(path) != Path(self.measure_data_folder.text()):
            def loaded(data):
                self.measure_data_folder.setText(path)
                self._saved_measurement_name = None
                self._show_measurement(data)

            self._submit('Load measurement', lambda task: self.workflow.open_measurement_folder(path, task=task),
                         loaded)

    def _show_measurement_status(self, data):
        """Show the run name, capture state, and human-readable archive name."""
        source = self.workflow.measurement_run
        run_name = data.run_id or (source.directory.name if source is not None else '')
        parts = [f'Run {run_name}'] if run_name else []
        if self._saved_measurement_name:
            parts.append(f'Saved as {self._saved_measurement_name}')
        else:
            archive_name = Path(self.measure_data_folder.text()).name
            if archive_name and archive_name != data.measurement_id:
                parts.append(f'Archive {archive_name}')
        if data.intensity is not None and data.phase_frames is not None:
            parts.append('Signal + three phase frames captured')
        elif data.intensity is not None:
            parts.append('Signal captured')
            parts.append('Unblock the external reference before Extracting Phase')
        else:
            parts.append('Phase extracted · Capture intensity with the reference blocked for full analysis')
        parts.append('Simulated' if data.metadata.get('simulated') else 'Camera data')
        self.measure_status.setText(' · '.join(parts))

    def _show_measurement(self, data, *, plot=True):
        """Display the current capture status and camera frames."""
        self._show_measurement_status(data)
        self.metrics.clear()
        self.beam_table.setRowCount(0)
        panels = [('Signal intensity', data.intensity, 'viridis')] if data.intensity is not None else []
        if data.phase_frames is not None:
            panels.extend((role, frame, 'viridis')
                          for role, frame in zip(('I₀', 'I₁₂₀', 'I₂₄₀'), data.phase_frames))
            phase, _, _ = phasemap_3step(data.phase_frames)
            panels.append(('Extracted relative phase (rad)', -phase, 'coolwarm',
                           {'vmin': -np.pi, 'vmax': np.pi}))
        if plot:
            self._plot(self.measure_canvas, panels)
        self._desired_phases = None

    def _analyze(self):
        """Register and evaluate camera data with settings entered on this page."""
        directory, radius, curvature = self._measurement_analysis_inputs()
        self._desired_phases = None
        self._submit('Analyze', lambda task: self.workflow.analyze_measurement_folder(
            directory, radius, curvature=curvature, task=task), self._show_analysis)

    def _measurement_analysis_inputs(self):
        """Read the current archive, match tolerance and requested curvature."""
        directory = self.measure_data_folder.text() or None
        if directory is None and self.workflow.measurement is None:
            raise ValueError('Capture Signal or select a measurement folder first')
        curvature = float(self.measure_curvature.text()) if self.measure_subtract_curvature.isChecked() else None
        if curvature is not None and not np.isfinite(curvature):
            raise ValueError('Enter a finite curvature number')
        return directory, float(self.match_radius.text()), curvature

    def _reanalyze_measurement_curvature(self):
        """Recompute phase statistics when the operator toggles curvature or presses Enter."""
        data = self.workflow.measurement
        if self._measurement_result_visible and data is not None and data.phase_frames is not None:
            _, _, curvature = self._measurement_analysis_inputs()
            result = self.workflow.analysis
            if result is None or result.metrics['curvature_subtraction']['curvature_number'] != curvature:
                self._analyze()

    def _show_analysis(self, evaluation):
        """Display evaluation and phase/intensity panels on the GUI thread."""
        self._show_measurement(self.workflow.measurement, plot=False)
        result, self._desired_phases = evaluation
        self._measurement_result_visible = True
        self.measure_result_tabs.show()
        plot_measurement(result, figure=self.measure_canvas.figure)
        self._draw_chart(self.measure_canvas)
        summary = dict(result.metrics)
        if 'crosstalk' in summary:
            summary['crosstalk'] = {k: v for k, v in summary['crosstalk'].items() if k != 'edges'}
        self.metrics.setPlainText(json.dumps(summary, indent=2))
        beams = sorted(result.beams, key=lambda beam: (beam.beam_id is None, beam.beam_id or ()))
        self.beam_table.setRowCount(len(beams))
        for row, beam in enumerate(beams):
            phase = result.beam_stats.get(beam.beam_id, {}).get('feedback_phase')
            peak = f'{beam.amplitude:.3g}' if beam.amplitude is not None else '—'
            values = (str(beam.beam_id) if beam.beam_id is not None else 'Unmatched',
                      f'{beam.center[0]:.2f}', f'{beam.center[1]:.2f}', peak,
                      f'{phase:.3f}' if phase is not None else '—')
            for col, value in enumerate(values):
                item = W.QTableWidgetItem(value)
                if beam.error:
                    item.setToolTip(beam.error)
                self.beam_table.setItem(row, col, item)

    def _save_measurement(self):
        """Save the active capture and the analysis made with the current curvature."""
        data = self.workflow.measurement
        if data is None:
            raise ValueError('Capture or select a measurement first')
        complete = data.intensity is not None and data.phase_frames is not None
        if complete:
            directory, radius, curvature = self._measurement_analysis_inputs()
        source = self.workflow.require_measurement_run()
        parent = source.directory/'measurements'
        i = 1
        while (parent/f'measurement_{i:02d}').exists():
            i += 1
        name, accepted = W.QInputDialog.getText(
            self, 'Save measurement and report', 'Measurement name', text=f'measurement_{i:02d}')
        if accepted:
            name = validate_task_name(name)

            def save(task):
                evaluation = None
                result = self.workflow.analysis
                if complete and (result is None or result.metrics['curvature_subtraction']['curvature_number'] != curvature):
                    evaluation = self.workflow.analyze_measurement_folder(directory, radius, curvature=curvature, task=task)
                task.check()
                return self.workflow.save_named_measurement(name), evaluation

            def saved(archive):
                path, evaluation = archive
                self._saved_measurement_name = path.name
                if evaluation is not None:
                    self._show_analysis(evaluation)
                else:
                    self._show_measurement_status(self.workflow.measurement)
                self.status.setText(f'Measurement saved · {path}')

            self._submit('Save measurement and report', save, saved)

    def _export_target_config(self):
        """Save this feedback round as a preset for explicit import in Optimize."""
        desired = self._desired_phases
        if desired is None:
            raise ValueError('Analyze a TEM00 three-step measurement with a fitted target layout first')
        reference = tuple(json.loads(self.reference_beam.text()))
        parent = self.workflow.require_measurement_run().directory/'feedback'
        i = 1
        while (parent/f'feedback_{i:02d}').exists():
            i += 1
        name, accepted = W.QInputDialog.getText(
            self, 'Export target config', 'Feedback name', text=f'feedback_{i:02d}')
        if accepted:
            name = validate_task_name(name)
            self._submit('Export Target Config', lambda task: self.workflow.export_target_config(desired, reference, name),
                         lambda path: self.status.setText(f'Import this preset in Optimize · {path}'))

    def _calibration_advanced(self):
        """Edit the selected scan type's fields while preserving the other type's settings."""
        scan_kind = self.scan_kind.currentText()
        block_scan = scan_kind == 'SLM block'
        geometry = json.loads(self._scan_geometry_json)
        dialog = W.QDialog(self)
        dialog.setWindowTitle(f'Calibration Advanced Settings · {scan_kind}')
        layout = W.QVBoxLayout(dialog)
        scroll = W.QScrollArea()
        pane = W.QWidget()
        form = W.QFormLayout(pane)
        scroll.setWidget(pane)
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll)
        fields = {
            'fixed_center': ('Fixed block center [row, col]', '[row, col] in SLM pixels'),
            'moving_centers': ('Moving block centers', '[[row, col], …] in scan order on the SLM'),
            'manual_block_size': ('Block [width, height] (SLM px)', 'Full width and height in SLM pixels'),
            'block_slope': ('Phase slope [row, col] (rad/SLM px)', 'Default comes from the selected calibration preset'),
            'block_camera_to_fft': ('Camera-to-FFT registration', '2×3 map from camera [row, col, 1] to unsteered FFT offsets'),
            'roi_size': ('Camera ROI [width, height] (px)', 'Center is calculated from the phase slope and registration'),
            'commanded_phase': ('Commanded phase (rad)', '0 for all points, a main-panel grid, or one value per manual moving center'),
        } if block_scan else {
            'reference_center': ('Phase origin [row, col] (camera px)', 'Default: registered FFT center'),
            'radius': ('Reference patch radius (camera px)', '100'),
            'camera_to_fft': ('Camera-to-FFT registration', '2×3 matrix mapping camera [row, col, 1] to FFT offsets'),
            'fit_roi': ('Fit ROI (camera px)', '[y0, y1, x0, x1]'),
            'min_overlap': ('Minimum overlap pixels', '8'),
            'curvature_response': ('Measured curvature response', 'Slope in units of probe curvature per input curvature'),
            'max_curvature_rms': ('Maximum circular fit RMS (rad)', 'Optional fit tolerance'),
        }
        fields.update({
            'min_modulation': ('Minimum modulation', '0'),
            'scan_repeats': ('Frames per phase', 'Number of camera frames averaged for each phase step'),
            'scan_settle': ('Optical settling time (s)', 'Wait after each SLM pattern change'),
            'scan_discard': ('Discard buffered frames', 'Buffered frames skipped after changing each pattern'),
        })
        integer_fields = {'radius', 'min_overlap', 'scan_repeats', 'scan_discard'}
        float_fields = {'min_modulation', 'scan_settle', 'curvature_response', 'max_curvature_rms'}
        path_labels = {'block_slm_calibration': 'Load existing SLM correction NPY',
                       'block_preset': 'SLM block preset JSON'} if block_scan else {
            'known_reference': 'Known reference phase NPY',
            'known_probe': 'Known probe phase NPY',
            'signal_mask': 'Signal phase-step mask NPY',
        }
        timing = self._calibration_defaults()
        try:
            block_config = self._calibration_config(options=geometry, block=True)[0] if block_scan else None
        except (ValueError, OSError):
            block_config = RunConfig()  # Keep the settings dialog available to repair the preset path.
        defaults = {
            'radius': 100, 'min_overlap': 8, 'min_modulation': 0,
            'block_slope': np.asarray(block_steering_slope(block_config, {})).tolist() if block_scan else None,
            'commanded_phase': 0,
            **timing,
        }
        entries = {}
        for key, (label, placeholder) in fields.items():
            default = json.dumps(defaults.get(key))
            value = json.dumps(geometry[key]) if key in geometry else default
            entry = self._line(form, label, value)
            entry.setPlaceholderText(placeholder)
            entry.setToolTip(placeholder)
            entry.setObjectName(key)
            entries[key] = entry
        control_count = len(self._controls)
        for key, label in path_labels.items():
            entries[key] = self._path(form, label)
            entries[key].setText(geometry.get(key) or 'null')
            entries[key].setObjectName(key)
        if block_scan:
            entries['block_slm_calibration'].setToolTip(
                'Optional hardware-sized phase in radians. Null starts with zero correction.')
        initial = {key: entry.text() for key, entry in entries.items()}
        del self._controls[control_count:]
        if block_scan:
            source = W.QComboBox()
            source.addItem('Main panel (recommended)', 'panel')
            source.addItem('Advanced Settings geometry', 'advanced')
            source.setCurrentIndex(max(0, source.findData(geometry.get('block_geometry_source', 'panel'))))
            source.setObjectName('block_geometry_source')
            source.setToolTip('Used by Preview Scan and Generate SLM Phase')
            form.insertRow(0, 'Block geometry source', source)
            manual_fields = ('fixed_center', 'moving_centers', 'manual_block_size')

            def update_geometry_source():
                for key in manual_fields:
                    entries[key].setEnabled(source.currentData() == 'advanced')

            source.currentIndexChanged.connect(update_geometry_source)
            update_geometry_source()
            sign = W.QComboBox()
            sign.addItem('+1', 1)
            sign.addItem('-1', -1)
            sign.setCurrentIndex(max(0, sign.findData(geometry.get('correction_sign', 1))))
            sign.setToolTip('+1 adds the measured fixed-minus-moving residual to the commanded SLM phase')
            sign.setObjectName('correction_sign')
            form.addRow('Correction sign', sign)
        else:
            external = W.QCheckBox('External reference stays unshifted during SLM phase steps')
            external.setChecked(geometry.get('external_reference') is True)
            form.addRow(external)

        error = W.QLabel()
        error.setWordWrap(True)
        layout.addWidget(error)
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)
        layout.addWidget(buttons)

        def save():
            """Commit valid field values together when the user accepts the form."""
            updated = geometry.copy()
            for key, entry in entries.items():
                text = entry.text().strip()
                if not text or text.lower() == 'null':
                    updated.pop(key, None)
                    continue
                if key not in geometry and text == initial[key]:
                    continue  # Keep displayed defaults linked to their source until overridden.
                label = path_labels[key] if key in path_labels else fields[key][0]
                try:
                    if key in path_labels:
                        value = str(Path(text).resolve())
                    elif key in integer_fields:
                        value = int(text)
                    elif key in float_fields:
                        value = float(text)
                    else:
                        value = json.loads(text)
                        if not isinstance(value, list) and (key != 'commanded_phase' or value != 0):
                            raise ValueError(f'Enter a list such as {fields[key][1]}.')
                    if key in integer_fields-{'scan_discard'} and value < 1:
                        raise ValueError('Enter a positive integer.')
                    if key in float_fields and not np.isfinite(value):
                        raise ValueError('Enter a finite number.')
                    if key in {'scan_discard', 'scan_settle', 'min_modulation', 'max_curvature_rms'} and value < 0:
                        raise ValueError('Enter a nonnegative value.')
                except ValueError as exc:
                    error.setText(f'{label} — {exc}')
                    entry.setFocus()
                    return
                updated[key] = value
            if block_scan:
                for key in ('half_size', 'grid_shape', 'cells', 'reference_cell', 'slm_regions'):
                    updated.pop(key, None)
                if source.currentData() == 'advanced':
                    updated['block_geometry_source'] = 'advanced'
                else:
                    updated.pop('block_geometry_source', None)
                updated.pop('correction_sign', None)
                if sign.currentData() != 1:
                    updated['correction_sign'] = sign.currentData()
            else:
                updated.pop('reference_geometry_source', None)
                updated.pop('reference_moving_centers', None)
                updated.pop('external_reference', None)
                if external.isChecked():
                    updated['external_reference'] = True
            self._scan_geometry_json = json.dumps(updated)
            self._save_defaults()
            dialog.accept()

        buttons.accepted.connect(save)
        buttons.rejected.connect(dialog.reject)
        dialog.resize(780, 630)
        dialog.exec_()
        dialog.deleteLater()

    def _calibration_inputs(self):
        """Read the current calibration mode and freeze its geometry and optimizer inputs."""
        options = json.loads(self._scan_geometry_json)
        block = self.scan_kind.currentText() == 'SLM block'
        config, zernike = self._calibration_config(options=options, block=block)
        if block:
            if options.get('block_geometry_source') == 'advanced':
                grid = manual_block_grid(config.hardware_shape, options)
            else:
                grid = block_grid(config.hardware_shape, json.loads(self.cal_area.text())[::-1],
                                  json.loads(self.cal_counts.text())[::-1], json.loads(self.cal_block.text())[::-1])
        else:
            grid = reference_grid(config.shape, json.loads(self.cal_area.text())[::-1], float(self.cal_waist.text()),
                                  output_spacing=config.output_spacing_m)
            path = self.cal_slm_file.text().strip()
            if path:
                options['slm_calibration'] = str(Path(path).resolve())
        return config, grid, options, zernike

    def _calibration_config(self, *, options, block):
        """Load independent calibration inputs from the selected file or default preset."""
        preset = options.get('block_preset') if block else self.cal_preset.text().strip()
        if not preset:
            return load_preset('tem00_11x11'), []
        return load_preset(preset), read_settings(preset).get('gui', {}).get('zernike', [])

    def _preview_calibration(self):
        """Show scan geometry and the number of patterns before starting hardware."""
        from matplotlib.patches import Ellipse, Rectangle

        config, grid, options, _ = self._calibration_inputs()
        figure = self.cal_canvas.figure
        figure.clear()
        affine = np.asarray(options.get('camera_to_fft'), dtype=float)
        registered = grid['kind'] == 'ref' and affine.shape == (2, 3) and np.isfinite(affine).all()
        registered = registered and np.linalg.matrix_rank(affine[:, :2]) == 2
        ax = figure.add_subplot(1, 2 if registered else 1, 1)
        points = list(grid['points'])
        if 'reference_block' in grid:
            points.append({**grid['reference_block'], 'reference': True})
        for point in points:
            y, x = point['center']
            is_reference = point.get('reference', False)
            color = 'tab:red' if is_reference else 'tab:blue'
            if grid['kind'] == 'slm':
                (y0, y1), (x0, x1) = point['region']
                ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor='0.7'))
                (y0, y1), (x0, x1) = point['block']
                ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, color=color, alpha=.3))
            elif not is_reference:
                wy, wx = grid['waist']
                ax.add_patch(Ellipse((x, y), 2*wx, 2*wy, fill=False, edgecolor=color, alpha=.4))
        y, x = grid['reference']
        ax.scatter(x, y, c='tab:red', marker='+', label='Fixed reference')
        count = sum(not point.get('reference', False) for point in grid['points'])
        units = 'SLM px' if grid['kind'] == 'slm' else 'FFT px from center'
        if grid['kind'] == 'ref':
            ax.set_aspect(grid['waist'][1]/grid['waist'][0])
            grid_height, grid_width = grid['spacing']
            ax.add_patch(Rectangle((-grid_width*grid['shape'][1]/2, -grid_height*grid['shape'][0]/2),
                                   grid_width*grid['shape'][1], grid_height*grid['shape'][0],
                                   fill=False, linestyle='--', edgecolor='0.4'))
        else:
            ax.set_aspect('equal')
        ax.autoscale_view()
        ax.invert_yaxis()
        ax.set(xlabel=f'Column ({units})', ylabel=f'Row ({units})')
        ax.legend()
        if registered:
            camera = figure.add_subplot(1, 2, 2)
            centers = np.array([point['center'] for point in grid['points'] if not point['reference']])
            target = _spot_layout(config)[0] - np.asarray(config.shape)/2
            for values, marker, label in ((centers, '.', 'Scan points'), (target, '+', 'Target beams')):
                y, x = np.linalg.solve(affine[:, :2], (values-affine[:, 2]).T)
                camera.scatter(x, y, marker=marker, label=label)
            camera.invert_yaxis()
            camera.set(xlabel='Camera column (px)', ylabel='Camera row (px)', aspect='equal')
            camera.legend()
        step_y, step_x = grid['spacing']
        step_units = 'SLM px' if grid['kind'] == 'slm' else 'FFT px'
        parts = ['–' if step is None else f'{step:.2f}' for step in (step_x, step_y)]
        spacing_text = f'step {" × ".join(parts)} {step_units}'
        self.cal_status.setText(f'{count} moving points · {3*count} phase frames · {spacing_text}')
        if grid['kind'] == 'slm' and options.get('block_camera_to_fft') is not None:
            y, x = block_camera_center(config, options)
            self.cal_status.setText(self.cal_status.text() + f' · camera ROI center [{y:.2f}, {x:.2f}]')
        self._draw_chart(self.cal_canvas)

    def _calibration_defaults(self):
        """Return the initial acquisition timing for the selected device mode."""
        return {'scan_repeats': 1, 'scan_settle': 0 if self.simulated else .3,
                'scan_discard': 0 if self.simulated else 1}

    def _calibration_capture_settings(self, options):
        """Resolve and freeze calibration timing independently of Measurement."""
        timing = {**self._calibration_defaults(), **options}
        return CaptureSettings(timing['scan_repeats'], timing['scan_settle'], timing['scan_discard'])

    def _prepare_calibration(self):
        config, grid, options, zernike = self._calibration_inputs()
        settings = self._calibration_capture_settings(options)
        name = validate_task_name(self.cal_name.text() or self.scan_kind.currentText().lower().replace(' ', '_'))
        self.workflow.last_calibration_dir = None
        self._submit('Generate SLM Phase', lambda task: prepare_calibration(
            self.workflow, config, grid, settings, options, task=task, zernike=zernike, task_name=name),
            self._calibration_prepared)

    def _calibration_prepared(self, path):
        self.cal_capture_folder.setText(str(path))
        self._show_calibration_results(path)

    def _capture_calibration(self):
        path = self.cal_capture_folder.text().strip()
        if not path:
            raise ValueError('Generate SLM phase or select a camera scan folder')
        self.workflow.last_calibration_dir = None
        self._submit('Camera Scan', lambda task: capture_calibration(
            self.workflow, path, task=task), self._calibration_captured)

    def _calibration_captured(self, path):
        self.cal_capture_folder.setText(str(path))
        self.cal_analysis_folder.setText(str(path))
        self._show_calibration_results(path)

    def _analyze_calibration(self):
        path = self.cal_analysis_folder.text().strip()
        if not path:
            raise ValueError('Capture a camera scan or select an analysis folder')
        overrides = json.loads(self._scan_geometry_json) if self.cal_analysis_options.isChecked() else None
        self._submit('Analyze Scan', lambda task: analyze_calibration(path, task=task, overrides=overrides),
                     self._show_calibration_results)

    def _open_calibration_results(self):
        path = self._folder('Open a calibration run')
        if path:
            self._show_calibration_results(path)

    def _show_calibration_results(self, path):
        """Render saved maps and expose the run folder for later inspection."""
        root = Path(path)
        status = read_settings(root/'calibration.json')
        self._cal_run = root
        report = root/'image'/'scan_result.npz'
        if report.is_file() and status['status'] in ('complete', 'partial', 'diagnostic', 'incomplete'):
            data = load_npz(report)
            panels = [(title, data[key], cmap) for key, title, cmap in (
                ('correction', 'SLM compensation (rad)', 'coolwarm'),
                ('incremental_correction', 'Incremental SLM correction (rad)', 'coolwarm'),
                ('residual', 'Phase residual (rad)', 'coolwarm'),
                ('reference_phase', 'Reference phase (rad)', 'coolwarm'),
                ('relative_phase', 'Measured relative phase (rad)', 'coolwarm'),
                ('quadratic', 'Fitted quadratic phase (rad)', 'coolwarm'),
                ('modulation', 'Modulation', 'viridis'), ('coverage', 'Valid coverage', 'gray')) if key in data]
            artists = self._plot(self.cal_canvas, panels)
            if 'target_camera_centers' in data:
                coverage = np.asarray(status.get('target_coverage'), dtype=bool)
                y, x = data['target_camera_centers'].T
                artist = artists[-1]
                artist.axes.scatter(x[coverage], y[coverage], s=9, c='lime', marker='+')
                artist.axes.scatter(x[~coverage], y[~coverage], s=9, c='red', marker='x')
                artist.axes.set_xlim(artist.get_extent()[:2])
                artist.axes.set_ylim(artist.get_extent()[2:])
                self.cal_canvas.draw_idle()
        else:
            self.cal_canvas.figure.clear()
            self.cal_canvas.draw_idle()
        fitted = status.get('fit') if status['status'] in ('complete', 'partial', 'diagnostic') else None
        coverage = status.get('target_coverage', [])
        summary = [status['status'].capitalize(), str(root)]
        if fitted:
            summary.append(f'Circular fit RMS {fitted["rms_rad"]:.4g} rad')
        if coverage:
            summary.append(f'{sum(coverage)}/{len(coverage)} target beams covered')
        if status.get('missing_points'):
            summary.append(f'{len(status["missing_points"])} scan points require a repeat')
        for key in ('fit_error', 'error'):
            if status.get(key):
                summary.append(status[key])
        correction = root/'curvature_correction.json'
        if correction.is_file() and status['status'] in ('complete', 'partial'):
            summary.append(f'Suggested curvature {read_settings(correction)["curvature"]:.6g}')
        self.cal_status.setText('\n'.join(summary))

    def _inspect_calibration_point(self):
        """Show one saved acquisition triplet and its wrapped phase and modulation."""
        if self._cal_run is None:
            raise ValueError('Open a calibration run first')
        grid = read_settings(self._cal_run/'scan_grid.json')
        count = sum(not point.get('reference', False) for point in grid['points'])
        number, accepted = W.QInputDialog.getInt(self, 'Inspect scan point', 'Moving point', 1, 1, count)
        if not accepted:
            return
        status = read_settings(self._cal_run/'calibration.json')
        means = captured_means(self._cal_run, attempt=status.get('capture_attempt'))
        roles = [f'Point {number} / {angle}°' for angle in ANGLES]
        if any(role not in means for role in roles):
            raise ValueError('This point does not have a complete camera triplet')
        frames = np.stack([np.load(means[role], allow_pickle=False) for role in roles])
        phase, modulation, _ = phasemap_3step(frames)
        self._plot(self.cal_canvas, [(role, frame, 'gray') for role, frame in zip(roles, frames)]
                   + [('Relative phase (rad)', phase, 'coolwarm'), ('Modulation', modulation, 'viridis')])

    def _apply_slm_calibration(self):
        """Select a calibrated full-SLM radians correction for the next capture."""
        path = self._file('Select mapped SLM correction (radians)', 'NumPy (*.npy)')
        if path:
            run = self.workflow.measurement_run
            shape = run.config.hardware_shape if run else None
            correction = np.load(path, allow_pickle=False)
            if correction.ndim != 2:
                raise ValueError('Select a two-dimensional SLM phase correction')
            self.workflow.slm_calibration = _radians(correction, shape or correction.shape)
            self.workflow.slm_calibration_source = path
            self.measure_slm_status.setText(f'SLM capture correction: {Path(path).name}')
            self.measure_slm_status.setToolTip(path)

    def _load_curvature_calibration(self):
        """Apply the scalar from a manually selected calibration result to Optimize."""
        path = self._file('Load curvature correction', 'JSON (*.json)')
        if path:
            candidate = read_settings(path).get('curvature')
            if type(candidate) not in (int, float) or not np.isfinite(candidate):
                raise ValueError('The calibration file must contain a finite curvature')
            self.target_fields['curvature'].setText(str(candidate))
            self._loaded_curvature = candidate, str(Path(path).resolve())
            self._save_defaults()
            self.status.setText(f'Curvature {candidate:.6g} loaded from {Path(path).name}')

    def _apply_reference_phase(self):
        """Load a measured reference phase in the sign convention of the camera reconstruction."""
        path = self._file('Select camera reference phase (radians)', 'NumPy (*.npy)')
        if path:
            phase = np.load(path, allow_pickle=False)
            if phase.ndim != 2 or not np.isrealobj(phase) or not np.isfinite(phase).any():
                raise ValueError('Provide a real camera phase image with valid pixels')
            self.workflow.reference_phase = phase
            self.workflow.analysis = None
            self.metrics.clear()
            self.beam_table.setRowCount(0)
            self.status.setText(f'Camera reference selected · {path} · Analyze again to use it')

    def _clear_calibration(self):
        """Clear selected corrections and invalidate evaluation with the old reference."""
        self.workflow.slm_calibration = self.workflow.slm_calibration_source = self.workflow.reference_phase = None
        self.measure_slm_status.setText('SLM capture correction: preset default')
        self.measure_slm_status.setToolTip('')
        self.workflow.analysis = None
        self.metrics.clear()
        self.beam_table.setRowCount(0)
        self.status.setText('Measurement corrections cleared')

    def _submit(self, name, operation, completion=None):
        """Disable mutating controls while a single background task is in flight."""
        self.runner.submit(name, operation)
        self._completion = completion
        for widget in self._controls:
            widget.setEnabled(False)
        self.stop.setEnabled(True)
        self.status.setText(f'{name}…')
        self.progress.setRange(0, 0)
        self.progress.setVisible(True)

    def _progress(self, step, total, text):
        """Update progress for either optimization iterations or capture groups."""
        self.progress.setRange(0, total)
        self.progress.setValue(step)
        self.status.setText(text)
        if self._parameter_playback_id is not None and text.startswith('Playing scan step '):
            self.scan_playback_status.setText(text)

    def _done(self, name, value):
        """Finish the UI transition and render the result."""
        self.status.setText(f'{name} finished')
        completion, self._completion = self._completion, None
        if completion and not self._closing:
            self._guard(lambda: completion(value))

    def _failed(self, name, error):
        """Show the failure and discard the pending GUI update."""
        self._completion = None
        self.status.setText(f'{name}: {error}')
        if name in ('Generate SLM Phase', 'Camera Scan') and self.workflow.last_calibration_dir:
            self._guard(lambda: self._show_calibration_results(self.workflow.last_calibration_dir))
        if name == 'Capture measurement' and self.workflow.measurement is None:
            self.measure_status.setText('Capture incomplete or cancelled')
            self.metrics.clear()
            self.beam_table.setRowCount(0)
            self._desired_phases = None
        if name == 'Play parameter scan' and self._parameter_playback_id:
            try:
                manifest = load_scan(self._parameter_scan_folder)
            except (ValueError, OSError) as problem:
                self.status.setText(f'{name}: {error} · Cannot reload scan: {problem}')
                return
            self._update_scan_playback(manifest)
            previews = self._scan_measurement_buffer.previews()
            if previews:
                self._show_scan_results(previews)
                self.status.setText(f'{name}: {error}')

    def _idle(self):
        """Restore actions or continue the asynchronous shutdown sequence."""
        self._device_status()
        self.progress.setVisible(False)
        self.stop.setEnabled(False)
        if self._closing:
            if not self._cleanup_started:
                self._cleanup_started = True
                self.runner.submit('Close camera', lambda task: self.workflow.camera.close() if self.workflow.camera else None)
            else:
                try:
                    self.bridge.close()
                except Exception as error:
                    self._closing = self._cleanup_started = False
                    self.status.setText(f'Close SLM: {error}')
                    self._idle()
                else:
                    self.runner.finish_thread()
        else:
            for widget in self._controls:
                widget.setEnabled(True)
            self._update_measurement_capture()
            self._update_scan_playback()

    def _closed(self):
        """Close the window only after its camera/worker thread has exited."""
        self.workflow.clear_measurement()
        self._can_close = True
        self.close()

    def closeEvent(self, event):
        """Request cooperative stop without blocking the Qt event loop."""
        if self._can_close:
            if not self.usb_shutdown_complete:
                event.ignore()
                return
            self._save_defaults()
            event.accept()
            return
        event.ignore()
        if not self._closing:
            self._closing = True
            self._usb_shutdown()
            for widget in self._controls:
                widget.setEnabled(False)
            self.runner.request_stop()
            if not self.runner.busy:
                self._idle()
