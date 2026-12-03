"""Measure one A-to-B SLM transition. Edit SETTINGS below, then run:
python measure_slm_switching.py

Acquisition stores Mono8 frames in RAM. BMP/PNG encoding, circular integration,
and plotting run only after the camera stops. Centers are ROI-local [row, col].
The camera clock measures frame spacing; host command times use a separate clock.
"""
from copy import deepcopy
import csv
from dataclasses import asdict
import json
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import numpy as np
from PIL import Image
from data_processing.postprocessing import analyze_beams

from hardware_control.camera import CameraConfig, FlirCamController, nearest_camera_roi
from hardware_control.slm import SLMConfig, SLMController
from slm_optimization.config import RunConfig, load_preset
from slm_optimization.interfaces import load_corrections
from slm_optimization.workflow import _encode_phase, load_exported_phase


# Edit this block before running. Relative paths use this script's directory.
SETTINGS = {
    'phase_a': 'path/to/phase_mask0_0_A.bmp',
    'phase_b': 'path/to/phase_mask0_0_B.bmp',
    'optimize_config': None,  # Required for radians NPY inputs; use the matching config.json.
    'radii_px': [10, 10],  # A and B circular integration radii on the cropped camera image.
    'roi_xywh': [0, 0, 160, 80],
    'camera_serial': 19284652,  # None selects the camera when exactly one is connected.
    'exposure_us': 10,
    'gain_db': 0,
    'interval_s': 1e-4,  # Requested camera frame interval, subject to hardware limits.
    'switch_after_s': 0.05,  # Time after BeginAcquisition returns before sending image B.
    'duration_s': 0.8,
    'initial_settle_s': 0.5,  # Wait for each preparation image before fitting.
    'max_ram_mib': 1024,
    'slm': {'backend': 'opencv', 'monitor_index': 1},
    'output': '../results/switching_time/test_01',  # Must be a new directory.
}


def read_settings():
    """Copy inline settings, resolve paths relative to the script, and validate timing."""
    settings = deepcopy(SETTINGS)
    base = Path(__file__).resolve().parent
    for key in ('phase_a', 'phase_b', 'output', 'optimize_config'):
        if settings.get(key):
            settings[key] = str((base/settings[key]).resolve())
    for key in ('dll_path', 'control_dll_path'):
        if settings['slm'].get(key):
            settings['slm'][key] = str((base/settings['slm'][key]).resolve())
    for key in ('switch_after_s', 'duration_s', 'interval_s', 'exposure_us', 'max_ram_mib'):
        if not np.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    if settings['switch_after_s'] >= settings['duration_s']:
        raise ValueError('duration_s must exceed switch_after_s')
    if settings['exposure_us']*1e-6 > settings['interval_s']:
        raise ValueError('Exposure must not exceed the requested frame interval')
    if (not np.isfinite(settings['gain_db']) or
            not np.isfinite(settings.get('initial_settle_s', .5)) or
            settings.get('initial_settle_s', .5) < 0):
        raise ValueError('Gain and nonnegative initial settling time must be finite')
    if len(settings['radii_px']) != 2 or any(
            not np.isfinite(radius) or radius <= 0 for radius in settings['radii_px']):
        raise ValueError('Supply exactly two positive integration radii')
    roi = nearest_camera_roi(settings['roi_xywh'])
    settings['roi_xywh'] = list(roi)
    return settings


def fit_centers(settings, frames, slm, output, *, camera_factory=FlirCamController):
    """Capture A and B after settling, fit the brightest valid Gaussian in each ROI.

    Preparation runs before the timed recording. Save the two raw reference
    images and fit parameters so the fixed integration centers can be checked.
    """
    directory = output/'preparation'
    directory.mkdir()
    camera = camera_factory(CameraConfig(
        serial=settings.get('camera_serial'), exposure_us=settings['exposure_us'],
        gain_db=settings['gain_db'], roi=tuple(settings['roi_xywh']), pixel_format='Mono8'))
    centers, fits = [], []
    try:
        camera.initialize()
        camera._set_enum(camera._require_camera(idle=True).GetNodeMap(), 'TriggerMode', 'Off')
        for label, phase, radius in zip(('A', 'B'), frames, settings['radii_px']):
            slm.display(phase)
            sleep(settings.get('initial_settle_s', .5))
            # Acquisition starts after settling so the reference is not a buffered old frame.
            camera.start_continue()
            try:
                frame = camera.acquire_continue()
            finally:
                camera.stop_continue()
            Image.fromarray(frame.image).save(directory/f'{label}.bmp')
            Image.fromarray(frame.image).save(directory/f'{label}.png')
            beams = [beam for beam in analyze_beams(frame.image.astype(float)) if beam.success]
            if not beams:
                raise RuntimeError(f'No valid Gaussian beam fit in preparation image {label}')
            beam = max(beams, key=lambda item: item.amplitude)
            y, x = beam.center
            height, width = frame.image.shape
            if y-radius < 0 or x-radius < 0 or y+radius > height-1 or x+radius > width-1:
                raise ValueError(f'Integration disk {label} extends outside ROI. Adjust ROI or radius.')
            centers.append(list(beam.center))
            fits.append({'pattern': label, 'center_rc': list(beam.center),
                         'waist_rc_px': list(beam.waist_px), 'amplitude': beam.amplitude,
                         'candidate_count': len(beams), 'frame_metadata': frame.metadata})
    finally:
        camera.close()
    settings['centers_rc'] = centers
    (directory/'fits.json').write_text(json.dumps(fits, indent=2), encoding='utf-8')
    print(f'Fitted integration centers [row, col]: {centers}', flush=True)


def load_frames(settings):
    """Load two hardware-sized encoded images or encode radians NPY with the given LUT."""
    config = load_preset(settings['optimize_config']) if settings.get('optimize_config') else RunConfig()
    lut = load_corrections(config).lut
    frames = []
    for key in ('phase_a', 'phase_b'):
        path = Path(settings[key])
        if path.suffix.lower() == '.npy':
            if not settings.get('optimize_config'):
                raise ValueError('Radians NPY input requires optimize_config for matching LUT encoding')
            phase, _ = load_exported_phase(path)
            image = _encode_phase(phase, config, lut)
        else:
            with Image.open(path) as source:
                image = np.array(source)
        if image.ndim != 2 or image.dtype != np.uint8:
            raise ValueError(f'{path} must be an encoded 8-bit grayscale image')
        if image.shape != config.hardware_shape:
            raise ValueError(f'{path} shape {image.shape} differs from {config.hardware_shape}')
        frames.append(image)
    return config, frames


def record(settings, frames, slm, *, camera_factory=FlirCamController):
    """Acquire on the camera's owning thread while the main thread switches the SLM.

    switch_after_s is relative to BeginAcquisition returning on the host. The
    actual command start/end are recorded separately. Frames are never discarded
    deliberately. Frame-ID gaps reveal driver/transport loss (NewestOnly policy).
    """
    ready, stop = Event(), Event()
    state = {'frames': [], 'errors': [], 'switch_requested_s': settings['switch_after_s']}
    camera_config = CameraConfig(serial=settings.get('camera_serial'),
                                 exposure_us=settings['exposure_us'], gain_db=settings['gain_db'],
                                 roi=tuple(settings['roi_xywh']), pixel_format='Mono8', timeout_ms=1000)

    def capture():
        camera = camera_factory(camera_config)
        try:
            camera.initialize()
            # Frame rate is set on the camera, without sleeping between GetNextImage calls.
            device = camera._require_camera(idle=True)
            camera._set_enum(device.GetNodeMap(), 'TriggerMode', 'Off')
            device.AcquisitionFrameRateEnable.SetValue(True)
            camera._set_number(device.AcquisitionFrameRate, 'AcquisitionFrameRate',
                               1./settings['interval_s'])
            state['requested_camera_config'] = asdict(camera_config)
            state['frame_rate_readback_hz'] = float(device.AcquisitionFrameRate.GetValue())
            state['exposure_readback_us'] = camera.get_exposure()
            camera.start_continue()
            state['record_start_monotonic_s'] = monotonic()
            ready.set()
            used = 0
            while not stop.is_set() and monotonic()-state['record_start_monotonic_s'] < settings['duration_s']:
                frame = camera.acquire_continue()
                state['frames'].append((frame, monotonic()-state['record_start_monotonic_s']))
                used += frame.image.nbytes
                if used >= settings['max_ram_mib']*1024**2:
                    raise RuntimeError('Recording stopped at max_ram_mib. Shorten duration or reduce ROI.')
        except BaseException as error:
            state['errors'].append(f'{type(error).__name__}: {error}')
        finally:
            ready.set()
            try:
                camera.close()
            except Exception as error:
                state['errors'].append(f'Camera cleanup: {error}')
            stop.set()

    slm.display(frames[0])
    sleep(settings.get('initial_settle_s', .5))
    thread = Thread(target=capture, name='switching-camera')
    thread.start()
    try:
        ready.wait()
        if state['errors']:
            return state
        deadline = state['record_start_monotonic_s']+settings['switch_after_s']
        while not stop.is_set() and monotonic() < deadline:
            stop.wait(min(.001, max(0., deadline-monotonic())))
        if not stop.is_set():
            state['switch_command_start_s'] = monotonic()-state['record_start_monotonic_s']
            slm.display(frames[1])
            state['switch_command_end_s'] = monotonic()-state['record_start_monotonic_s']
        thread.join()
    except BaseException as error:
        state['errors'].append(f'{type(error).__name__}: {error}')
    finally:
        stop.set()
        thread.join()
    return state


def process_recording(settings, state, output):
    """Save original Mono8 frames, then integrate circular ROIs and plot the traces."""
    frames = state.pop('frames')
    manifest = {'settings': settings, **state, 'frame_count': len(frames), 'frames': []}
    bmp_dir, png_dir = output/'bmp', output/'png'
    bmp_dir.mkdir()
    png_dir.mkdir()
    # Save all raw pixels before integration or plotting so analysis can be repeated.
    for index, (frame, host_s) in enumerate(frames):
        Image.fromarray(frame.image).save(bmp_dir/f'{index:06d}.bmp')
        manifest['frames'].append({'index': index, 'host_received_s': host_s, **frame.metadata})
    if len(frames) > 1:
        ids = [frame.metadata['frame_id'] for frame, _ in frames]
        times = [frame.metadata['camera_timestamp_ns'] for frame, _ in frames]
        intervals = np.diff(times)*1e-9
        manifest['observed_interval_median_s'] = float(np.median(intervals))
        manifest['observed_interval_min_s'] = float(intervals.min())
        manifest['observed_interval_max_s'] = float(intervals.max())
        manifest['missing_frame_ids'] = int(np.maximum(np.diff(ids)-1, 0).sum())
    (output/'recording.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if not frames:
        return
    yy, xx = np.ogrid[:frames[0][0].image.shape[0], :frames[0][0].image.shape[1]]
    masks = [(yy-y)**2+(xx-x)**2 <= radius**2
             for (y, x), radius in zip(settings['centers_rc'], settings['radii_px'])]
    origin = frames[0][0].metadata['camera_timestamp_ns']
    rows = []
    for index, (frame, host_s) in enumerate(frames):
        Image.fromarray(frame.image).save(png_dir/f'{index:06d}.png')
        timestamp = frame.metadata['camera_timestamp_ns']
        sums = [float(frame.image[mask].sum(dtype=np.float64)) for mask in masks]
        rows.append([index, frame.metadata['frame_id'], timestamp,
                     (timestamp-origin)*1e-9, host_s, *sums,
                     *[value/int(mask.sum()) for value, mask in zip(sums, masks)]])
    with (output/'integration.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['index', 'frame_id', 'camera_timestamp_ns', 'camera_elapsed_s',
                         'host_received_s', 'sum_a', 'sum_b', 'mean_a', 'mean_b'])
        writer.writerows(rows)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(9, 4), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    for ax, column, xlabel in zip(axes, (3, 4), ('Camera elapsed time (s)', 'Host time since acquisition start (s)')):
        for i, name in enumerate(('A', 'B')):
            ax.plot([r[column] for r in rows], [r[5+i] for r in rows], '.-', label=name)
        ax.set(xlabel=xlabel, ylabel='Integrated intensity (raw counts)')
        ax.legend()
    if 'switch_command_start_s' in state:
        axes[1].axvline(state['switch_command_start_s'], color='black', linestyle='--', label='Command')
        axes[1].legend()
    figure.savefig(output/'integration.png', dpi=160)


def main():
    """Run a new acquisition in an exclusive output folder, then report any partial failure."""
    settings = read_settings()
    config, frames = load_frames(settings)
    output = Path(settings['output'])
    output.mkdir(parents=True, exist_ok=False)
    (output/'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    print(f'Camera ROI {settings["roi_xywh"]}. Recording to RAM, then saving to {output}', flush=True)
    slm = SLMController(config.hardware_shape, SLMConfig(**settings['slm']))
    state = None
    try:
        slm.initialize()
        fit_centers(settings, frames, slm, output)
        (output/'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
        state = record(settings, frames, slm)
    finally:
        try:
            slm.close()
        except Exception as error:
            if state is None:
                raise
            state['errors'].append(f'SLM cleanup: {error}')
    print('Acquisition stopped. Saving frames and processing integration.', flush=True)
    process_recording(settings, state, output)
    if state['errors']:
        raise RuntimeError('; '.join(state['errors']))
    print(f'Saved {output}', flush=True)


if __name__ == '__main__':
    main()
