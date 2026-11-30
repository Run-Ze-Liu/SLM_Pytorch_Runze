# SLM Pytorch Clean

SLM phase optimization and a desktop GUI for simulation, measurement, and calibration. The GUI can start without laboratory hardware and includes simulated devices. Real FLIR camera and SLM operation require the corresponding drivers and hardware.

## Install on Windows

Use 64-bit Python 3.12 or newer. From this directory in PowerShell:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e ".[gui,hardware-display]"
```

`requirements.txt` lists the same runtime dependencies if a plain requirements file is preferred. For a real FLIR camera, install the vendor Spinnaker SDK and its **matching** PySpin wheel into this environment separately. PySpin is not supplied by this repository. For a real SLM, select its display in **Device Settings**; the display resolution must match the optimization task's hardware shape. The vendor display DLL is optional.

## Start

```powershell
& .\.venv\Scripts\python.exe -m GUI.launch_gui --simulate
& .\.venv\Scripts\python.exe -m GUI.launch_gui
```

The first command uses simulated camera and SLM devices. The second starts with real devices disconnected. Connect them through **Device Settings** after selecting the correct display and camera. To check that the GUI starts without opening a visible window, run `& .\.venv\Scripts\python.exe -m GUI.launch_gui --smoke-test`.

Optimization also has a command-line entry point:

```powershell
& .\.venv\Scripts\python.exe start_SLM.py --preset tem00_11x11 --steps 3 --repeats 1 --device cpu --task-name smoke
```

The short run only checks execution; it is not a converged optical result. Use `--preset` with one of the JSON names in `presets/` or a full path to a custom preset. The installed commands are `slm-gui` and `slm-optimize`.

## Files and workflow

- `slm_optimization/`: target construction, phase optimization, and export.
- `data_processing/`: phase extraction, beam fitting, metrics, and calibration calculations.
- `hardware_control/`: FLIR/PySpin, SLM display, and simulated devices.
- `GUI/`: desktop application and experimental workflows.
- `presets/`: example optimization settings.

Optimization results are saved under `results/optimization/` by default. Load a saved optimization folder in **Measurement**; camera data and reports remain attached to that run. Calibration and parameter scans save into separate subfolders under `results/`. Generated results are excluded from Git by `.gitignore`.

The simulated devices verify software flow only. Confirm SLM screen mapping, camera ROI, exposure, phase LUT, and reference-light switching on the actual optical setup before using measurement values for feedback.
