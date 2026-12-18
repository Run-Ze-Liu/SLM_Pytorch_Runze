# SLM Pytorch Clean

SLM phase optimization and a desktop GUI for simulation, measurement, and calibration. The GUI can start without laboratory hardware and includes simulated devices. Real FLIR camera and SLM operation require the corresponding drivers and hardware.

## Install on Windows

Use 64-bit Python 3.11 on Windows. From this directory in PowerShell:

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -e ".[gui,hardware-display]"
```

The package pins PyTorch 2.12.0 with CUDA 13.0 (`torch==2.12.0+cu130`). NumPy is kept below 2 for the Spinnaker/PySpin camera integration, and OpenCV is kept below 4.12 so that it can use NumPy 1.26. `requirements.txt` lists the same runtime dependencies if a plain requirements file is preferred; use the same `--extra-index-url` option when installing it. The PyTorch wheel supplies its CUDA runtime; a separate CUDA Toolkit is only needed for code that builds against CUDA. Check the installed build and GPU access with:

```powershell
& .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

For a real FLIR camera, install the Spinnaker 3.2 SDK and the separately supplied `spinnaker_python-3.2.0.57-cp311-cp311-win_amd64.zip`. This ZIP is an archive, not a pip wheel: extract it, then install the matching `cp311` wheel found inside it into this environment. For example, after placing the ZIP in this directory:

```powershell
Expand-Archive .\spinnaker_python-3.2.0.57-cp311-cp311-win_amd64.zip -DestinationPath .\PySpin
$pyspinWheel = Get-ChildItem .\PySpin -Recurse -Filter 'spinnaker_python-3.2.0.57-cp311-cp311-win_amd64.whl' | Select-Object -First 1
if ($null -eq $pyspinWheel) { throw 'Matching PySpin wheel not found in the extracted archive' }
& .\.venv\Scripts\python.exe -m pip install $pyspinWheel.FullName
```

PySpin is not supplied by this repository, and the archive contents have not been verified here. For a real SLM, select its display in **Device Settings**. A 1024×1272 optimization frame is padded with eight zero columns on the right when sent to a 1024×1280 display; saved phase files remain 1024×1272. Other display sizes must match the optimization task's hardware shape. The vendor display DLL is optional.

## Start

```powershell
& .\.venv\Scripts\python.exe -m GUI.launch_gui --simulate
& .\.venv\Scripts\python.exe -m GUI.launch_gui
```

The first command uses simulated camera and SLM devices. The second starts with real devices disconnected. Connect them through **Device Settings** after selecting the correct display and camera. To check that the GUI starts without opening a visible window, run `& .\.venv\Scripts\python.exe -m GUI.launch_gui --smoke-test`.

Optimization also has a command-line entry point:

```powershell
& .\.venv\Scripts\python.exe test/start_SLM.py --preset tem00_11x11 --steps 3 --repeats 1 --device cpu --task-name smoke
```

The short run only checks execution; it is not a converged optical result. Use `--preset` with one of the JSON names in `presets/` or a full path to a custom preset. The installed commands are `slm-gui` and `slm-optimize`.

## Files and workflow

- `slm_optimization/`: target construction, phase optimization, and export.
- `data_processing/`: phase extraction, beam fitting, metrics, and calibration calculations.
- `hardware_control/`: FLIR/PySpin, SLM display, and simulated devices.
- `GUI/`: desktop application and experimental workflows.
- `usb_scan/`: USB image preload and TCP software-trigger control; vendor DLLs are in `usb_scan/DLL/`.
- `presets/`: example optimization settings.

Optimization results are saved under `results/optimization/` by default. Load a saved optimization folder in **Measurement**; camera data and reports remain attached to that run. Calibration and parameter scans save into separate subfolders under `results/`. Generated results are excluded from Git by `.gitignore`.

The simulated devices verify software flow only. Confirm SLM screen mapping, camera ROI, exposure, phase LUT, and reference-light switching on the actual optical setup before using measurement values for feedback.

## USB Scan

The **USB Scan** tab preloads encoded grayscale BMPs in filename order into the
controller's memory, then selects them manually or through TCP commands from the
ARTIQ host. Use zero-padded filenames such as `001.bmp`, `002.bmp`.

The default vendor DLL directory is `usb_scan/DLL/`, included in the package.
USB control requires 64-bit Windows, the vendor USB driver/runtime, and a USB
connection to the SLM controller. No additional Python dependency is needed.
Stop and disconnect USB Scan before reconnecting the DVI display backend.

For host triggers, upload the sequence, choose **Host trigger (TCP)** and click
**Arm triggers**. The host connects to the SLM computer's IP and configured port
(default 5555), then sends `NEXT\n` or `SELECT <index>\n` over a persistent TCP
connection. An acknowledgment confirms the SDK call completed; optical settling
still takes additional time. See [usb_scan/README.md](usb_scan/README.md) for the
host-side Python example and complete usage instructions.
