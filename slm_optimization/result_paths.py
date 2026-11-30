"""Default result locations and non-overwriting task folder creation."""

from datetime import datetime
from pathlib import Path, PureWindowsPath
import sys


_ENVIRONMENT = Path(sys.prefix)
_WORKSPACE = _ENVIRONMENT.parent if _ENVIRONMENT.name.lower() == '.venv' else Path(__file__).resolve().parents[2]
RESULTS_ROOT = _WORKSPACE/'results'
OPTIMIZATION_ROOT = RESULTS_ROOT/'optimization'
SCAN_ROOT = RESULTS_ROOT/'scans'
CALIBRATION_ROOT = RESULTS_ROOT/'calibrations'


def validate_task_name(name: str) -> str:
    """Return a trimmed task label that is safe as one Windows folder name."""
    name = name.strip()
    if (not name or name.endswith('.') or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name)
            or PureWindowsPath(name).is_reserved()):
        raise ValueError('Enter a single folder name without path separators or reserved characters.')
    return name


def create_task_directory(parent, name: str, *, timestamp: bool = True,
                          created_at: datetime | None = None) -> Path:
    """Reserve a new task folder, raising if its final name is already in use."""
    name = validate_task_name(name)
    if timestamp:
        created_at = datetime.now().astimezone() if created_at is None else created_at
        name = f'{name}_{created_at:%Y%m%d%H%M}'
    folder = Path(parent).resolve()/name
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        folder.mkdir(exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(f'Task folder "{folder.name}" already exists. Choose a different name.') from error
    return folder
