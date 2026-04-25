from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_CANDIDATES = (PROJECT_ROOT, PROJECT_ROOT / "data")


def data_path(filename: str) -> Path:
    """Return the first existing data path, checking root and data/."""
    for directory in DATA_CANDIDATES:
        candidate = directory / filename
        if candidate.exists():
            return candidate
    return PROJECT_ROOT / "data" / filename


OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
SUBMISSION_DIR = OUTPUT_DIR / "submissions"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = PROJECT_ROOT / "reports"
