"""Central configuration for Smart Invoice & Expense Intelligence System."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

# Base directory resolved dynamically so no absolute paths are hardcoded.
BASE_DIR: Path = Path(__file__).resolve().parent

# Directory structure
DATA_DIR: Path = BASE_DIR / "data"
IMAGES_DIR: Path = DATA_DIR / "images"
LABELS_DIR: Path = DATA_DIR / "labels"
SAMPLES_DIR: Path = DATA_DIR / "samples"
CHARTS_DIR: Path = DATA_DIR / "charts"
NLTK_DATA_DIR: Path = DATA_DIR / "nltk_data"
WORKSPACES_DIR: Path = DATA_DIR / "workspaces"
ASSETS_DIR: Path = BASE_DIR / "assets"
WEB_DIR: Path = BASE_DIR / "web"
DB_DIR: Path = BASE_DIR / "db"
ML_DIR: Path = BASE_DIR / "ml"
MODELS_DIR: Path = ML_DIR / "models"

# Database configuration
DB_PATH: Path = DATA_DIR / "invoices.db"
SCHEMA_PATH: Path = DB_DIR / "schema.sql"
EXPENSES_CSV_PATH: Path = DATA_DIR / "expenses.csv"

# Expense categories (name, description)
DEFAULT_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("food", "Meals, groceries, coffee shops, and dining expenses"),
    ("travel", "Flights, hotels, rideshare, transit, and fuel"),
    ("office", "Office supplies, software subscriptions, and equipment"),
    ("utilities", "Electricity, water, internet, and telecom bills"),
    ("other", "Miscellaneous or uncategorized business expenses"),
)

# Domain defaults and thresholds
DEFAULT_CURRENCY: str = "USD"
SUPPORTED_IMAGE_SUFFIXES: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
OCR_MIN_CONFIDENCE: float = 50.0
ANOMALY_ZSCORE_THRESHOLD: float = 2.5
ANOMALY_MODIFIED_ZSCORE_THRESHOLD: float = 3.5
ANOMALY_IQR_MULTIPLIER: float = 1.5
ANOMALY_HYPOTHESIS_ALPHA: float = 0.05
ANOMALY_MIN_SAMPLES: int = 3
ANOMALY_DEFAULT_TEST: str = "kruskal"

# EDA defaults
EDA_TOP_VENDORS_N: int = 10
EDA_CHART_DPI: int = 150
EDA_FIGURE_SIZE: tuple[float, float] = (10.0, 6.0)
EDA_DEFAULT_VENDOR: str = "UNKNOWN"
EDA_DEFAULT_CATEGORY: str = "other"

# ML expense classification configuration
ML_CATEGORIES: tuple[str, ...] = tuple(name for name, _ in DEFAULT_CATEGORIES)
ML_MODEL_FILENAME: str = "expense_classifier.joblib"
ML_MODEL_PATH: Path = MODELS_DIR / ML_MODEL_FILENAME
ML_CV_FOLDS: int = 5
ML_RANDOM_STATE: int = 42
ML_MIN_CONFIDENCE: float = 0.35
ML_SYNTHETIC_SAMPLES_PER_CLASS: int = 60

# OpenCV preprocessing configuration
PREPROCESS_MIN_DIMENSION: int = 20
PREPROCESS_MEDIAN_KSIZE: int = 3
PREPROCESS_GAUSSIAN_KSIZE: tuple[int, int] = (5, 5)
PREPROCESS_BILATERAL_D: int = 5
PREPROCESS_BILATERAL_SIGMA_COLOR: float = 50.0
PREPROCESS_BILATERAL_SIGMA_SPACE: float = 50.0
PREPROCESS_ADAPTIVE_BLOCK_SIZE: int = 21
PREPROCESS_ADAPTIVE_C: int = 10
PREPROCESS_CANNY_LOW: int = 50
PREPROCESS_CANNY_HIGH: int = 150
PREPROCESS_CONTOUR_MIN_AREA_RATIO: float = 0.15
PREPROCESS_CONTOUR_MIN_CONTRAST: float = 18.0
PREPROCESS_SKEW_ADAPTIVE_BLOCK_SIZE: int = 21
PREPROCESS_SKEW_ADAPTIVE_C: int = 12
PREPROCESS_DESKEW_MIN_ANGLE: float = 0.5
PREPROCESS_DESKEW_MAX_ANGLE: float = 45.0
PREPROCESS_SAMPLE_COUNT: int = 5

# OCR configuration
OCR_DEFAULT_LANG: str = "eng"
OCR_DEFAULT_OEM: int = 3
OCR_DEFAULT_PSM: int = 6
OCR_BORDER_PADDING_PX: int = 0

# NLP cleaning & extraction configuration
NLP_STOPWORD_LANGUAGE: str = "english"
NLP_VENDOR_SCAN_LINES: int = 6
NLP_MIN_VENDOR_CHARS: int = 2
NLP_TOTAL_TOLERANCE: float = 0.02
NLP_FUZZY_MATCH_THRESHOLD: float = 0.80
NLP_CURRENCY_SYMBOLS: dict[str, str] = {
    "$": "USD",
    "USD": "USD",
    "€": "EUR",
    "EUR": "EUR",
    "£": "GBP",
    "GBP": "GBP",
    "₹": "INR",
    "INR": "INR",
    "¥": "JPY",
    "JPY": "JPY",
    "CAD": "CAD",
    "AUD": "AUD",
}


def resolve_tesseract_cmd(explicit_cmd: str | Path | None = None) -> str | None:
    """Resolve the Tesseract OCR executable path portably across platforms.

    Resolution order:
    1. Explicit ``explicit_cmd`` argument if provided and valid.
    2. ``TESSERACT_CMD`` environment variable if set and valid.
    3. ``tesseract`` executable discovered on ``PATH`` via ``shutil.which``.
    4. Standard OS candidate paths derived from environment variables and ``Path.home()``.

    Args:
        explicit_cmd: Optional explicit path or executable name override.

    Returns:
        Resolved executable path string, or None if Tesseract could not be located.
    """
    if explicit_cmd is not None:
        raw = str(explicit_cmd).strip()
        if not raw:
            return None
        candidate = Path(raw)
        if candidate.is_file():
            return str(candidate)
        return shutil.which(raw)

    env_cmd = os.environ.get("TESSERACT_CMD", "").strip()
    if env_cmd:
        env_path = Path(env_cmd)
        if env_path.is_file():
            return str(env_path)
        which_env = shutil.which(env_cmd)
        if which_env:
            return which_env

    which_default = shutil.which("tesseract")
    if which_default:
        return which_default

    candidates: list[Path] = []
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        program_files = os.environ.get("PROGRAMFILES", "").strip()
        program_files_x86 = os.environ.get("PROGRAMFILES(X86)", "").strip()
        if local_app_data:
            candidates.append(Path(local_app_data) / "Programs" / "Tesseract-OCR" / "tesseract.exe")
        candidates.append(
            Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"
        )
        if program_files:
            candidates.append(Path(program_files) / "Tesseract-OCR" / "tesseract.exe")
        if program_files_x86:
            candidates.append(Path(program_files_x86) / "Tesseract-OCR" / "tesseract.exe")
    else:
        candidates.extend(
            [
                Path("/usr/bin/tesseract"),
                Path("/usr/local/bin/tesseract"),
                Path("/opt/homebrew/bin/tesseract"),
            ]
        )

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None

# Logging configuration
LOG_LEVEL: str = "INFO"
LOG_FORMAT: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def ensure_directories() -> None:
    """Create required runtime data directories if they do not already exist."""
    for directory in (DATA_DIR, IMAGES_DIR, LABELS_DIR, SAMPLES_DIR, CHARTS_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def get_logger(name: str, level: str = LOG_LEVEL) -> logging.Logger:
    """Return a configured logger instance with stream formatting.

    Args:
        name: Module or component logger name.
        level: Logging level name (e.g., 'INFO', 'DEBUG').

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger
