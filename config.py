"""Central configuration for Smart Invoice & Expense Intelligence System."""

from __future__ import annotations

import logging
from pathlib import Path

# Base directory resolved dynamically so no absolute paths are hardcoded.
BASE_DIR: Path = Path(__file__).resolve().parent

# Directory structure
DATA_DIR: Path = BASE_DIR / "data"
IMAGES_DIR: Path = DATA_DIR / "images"
LABELS_DIR: Path = DATA_DIR / "labels"
SAMPLES_DIR: Path = DATA_DIR / "samples"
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
OCR_MIN_CONFIDENCE: float = 50.0
ANOMALY_ZSCORE_THRESHOLD: float = 2.5
ANOMALY_IQR_MULTIPLIER: float = 1.5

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

# Logging configuration
LOG_LEVEL: str = "INFO"
LOG_FORMAT: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def ensure_directories() -> None:
    """Create required runtime data directories if they do not already exist."""
    for directory in (DATA_DIR, IMAGES_DIR, LABELS_DIR, SAMPLES_DIR, MODELS_DIR):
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
