"""
Constants and diagnostic labels for the ECG research project.
Defines superclass mappings, label formats, and other static values.
"""

from typing import Dict, List, Set, Tuple

# ============================================================================
# ECG DIAGNOSTIC SUPERCLASSES
# ============================================================================
# PTB-XL defines five diagnostic superclasses
SUPERCLASS_LABELS = {
    "NORM": "Normal ECG",
    "MI": "Myocardial Infarction",
    "STTC": "ST/T Change",
    "CD": "Conduction Disturbance",
    "HYP": "Hypertrophy",
}

SUPERCLASS_ABBREV = list(SUPERCLASS_LABELS.keys())
SUPERCLASS_FULL_NAMES = list(SUPERCLASS_LABELS.values())
NUM_CLASSES = len(SUPERCLASS_ABBREV)

# Map from abbreviation to index
SUPERCLASS_TO_IDX = {abbrev: idx for idx, abbrev in enumerate(SUPERCLASS_ABBREV)}
IDX_TO_SUPERCLASS = {idx: abbrev for abbrev, idx in SUPERCLASS_TO_IDX.items()}

# ============================================================================
# ECG RECORDING CHARACTERISTICS
# ============================================================================
PTBXL_STANDARD_FREQUENCY = 500  # Hz, original PTB-XL sampling rate
PTBXL_LEADS = [
    "I", "II", "III",       # Limb leads
    "aVR", "aVL", "aVF",    # Augmented limb leads
    "V1", "V2", "V3",       # Precordial leads
    "V4", "V5", "V6"        # Precordial leads
]
NUM_LEADS = len(PTBXL_LEADS)

STANDARD_RECORDING_LENGTH_SECONDS = 10
STANDARD_RECORDING_SAMPLES_500HZ = PTBXL_STANDARD_FREQUENCY * STANDARD_RECORDING_LENGTH_SECONDS

# ============================================================================
# IMAGE GENERATION PARAMETERS
# ============================================================================
# ECG paper specifications
ECG_PAPER_WIDTH_MM = 210
ECG_PAPER_HEIGHT_MM = 297
ECG_PAPER_GRID_SIZE_MM = 1.0
ECG_PAPER_GRID_SMALL = 0.1  # Small squares per large square
ECG_PAPER_DPI = 300

# Image generation defaults
DEFAULT_IMAGE_WIDTH = 2400  # pixels at 300 DPI for ~200mm
DEFAULT_IMAGE_HEIGHT = 3200  # pixels at 300 DPI for ~270mm
DEFAULT_IMAGE_DPI = 300

# ECG scale (mm/mV on standard paper)
ECG_VOLTAGE_SCALE = 10.0  # mm/mV (standard)
ECG_TIME_SCALE = 25.0  # mm/s (standard)

# Colors for rendering
COLOR_GRID_MAJOR = (220, 220, 220)      # Light gray
COLOR_GRID_MINOR = (240, 240, 240)      # Lighter gray
COLOR_BACKGROUND = (255, 255, 255)      # White
COLOR_WAVEFORM = (0, 0, 0)              # Black
COLOR_TEXT = (0, 0, 0)                  # Black

# ============================================================================
# IMAGE DEGRADATION SETTINGS
# ============================================================================
# Degradation levels
DEGRADATION_LEVELS = ["clean", "mild", "moderate", "severe"]

# Degradation transformations
DEGRADATION_TRANSFORMS = {
    "rotation": {
        "mild": (-2, 2),
        "moderate": (-5, 5),
        "severe": (-10, 10),
    },
    "blur": {
        "mild": 1,
        "moderate": 2,
        "severe": 3,
    },
    "compression_quality": {
        "mild": 95,
        "moderate": 75,
        "severe": 50,
    },
    "perspective": {
        "mild": 0.02,
        "moderate": 0.05,
        "severe": 0.10,
    },
    "shadow_intensity": {
        "mild": 0.1,
        "moderate": 0.3,
        "severe": 0.5,
    },
}

# ============================================================================
# MODEL ARCHITECTURE CHOICES
# ============================================================================
VISION_MODEL_ARCHITECTURES = [
    "resnet18",
    "resnet34",
    "efficientnet_b0",
    "efficientnet_b1",
    "convnext_tiny",
    "vit_tiny_patch16_224",
]

SIGNAL_MODEL_ARCHITECTURES = [
    "resnet1d",
    "inceptiontime",
    "lstm_cnn",
    "transformer1d",
]

# ============================================================================
# TRAINING HYPERPARAMETER RANGES
# ============================================================================
# Learning rates
LEARNING_RATE_RANGES = {
    "image_model": (1e-5, 1e-3),
    "signal_model": (1e-4, 1e-2),
    "fusion_model": (1e-5, 1e-3),
}

# Batch sizes (conservative for Colab T4)
BATCH_SIZE_OPTIONS = [4, 8, 16, 32]
SIGNAL_BATCH_SIZE_OPTIONS = [32, 64, 128]

# ============================================================================
# EVALUATION METRICS
# ============================================================================
PRIMARY_METRICS = [
    "macro_auroc",
    "macro_f1",
    "macro_auprc",
]

SECONDARY_METRICS = [
    "micro_auroc",
    "micro_f1",
    "per_class_auroc",
    "per_class_auprc",
    "per_class_precision",
    "per_class_recall",
    "per_class_specificity",
    "balanced_accuracy",
    "hamming_loss",
    "subset_accuracy",
    "brier_score",
    "expected_calibration_error",
]

# ============================================================================
# STATISTICAL TESTING
# ============================================================================
CONFIDENCE_INTERVAL_LEVEL = 0.95
BOOTSTRAP_ITERATIONS = 1000
ALPHA_SIGNIFICANCE = 0.05

# Multiple comparison corrections
MULTIPLE_COMPARISON_METHODS = [
    "bonferroni",
    "holm",
    "benjamini_hochberg",
]

# ============================================================================
# ROBUSTNESS TESTING
# ============================================================================
ROBUSTNESS_ARTIFACT_TYPES = [
    "rotation",
    "blur",
    "jpeg_compression",
    "perspective_distortion",
    "shadow",
    "cropping",
    "grid_variation",
    "uneven_lighting",
]

# ============================================================================
# FILE PATHS AND NAMING
# ============================================================================
# Data subdirectories
DIR_RAW_DATA = "data/raw"
DIR_PROCESSED_DATA = "data/processed"
DIR_IMAGES = "data/images"
DIR_SPLITS = "data/splits"
DIR_CHECKPOINTS = "outputs/checkpoints"
DIR_PREDICTIONS = "outputs/predictions"
DIR_FIGURES = "outputs/figures"
DIR_TABLES = "outputs/tables"
DIR_LOGS = "outputs/logs"

# File naming conventions
FILE_TRAIN_METADATA = "train_metadata.parquet"
FILE_IMAGE_METADATA = "image_metadata.csv"
FILE_LEAKAGE_CHECK = "leakage_check.json"
FILE_PROGRESS = "progress.json"

# ============================================================================
# DATA SPLIT PROPORTIONS
# ============================================================================
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Stratification
STRATIFY_BY_SUPERCLASS = True
STRATIFY_BY_MULTILABEL = True

# ============================================================================
# DATASET STATISTICS (PLACEHOLDERS - TO BE FILLED FROM ACTUAL DATA)
# ============================================================================
# These will be updated after data inspection
EXPECTED_STATISTICS = {
    "total_recordings": None,  # [PENDING: From dataset inspection]
    "total_patients": None,    # [PENDING: From dataset inspection]
    "recording_length_seconds": 10,
    "sampling_frequency_hz": 500,
    "num_leads": 12,
    "num_superclasses": 5,
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_superclass_index(label: str) -> int:
    """Get numeric index for a superclass label."""
    if label not in SUPERCLASS_TO_IDX:
        raise ValueError(f"Unknown superclass label: {label}")
    return SUPERCLASS_TO_IDX[label]


def get_superclass_label(idx: int) -> str:
    """Get label for a superclass index."""
    if idx not in IDX_TO_SUPERCLASS:
        raise ValueError(f"Unknown superclass index: {idx}")
    return IDX_TO_SUPERCLASS[idx]


def validate_superclass_labels(labels: List[str]) -> bool:
    """Validate that all labels are valid superclass labels."""
    return all(label in SUPERCLASS_TO_IDX for label in labels)


def get_lead_index(lead_name: str) -> int:
    """Get numeric index for an ECG lead."""
    if lead_name not in PTBXL_LEADS:
        raise ValueError(f"Unknown lead: {lead_name}")
    return PTBXL_LEADS.index(lead_name)


def get_lead_name(idx: int) -> str:
    """Get name for an ECG lead index."""
    if idx < 0 or idx >= NUM_LEADS:
        raise ValueError(f"Unknown lead index: {idx}")
    return PTBXL_LEADS[idx]


def get_sample_count_at_frequency(frequency_hz: int, length_seconds: int = 10) -> int:
    """Calculate number of samples for given frequency and length."""
    return frequency_hz * length_seconds


def downsampling_factor(from_freq: int, to_freq: int) -> int:
    """Calculate downsampling factor."""
    if from_freq < to_freq:
        raise ValueError(f"Cannot upsample from {from_freq} to {to_freq}")
    if from_freq % to_freq != 0:
        raise ValueError(f"Cannot downsample from {from_freq} to {to_freq} (not integer factor)")
    return from_freq // to_freq
