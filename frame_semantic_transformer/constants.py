from __future__ import annotations

import os


MODEL_MAX_LENGTH = 512
OFFICIAL_RELEASES = ["base", "small"]  # TODO: small, large
MODEL_REVISION = "v0.2.0"
PADDING_LABEL_ID = -100
DEFAULT_NUM_WORKERS = os.cpu_count() or 2

# Supported base models for training
SUPPORTED_BASE_MODELS = [
    # Standard T5 models
    "t5-small",
    "t5-base",
    "t5-large",
    "t5-3b",
    "t5-11b",
    # Flan-T5 models (instruction-tuned, recommended)
    "google/flan-t5-small",
    "google/flan-t5-base",
    "google/flan-t5-large",
    "google/flan-t5-xl",
    "google/flan-t5-xxl",
]

# Default base model for training (Flan-T5 recommended for better performance)
DEFAULT_BASE_MODEL = "google/flan-t5-base"
