"""
config.py

Configuration constants for the Vision Core object detection module.
"""

from typing import Dict, List

# Detection model configuration
MODEL_NAME: str = "yolo11n.pt"

# Video file extensions supported by the pipeline
SUPPORTED_EXTENSIONS: List[str] = [
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
]

# Minimum confidence threshold for object detections
CONFIDENCE_THRESHOLD: float = 0.25

# COCO dataset class IDs mapped to target class names
TARGET_CLASSES: Dict[int, str] = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Default output subdirectories
JSON_OUTPUT_DIR: str = "outputs/json"
CSV_OUTPUT_DIR: str = "outputs/csv"
