"""
exporter.py

Exporter module for saving DetectionRecord objects to JSON and CSV files.
"""

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    from .config import CONFIDENCE_THRESHOLD, MODEL_NAME
    from .schema import DetectionRecord
except ImportError:
    from config import CONFIDENCE_THRESHOLD, MODEL_NAME
    from schema import DetectionRecord

logger = logging.getLogger(__name__)

# CSV Fieldnames preserving base fields and appending extended metadata fields
CSV_FIELDNAMES: List[str] = [
    "case_id",
    "video_id",
    "frame_number",
    "timestamp_sec",
    "object_class",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "track_id",
    "reid_id",
    "frame_width",
    "frame_height",
    "model_name",
    "detection_id",
]


def export_json(
    records: List[DetectionRecord],
    output_file: Union[str, Path],
    case_id: str,
    model_name: str = MODEL_NAME,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    total_videos: int = 1,
) -> None:
    """
    Export detection records to a metadata-rich JSON file.

    Args:
        records: List of DetectionRecord dataclass objects.
        output_file: Destination JSON file path.
        case_id: Investigation case identifier.
        model_name: Name/identifier of model used.
        confidence_threshold: Confidence threshold used during inference.
        total_videos: Total number of video files processed.
    """
    path = Path(output_file).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    # Construct metadata-wrapped JSON structure
    output_data: Dict[str, Any] = {
        "case_id": case_id,
        "model": model_name,
        "confidence_threshold": confidence_threshold,
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "total_videos": total_videos,
        "total_detections": len(records),
        "detections": [record.to_dict() for record in records],
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    logger.info("Exported metadata-rich JSON with %d detections to: %s", len(records), path)


def export_csv(
    records: List[DetectionRecord],
    output_file: Union[str, Path],
) -> None:
    """
    Export a list of DetectionRecord objects to a CSV file.

    Args:
        records: List of DetectionRecord dataclass objects.
        output_file: Destination CSV file path.
    """
    path = Path(output_file).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_dict())

    logger.info("Exported CSV with %d detections to: %s", len(records), path)
