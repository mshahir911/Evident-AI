"""
schema.py

Data structures for Vision Core detection pipeline outputs.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass
class DetectionRecord:
    """
    Data record representing a single object detection event within a video frame.

    Attributes:
        detection_id: Unique identifier for the detection record (e.g. CASE_001_camera01.mp4_000001_001).
        case_id: Investigation case identifier.
        video_id: Video file name with extension (e.g. camera01.mp4).
        frame_number: Sequential frame index (1-based).
        timestamp_sec: Timestamp in seconds from video start.
        object_class: Name of detected class (e.g. 'person', 'car').
        confidence: Detection confidence score (0.0 to 1.0).
        x1: Bounding box top-left X coordinate.
        y1: Bounding box top-left Y coordinate.
        x2: Bounding box bottom-right X coordinate.
        y2: Bounding box bottom-right Y coordinate.
        frame_width: Source video frame width in pixels.
        frame_height: Source video frame height in pixels.
        model_name: Model identifier used for detection.
        track_id: Optional object tracking identifier (for ByteTrack integration).
        reid_id: Optional re-identification identifier (for FastReID integration).
    """

    detection_id: str
    case_id: str
    video_id: str
    frame_number: int
    timestamp_sec: float
    object_class: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    frame_width: int
    frame_height: int
    model_name: str
    track_id: Optional[int] = None
    reid_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert DetectionRecord dataclass instance to a dictionary.

        Returns:
            Dict[str, Any]: Dictionary representation of the record.
        """
        return asdict(self)
