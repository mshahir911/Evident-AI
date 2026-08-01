"""
detector.py

Detector module using Ultralytics YOLO to process video files and return DetectionRecord instances.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import cv2
from ultralytics import YOLO

try:
    from .config import CONFIDENCE_THRESHOLD, MODEL_NAME, TARGET_CLASSES
    from .schema import DetectionRecord
except ImportError:
    from config import CONFIDENCE_THRESHOLD, MODEL_NAME, TARGET_CLASSES
    from schema import DetectionRecord

logger = logging.getLogger(__name__)


class ObjectDetector:
    """
    Object detector wrapper for Ultralytics YOLO models.
    Loads the YOLO model once upon initialization and performs object detection frame-by-frame on video files.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        target_classes: Optional[Dict[int, str]] = None,
    ) -> None:
        """
        Initialize the YOLO object detector.

        Args:
            model_name: Ultralytics YOLO model weight file or model identifier.
            confidence_threshold: Minimum detection confidence score.
            target_classes: Dictionary mapping class IDs to class name strings.
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.target_classes = target_classes if target_classes is not None else TARGET_CLASSES

        logger.info("Loading YOLO model: %s", self.model_name)
        # Load model once on initialization
        self.model = YOLO(self.model_name)

    def detect_video(
        self,
        video_path: Union[str, Path],
        case_id: str,
        video_id: Optional[str] = None,
    ) -> List[DetectionRecord]:
        """
        Process a single video file frame-by-frame and return detection records.

        Args:
            video_path: Path to the input video file.
            case_id: Investigation case identifier.
            video_id: Video identifier. If None, the original filename (including extension) is preserved.

        Returns:
            List[DetectionRecord]: List of detection record dataclass objects.

        Raises:
            FileNotFoundError: If the video path does not exist.
            RuntimeError: If OpenCV fails to open the video file.
        """
        path = Path(video_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")

        # Preserve full filename with extension for video_id
        if video_id is None:
            video_id = path.name

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video stream for file: {path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0

        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        records: List[DetectionRecord] = []
        frame_number = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_number += 1

                # Native original frame dimensions
                native_h, native_w = frame.shape[:2]

                # Ensure frame_width and frame_height store the video's actual native resolution
                frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if frame_width <= 0 or frame_height <= 0:
                    frame_width = native_w
                    frame_height = native_h

                # Elapsed timestamp calculation in seconds
                pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                if pos_msec > 0:
                    timestamp_sec = round(pos_msec / 1000.0, 3)
                else:
                    timestamp_sec = round((frame_number - 1) / fps, 3)

                # Run object detection inference reusing pre-loaded model
                results = self.model(
                    frame,
                    conf=self.confidence_threshold,
                    verbose=False,
                )

                if not results or len(results) == 0:
                    continue

                boxes = results[0].boxes
                if boxes is None or len(boxes) == 0:
                    continue

                # Calculate explicit scale ratio between inference result shape and original frame resolution
                result_h, result_w = results[0].orig_shape
                scale_x = frame_width / float(result_w) if result_w > 0 else 1.0
                scale_y = frame_height / float(result_h) if result_h > 0 else 1.0

                detection_idx = 0
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())

                    if cls_id in self.target_classes and conf >= self.confidence_threshold:
                        detection_idx += 1
                        raw_x1, raw_y1, raw_x2, raw_y2 = box.xyxy[0].tolist()

                        # Scale bounding box coordinates back to native original frame resolution
                        x1 = int(round(raw_x1 * scale_x))
                        y1 = int(round(raw_y1 * scale_y))
                        x2 = int(round(raw_x2 * scale_x))
                        y2 = int(round(raw_y2 * scale_y))

                        # Clamp within native image boundaries
                        x1 = max(0, min(x1, frame_width))
                        y1 = max(0, min(y1, frame_height))
                        x2 = max(0, min(x2, frame_width))
                        y2 = max(0, min(y2, frame_height))

                        object_class = self.target_classes[cls_id]

                        # Format unique detection ID: CASE_001_camera01.mp4_000001_001
                        detection_id = f"{case_id}_{video_id}_{frame_number:06d}_{detection_idx:03d}"

                        record = DetectionRecord(
                            detection_id=detection_id,
                            case_id=case_id,
                            video_id=video_id,
                            frame_number=frame_number,
                            timestamp_sec=timestamp_sec,
                            object_class=object_class,
                            confidence=round(conf, 4),
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            frame_width=frame_width,
                            frame_height=frame_height,
                            model_name=self.model_name,
                            track_id=None,
                            reid_id=None,
                        )
                        records.append(record)

        finally:
            cap.release()

        logger.info(
            "Video %s processed. Total frames: %d, Detections: %d",
            path.name,
            frame_number,
            len(records),
        )
        return records
