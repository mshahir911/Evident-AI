"""
multi_video_pipeline.py

Orchestration layer to process multiple video files for a given investigation case,
run YOLO11 object detection, perform ByteTrack multi-object tracking, and export aggregated records.

Usage:
    python multi_video_pipeline.py --case-id CASE_001 --input ../../data/sample/case_001 --output ./outputs
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Union

import cv2

# Ensure current directory and vision-core directory are in sys.path
current_dir = Path(__file__).resolve().parent
vision_core_dir = current_dir.parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))
if str(vision_core_dir) not in sys.path:
    sys.path.insert(0, str(vision_core_dir))

try:
    from .config import (
        CONFIDENCE_THRESHOLD,
        MODEL_NAME,
        SUPPORTED_EXTENSIONS,
        TARGET_CLASSES,
    )
    from .detector import ObjectDetector
    from .exporter import export_csv, export_json
    from .schema import DetectionRecord
except ImportError:
    from config import (
        CONFIDENCE_THRESHOLD,
        MODEL_NAME,
        SUPPORTED_EXTENSIONS,
        TARGET_CLASSES,
    )
    from detector import ObjectDetector
    from exporter import export_csv, export_json
    from schema import DetectionRecord

try:
    from tracking.tracker import ObjectTracker
except ImportError:
    tracking_dir = vision_core_dir / "tracking"
    if str(tracking_dir) not in sys.path:
        sys.path.insert(0, str(tracking_dir))
    from tracker import ObjectTracker

try:
    from tracking.reidentification.track_stitcher import TrackStitcher
except ImportError:
    reid_dir = vision_core_dir / "tracking" / "reidentification"
    if str(reid_dir) not in sys.path:
        sys.path.insert(0, str(reid_dir))
    try:
        from reidentification.track_stitcher import TrackStitcher
    except ImportError:
        from track_stitcher import TrackStitcher

# Configure standard logging format
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def find_video_files(input_dir: Path) -> List[Path]:
    """
    Recursively/sequentially scan an input directory for supported video files.

    Args:
        input_dir: Path to input directory or single video file.

    Returns:
        List[Path]: Sorted list of supported video file paths.
    """
    if input_dir.is_file():
        if input_dir.suffix.lower() in SUPPORTED_EXTENSIONS:
            return [input_dir]
        return []

    video_files: List[Path] = []
    for file_path in input_dir.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            video_files.append(file_path)

    return sorted(video_files)


def run_pipeline(
    case_id: str,
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    model_name: str = MODEL_NAME,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> None:
    """
    Execute multi-video detection and tracking pipeline for a given investigation case.

    Args:
        case_id: Investigation Case ID (e.g. 'CASE_001').
        input_path: Path to directory containing video files or a single video file.
        output_path: Path to base output directory.
        model_name: YOLO model file or identifier.
        confidence_threshold: Minimum detection confidence threshold.

    Raises:
        FileNotFoundError: If input path does not exist.
        ValueError: If no supported video files are found in input path.
    """
    input_dir = Path(input_path).resolve()
    base_output_dir = Path(output_path).resolve()

    # Input path validation
    if not input_dir.exists():
        logger.error("Input directory or file does not exist: %s", input_dir)
        raise FileNotFoundError(f"Input path does not exist: {input_dir}")

    video_files = find_video_files(input_dir)

    # Video file presence validation
    if not video_files:
        logger.error(
            "No supported video files found in %s (Supported extensions: %s)",
            input_dir,
            SUPPORTED_EXTENSIONS,
        )
        raise ValueError(f"No supported video files found in: {input_dir}")

    logger.info("Found %d video file(s) to process in %s", len(video_files), input_dir)

    # Initialize YOLO detector (loads model ONCE upon creation)
    detector = ObjectDetector(
        model_name=model_name,
        confidence_threshold=confidence_threshold,
        target_classes=TARGET_CLASSES,
    )

    all_records: List[DetectionRecord] = []
    video_fps_map: Dict[str, float] = {}

    # Step 1: Detect objects sequentially across all videos
    for video_file in video_files:
        logger.info("Processing %s ...", video_file.name)

        # Retrieve exact video FPS dynamically per video
        cap = cv2.VideoCapture(str(video_file))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        if fps > 0:
            video_fps_map[video_file.name] = fps

        records = detector.detect_video(
            video_path=video_file,
            case_id=case_id,
            video_id=video_file.name,  # Preserves full filename with extension
        )
        all_records.extend(records)
        logger.info("Finished detection on %s (%d detections)", video_file.name, len(records))

    # Step 2: Perform ByteTrack Object Tracking per video
    logger.info("Running ByteTrack object tracking stage ...")
    tracker = ObjectTracker()
    all_records = tracker.track(all_records, video_fps_map=video_fps_map)

    # Step 3: Perform Appearance-Based Intra-Video Track Stitching
    logger.info("Running appearance-based track stitching stage ...")
    video_paths_map = {vf.name: vf for vf in video_files}
    stitcher = TrackStitcher()
    all_records, merge_records = stitcher.stitch(
        records=all_records,
        video_paths_map=video_paths_map,
    )

    # Automatic output folder creation
    json_dir = base_output_dir / "json"
    csv_dir = base_output_dir / "csv"
    json_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    json_file = json_dir / f"{case_id}.json"
    csv_file = csv_dir / f"{case_id}.csv"

    # Step 4: Export structured tracked & stitched results
    export_json(
        records=all_records,
        output_file=json_file,
        case_id=case_id,
        model_name=model_name,
        confidence_threshold=confidence_threshold,
        total_videos=len(video_files),
    )
    export_csv(
        records=all_records,
        output_file=csv_file,
    )

    # Summary log outputs
    logger.info("Processed %d videos", len(video_files))
    logger.info("Total detections: %d", len(all_records))
    logger.info("Export completed: JSON -> %s, CSV -> %s", json_file, csv_file)


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments for the multi-video detection pipeline.

    Returns:
        argparse.Namespace: Parsed command line arguments.
    """
    parser = argparse.ArgumentParser(
        description="EVIDENT AI - Multi-Video Detection & ByteTrack Pipeline (Vision Core)"
    )
    parser.add_argument(
        "--case-id",
        required=True,
        type=str,
        help="Investigation Case ID (e.g., CASE_001)",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=str,
        help="Path to directory containing input videos or a single video file",
    )
    parser.add_argument(
        "--output",
        default="./outputs",
        type=str,
        help="Base output directory (default: ./outputs)",
    )
    return parser.parse_args()


def main() -> None:
    """
    Main CLI entrypoint.
    """
    args = parse_args()
    try:
        run_pipeline(
            case_id=args.case_id,
            input_path=args.input,
            output_path=args.output,
        )
    except Exception as err:
        logger.error("Pipeline execution failed: %s", err)
        sys.exit(1)


if __name__ == "__main__":
    main()
