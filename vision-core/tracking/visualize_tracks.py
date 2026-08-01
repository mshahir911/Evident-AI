"""
visualize_tracks.py

Read-only visualization script to overlay bounding boxes and track IDs onto video frames.
Generates an annotated video output file (e.g., outputs/camera01_tracked.mp4).

Usage:
    python vision-core/tracking/visualize_tracks.py \
        --video data/sample/case_001/camera01.mp4 \
        --json vision-core/detection/outputs/json/CASE_001.json \
        --output vision-core/detection/outputs/camera01_tracked.mp4
"""

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2

# Standard logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


import colorsys


def generate_color_palette(seed_count: int = 256) -> List[Tuple[int, int, int]]:
    """
    Generate a deterministic list of distinct BGR colors for visualization.

    Returns:
        List[Tuple[int, int, int]]: List of BGR color tuples.
    """
    colors: List[Tuple[int, int, int]] = []
    for i in range(seed_count):
        # Golden ratio hue distribution for distinct colors
        hue = (i * 0.618033988749895) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
        colors.append((int(b * 255), int(g * 255), int(r * 255)))
    return colors


DEFAULT_PALETTE = generate_color_palette(256)


def get_track_color(track_id: int) -> Tuple[int, int, int]:
    """
    Get a distinct BGR color for a given track_id.

    Args:
        track_id: Unique integer track identifier.

    Returns:
        Tuple[int, int, int]: BGR color tuple.
    """
    if track_id is None:
        return (128, 128, 128)  # Gray for untracked detections
    idx = abs(int(track_id)) % len(DEFAULT_PALETTE)
    return DEFAULT_PALETTE[idx]


def visualize_tracks(
    video_path: Path,
    json_path: Path,
    output_path: Path,
    target_video_id: str = "camera01.mp4",
) -> None:
    """
    Overlay bounding boxes and track IDs onto a video and export the annotated video file.

    Args:
        video_path: Input video file path.
        json_path: Input CASE JSON output file path containing tracked detections.
        output_path: Destination annotated video file path.
        target_video_id: Video identifier matching video_id in JSON payload.
    """
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video file not found: {video_path}")
    if not json_path.is_file():
        raise FileNotFoundError(f"Tracked JSON file not found: {json_path}")

    # Load JSON detection records
    logger.info("Loading tracked detections from: %s", json_path)
    with json_path.open("r", encoding="utf-8") as f:
        json_data = json.load(f)

    raw_detections = json_data.get("detections", [])
    if isinstance(json_data, list):
        raw_detections = json_data

    if not target_video_id:
        target_video_id = video_path.name

    # Filter records for the target video
    video_records = [
        r for r in raw_detections if r.get("video_id", "").lower() == target_video_id.lower()
    ]
    logger.info(
        "Found %d detection records for video '%s'",
        len(video_records),
        target_video_id,
    )

    # Group detections by frame_number
    frame_detections_map: Dict[int, List[dict]] = defaultdict(list)
    for record in video_records:
        frame_number = record.get("frame_number", 1)
        frame_detections_map[frame_number].append(record)

    # Open video capture
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Ensure output parent directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Setup VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not out.isOpened():
        # Fallback codec if mp4v fails
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    frame_count = 0
    total_annotations = 0

    logger.info("Processing video frames and rendering track overlays...")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            detections = frame_detections_map.get(frame_count, [])

            for det in detections:
                x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
                track_id = det.get("track_id")
                object_class = det.get("object_class", "")

                color = get_track_color(track_id)
                label_text = f"ID:{track_id}" if track_id is not None else object_class

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Draw text label box
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                thickness = 1
                (text_w, text_h), baseline = cv2.getTextSize(
                    label_text, font, font_scale, thickness
                )

                # Position text box above bounding box top-left
                label_y1 = max(y1 - text_h - 6, 0)
                label_y2 = max(y1, text_h + 6)
                cv2.rectangle(
                    frame,
                    (x1, label_y1),
                    (x1 + text_w + 6, label_y2),
                    color,
                    -1,
                )
                # Text in white
                cv2.putText(
                    frame,
                    label_text,
                    (x1 + 3, label_y2 - 3),
                    font,
                    font_scale,
                    (255, 255, 255),
                    thickness,
                    cv2.LINE_AA,
                )
                total_annotations += 1

            out.write(frame)

    finally:
        cap.release()
        out.release()

    logger.info(
        "Successfully saved annotated video to: %s (%d frames, %d annotations)",
        output_path.resolve(),
        frame_count,
        total_annotations,
    )


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="EVIDENT AI - Track Visualization Tool"
    )
    parser.add_argument(
        "--video",
        default="data/sample/case_001/camera01.mp4",
        type=str,
        help="Path to input video file (default: data/sample/case_001/camera01.mp4)",
    )
    parser.add_argument(
        "--json",
        default="vision-core/detection/outputs/json/CASE_001.json",
        type=str,
        help="Path to tracked JSON file (default: vision-core/detection/outputs/json/CASE_001.json)",
    )
    parser.add_argument(
        "--output",
        default="vision-core/detection/outputs/camera01_tracked.mp4",
        type=str,
        help="Path to output annotated video file (default: vision-core/detection/outputs/camera01_tracked.mp4)",
    )
    parser.add_argument(
        "--video-id",
        default=None,
        type=str,
        help="Video identifier matching video_id in JSON records (default: derived from video filename)",
    )
    return parser.parse_args()


def main() -> None:
    """
    Main CLI entrypoint.
    """
    args = parse_args()
    visualize_tracks(
        video_path=Path(args.video),
        json_path=Path(args.json),
        output_path=Path(args.output),
        target_video_id=args.video_id,
    )


if __name__ == "__main__":
    main()
