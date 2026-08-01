"""
tracker.py

ByteTrack object tracking module for Vision Core.
Consumes DetectionRecord objects from detection stage and populates track_id fields per video.
"""

import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
import supervision as sv

# Resolve imports for DetectionRecord and tracker_config
try:
    from ..detection.schema import DetectionRecord
except (ImportError, ValueError):
    detection_dir = Path(__file__).resolve().parent.parent / "detection"
    if str(detection_dir) not in sys.path:
        sys.path.insert(0, str(detection_dir))
    from schema import DetectionRecord

try:
    from .tracker_config import (
        DEFAULT_FRAME_RATE,
        MATCH_THRESH,
        MIN_CONSECUTIVE_FRAMES,
        TRACK_BUFFER,
        TRACK_HIGH_THRESH,
        TRACK_LOW_THRESH,
    )
except ImportError:
    from tracker_config import (
        DEFAULT_FRAME_RATE,
        MATCH_THRESH,
        MIN_CONSECUTIVE_FRAMES,
        TRACK_BUFFER,
        TRACK_HIGH_THRESH,
        TRACK_LOW_THRESH,
    )

logger = logging.getLogger(__name__)

# Class name to integer ID mapping for supervision Detections payload
CLASS_NAME_TO_ID: Dict[str, int] = {
    "person": 0,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
}


class ObjectTracker:
    """
    Decoupled multi-object tracker wrapping Supervision ByteTrack.
    Processes detection records per video independently and populates track_id attributes.
    """

    def __init__(
        self,
        track_high_thresh: float = TRACK_HIGH_THRESH,
        track_low_thresh: float = TRACK_LOW_THRESH,
        match_thresh: float = MATCH_THRESH,
        track_buffer: int = TRACK_BUFFER,
        min_consecutive_frames: int = MIN_CONSECUTIVE_FRAMES,
        default_frame_rate: float = DEFAULT_FRAME_RATE,
    ) -> None:
        """
        Initialize ObjectTracker hyperparameters.

        Args:
            track_high_thresh: Confidence threshold for track activation.
            track_low_thresh: Confidence threshold for low-confidence association.
            match_thresh: IOU matching threshold for detection-track association.
            track_buffer: Number of frames to buffer lost tracks before deletion.
            min_consecutive_frames: Minimum consecutive frames required for valid track.
            default_frame_rate: Fallback FPS if video FPS is not provided.
        """
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.match_thresh = match_thresh
        self.track_buffer = track_buffer
        self.min_consecutive_frames = min_consecutive_frames
        self.default_frame_rate = default_frame_rate

    def _get_class_id(self, object_class: str) -> int:
        """
        Convert string class name to integer class ID.

        Args:
            object_class: Class string name.

        Returns:
            int: Integer class ID.
        """
        return CLASS_NAME_TO_ID.get(object_class.lower(), 0)

    def track(
        self,
        records: List[DetectionRecord],
        video_fps_map: Optional[Dict[str, float]] = None,
    ) -> List[DetectionRecord]:
        """
        Track objects across frames for each video independently.

        Args:
            records: List of DetectionRecord dataclass objects.
            video_fps_map: Optional dictionary mapping video_id to actual video FPS.

        Returns:
            List[DetectionRecord]: List of DetectionRecord objects with track_id populated.
        """
        if not records:
            logger.warning("No detection records provided to tracker.")
            return []

        if video_fps_map is None:
            video_fps_map = {}

        # 1. Group records by video_id
        video_records_map: Dict[str, List[DetectionRecord]] = defaultdict(list)
        for record in records:
            video_records_map[record.video_id].append(record)

        updated_records: List[DetectionRecord] = []

        # 2. Process each video independently
        for video_id, v_records in video_records_map.items():
            # Crucial step: sort detections by frame_number ascending
            v_records.sort(key=lambda r: r.frame_number)

            video_fps = video_fps_map.get(video_id, self.default_frame_rate)
            if video_fps <= 0:
                video_fps = self.default_frame_rate

            # Instantiate fresh ByteTrack tracker for this video
            byte_tracker = sv.ByteTrack(
                track_activation_threshold=self.track_high_thresh,
                lost_track_buffer=self.track_buffer,
                minimum_matching_threshold=self.match_thresh,
                frame_rate=float(video_fps),
                minimum_consecutive_frames=self.min_consecutive_frames,
            )

            # Group frame records by frame_number
            frame_map: Dict[int, List[DetectionRecord]] = defaultdict(list)
            for record in v_records:
                frame_map[record.frame_number].append(record)

            min_frame = min(frame_map.keys()) if frame_map else 1
            max_frame = max(frame_map.keys()) if frame_map else 1

            # Process frames sequentially from min_frame to max_frame
            for frame_num in range(min_frame, max_frame + 1):
                frame_records = frame_map.get(frame_num, [])

                if not frame_records:
                    # Empty frame: advance tracker state
                    byte_tracker.update_with_detections(sv.Detections.empty())
                    continue

                # Prepare supervision Detections payload
                xyxy_list = [[r.x1, r.y1, r.x2, r.y2] for r in frame_records]
                conf_list = [r.confidence for r in frame_records]
                cls_list = [self._get_class_id(r.object_class) for r in frame_records]
                idx_list = list(range(len(frame_records)))

                sv_detections = sv.Detections(
                    xyxy=np.array(xyxy_list, dtype=np.float32),
                    confidence=np.array(conf_list, dtype=np.float32),
                    class_id=np.array(cls_list, dtype=int),
                    data={"record_index": np.array(idx_list, dtype=int)},
                )

                # Update ByteTrack tracker
                tracked_sv = byte_tracker.update_with_detections(sv_detections)

                # Map tracker_id back to DetectionRecord instances
                if tracked_sv is not None and len(tracked_sv) > 0 and hasattr(tracked_sv, "tracker_id"):
                    if tracked_sv.tracker_id is not None:
                        for i in range(len(tracked_sv)):
                            tr_id = tracked_sv.tracker_id[i]
                            if tr_id is not None:
                                orig_idx = int(tracked_sv.data["record_index"][i])
                                frame_records[orig_idx].track_id = int(tr_id)

            updated_records.extend(v_records)

            # Calculate and print/log tracking statistics for this video
            self._log_video_statistics(video_id, v_records, max_frame - min_frame + 1)

        return updated_records

    def _log_video_statistics(
        self,
        video_id: str,
        records: List[DetectionRecord],
        total_frames: int,
    ) -> None:
        """
        Calculate and output tracking validation statistics for a video.

        Args:
            video_id: Identifier of video file.
            records: List of DetectionRecord objects for this video.
            total_frames: Total number of frames processed.
        """
        total_detections = len(records)
        tracked_records = [r for r in records if r.track_id is not None]
        total_tracked_detections = len(tracked_records)

        # Audit duplicate track assignments per frame
        frame_track_counter = Counter(
            (r.frame_number, r.track_id) for r in tracked_records
        )
        duplicate_pairs = {k: v for k, v in frame_track_counter.items() if v > 1}
        frames_with_duplicates = len(set(k[0] for k in duplicate_pairs.keys()))
        duplicate_detection_count = sum(v - 1 for v in duplicate_pairs.values())

        # Gather track frame sets per unique track_id
        track_frames_map: Dict[int, Set[int]] = defaultdict(set)
        for record in tracked_records:
            track_frames_map[record.track_id].add(record.frame_number)

        unique_tracks = len(track_frames_map)

        if unique_tracks > 0:
            avg_detections_per_track = total_tracked_detections / unique_tracks
            track_lengths = [len(frames) for frames in track_frames_map.values()]
            avg_frames_per_track = sum(track_lengths) / unique_tracks
            longest_track = max(track_lengths)
            shortest_track = min(track_lengths)
        else:
            avg_detections_per_track = 0.0
            avg_frames_per_track = 0.0
            longest_track = 0
            shortest_track = 0

        # Formatted output display as required by validation spec
        divider = "------------------------------------------------"
        print(f"\n{divider}")
        print(f"{video_id}")
        print(f"Frames: {total_frames}")
        print(f"Detections: {total_detections}")
        print(f"Unique Tracks: {unique_tracks}")
        print(f"Average Detections/Track: {avg_detections_per_track:.1f}")
        print(f"Average Frames/Track: {avg_frames_per_track:.1f}")
        print(f"Longest Track: {longest_track} frames")
        print(f"Shortest Track: {shortest_track} frames")
        print(f"Frames containing duplicate track assignments: {frames_with_duplicates}")
        print(f"Duplicate detection count: {duplicate_detection_count}")
        print(f"{divider}\n")

        logger.info(
            "Tracking stats for %s - Frames: %d, Detections: %d, Tracked Detections: %d, Unique Tracks: %d, Avg Detections/Track: %.1f, Avg Frames/Track: %.1f, Max Track: %d, Min Track: %d, Duplicate Frames: %d, Duplicate Detections: %d",
            video_id,
            total_frames,
            total_detections,
            total_tracked_detections,
            unique_tracks,
            avg_detections_per_track,
            avg_frames_per_track,
            longest_track,
            shortest_track,
            frames_with_duplicates,
            duplicate_detection_count,
        )
