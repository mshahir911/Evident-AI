"""
test_track_stitching.py

Unit and integration tests for appearance-based intra-video track stitching.
"""

import sys
from pathlib import Path
import numpy as np
import pytest

# Setup path imports
vision_core_dir = Path(__file__).resolve().parent.parent / "vision-core"
if str(vision_core_dir) not in sys.path:
    sys.path.insert(0, str(vision_core_dir))
detection_dir = vision_core_dir / "detection"
if str(detection_dir) not in sys.path:
    sys.path.insert(0, str(detection_dir))
tracking_dir = vision_core_dir / "tracking"
if str(tracking_dir) not in sys.path:
    sys.path.insert(0, str(tracking_dir))
reid_dir = vision_core_dir / "tracking" / "reidentification"
if str(reid_dir) not in sys.path:
    sys.path.insert(0, str(reid_dir))

from schema import DetectionRecord
from embedding_extractor import AppearanceEmbeddingExtractor
from track_stitcher import TrackStitcher, UnionFind


def test_crop_region_valid():
    extractor = AppearanceEmbeddingExtractor()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    crop = extractor.crop_region(frame, [10, 10, 50, 60])
    assert crop is not None
    assert crop.shape == (50, 40, 3)


def test_crop_region_out_of_bounds_clamped():
    extractor = AppearanceEmbeddingExtractor()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    crop = extractor.crop_region(frame, [-10, -5, 120, 150])
    assert crop is not None
    assert crop.shape == (100, 100, 3)


def test_crop_region_invalid_coordinates():
    extractor = AppearanceEmbeddingExtractor()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    crop = extractor.crop_region(frame, [50, 50, 40, 40])
    assert crop is None


def test_cosine_similarity_computation():
    extractor = AppearanceEmbeddingExtractor()
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v3 = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    assert pytest.approx(extractor.compute_similarity(v1, v2), 1e-4) == 1.0
    assert pytest.approx(extractor.compute_similarity(v1, v3), 1e-4) == 0.0


def test_union_find_transitive_merging():
    uf = UnionFind()
    # Chain: 16 -> 30, 30 -> 45
    uf.union(16, 30)
    uf.union(30, 45)

    assert uf.find(16) == uf.find(30)
    assert uf.find(30) == uf.find(45)
    assert uf.find(16) == uf.find(45)


def test_track_stitcher_synthetic_records():
    """
    Test TrackStitcher on synthetic detection records without video frames
    (spatial + temporal gating logic).
    """
    stitcher = TrackStitcher(
        max_gap_frames=30,
        spatial_plausibility_radius=100.0,
        appearance_similarity_threshold=0.80,
    )

    records = [
        # Track 1: frames 1-10
        DetectionRecord(
            detection_id="c1_1", case_id="C1", video_id="v1.mp4",
            frame_number=1, timestamp_sec=0.033, object_class="person",
            confidence=0.9, x1=100, y1=100, x2=150, y2=200,
            frame_width=640, frame_height=360, model_name="yolo", track_id=1
        ),
        DetectionRecord(
            detection_id="c1_10", case_id="C1", video_id="v1.mp4",
            frame_number=10, timestamp_sec=0.33, object_class="person",
            confidence=0.9, x1=110, y1=100, x2=160, y2=200,
            frame_width=640, frame_height=360, model_name="yolo", track_id=1
        ),
        # Track 2: frames 15-25 (candidate continuation of Track 1)
        DetectionRecord(
            detection_id="c1_15", case_id="C1", video_id="v1.mp4",
            frame_number=15, timestamp_sec=0.5, object_class="person",
            confidence=0.9, x1=115, y1=102, x2=165, y2=202,
            frame_width=640, frame_height=360, model_name="yolo", track_id=2
        ),
        DetectionRecord(
            detection_id="c1_25", case_id="C1", video_id="v1.mp4",
            frame_number=25, timestamp_sec=0.83, object_class="person",
            confidence=0.9, x1=125, y1=105, x2=175, y2=205,
            frame_width=640, frame_height=360, model_name="yolo", track_id=2
        ),
    ]

    stitched, merges = stitcher.stitch_video_tracks(records, video_path=None)
    assert len(stitched) == 4
    assert stitched[0].track_id == 1
    assert stitched[2].track_id == 2
