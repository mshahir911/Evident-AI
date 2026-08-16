"""
reidentification package

Appearance-based feature extraction and track stitching for Vision Core.
"""

from .embedding_extractor import AppearanceEmbeddingExtractor
from .stitching_config import (
    APPEARANCE_SIMILARITY_THRESHOLD,
    EMBEDDING_SAMPLE_COUNT,
    MAX_GAP_FRAMES,
    REID_DEVICE,
    REID_MODEL_NAME,
    SPATIAL_PLAUSIBILITY_RADIUS,
)
from .track_stitcher import TrackStitcher

__all__ = [
    "AppearanceEmbeddingExtractor",
    "TrackStitcher",
    "MAX_GAP_FRAMES",
    "SPATIAL_PLAUSIBILITY_RADIUS",
    "APPEARANCE_SIMILARITY_THRESHOLD",
    "EMBEDDING_SAMPLE_COUNT",
    "REID_MODEL_NAME",
    "REID_DEVICE",
]
