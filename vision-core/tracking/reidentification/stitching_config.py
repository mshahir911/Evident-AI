"""
stitching_config.py

Configuration parameters and hyperparameters for appearance-based intra-video track stitching.
All thresholds and constants are centralized here to eliminate magic numbers from application logic.
"""

import torch

# Maximum gap in frames between when a track fragment ends and when a candidate continuation starts.
# At 30 FPS, 60 frames corresponds to 2.0 seconds of occlusion buffer.
MAX_GAP_FRAMES: int = 60

# Maximum Euclidean spatial distance (in pixels) between the last known bounding box center
# of track A and the initial bounding box center of candidate track B (accounts for camera panning).
SPATIAL_PLAUSIBILITY_RADIUS: float = 220.0

# Maximum allowable vertical (Y-axis) center displacement between track A's end and candidate track B's start.
# Prevents false merges across different scene depths (e.g. background standing vs foreground seated).
MAX_VERTICAL_DELTA: float = 75.0

# Maximum allowable bounding box area ratio between track A's end and candidate track B's start.
# Prevents merging distant/background subjects with large foreground passersby.
MAX_AREA_RATIO: float = 3.5

# Minimum cosine similarity required between composite track appearance embeddings to trigger a merge.
APPEARANCE_SIMILARITY_THRESHOLD: float = 0.78

# Number of representative frames sampled per track to compute the composite averaged embedding.
EMBEDDING_SAMPLE_COUNT: int = 5

# Deep visual feature extractor architecture ('osnet_x1_0', 'osnet_x0_25', or CLIP fallback 'ViT-B-32').
REID_MODEL_NAME: str = "osnet_x1_0"

# Target device for feature extractor inference ('mps', 'cuda', or 'cpu').
REID_DEVICE: str = (
    "cuda"
    if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_available() else "cpu")
)

# Batch size for deep feature extraction inference
REID_BATCH_SIZE: int = 64
