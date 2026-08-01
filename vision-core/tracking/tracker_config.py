"""
tracker_config.py

Configuration parameters for ByteTrack object tracking stage in Vision Core.
"""

# Detection confidence threshold for track activation (ByteTrack high threshold)
TRACK_HIGH_THRESH: float = 0.25

# Detection confidence threshold for low-confidence detection association
TRACK_LOW_THRESH: float = 0.10

# Minimum confidence threshold for initializing a new track
NEW_TRACK_THRESH: float = 0.25

# Matching threshold for bounding box IOU association
MATCH_THRESH: float = 0.80

# Number of frames to buffer when a track is lost (lost track buffer)
TRACK_BUFFER: int = 30

# Default video frame rate (FPS) used if video FPS cannot be determined
DEFAULT_FRAME_RATE: float = 30.0

# Minimum consecutive tracked frames required before a track is considered valid
MIN_CONSECUTIVE_FRAMES: int = 1
