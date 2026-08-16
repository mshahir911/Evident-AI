# Vision Core — Intra-Video Track Re-Identification & Stitching

This submodule provides **appearance-based intra-video track stitching** for the **EVIDENT AI** Visual Investigation Platform.

---

## 1. Overview & Problem Definition

In multi-object tracking pipelines, ByteTrack utilizes spatial overlap (bounding box IoU) and Kalman-filter motion models. While highly effective for continuous frame-to-frame association, ByteTrack maintains **no appearance memory**.

When an object is fully occluded (e.g. by another person walking past or a hand moving in front of the lens) for longer than `TRACK_BUFFER` frames, or when sudden motion breaks spatial overlap, ByteTrack drops the active track. When the subject reappears, ByteTrack erroneously initializes a **new `track_id`**.

**Example**:
- A person is tracked as `ID:16` from frame 37 to 93.
- From frame 94 to 98, another person's hand (`ID:1`) occludes the subject.
- At frame 100, the subject reappears and is assigned `ID:30`.
- **Result without stitching**: Two fragmented identities representing the exact same individual.

The **Track Stitcher** resolves this by computing deep visual appearance embeddings for each track fragment and performing spatial-temporal and transitive appearance-based merging **within a single video**.

---

## 2. Distinction: Intra-Video Stitching vs. Cross-Video Re-Identification

It is crucial to understand how this module relates to the broader system:

| Aspect | Intra-Video Track Stitching (This Module) | Cross-Video Re-Identification (Planned Module) |
| :--- | :--- | :--- |
| **Scope** | Within the **same video stream** | Across **different camera streams** |
| **Objective** | Recover lost tracks split by occlusion / fragmentation | Identify the same subject across different locations / times |
| **Constraints** | Strict temporal non-overlap and spatial motion continuity | Temporal overlap allowed, spatial topology constraints |
| **Backbone** | Reusable `AppearanceEmbeddingExtractor` | Reusable `AppearanceEmbeddingExtractor` |

> [!IMPORTANT]
> **REUSABILITY NOTICE**:  
> `embedding_extractor.py` is designed as a standalone, modular visual feature extractor. Future cross-video re-identification modules (`vision-core/reid/`) must **import and reuse** `AppearanceEmbeddingExtractor` directly from this package rather than duplicating model loading or inference routines.

---

## 3. Module Architecture & Key Files

```
vision-core/tracking/reidentification/
├── __init__.py              # Package initialization and public symbol exports
├── stitching_config.py      # Tunable hyperparameters and thresholds
├── embedding_extractor.py   # Deep visual feature extraction (OSNet & CLIP fallback)
├── track_stitcher.py        # Intra-video track stitching orchestration
└── README.md                # Submodule documentation (this file)
```

### 1. `embedding_extractor.py` (`AppearanceEmbeddingExtractor`)
- Encapsulates deep feature extraction using **OSNet** (`osnet_x1_0` / `osnet_x0_25` via `torchreid`) with a documented fallback to **OpenCLIP** (`ViT-B-32`).
- Provides safe image crop extraction (`crop_region`), single-crop extraction (`extract_from_crop`), frame cropping (`extract_from_frame`), high-throughput batch extraction (`extract_batch`), and cosine similarity evaluation (`compute_similarity`).

### 2. `track_stitcher.py` (`TrackStitcher`)
- **Single-Pass Video Reading**: Extracts crops for all tracks across the video in a single sequential pass over the video frames, minimizing I/O overhead.
- **Representative Embedding Aggregation**: Samples $K$ evenly spaced frames per track, computes deep feature vectors, and computes an averaged L2-normalized unit vector.
- **Spatial-Temporal Filtering**: Filters candidate fragment pairs $(A, B)$ where:
  1. $A$ and $B$ share the same semantic `object_class`.
  2. $B$ starts strictly after $A$ ends ($0 < \text{gap} \le \text{MAX\_GAP\_FRAMES}$).
  3. The Euclidean distance between $A$'s end center and $B$'s start center is within $\text{SPATIAL\_PLAUSIBILITY\_RADIUS}$.
- **Appearance Cosine Association**: Computes $\text{sim}(A, B) = \mathbf{e}_A \cdot \mathbf{e}_B \ge \text{APPEARANCE\_SIMILARITY\_THRESHOLD}$.
- **Transitive-Safe Disjoint Set Union (Union-Find)**: Chains transitive merges (e.g. $A \to B \to C$) into connected components and relabels all records to the canonical earliest track ID.

### 3. `stitching_config.py`
Centralized hyperparameters eliminating magic numbers:
- `MAX_GAP_FRAMES`: Maximum frame gap allowed between fragments (`60` frames = ~2.0s at 30 fps).
- `SPATIAL_PLAUSIBILITY_RADIUS`: Spatial distance threshold in pixels (`150.0` px).
- `APPEARANCE_SIMILARITY_THRESHOLD`: Cosine similarity merge threshold (`0.80`).
- `EMBEDDING_SAMPLE_COUNT`: Sampled frame count per track (`5`).
- `REID_MODEL_NAME`: ReID backbone (`osnet_x1_0`).
- `REID_DEVICE`: Inference device (`cuda`, `mps`, or `cpu`).

---

## 4. Usage Example

```python
from pathlib import Path
from tracking.reidentification import TrackStitcher

# Initialize stitcher
stitcher = TrackStitcher(
    max_gap_frames=60,
    spatial_plausibility_radius=150.0,
    appearance_similarity_threshold=0.80,
)

# Map video IDs to local video paths
video_paths = {
    "camera01.MP4": Path("data/sample/case_001/camera01.MP4")
}

# Run stitching on detection records produced by ByteTrack
stitched_records, merge_records = stitcher.stitch(
    records=tracked_records,
    video_paths_map=video_paths,
)
```
