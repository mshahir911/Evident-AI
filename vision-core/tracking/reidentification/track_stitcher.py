"""
track_stitcher.py

Appearance-based intra-video track re-identification and stitching module for Vision Core.
Consumes tracked DetectionRecord objects from ByteTrack, identifies track fragments caused
by full occlusion, matches candidate continuations using spatial-temporal constraints and
deep visual feature cosine similarity, and performs transitive-safe track merges.
"""

import logging
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

import cv2
import numpy as np

# Resolve schema and local configuration imports
try:
    from ...detection.schema import DetectionRecord
except (ImportError, ValueError):
    detection_dir = Path(__file__).resolve().parent.parent.parent / "detection"
    if str(detection_dir) not in sys.path:
        sys.path.insert(0, str(detection_dir))
    from schema import DetectionRecord

try:
    from .embedding_extractor import AppearanceEmbeddingExtractor
    from .stitching_config import (
        APPEARANCE_SIMILARITY_THRESHOLD,
        EMBEDDING_SAMPLE_COUNT,
        MAX_AREA_RATIO,
        MAX_GAP_FRAMES,
        MAX_VERTICAL_DELTA,
        REID_DEVICE,
        REID_MODEL_NAME,
        SPATIAL_PLAUSIBILITY_RADIUS,
    )
except (ImportError, ValueError):
    from embedding_extractor import AppearanceEmbeddingExtractor
    from stitching_config import (
        APPEARANCE_SIMILARITY_THRESHOLD,
        EMBEDDING_SAMPLE_COUNT,
        MAX_AREA_RATIO,
        MAX_GAP_FRAMES,
        MAX_VERTICAL_DELTA,
        REID_DEVICE,
        REID_MODEL_NAME,
        SPATIAL_PLAUSIBILITY_RADIUS,
    )

logger = logging.getLogger(__name__)


@dataclass
class TrackMetadata:
    """
    Metadata representation for a single track within a video stream.
    """

    track_id: int
    object_class: str
    start_frame: int
    end_frame: int
    start_center: Tuple[float, float]
    end_center: Tuple[float, float]
    start_bbox: List[int]
    end_bbox: List[int]
    start_area: float
    end_area: float
    detection_count: int


@dataclass
class TrackMergeRecord:
    """
    Audit record for a successful track merge operation.
    """

    video_id: str
    source_track_id: int
    target_track_id: int
    canonical_track_id: int
    cosine_similarity: float
    frame_gap: int
    spatial_distance: float


class UnionFind:
    """
    Disjoint Set Union (DSU) data structure with path compression
    for transitive-safe track clustering.
    """

    def __init__(self) -> None:
        self.parent: Dict[int, int] = {}

    def find(self, i: int) -> int:
        if i not in self.parent:
            self.parent[i] = i
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i: int, j: int) -> bool:
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            self.parent[root_j] = root_i
            return True
        return False


class TrackStitcher:
    """
    Post-processing track stitcher that fuses fragmented track IDs within each video stream
    based on spatial-temporal plausibility, scale consistency, and appearance embedding similarity.
    """

    def __init__(
        self,
        max_gap_frames: int = MAX_GAP_FRAMES,
        spatial_plausibility_radius: float = SPATIAL_PLAUSIBILITY_RADIUS,
        max_vertical_delta: float = MAX_VERTICAL_DELTA,
        max_area_ratio: float = MAX_AREA_RATIO,
        appearance_similarity_threshold: float = APPEARANCE_SIMILARITY_THRESHOLD,
        sample_count: int = EMBEDDING_SAMPLE_COUNT,
        model_name: str = REID_MODEL_NAME,
        device: Optional[str] = REID_DEVICE,
        embedding_extractor: Optional[AppearanceEmbeddingExtractor] = None,
    ) -> None:
        """
        Initialize the TrackStitcher.

        Args:
            max_gap_frames: Maximum allowable frame gap between track fragments.
            spatial_plausibility_radius: Max Euclidean distance (pixels) between track end and candidate start.
            max_vertical_delta: Max vertical displacement (pixels) between track end and candidate start.
            max_area_ratio: Max bounding box area ratio between track end and candidate start.
            appearance_similarity_threshold: Cosine similarity threshold to trigger a merge.
            sample_count: Number of frames to sample per track for appearance embedding.
            model_name: ReID model backbone architecture name.
            device: Inference hardware device.
            embedding_extractor: Optional pre-instantiated AppearanceEmbeddingExtractor instance.
        """
        self.max_gap_frames = max_gap_frames
        self.spatial_plausibility_radius = spatial_plausibility_radius
        self.max_vertical_delta = max_vertical_delta
        self.max_area_ratio = max_area_ratio
        self.appearance_similarity_threshold = appearance_similarity_threshold
        self.sample_count = sample_count

        if embedding_extractor is not None:
            self.extractor = embedding_extractor
        else:
            self.extractor = AppearanceEmbeddingExtractor(
                model_name=model_name,
                device=device,
            )

    def _extract_all_track_crops_sequential(
        self,
        video_path: Path,
        track_records_map: Dict[int, List[DetectionRecord]],
    ) -> Tuple[
        Dict[int, List[np.ndarray]],
        Dict[int, List[np.ndarray]],
        Dict[int, List[np.ndarray]],
    ]:
        """
        Extract head, tail, and overall sampled bounding box crops for all tracks
        in a single sequential video pass.

        Args:
            video_path: Path to the input video file.
            track_records_map: Mapping from track_id to sorted DetectionRecord objects.

        Returns:
            Tuple of (head_crops_by_track, tail_crops_by_track, overall_crops_by_track).
        """
        if not video_path.is_file():
            logger.warning("Video file not found for crop extraction: %s", video_path)
            return {}, {}, {}

        # Frame -> list of (crop_type, track_id, DetectionRecord)
        frame_to_requests: Dict[
            int, List[Tuple[str, int, DetectionRecord]]
        ] = defaultdict(list)

        for tid, t_recs in track_records_map.items():
            head_dets = t_recs[: self.sample_count]
            tail_dets = t_recs[-self.sample_count :]
            step = max(1, len(t_recs) // self.sample_count)
            overall_dets = t_recs[::step][: self.sample_count]

            for d in head_dets:
                frame_to_requests[d.frame_number].append(("head", tid, d))
            for d in tail_dets:
                frame_to_requests[d.frame_number].append(("tail", tid, d))
            for d in overall_dets:
                frame_to_requests[d.frame_number].append(("all", tid, d))

        head_crops: Dict[int, List[np.ndarray]] = defaultdict(list)
        tail_crops: Dict[int, List[np.ndarray]] = defaultdict(list)
        overall_crops: Dict[int, List[np.ndarray]] = defaultdict(list)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning("Failed to open video file: %s", video_path)
            return {}, {}, {}

        curr_frame = 0
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                curr_frame += 1

                if curr_frame in frame_to_requests:
                    for ctype, tid, det in frame_to_requests[curr_frame]:
                        crop = self.extractor.crop_region(
                            frame, [det.x1, det.y1, det.x2, det.y2]
                        )
                        if crop is not None and crop.size > 0:
                            if ctype == "head":
                                head_crops[tid].append(crop)
                            elif ctype == "tail":
                                tail_crops[tid].append(crop)
                            else:
                                overall_crops[tid].append(crop)
        finally:
            cap.release()

        return head_crops, tail_crops, overall_crops

    def _compute_embeddings_for_crops(
        self,
        crops_map: Dict[int, List[np.ndarray]],
    ) -> Dict[int, np.ndarray]:
        """
        Compute L2-normalized composite feature vectors for a dictionary of track crops.

        Args:
            crops_map: Mapping from track_id to list of image crops.

        Returns:
            Dict[int, np.ndarray]: Mapping from track_id to 1D unit-norm feature vector.
        """
        embeddings: Dict[int, np.ndarray] = {}
        flat_crops: List[np.ndarray] = []
        slices: Dict[int, Tuple[int, int]] = {}

        for tid, crops in crops_map.items():
            if not crops:
                continue
            start_idx = len(flat_crops)
            flat_crops.extend(crops)
            end_idx = len(flat_crops)
            slices[tid] = (start_idx, end_idx)

        if not flat_crops:
            return {}

        all_feats = self.extractor.extract_batch(flat_crops)

        for tid, (start_idx, end_idx) in slices.items():
            feats = all_feats[start_idx:end_idx]
            if len(feats) > 0:
                mean_feat = np.mean(feats, axis=0)
                norm = np.linalg.norm(mean_feat)
                if norm > 1e-12:
                    embeddings[tid] = (mean_feat / norm).astype(np.float32)
                else:
                    embeddings[tid] = mean_feat.astype(np.float32)

        return embeddings

    def stitch_video_tracks(
        self,
        records: List[DetectionRecord],
        video_path: Optional[Path] = None,
    ) -> Tuple[List[DetectionRecord], List[TrackMergeRecord]]:
        """
        Perform intra-video track stitching on detection records for a single video.

        Args:
            records: List of DetectionRecord objects for one video.
            video_path: Optional path to video file for appearance crop extraction.

        Returns:
            Tuple[List[DetectionRecord], List[TrackMergeRecord]]: Updated records with relabeled track_ids
            and list of TrackMergeRecord audit items.
        """
        tracked_records = [r for r in records if r.track_id is not None]
        if not tracked_records:
            return records, []

        video_id = records[0].video_id if records else "unknown"

        # Group records by track_id
        track_records_map: Dict[int, List[DetectionRecord]] = defaultdict(list)
        for r in tracked_records:
            track_records_map[r.track_id].append(r)

        unique_tracks_before = len(track_records_map)
        if unique_tracks_before <= 1:
            return records, []

        # Build track metadata
        track_meta: Dict[int, TrackMetadata] = {}

        for tid, t_recs in track_records_map.items():
            t_recs.sort(key=lambda x: x.frame_number)
            first_rec = t_recs[0]
            last_rec = t_recs[-1]

            w_start = max(1, first_rec.x2 - first_rec.x1)
            h_start = max(1, first_rec.y2 - first_rec.y1)
            w_end = max(1, last_rec.x2 - last_rec.x1)
            h_end = max(1, last_rec.y2 - last_rec.y1)

            track_meta[tid] = TrackMetadata(
                track_id=tid,
                object_class=first_rec.object_class,
                start_frame=first_rec.frame_number,
                end_frame=last_rec.frame_number,
                start_center=(
                    (first_rec.x1 + first_rec.x2) / 2.0,
                    (first_rec.y1 + first_rec.y2) / 2.0,
                ),
                end_center=(
                    (last_rec.x1 + last_rec.x2) / 2.0,
                    (last_rec.y1 + last_rec.y2) / 2.0,
                ),
                start_bbox=[first_rec.x1, first_rec.y1, first_rec.x2, first_rec.y2],
                end_bbox=[last_rec.x1, last_rec.y1, last_rec.x2, last_rec.y2],
                start_area=float(w_start * h_start),
                end_area=float(w_end * h_end),
                detection_count=len(t_recs),
            )

        # Extract appearance embeddings
        head_embs: Dict[int, np.ndarray] = {}
        tail_embs: Dict[int, np.ndarray] = {}
        overall_embs: Dict[int, np.ndarray] = {}

        if video_path and video_path.is_file():
            head_crops, tail_crops, all_crops = (
                self._extract_all_track_crops_sequential(
                    video_path, track_records_map
                )
            )
            head_embs = self._compute_embeddings_for_crops(head_crops)
            tail_embs = self._compute_embeddings_for_crops(tail_crops)
            overall_embs = self._compute_embeddings_for_crops(all_crops)

        # Identify candidate fragment pairs with affinity scoring
        candidate_matches: List[Tuple[float, float, int, int, int, float]] = []

        for tid_a, meta_a in track_meta.items():
            for tid_b, meta_b in track_meta.items():
                if tid_a == tid_b:
                    continue
                # 1. Semantic class consistency
                if meta_a.object_class != meta_b.object_class:
                    continue
                # 2. Chronological continuation: B starts after A ends
                gap = meta_b.start_frame - meta_a.end_frame
                if not (0 < gap <= self.max_gap_frames):
                    continue
                # 3. Bounding box scale plausibility
                area_ratio = max(
                    meta_a.end_area / meta_b.start_area,
                    meta_b.start_area / meta_a.end_area,
                )
                if area_ratio > self.max_area_ratio:
                    continue

                # 4. Spatial plausibility: Euclidean distance and vertical displacement
                dx = meta_b.start_center[0] - meta_a.end_center[0]
                dy = meta_b.start_center[1] - meta_a.end_center[1]
                dist = float(np.hypot(dx, dy))

                if dist > self.spatial_plausibility_radius:
                    continue
                if abs(dy) > self.max_vertical_delta:
                    continue

                # 5. Appearance similarity matching (tail-to-head and overall)
                sims: List[float] = []
                if tid_a in tail_embs and tid_b in head_embs:
                    sims.append(
                        self.extractor.compute_similarity(
                            tail_embs[tid_a], head_embs[tid_b]
                        )
                    )
                if tid_a in overall_embs and tid_b in overall_embs:
                    sims.append(
                        self.extractor.compute_similarity(
                            overall_embs[tid_a], overall_embs[tid_b]
                        )
                    )

                if sims:
                    best_sim = max(sims)
                    if best_sim >= self.appearance_similarity_threshold:
                        # Combined affinity score: visual similarity penalized by relative distance and frame gap
                        dist_penalty = 0.12 * (dist / self.spatial_plausibility_radius)
                        gap_penalty = 0.05 * (gap / self.max_gap_frames)
                        affinity_score = best_sim - dist_penalty - gap_penalty
                        candidate_matches.append(
                            (affinity_score, best_sim, tid_a, tid_b, gap, dist)
                        )

        # Sort candidate matches by affinity score descending
        candidate_matches.sort(key=lambda x: x[0], reverse=True)

        # Union-Find transitive clustering with temporal interval collision avoidance
        uf = UnionFind()
        matched_tails: Set[int] = set()
        matched_heads: Set[int] = set()
        accepted_merges: List[Tuple[int, int, float, int, float]] = []

        comp_intervals: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for tid, meta in track_meta.items():
            comp_intervals[tid].append((meta.start_frame, meta.end_frame))

        for aff_score, sim, a, b, gap, dist in candidate_matches:
            if a in matched_tails or b in matched_heads:
                continue

            root_a = uf.find(a)
            root_b = uf.find(b)
            if root_a == root_b:
                continue

            # Verify no temporal overlap between the components of A and B
            intervals_a = comp_intervals[root_a]
            intervals_b = comp_intervals[root_b]
            overlap = False
            for s_a, e_a in intervals_a:
                for s_b, e_b in intervals_b:
                    if not (e_a < s_b or e_b < s_a):
                        overlap = True
                        break
                if overlap:
                    break

            if overlap:
                continue

            # Accept merge
            uf.union(root_a, root_b)
            new_root = uf.find(root_a)
            comp_intervals[new_root] = intervals_a + intervals_b
            matched_tails.add(a)
            matched_heads.add(b)
            accepted_merges.append((a, b, sim, gap, dist))

        # Build canonical track_id mapping for each component
        components: Dict[int, List[int]] = defaultdict(list)
        for tid in track_meta:
            components[uf.find(tid)].append(tid)

        canonical_id_map: Dict[int, int] = {}
        merge_records: List[TrackMergeRecord] = []

        for root, members in components.items():
            members.sort(key=lambda t: track_meta[t].start_frame)
            canonical_id = members[0]
            for m in members:
                canonical_id_map[m] = canonical_id

        for a, b, sim, gap, dist in accepted_merges:
            merge_records.append(
                TrackMergeRecord(
                    video_id=video_id,
                    source_track_id=b,
                    target_track_id=a,
                    canonical_track_id=canonical_id_map[b],
                    cosine_similarity=sim,
                    frame_gap=gap,
                    spatial_distance=dist,
                )
            )

        # Relabel detection records in-place
        for r in records:
            if r.track_id is not None and r.track_id in canonical_id_map:
                r.track_id = canonical_id_map[r.track_id]

        unique_tracks_after = len(set(canonical_id_map.values()))

        divider = "================================================"
        print(f"\n{divider}")
        print(f"TRACK STITCHING REPORT: {video_id}")
        print(f"Unique tracks before stitching: {unique_tracks_before}")
        print(f"Unique tracks after stitching:  {unique_tracks_after}")
        print(f"Total track merges performed:   {len(accepted_merges)}")
        if accepted_merges:
            print("Accepted Merges:")
            for a, b, sim, gap, dist in accepted_merges:
                print(
                    f"  Track {a:3d} (frames {track_meta[a].start_frame:3d}-{track_meta[a].end_frame:3d}) "
                    f"-> Track {b:3d} (frames {track_meta[b].start_frame:3d}-{track_meta[b].end_frame:3d}): "
                    f"sim={sim:.4f}, gap={gap:2d} frames, dist={dist:5.1f}px (Canonical ID: {canonical_id_map[b]})"
                )
        print(f"{divider}\n")

        logger.info(
            "Track stitching for %s - Before: %d tracks, After: %d tracks, Merges: %d",
            video_id,
            unique_tracks_before,
            unique_tracks_after,
            len(accepted_merges),
        )

        return records, merge_records

    def stitch(
        self,
        records: List[DetectionRecord],
        video_paths_map: Optional[Dict[str, Path]] = None,
    ) -> Tuple[List[DetectionRecord], List[TrackMergeRecord]]:
        """
        Process multiple video streams independently, stitching tracks within each video.

        Args:
            records: Aggregated list of DetectionRecord dataclass objects.
            video_paths_map: Optional mapping from video_id (filename) to Path.

        Returns:
            Tuple[List[DetectionRecord], List[TrackMergeRecord]]: Updated records with stitched track_ids
            and complete list of TrackMergeRecord audit items.
        """
        if not records:
            return [], []

        if video_paths_map is None:
            video_paths_map = {}

        video_records_map: Dict[str, List[DetectionRecord]] = defaultdict(list)
        for r in records:
            video_records_map[r.video_id].append(r)

        all_stitched_records: List[DetectionRecord] = []
        all_merge_records: List[TrackMergeRecord] = []

        for video_id, v_records in video_records_map.items():
            video_path = video_paths_map.get(video_id)
            stitched_recs, merge_recs = self.stitch_video_tracks(
                v_records, video_path=video_path
            )
            all_stitched_records.extend(stitched_recs)
            all_merge_records.extend(merge_recs)

        return all_stitched_records, all_merge_records
