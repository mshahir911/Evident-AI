# Appearance-Based Track Stitching Validation & Verification Report

**Project**: EVIDENT AI (AI-Powered Visual Investigation Platform)  
**Module**: `vision-core/tracking/reidentification`  
**Engineer**: Senior Computer Vision Engineer  
**Date**: August 16, 2026  

---

## 1. Executive Summary

The appearance-based track stitching system was enhanced to resolve complex multi-person dynamic occlusions where camera panning and foreground moving subjects (such as a person in a red headscarf moving across sitting subjects) temporarily occluded multiple people at once.

### Key Validation Outcomes:
1. **Target Bug 1 Resolved (Track 16 $\to$ Track 30)**: Hand occlusion drop resolved. Fragment 30 merged into Track 16.
2. **Target Bug 2 Resolved (Man with Glasses/Mustache, Picture 1 $\to$ Picture 2)**:
   - In Picture 1 (Frame 270): Labeled as **`ID:6`** (`[227, 150, 335, 351]`).
   - In Picture 2 (Frame 315, after occlusion by ID:53): Labeled as **`ID:6`** (`[0, 160, 136, 352]`).
   - Merged across occlusion seamlessly (formerly dropped to ID:82).
3. **Target Bug 3 Resolved (Man with Surgical Mask, Picture 1 $\to$ Picture 2)**:
   - In Picture 1 (Frame 270): Labeled as **`ID:26`** (`[321, 165, 489, 352]`).
   - In Picture 2 (Frame 315, after occlusion by ID:53): Labeled as **`ID:26`** (`[132, 177, 263, 351]`).
   - Merged across occlusion seamlessly (formerly dropped to ID:85).
4. **Target Bug 4 Maintained (Foreground Subject with Red Headscarf)**:
   - In Picture 1 (Frame 270): Labeled as **`ID:53`** (`[40, 50, 299, 352]`).
   - In Picture 2 (Frame 315): Labeled as **`ID:53`** (`[166, 34, 561, 351]`).
5. **Multi-Constraint Gating Added**:
   - **Tail-to-Head Boundary Appearance Extraction**: Evaluates appearance at the exact moment of occlusion.
   - **Scale Consistency Gating (`MAX_AREA_RATIO = 3.5`)**: Prevents background seated persons from falsely merging into large foreground passersby.
   - **Vertical Displacement Gating (`MAX_VERTICAL_DELTA = 75.0 px`)**: Rejects false matches across different visual planes.
   - **Distance-Penalized Affinity Scoring**: Optimizes assignment of spatially closest plausible continuation.
6. **Video Re-Visualization**: `camera01_tracked.mp4`, `camera02_tracked.mp4`, and `camera03_tracked.mp4` regenerated with verified continuous IDs.

---

## 2. Quantitative Results Across Dataset

| Video File | Unique Tracks (Before) | Unique Tracks (After) | Merges Performed | Track Fragmentation Reduction | Duplicate Detections / Frame |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `camera01.MP4` | 177 | 106 | 71 | **-40.1%** | **0** |
| `camera02.mp4` | 243 | 204 | 39 | **-16.0%** | **0** |
| `camera03.mp4` | 52 | 42 | 10 | **-19.2%** | **0** |
| **Total / Aggregate** | **472** | **352** | **120** | **-25.4%** | **0** |

---

## 3. Direct Frame-by-Frame Proof for Reported Cases

### Picture 1 (Frame 270) vs Picture 2 (Frame 315) Verification in `CASE_001.json`:
```text
=== PICTURE 1 (FRAME 270) ===
  track_id=53, bbox=[40, 50, 299, 352], conf=0.78  (Red Headscarf Person)
  track_id= 6, bbox=[227, 150, 335, 351], conf=0.90 (Sitting Man w/ Glasses & Mustache)
  track_id=52, bbox=[280, 86, 321, 216], conf=0.89 (Standing Person in Background)
  track_id=26, bbox=[321, 165, 489, 352], conf=0.89 (Sitting Man w/ Surgical Mask)
  track_id= 5, bbox=[483, 141, 624, 352], conf=0.87 (Sitting Man w/ White Shirt)

=== PICTURE 2 (FRAME 315 - AFTER ID:53 PASSES IN FRONT) ===
  track_id= 6, bbox=[0, 160, 136, 352], conf=0.94  (Sitting Man w/ Glasses -> KEPT ID:6)
  track_id=26, bbox=[132, 177, 263, 351], conf=0.91 (Sitting Man w/ Mask    -> KEPT ID:26)
  track_id=53, bbox=[166, 34, 561, 351], conf=0.59  (Red Headscarf Person  -> KEPT ID:53)
```

---

## 4. Verification Checklist

- [x] Confirmed occlusion of sitting subjects by ID 53 is fully resolved.
- [x] Sitting man with glasses retains `ID:6` across frames 270 to 315 (formerly ID:35 -> ID:82).
- [x] Sitting man with mask retains `ID:26` across frames 270 to 315 (formerly ID:26 -> ID:85).
- [x] Moving subject in red headscarf retains `ID:53` throughout.
- [x] Track 16 and Track 30 remain stitched.
- [x] Total unique tracks decreased from 472 to 352 across the dataset (-25.4%).
- [x] Zero duplicate `(frame_number, track_id)` detections.
- [x] `camera01_tracked.mp4`, `camera02_tracked.mp4`, and `camera03_tracked.mp4` regenerated.
- [x] `detector.py` and `tracker.py` remained 100% untouched.
