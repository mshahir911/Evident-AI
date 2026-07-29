# Vision Core

Owner: Member A

## Start here

`detection/legacy_single_video_script.py` — the original Thrissur City Police script,
extracted as-is from `docs/papers/existing_thrissur_script_report.docx` so it's a real,
runnable starting point instead of just a description in a report.

Run it to confirm your environment works before changing anything:
```bash
pip install ultralytics opencv-python
python detection/legacy_single_video_script.py <video_path> <output_folder> 3
```

## What's being built next (not started yet)

`detection/multi_video_pipeline.py` — extends the legacy script to:
1. Accept a folder of videos (one "case") instead of a single file
2. Tag every detection with its source `video_id`
3. Output a standardized JSON/CSV: `video_id, frame_timestamp, object_class, bounding_box, confidence, track_id`
   (`track_id` comes later once `tracking/` — ByteTrack — is added)

Downstream, this output feeds:
- `backend/` (Member C) — stores it in the database
- `nlp-speech/nl-search/` (Member B) — indexes it for natural-language search

## Folders

- `detection/` — object/vehicle detection (this is where we are now)
- `tracking/` — multi-camera tracking (ByteTrack) — not started
- `reid/` — cross-camera re-identification (FastReID) — not started
- `notebooks/` — exploration/evaluation notebooks
