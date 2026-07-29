"""
legacy_single_video_script.py

This is the ORIGINAL existing script (unmodified in logic) written by Kerala Police
(Thrissur City Police / Peechi PS) for single-video bike/object detection, as
documented in docs/papers/existing_thrissur_script_report.docx.

Kept here as-is for reference and as the starting point to extend. Do NOT build new
features into this file directly — see multi_video_pipeline.py (to be built) for the
multi-video, standardized-output version this project is extending it into.

Original usage:
    python legacy_single_video_script.py <video_path> <output_folder> [frames_per_second]

Limitations of this version (this is exactly what we are extending beyond):
    - Processes exactly one video file per run
    - No linkage between different videos/cameras (no video_id, no cross-camera IDs)
    - No structured output (JSON/CSV) — only saves annotated JPG frames
    - Only detects bicycles/motorcycles (COCO classes 1, 3) by default
    - No tracking — every frame is treated independently, no track_id
"""

import cv2
import os
import sys
from ultralytics import YOLO


def processData(video_file, output_folder, frames_per_second=3):
    # Load YOLO model
    model = YOLO('yolov8n.pt')  # Pre-trained YOLOv8 model

    # Load CCTV video
    cap = cv2.VideoCapture(video_file)

    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_interval = max(1, fps // frames_per_second)

    # Frame processing loop
    frame_count = 0
    saved_frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Process every `frame_interval` frame
        if frame_count % frame_interval != 0:
            continue

        # Get elapsed time in HH:MM:SS format
        elapsed_time = int(cap.get(cv2.CAP_PROP_POS_MSEC) // 1000)
        h, rem = divmod(elapsed_time, 3600)
        m, s = divmod(rem, 60)
        timestamp = f"Time: {h:02}:{m:02}:{s:02}"

        # Perform object detection
        results = model(frame)
        bike_detected = False

        for r in results[0].boxes:
            if int(r.cls) in [1, 3]:  # Only detect bicycles and motorcycles
                x1, y1, x2, y2 = map(int, r.xyxy[0])  # Get bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)  # yellow box
                bike_detected = True

        # Save the frame only if a bike is detected
        if bike_detected:
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(frame, timestamp, (10, 30), font, 1, (0, 255, 0), 2, cv2.LINE_AA)

            saved_frame_count += 1
            output_path = os.path.join(output_folder, f'bike_frame_{saved_frame_count:04}.jpg')
            cv2.imwrite(output_path, frame)

    cap.release()
    cv2.destroyAllWindows()

    print(f"Processed {frame_count} frames. Saved {saved_frame_count} frames with bikes to '{output_folder}'.")


def main():
    if len(sys.argv) < 3:
        print(f"Usage: python {sys.argv[0]} <video_path> <output_folder> [frames_per_second]")
        print(f"Example: python {sys.argv[0]} cctv_footage_1.mp4 cctv_bike_output 3")
        sys.exit(1)

    video_path = sys.argv[1]
    output_folder = sys.argv[2]
    frames_per_second = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    processData(video_path, output_folder, frames_per_second)


if __name__ == "__main__":
    main()
