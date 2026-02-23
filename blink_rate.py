import argparse
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


@dataclass
class BlinkConfig:
    ear_threshold: float = 0.20
    consec_frames: int = 2
    min_gap_s: float = 0.10


LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


def dist(a, b):
    return float(np.linalg.norm(a - b))


def eye_ear(pts):
    p1, p2, p3, p4, p5, p6 = pts
    return (dist(p2, p6) + dist(p3, p5)) / max(1e-6, (2.0 * dist(p1, p4)))


def extract_points(landmarks, idxs, w, h):
    pts = []
    for i in idxs:
        lm = landmarks[i]  # normalized
        pts.append([lm.x * w, lm.y * h])
    return np.array(pts, dtype=np.float32)


def measure(video_path: str, cfg: BlinkConfig, max_seconds: Optional[float], show: bool):
    cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if (fps and fps > 1) else 30.0

    base_options = mp_python.BaseOptions(model_asset_path="face_landmarker.task")
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    blinks = 0
    below = 0
    frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frames += 1
        elapsed = frames / fps
        if max_seconds and elapsed >= max_seconds:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ✅ Correct MediaPipe Image API for 0.10.x
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int(elapsed * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        ear = None
        if result.face_landmarks:
            face = result.face_landmarks[0]
            left = extract_points(face, LEFT_EYE, w, h)
            right = extract_points(face, RIGHT_EYE, w, h)
            ear = (eye_ear(left) + eye_ear(right)) / 2.0

            if ear < cfg.ear_threshold:
                below += 1
            else:
                if below >= cfg.consec_frames:
                    blinks += 1
                below = 0

        if show:
            cv2.putText(frame, f"Blinks: {blinks}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            if ear is not None:
                cv2.putText(frame, f"EAR: {ear:.3f}", (20, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Blink Detector", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break

    cap.release()
    cv2.destroyAllWindows()

    duration = frames / fps
    duration = max(1e-6, duration)
    bps = blinks / duration
    bpm = bps * 60.0

    print("\n=== RESULTS ===")
    print("Video:", video_path)
    print("Duration:", round(duration, 2), "seconds")
    print("Total blinks:", blinks)
    print("Blinks/sec:", round(bps, 4))
    print("Blinks/min:", round(bpm, 2))
    print("================\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--thr", type=float, default=0.20)
    parser.add_argument("--frames", type=int, default=2)
    args = parser.parse_args()

    cfg = BlinkConfig(ear_threshold=args.thr, consec_frames=args.frames)
    measure(args.video, cfg, args.seconds, show=(not args.no_show))


if __name__ == "__main__":
    main()