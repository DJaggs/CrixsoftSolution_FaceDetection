"""
app.py
------
Command-line entry point for Face Detection using OpenCV in Python.

Usage
-----
    # Detect faces in a single image
    python app.py image --input samples/test.jpg --output outputs/result.jpg

    # Detect faces in a video file, save annotated output
    python app.py video --input samples/test.mp4 --output outputs/result.mp4

    # Detect faces live from your webcam (press 'q' to quit)
    python app.py webcam

Author: Crixsoft Solution Internship Submission
"""

import argparse
import os
import sys
import time

import cv2

from src.face_detector import FaceDetector

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
PROTOTXT = os.path.join(MODELS_DIR, "deploy.prototxt")
WEIGHTS = os.path.join(MODELS_DIR, "res10_300x300_ssd_iter_140000_fp16.caffemodel")


def build_detector(confidence: float) -> FaceDetector:
    return FaceDetector(PROTOTXT, WEIGHTS, confidence_threshold=confidence)


def run_image(args):
    detector = build_detector(args.confidence)
    frame = cv2.imread(args.input)
    if frame is None:
        sys.exit(f"[ERROR] Could not read image: {args.input}")

    detections = detector.detect(frame)
    print(f"[INFO] Detected {len(detections)} face(s) in {args.input}")

    output = detector.draw_detections(frame, detections)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    cv2.imwrite(args.output, output)
    print(f"[INFO] Saved annotated image to {args.output}")


def run_video(args):
    detector = build_detector(args.confidence)
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Could not open video: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    frame_count = 0
    start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        detections = detector.detect(frame)
        output = detector.draw_detections(frame, detections)
        writer.write(output)
        frame_count += 1

    cap.release()
    writer.release()
    elapsed = time.time() - start
    print(f"[INFO] Processed {frame_count} frames in {elapsed:.1f}s "
          f"({frame_count / max(elapsed, 1e-6):.1f} FPS)")
    print(f"[INFO] Saved annotated video to {args.output}")


def run_webcam(args):
    detector = build_detector(args.confidence)
    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        sys.exit("[ERROR] Could not access webcam. Try a different --camera-index.")

    print("[INFO] Starting webcam stream. Press 'q' to quit.")
    prev_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        detections = detector.detect(frame)
        output = detector.draw_detections(frame, detections)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        cv2.putText(output, f"FPS: {fps:.1f}  Faces: {len(detections)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Face Detection - Crixsoft Solution", output)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Face Detection using OpenCV in Python (DNN-based)."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    common = dict(
        confidence=dict(
            flags=["--confidence", "-c"],
            kwargs=dict(type=float, default=0.5,
                        help="Minimum confidence threshold (0-1). Default: 0.5")
        )
    )

    p_image = subparsers.add_parser("image", help="Detect faces in a single image.")
    p_image.add_argument("--input", "-i", required=True, help="Path to input image.")
    p_image.add_argument("--output", "-o", default="outputs/result.jpg",
                          help="Path to save annotated image.")
    p_image.add_argument(*common["confidence"]["flags"], **common["confidence"]["kwargs"])
    p_image.set_defaults(func=run_image)

    p_video = subparsers.add_parser("video", help="Detect faces in a video file.")
    p_video.add_argument("--input", "-i", required=True, help="Path to input video.")
    p_video.add_argument("--output", "-o", default="outputs/result.mp4",
                          help="Path to save annotated video.")
    p_video.add_argument(*common["confidence"]["flags"], **common["confidence"]["kwargs"])
    p_video.set_defaults(func=run_video)

    p_webcam = subparsers.add_parser("webcam", help="Detect faces live from webcam.")
    p_webcam.add_argument("--camera-index", type=int, default=0,
                           help="Webcam device index. Default: 0")
    p_webcam.add_argument(*common["confidence"]["flags"], **common["confidence"]["kwargs"])
    p_webcam.set_defaults(func=run_webcam)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
