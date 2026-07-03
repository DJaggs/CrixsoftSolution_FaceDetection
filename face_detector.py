"""
face_detector.py
------------------
Core face detection engine built on OpenCV's DNN module.

Uses a pre-trained Caffe SSD (Single Shot Detector) model with a ResNet-10
backbone (res10_300x300_ssd_iter_140000). This is the same deep-learning
face detector shipped in OpenCV's official samples, and it is significantly
more accurate and robust to pose/lighting variation than classic Haar
cascades.

Author: Crixsoft Solution Internship Submission
Project: Face Detection using OpenCV in Python
"""

import os
import cv2
import numpy as np


class FaceDetector:
    """Deep-learning based face detector wrapping cv2.dnn.

    Parameters
    ----------
    prototxt_path : str
        Path to the deploy.prototxt (network architecture definition).
    model_path : str
        Path to the .caffemodel (trained weights).
    confidence_threshold : float
        Minimum confidence (0-1) required to keep a detection.
    """

    def __init__(self, prototxt_path: str, model_path: str,
                 confidence_threshold: float = 0.5):
        if not os.path.isfile(prototxt_path):
            raise FileNotFoundError(f"Prototxt not found: {prototxt_path}")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model weights not found: {model_path}")

        self.confidence_threshold = confidence_threshold
        self.net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)

    def detect(self, frame: np.ndarray):
        """Run face detection on a single BGR frame.

        Returns
        -------
        list of dict
            Each dict has keys: box (x1, y1, x2, y2), confidence (float)
        """
        (h, w) = frame.shape[:2]

        # The model expects a 300x300 input, mean-subtracted per its training config
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0)
        )

        self.net.setInput(blob)
        detections = self.net.forward()

        results = []
        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence < self.confidence_threshold:
                continue

            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")

            # Clip to frame bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            results.append({
                "box": (int(x1), int(y1), int(x2), int(y2)),
                "confidence": confidence
            })

        return results

    @staticmethod
    def draw_detections(frame: np.ndarray, detections: list,
                         box_color=(0, 200, 0), text_color=(255, 255, 255)):
        """Draw bounding boxes + confidence scores onto a frame (in place-safe copy)."""
        output = frame.copy()
        for det in detections:
            (x1, y1, x2, y2) = det["box"]
            confidence = det["confidence"]
            label = f"{confidence * 100:.1f}%"

            cv2.rectangle(output, (x1, y1), (x2, y2), box_color, 2)

            label_y = y1 - 10 if y1 - 10 > 10 else y1 + 20
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(output, (x1, label_y - th - 4), (x1 + tw + 4, label_y + 4),
                          box_color, -1)
            cv2.putText(output, label, (x1 + 2, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)

        return output
