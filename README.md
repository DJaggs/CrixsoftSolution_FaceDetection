# Face Detection using OpenCV in Python

Internship Project | **Crixsoft Solution** — *Code | Create | Get Placed.*
Domain: **Artificial Intelligence**

A real-time face detection system built with OpenCV's deep-learning module
(`cv2.dnn`). Unlike classic Haar cascades, this project uses a pre-trained
**SSD (Single Shot Detector) with a ResNet-10 backbone**, giving much more
accurate and robust detection across angles, lighting, and partial
occlusion. It supports still images, video files, and live webcam streams.

---

## ✨ Features

- Deep-learning face detection (Caffe SSD ResNet-10 model), not just Haar cascades
- Three modes: **image**, **video file**, and **live webcam**
- Bounding boxes with confidence scores drawn on every detected face
- Adjustable confidence threshold via CLI flag
- Clean, modular codebase (`src/face_detector.py` is fully reusable)
- FPS counter in webcam mode

## 📁 Project Structure

```
face-detection-project/
├── app.py                     # CLI entry point (image / video / webcam)
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── models/
│   ├── deploy.prototxt                              # network architecture
│   └── res10_300x300_ssd_iter_140000_fp16.caffemodel # pre-trained weights
├── src/
│   ├── __init__.py
│   └── face_detector.py       # FaceDetector class (core detection logic)
├── samples/                   # put test images/videos here
└── outputs/                   # annotated results are saved here
```

## 🛠️ Tech Stack

| Component        | Details                                   |
|-------------------|-------------------------------------------|
| Language          | Python 3.8+                               |
| Core library       | OpenCV (`cv2.dnn`)                        |
| Model              | SSD + ResNet-10 (Caffe, pre-trained)      |
| Supporting libs    | NumPy, imutils                            |

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<DJaggs>/CrixsoftSolution_FaceDetection.git
cd CrixsoftSolution_FaceDetection
```

### 2. Create a virtual environment (recommended)
```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** the pre-trained model files are already included in `models/`.
> If you ever need to re-download them:
> ```bash
> curl -L -o models/deploy.prototxt \
>   https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt
> curl -L -o models/res10_300x300_ssd_iter_140000_fp16.caffemodel \
>   https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20180205_fp16/res10_300x300_ssd_iter_140000_fp16.caffemodel
> ```

## ▶️ Usage

### Detect faces in an image
```bash
python app.py image --input samples/your_photo.jpg --output outputs/result.jpg
```

### Detect faces in a video
```bash
python app.py video --input samples/your_video.mp4 --output outputs/result.mp4
```

### Detect faces live from your webcam
```bash
python app.py webcam
```
Press **`q`** to quit the webcam window.

### Optional flags
| Flag | Description | Default |
|------|-------------|---------|
| `--confidence` / `-c` | Minimum detection confidence (0–1) | `0.5` |
| `--camera-index` | Webcam device index (webcam mode only) | `0` |

## 🧠 How It Works

1. Each frame is resized to 300×300 and converted into a **blob** (OpenCV's
   normalized input format for DNN models).
2. The blob is passed through the pre-trained SSD/ResNet-10 network.
3. The network outputs candidate face regions with confidence scores.
4. Detections below the confidence threshold are discarded.
5. Remaining boxes are drawn back onto the original frame at full resolution.

## 📌 Applications

- Surveillance & security systems
- Photo tagging / auto-cropping
- Attendance systems
- User authentication pipelines
- Pre-processing step for emotion/age/gender models

## 🔮 Possible Extensions

- Add face recognition (identify *who* the face belongs to) using `face_recognition` or `dlib`
- Combine with the Emotion Detection / Age & Gender Estimation projects from this internship track
- Deploy as a Flask/FastAPI web app with live browser webcam feed
- Export detections to CSV/JSON for analytics

## 🙌 Internship Submission Checklist

- [x] Project completed within the assigned timeframe
- [x] Source code uploaded to this GitHub repository
- [ ] Intern status shared on LinkedIn tagging **@Crixsoft Solution**
- [ ] Project completion post on LinkedIn with a video explanation + this repo link
- [ ] Submitted via the official Submission Form

## 📬 About Crixsoft Solution

- 🌐 [www.crixsoftsolution.com](https://www.crixsoftsolution.com)
- 📧 info@crixsoftsolution.com
- 💼 [LinkedIn – Crixsoft Solution](https://www.linkedin.com/company/crixsoft-solution)

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
