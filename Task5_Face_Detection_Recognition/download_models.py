"""
Downloads the two pre-trained ONNX models from the official OpenCV Model Zoo:
  - YuNet  : deep-learning face detector (gives 5 facial landmarks)       ~0.3 MB
  - SFace  : face recognition model trained with an ArcFace-style loss    ~37 MB

Run once:  python download_models.py
"""

import os
import urllib.request

MODELS = {
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for name, url in MODELS.items():
        path = os.path.join(MODEL_DIR, name)
        if os.path.exists(path) and os.path.getsize(path) > 100_000:
            print(f"[ok] {name} already present")
            continue
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(url, path)
        print(f"  saved {os.path.getsize(path) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
