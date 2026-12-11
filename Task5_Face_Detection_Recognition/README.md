# Task 5 – Face Detection and Recognition

Detects and recognizes faces in **images, video files or a live webcam**.

| Stage | Model |
|---|---|
| Detection (classic) | **Haar cascade** (`haarcascade_frontalface_default.xml`, ships with OpenCV) |
| Detection (deep learning) | **YuNet** CNN detector (OpenCV Model Zoo), also gives 5 facial landmarks |
| Recognition | **SFace** (trained with an ArcFace-style angular-margin loss) → 128-d embedding per face, matched by **cosine similarity** (threshold 0.363) |

## Setup
```
pip install -r requirements.txt
python download_models.py        # downloads YuNet + SFace ONNX models (~37 MB) into models/
```
Haar detection works without the download.

## 1. Face detection
```
python face_app.py detect --image photo.jpg                 # Haar cascade
python face_app.py detect --image photo.jpg --detector yunet # deep-learning detector
python face_app.py detect --webcam
python face_app.py detect --video clip.mp4
```
The annotated image is saved as `photo_detected_haar.jpg` (or `_yunet`).

## 2. Face recognition
1. Add photos of each person (1–10 clear, front-facing photos):
   ```
   known_faces/
       Harini/  img1.jpg  img2.jpg ...
       Priya/   a.jpg ...
   ```
   Or take them with your webcam: `python face_app.py capture --name Harini` (press SPACE to take a photo).
2. Build the face database:
   ```
   python face_app.py enroll
   ```
3. Recognize:
   ```
   python face_app.py recognize --image group.jpg
   python face_app.py recognize --webcam
   ```
   Known people get a green box with their name and similarity; others are labelled **Unknown** (red).

## How recognition works
1. YuNet finds the face and 5 landmarks (eyes, nose, mouth corners).
2. The face is aligned and cropped to 112×112 using the landmarks.
3. SFace maps it to a 128-d unit vector, so faces of the same person point in similar directions.
4. The vector is compared with every enrolled embedding. The best cosine similarity above 0.363 gives the name.

> Note: webcam windows need the regular `opencv-python` package. With `opencv-python-headless` the image mode still works (results are saved to a file) but no windows open.
