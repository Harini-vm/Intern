"""
Task 5 - Face Detection and Recognition
=======================================
Detection:   Haar cascade (classic, built into OpenCV)  or  YuNet (deep learning CNN).
Recognition: SFace embeddings (ArcFace-style, 128-d) + cosine similarity
             against a database of known people.

Commands:
    python face_app.py detect    --image photo.jpg [--detector haar|yunet]
    python face_app.py detect    --webcam
    python face_app.py enroll    [--faces known_faces]          # build face_db.npz
    python face_app.py recognize --image group.jpg
    python face_app.py recognize --video clip.mp4 | --webcam
    python face_app.py capture   --name Harini                  # save webcam photos of a person

Known faces layout:
    known_faces/<person name>/*.jpg     (1-10 clear photos per person)
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
YUNET_PATH = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")
DB_PATH = os.path.join(HERE, "face_db.npz")
COSINE_THRESHOLD = 0.363  # recommended threshold for SFace


def _require(path):
    if not os.path.exists(path):
        sys.exit(f"Model not found: {path}\nRun:  python download_models.py")


# ---------------------------------------------------------------------------
# Detectors - both return a list of (x, y, w, h, score, landmarks_or_None)
# ---------------------------------------------------------------------------
class HaarDetector:
    def __init__(self):
        path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError("Could not load Haar cascade")

    def detect(self, img):
        gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        return [(int(x), int(y), int(w), int(h), 1.0, None) for (x, y, w, h) in faces]


class YuNetDetector:
    def __init__(self, score_threshold=0.8):
        _require(YUNET_PATH)
        self.model = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), score_threshold, 0.3, 5000)

    def detect_raw(self, img):
        h, w = img.shape[:2]
        self.model.setInputSize((w, h))
        _, faces = self.model.detect(img)
        return faces if faces is not None else np.empty((0, 15), np.float32)

    def detect(self, img):
        return [(int(f[0]), int(f[1]), int(f[2]), int(f[3]), float(f[14]), f[4:14].reshape(5, 2))
                for f in self.detect_raw(img)]


# ---------------------------------------------------------------------------
# Recognizer
# ---------------------------------------------------------------------------
class FaceRecognizer:
    def __init__(self):
        _require(SFACE_PATH)
        self.detector = YuNetDetector()
        self.model = cv2.FaceRecognizerSF.create(SFACE_PATH, "")
        self.names, self.embeddings = [], np.empty((0, 128), np.float32)

    def embed(self, img, face_row):
        aligned = self.model.alignCrop(img, face_row)            # landmark-based alignment, 112x112
        feat = self.model.feature(aligned).flatten()
        return feat / np.linalg.norm(feat)

    # ---- database -----------------------------------------------------
    def enroll(self, faces_dir):
        names, embs = [], []
        for person in sorted(os.listdir(faces_dir)):
            pdir = os.path.join(faces_dir, person)
            if not os.path.isdir(pdir):
                continue
            files = [f for ext in ("jpg", "jpeg", "png", "bmp") for f in glob.glob(os.path.join(pdir, f"*.{ext}"))]
            count = 0
            for f in files:
                img = cv2.imread(f)
                if img is None:
                    continue
                faces = self.detector.detect_raw(img)
                if len(faces) == 0:
                    print(f"  [skip] no face found in {f}")
                    continue
                biggest = max(faces, key=lambda r: r[2] * r[3])   # use the largest face in the photo
                names.append(person)
                embs.append(self.embed(img, biggest))
                count += 1
            print(f"  {person}: {count} face(s) enrolled")
        if not embs:
            sys.exit("No faces enrolled. Put photos in known_faces/<name>/")
        np.savez(DB_PATH, names=np.array(names), embeddings=np.array(embs, np.float32))
        print(f"Saved database with {len(set(names))} people ({len(embs)} embeddings) -> {DB_PATH}")

    def load_db(self):
        if not os.path.exists(DB_PATH):
            sys.exit("No face database. Run:  python face_app.py enroll")
        data = np.load(DB_PATH)
        self.names, self.embeddings = list(data["names"]), data["embeddings"]

    def identify(self, emb):
        """Return (name, similarity). Each person's score = best match over their photos."""
        sims = self.embeddings @ emb
        best = {}
        for n, s in zip(self.names, sims):
            best[n] = max(best.get(n, -1.0), float(s))
        name, score = max(best.items(), key=lambda kv: kv[1])
        return (name if score >= COSINE_THRESHOLD else "Unknown"), score

    def recognize(self, img):
        results = []
        for row in self.detector.detect_raw(img):
            name, score = self.identify(self.embed(img, row))
            x, y, w, h = row[:4].astype(int)
            results.append((x, y, w, h, name, score))
        return results


# ---------------------------------------------------------------------------
# Drawing + I/O helpers
# ---------------------------------------------------------------------------
def draw_detections(img, faces):
    for x, y, w, h, score, lm in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        if lm is not None:
            for px, py in lm.astype(int):
                cv2.circle(img, (px, py), 2, (0, 0, 255), -1)
            cv2.putText(img, f"{score:.2f}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(img, f"Faces: {len(faces)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    return img


def draw_recognitions(img, results):
    for x, y, w, h, name, score in results:
        color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        label = f"{name} ({score:.2f})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x, y - th - 10), (x + tw + 6, y), color, -1)
        cv2.putText(img, label, (x + 3, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def process_image(path, fn, out_suffix):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Cannot read image: {path}")
    img = fn(img)
    out = os.path.splitext(path)[0] + out_suffix + ".jpg"
    cv2.imwrite(out, img)
    print(f"Saved result -> {out}")
    try:
        cv2.imshow("Result (press any key)", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error:
        pass  # headless OpenCV: no window, file is still saved


def process_stream(source, fn):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Cannot open video source: {source}")
    print("Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("Face App", fn(frame))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def capture_person(name, faces_dir, count=10):
    """Save `count` webcam snapshots of a person (press SPACE to take a photo)."""
    pdir = os.path.join(faces_dir, name)
    os.makedirs(pdir, exist_ok=True)
    detector = HaarDetector()
    cap = cv2.VideoCapture(0)
    taken = 0
    print("Press SPACE to capture, 'q' to stop.")
    while taken < count:
        ok, frame = cap.read()
        if not ok:
            break
        view = draw_detections(frame.copy(), detector.detect(frame))
        cv2.putText(view, f"{taken}/{count}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imshow("Capture", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            cv2.imwrite(os.path.join(pdir, f"{name}_{taken:02d}.jpg"), frame)
            taken += 1
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {taken} photos to {pdir}. Now run:  python face_app.py enroll")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Face detection and recognition")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for cmd in ("detect", "recognize"):
        p = sub.add_parser(cmd)
        src = p.add_mutually_exclusive_group(required=True)
        src.add_argument("--image")
        src.add_argument("--video")
        src.add_argument("--webcam", action="store_true")
        if cmd == "detect":
            p.add_argument("--detector", choices=["haar", "yunet"], default="haar")

    p = sub.add_parser("enroll")
    p.add_argument("--faces", default=os.path.join(HERE, "known_faces"))
    p = sub.add_parser("capture")
    p.add_argument("--name", required=True)
    p.add_argument("--faces", default=os.path.join(HERE, "known_faces"))
    p.add_argument("--count", type=int, default=10)
    args = ap.parse_args()

    if args.cmd == "detect":
        det = HaarDetector() if args.detector == "haar" else YuNetDetector()
        fn = lambda img: draw_detections(img, det.detect(img))
        suffix = f"_detected_{args.detector}"
    elif args.cmd == "recognize":
        rec = FaceRecognizer()
        rec.load_db()
        fn = lambda img: draw_recognitions(img, rec.recognize(img))
        suffix = "_recognized"
    elif args.cmd == "enroll":
        FaceRecognizer().enroll(args.faces)
        return
    else:
        capture_person(args.name, args.faces, args.count)
        return

    if args.image:
        process_image(args.image, fn, suffix)
    else:
        process_stream(0 if args.webcam else args.video, fn)


if __name__ == "__main__":
    main()
