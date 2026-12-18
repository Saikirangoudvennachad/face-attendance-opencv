from pathlib import Path
import cv2
import numpy as np

DATA_DIR = Path("data")
FACES_DIR = DATA_DIR / "faces"
MODELS_DIR = DATA_DIR / "models"
MODEL_PATH = MODELS_DIR / "lbph_model.yml"

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# LBPH distance at or below which a face is accepted (lower = stricter).
# Chosen with src/evaluate.py: at the old value of 65, 70-86% of faces of
# people who were never enrolled were accepted; at 45 that drops to 0-0.2%.
# See README "Accuracy" before changing it.
CONFIDENCE_THRESHOLD = 45.0


def ensure_dirs():
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def _face_cascade():
    cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if cascade.empty():
        raise RuntimeError("Could not load Haar cascade for face detection.")
    return cascade


def detect_faces(gray_frame):
    cascade = _face_cascade()
    faces = cascade.detectMultiScale(
        gray_frame,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80),
    )
    return faces


def _user_face_dir(user_id: int) -> Path:
    return FACES_DIR / str(user_id)


def save_face_samples(user_id: int, frames, max_samples: int = 25):
    """
    frames: iterable of BGR frames from cv2
    Saves cropped grayscale face images for the given user_id.
    """
    ensure_dirs()
    user_dir = _user_face_dir(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for frame in frames:
        if saved >= max_samples:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)

        # choose the largest detected face
        if len(faces) == 0:
            continue

        x, y, w, h = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
        face = gray[y:y + h, x:x + w]

        # normalize face size
        face = cv2.resize(face, (200, 200))

        out_path = user_dir / f"{saved:03d}.png"
        cv2.imwrite(str(out_path), face)
        saved += 1

    return saved


def _load_training_data():
    ensure_dirs()
    images = []
    labels = []

    for user_dir in FACES_DIR.iterdir():
        if not user_dir.is_dir():
            continue
        try:
            user_id = int(user_dir.name)
        except ValueError:
            continue

        for img_path in user_dir.glob("*.png"):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            images.append(img)
            labels.append(user_id)

    return images, np.array(labels, dtype=np.int32)


def train_model():
    """
    Trains LBPH model from saved face samples and writes it to data/models/.
    """
    ensure_dirs()
    images, labels = _load_training_data()
    if len(images) < 10:
        raise ValueError("Not enough face samples to train. Enroll at least one user with multiple samples.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, labels)
    recognizer.write(str(MODEL_PATH))
    return str(MODEL_PATH)


def load_model():
    ensure_dirs()
    if not MODEL_PATH.exists():
        return None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))
    return recognizer


def predict_user_id(recognizer, frame, confidence_threshold: float = CONFIDENCE_THRESHOLD):
    """
    Returns (user_id or None, confidence, face_box)
    Lower confidence is better for LBPH.
    """
    if recognizer is None:
        return None, None, None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(gray)
    if len(faces) == 0:
        return None, None, None

    x, y, w, h = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
    face = gray[y:y + h, x:x + w]
    face = cv2.resize(face, (200, 200))

    user_id, conf = recognizer.predict(face)
    if conf <= confidence_threshold:
        return int(user_id), float(conf), (x, y, w, h)

    return None, float(conf), (x, y, w, h)