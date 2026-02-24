import cv2


def open_camera(index: int = 0):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try a different camera index.")
    return cap


def read_frame(cap):
    ok, frame = cap.read()
    if not ok:
        return None
    return frame


def release_camera(cap):
    try:
        cap.release()
    except Exception:
        pass
