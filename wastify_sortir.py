import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
from ultralytics import YOLO


# Isi dengan alamat IP Wemos Sortir yang terpasang pada jaringan yang sama.
# Ganti dengan alamat IPv4 Wemos dari Serial Monitor.
WEMOS_IP = "192.168.1.10"

CONFIDENCE = 0.45
STABLE_SECONDS = 1.0
HTTP_TIMEOUT_SECONDS = 10
COOLDOWN_SECONDS = 5.0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
DETECTION_INTERVAL_FRAMES = 3
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "runs" / "wastify_yolov8n" / "weights" / "best.pt"
ALLOWED_LABELS = {"logam", "paper", "plastic"}


def send_sorting_request(label):
    url = f"http://{WEMOS_IP}/servo?jenis={urllib.parse.quote(label)}"
    try:
        with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_SECONDS) as response:
            print(f"[WEMOS] {label}: HTTP {response.status}")
            return response.status == 200
    except Exception as error:
        print(f"[WEMOS] Gagal mengirim {label}: {error}")
        return False


def main():
    if WEMOS_IP == "192.168.1.XXX":
        print("[ERROR] Isi alamat WEMOS_IP di bagian atas wastify_sortir.py.")
        return

    if not MODEL_PATH.exists():
        print(f"[ERROR] Model tidak ditemukan: {MODEL_PATH}")
        return

    model = YOLO(str(MODEL_PATH))
    camera = cv2.VideoCapture(1)

    if not camera.isOpened():
        print("[ERROR] Kamera tidak dapat dibuka.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    stable_label = None
    stable_since = None
    sent_label = None
    last_successful_send = None
    frame_index = 0
    detected_results = []
    frame_area = CAMERA_WIDTH * CAMERA_HEIGHT

    print("[INFO] Demo sortir kamera aktif.")
    print("[INFO] Jendela ditutup dengan tombol q.")

    while True:
        success, frame = camera.read()
        if not success:
            print("[ERROR] Frame kamera tidak dapat dibaca.")
            break

        frame_height, frame_width = frame.shape[:2]
        frame_area = frame_height * frame_width
        detected_label = None
        detected_confidence = 0.0

        frame_index += 1
        if frame_index % DETECTION_INTERVAL_FRAMES == 1:
            detected_results = model(frame, conf=CONFIDENCE, verbose=False)

        for result in detected_results:
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                label = str(model.names[class_id]).lower()
                confidence = float(box.conf[0].item())

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                box_area = (x2 - x1) * (y2 - y1)
                area_ratio = box_area / frame_area

                if label not in ALLOWED_LABELS:
                    continue
                if area_ratio > 0.65:
                    continue
                if confidence > detected_confidence:
                    detected_label = label
                    detected_confidence = confidence

        if detected_label is None:
            stable_label = None
            stable_since = None
            sent_label = None
        elif detected_label != stable_label:
            stable_label = detected_label
            stable_since = time.monotonic()
            sent_label = None
        elif stable_since is not None:
            elapsed = time.monotonic() - stable_since
            now = time.monotonic()
            cooldown_expired = (
                last_successful_send is None
                or now - last_successful_send >= COOLDOWN_SECONDS
            )
            if cooldown_expired:
                sent_label = None
            if (
                elapsed >= STABLE_SECONDS
                and cooldown_expired
                and sent_label != detected_label
            ):
                sent_successfully = send_sorting_request(detected_label)
                if sent_successfully:
                    sent_label = detected_label
                    last_successful_send = now

        for result in detected_results:
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                label = str(model.names[class_id]).lower()
                confidence = float(box.conf[0].item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                if label not in ALLOWED_LABELS:
                    continue

                box_area = (x2 - x1) * (y2 - y1)
                if box_area / frame_area > 0.65:
                    continue

                color = {
                    "logam": (0, 255, 255),
                    "paper": (255, 191, 0),
                    "plastic": (0, 255, 0),
                }[label]

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                text = f"{label.capitalize()} {confidence * 100:.1f}%"
                (text_width, text_height), _ = cv2.getTextSize(
                    text,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    2,
                )
                cv2.rectangle(
                    frame,
                    (x1, y1 - text_height - 10),
                    (x1 + text_width, y1),
                    color,
                    -1,
                )
                cv2.putText(
                    frame,
                    text,
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 0),
                    2,
                )

        cv2.imshow("Wastify Sortir Kamera", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
