from ultralytics import YOLO
import cv2
import time
import os

from datetime import datetime
from collections import defaultdict, deque

os.environ["YOLO_VERBOSE"] = "False"

MODEL_PATH = "../models/ppe.pt"
VIDEO_PATH = "../videos/hardtest.mp4"

CONF_THRESHOLD = 0.4
IOU_THRESHOLD = 0.05

HISTORY_SIZE = 20
OK_RATIO = 0.6
BAD_RATIO = 0.10

FRAME_SKIP = 1
IMG_SIZE = 1080

SAVE_COOLDOWN = 2
VIOLATION_CONFIRMATION_TIME = 2

CAMERA_NAME = "CAMERA 01"

model = YOLO(MODEL_PATH)

model.to("cuda")
model.half()

names = model.names

history = defaultdict(lambda: deque(maxlen=HISTORY_SIZE))
violation_start_times = {}

last_save_time = 0
latest_evidence_path = None

event_history = []


def iou(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    inter = max(0, x2 - x1) * max(0, y2 - y1)

    if inter == 0:
        return 0

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    return inter / (area_a + area_b - inter)


def get_class_id(keyword):
    for k, v in names.items():
        if keyword in v.lower():
            return k
    return None


def create_evidence_path():
    now = datetime.now()

    date_folder = now.strftime("%Y-%m-%d")
    filename = now.strftime("%H-%M-%S.jpg")

    directory = os.path.join("../evidences", date_folder)

    os.makedirs(directory, exist_ok=True)

    return os.path.join(directory, filename)


def register_event(image_path):
    event = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "event": "NO HELMET",
        "camera": CAMERA_NAME,
        "image": image_path
    }

    event_history.insert(0, event)

    if len(event_history) > 20:
        event_history.pop()


def save_evidence(frame):
    global latest_evidence_path

    path = create_evidence_path()

    cv2.imwrite(path, frame)

    latest_evidence_path = path

    register_event(path)

    print(f"[EVENT] NO HELMET DETECTED")
    print(f"[SAVED] {path}")


PERSON_CLASS = get_class_id("human")
HELMET_CLASS = get_class_id("helmet")


def process_frame(frame, current_time):
    global last_save_time

    results = model.predict(
        frame,
        verbose=False,
        conf=CONF_THRESHOLD,
        imgsz=IMG_SIZE
    )[0]

    persons = []
    helmets = []

    for box in results.boxes:

        cls = int(box.cls[0])
        conf = float(box.conf[0])

        if conf < CONF_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if cls == PERSON_CLASS:
            persons.append((x1, y1, x2, y2))

        elif cls == HELMET_CLASS:
            helmets.append((x1, y1, x2, y2))

    violations = 0

    for px1, py1, px2, py2 in persons:

        person_id = f"{(px1 + px2) // 2}_{(py1 + py2) // 2}"

        head_y2 = py1 + int((py2 - py1) * 0.25)

        helmet_detected = False

        for hx1, hy1, hx2, hy2 in helmets:

            overlap = iou(
                px1,
                py1,
                px2,
                head_y2,
                hx1,
                hy1,
                hx2,
                hy2
            )

            if overlap > IOU_THRESHOLD:
                helmet_detected = True
                break

        history[person_id].append(helmet_detected)

        ratio = sum(history[person_id]) / len(history[person_id])

        if ratio >= OK_RATIO:

            state = "PPE OK"
            color = (0, 200, 0)

            if person_id in violation_start_times:
                del violation_start_times[person_id]

        elif ratio <= BAD_RATIO:

            state = "NO HELMET"
            color = (0, 0, 255)

            violations += 1

            if person_id not in violation_start_times:
                violation_start_times[person_id] = current_time

            violation_duration = (
                current_time - violation_start_times[person_id]
            )

            if (
                violation_duration >= VIOLATION_CONFIRMATION_TIME
                and current_time - last_save_time >= SAVE_COOLDOWN
            ):
                save_evidence(frame)
                last_save_time = current_time

        else:

            state = "ANALYZING"
            color = (0, 255, 255)

        # BOUNDING BOX
        cv2.rectangle(
            frame,
            (px1, py1),
            (px2, py2),
            color,
            2
        )

        # LABEL BACKGROUND
        (label_width, label_height), _ = cv2.getTextSize(
            state,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            2
        )

        cv2.rectangle(
            frame,
            (px1, py1 - 35),
            (px1 + label_width + 10, py1),
            color,
            -1
        )

        # LABEL TEXT
        cv2.putText(
            frame,
            state,
            (px1 + 5, py1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    # TOP OVERLAY
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (frame.shape[1], 80),
        (30, 30, 30),
        -1
    )

    frame = cv2.addWeighted(
        overlay,
        0.6,
        frame,
        0.4,
        0
    )

    status_text = (
        "ALERT"
        if violations > 0
        else "SAFE"
    )

    status_color = (
        (0, 0, 255)
        if violations > 0
        else (0, 255, 0)
    )

    cv2.putText(
        frame,
        "PPE MONITORING SYSTEM",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    return frame, violations, status_text, status_color


if __name__ == "__main__":

    _VIDEO_PATH = "../videos/nohelment2.mp4"

    cap = cv2.VideoCapture(_VIDEO_PATH)

    cv2.namedWindow("PPE", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("PPE", 1280, 720)

    prev_time = time.time()
    frame_count = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        if frame_count % FRAME_SKIP != 0:
            continue

        current_time = time.time()

        fps_display = 1 / (current_time - prev_time)
        prev_time = current_time

        frame, violations, status_text, status_color = process_frame(
            frame, current_time
        )

        cv2.putText(
            frame,
            f"FPS: {fps_display:.1f}",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"VIOLATIONS: {violations}",
            (220, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"STATUS: {status_text}",
            (500, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2
        )

        cv2.imshow("PPE", frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()