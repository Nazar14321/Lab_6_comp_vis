from ultralytics import YOLO
import cv2

MODEL_PATH = "yolov8n.pt"
VIDEO_PATH = "video_persons.mp4"

CONF_THRESHOLD = 0.4
IMG_SIZE = 640

FOCUS_CLASSES = {
    "person",
    "car",
    "truck",
    "bus",
    "motorbike",
    "bicycle",
}

def to_bgr(frame):
    if len(frame.shape) == 2 or frame.shape[2] == 1:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame


def draw_detection(img, xyxy, label, conf):
    x1, y1, x2, y2 = map(int, xyxy)

    text = f"{label} {conf:.2f}"

    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)

    (tw, th), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    )
    cv2.rectangle(
        img,
        (x1, y1 - th - baseline - 4),
        (x1 + tw + 4, y1),
        (0, 220, 0),
        thickness=-1,
    )
    cv2.putText(
        img,
        text,
        (x1 + 2, y1 - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

def main():
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = to_bgr(frame)

        result = model(
            frame,
            imgsz=IMG_SIZE,
            conf=CONF_THRESHOLD
        )[0]

        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]

            if label not in FOCUS_CLASSES:
                continue

            draw_detection(frame, box.xyxy[0], label, conf)

        cv2.imshow("Video analyze", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()