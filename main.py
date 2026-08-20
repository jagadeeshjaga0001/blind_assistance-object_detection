
import time
import sys

import cv2
from ultralytics import YOLO

import config
from audio_feedback import AudioFeedback
from spatial import describe_detection, build_sentence


# Box colors (BGR) by distance category, for the sighted-caregiver view.
DISTANCE_COLORS = {
    "very close": (0, 0, 255),   # red
    "close": (0, 140, 255),      # orange
    "nearby": (0, 255, 255),     # yellow
    "far": (0, 255, 0),          # green
}


def load_model() -> YOLO:
    print(f"[Setup] Loading YOLO model '{config.MODEL_PATH}' ...")
    model = YOLO(config.MODEL_PATH)
    print("[Setup] Model loaded.")
    return model


def open_camera() -> cv2.VideoCapture:
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {config.CAMERA_INDEX}. "
            "Check that a webcam is connected and not in use by another app."
        )
    return cap


def draw_zone_guides(frame, width, height):
    left_x = int(width * config.LEFT_ZONE_RATIO)
    right_x = int(width * config.RIGHT_ZONE_RATIO)
    cv2.line(frame, (left_x, 0), (left_x, height), (80, 80, 80), 1)
    cv2.line(frame, (right_x, 0), (right_x, height), (80, 80, 80), 1)


def draw_detection(frame, xyxy, detection: dict):
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    color = DISTANCE_COLORS.get(detection["distance"], (255, 255, 255))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label_text = f"{detection['label']} | {detection['position']} | {detection['distance']}"
    cv2.putText(
        frame, label_text, (x1, max(0, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA,
    )


def process_frame(model, frame, audio: AudioFeedback):
    height, width = frame.shape[:2]
    results = model.predict(
        source=frame,
        conf=config.CONFIDENCE_THRESHOLD,
        iou=config.IOU_THRESHOLD,
        verbose=False,
    )

    detections = []
    result = results[0]
    names = result.names

    for box in result.boxes:
        cls_id = int(box.cls[0])
        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]

        if config.ANNOUNCE_CLASSES is not None and label not in config.ANNOUNCE_CLASSES:
            continue

        xyxy = box.xyxy[0].tolist()
        detection = describe_detection(label, xyxy, width, height)
        detections.append((xyxy, detection))

    # Prioritize the largest / closest objects first so the most urgent
    # information is spoken before less important background objects.
    detections.sort(key=lambda item: item[1]["area_ratio"], reverse=True)

    announced = 0
    for xyxy, detection in detections:
        if config.SHOW_VIDEO_WINDOW:
            draw_detection(frame, xyxy, detection)

        if announced < config.MAX_ANNOUNCEMENTS_PER_FRAME:
            sentence = build_sentence(detection)
            audio.announce(detection, sentence)
            announced += 1

    if config.SHOW_VIDEO_WINDOW and config.DRAW_ZONES:
        draw_zone_guides(frame, width, height)

    return frame


def main():
    model = load_model()
    audio = AudioFeedback()

    try:
        cap = open_camera()
    except RuntimeError as exc:
        print(f"[Error] {exc}")
        sys.exit(1)

    print("[Run] Starting detection loop. Press 'q' (in video window) or Ctrl+C to stop.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[Warning] Failed to read frame from camera. Retrying...")
                time.sleep(0.1)
                continue

            if config.FLIP_FRAME:
                frame = cv2.flip(frame, 1)

            frame = process_frame(model, frame, audio)

            if config.SHOW_VIDEO_WINDOW:
                cv2.imshow(config.WINDOW_NAME, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\n[Run] Interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        audio.stop()
        print("[Run] Shutdown complete.")


if __name__ == "__main__":
    main()