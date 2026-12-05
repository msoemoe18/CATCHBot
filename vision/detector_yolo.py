import time
from pathlib import Path

import cv2
from ultralytics import YOLO


# Find the main CATCHBot folder automatically.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Custom model trained with the H2TC bottle dataset.
CUSTOM_MODEL_PATH = PROJECT_ROOT / "models" / "catchbot_bottle.pt"

# Standard YOLO model used as a fallback.
DEFAULT_MODEL_PATH = PROJECT_ROOT / "yolo11n.pt"

# Prefer the custom-trained model when available.
MODEL_PATH = str(
    CUSTOM_MODEL_PATH
    if CUSTOM_MODEL_PATH.exists()
    else DEFAULT_MODEL_PATH
)

# Only detect the class used in your dataset.
TARGET_CLASSES = {"bottle"}

# Lower value allows more detections but may create false positives.
MIN_CONFIDENCE = 0.10


class YoloDetector:
    """
    YOLO detector used by the CATCHBot dashboard.

    Returns:
        (center_x, center_y, radius)
    """

    def __init__(
        self,
        model_path=MODEL_PATH,
        targets=TARGET_CLASSES,
        conf=MIN_CONFIDENCE
    ):
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"YOLO model was not found:\n{model_path}"
            )

        print(f"Loading YOLO model: {model_path}")

        self.model = YOLO(model_path)

        print("YOLO model loaded successfully.")

        self.class_ids = [
            class_id
            for class_id, class_name in self.model.names.items()
            if class_name in targets
        ]

        if not self.class_ids:
            raise ValueError(
                f"None of the target classes {targets} "
                f"were found in the model.\n"
                f"Available classes: {self.model.names}"
            )

        self.conf = conf
        self.last_label = None
        self.last_confidence = 0.0

    def detect(self, frame):
        """
        Detect the highest-confidence bottle in a frame.

        Returns:
            None if no bottle is detected.

            Otherwise:
            (center_x, center_y, radius)
        """

        result = self.model(
            frame,
            classes=self.class_ids,
            conf=self.conf,
            verbose=False
        )[0]

        if len(result.boxes) == 0:
            return None

        best_index = int(result.boxes.conf.argmax())
        best_box = result.boxes[best_index]

        x1, y1, x2, y2 = best_box.xyxy[0].tolist()

        self.last_label = self.model.names[
            int(best_box.cls)
        ]

        self.last_confidence = float(
            best_box.conf.item()
        )

        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        radius = int(
            max(x2 - x1, y2 - y1) / 2
        )

        return center_x, center_y, radius


if __name__ == "__main__":
    detector = YoloDetector()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise SystemExit(
            "Could not open the camera."
        )

    previous_time = time.perf_counter()

    while True:
        success, frame = camera.read()

        if not success:
            break

        current_time = time.perf_counter()
        fps = 1.0 / max(
            current_time - previous_time,
            1e-6
        )
        previous_time = current_time

        detection = detector.detect(frame)

        if detection is not None:
            x, y, radius = detection

            cv2.circle(
                frame,
                (x, y),
                radius,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"{detector.last_label} "
                f"{detector.last_confidence:.0%}",
                (x - 60, y - radius - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "CATCHBot Custom YOLO Detector",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break

    camera.release()
    cv2.destroyAllWindows()