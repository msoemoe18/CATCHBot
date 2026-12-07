from pathlib import Path
import time

import cv2


# Save images inside the project dataset.
PROJECT_ROOT = Path(__file__).resolve().parent
SAVE_FOLDER = (
    PROJECT_ROOT
    / "data"
    / "h2tc_yolo"
    / "images"
    / "new_bottle"
)

SAVE_FOLDER.mkdir(parents=True, exist_ok=True)

# Capture every 6th frame.
# At approximately 60 FPS, this saves about 10 images per second.
CAPTURE_EVERY_N_FRAMES = 6

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    raise SystemExit("Could not open the webcam.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
camera.set(cv2.CAP_PROP_FPS, 60)

frame_number = 0
saved_images = 0
recording = False

print("Press S to start/stop capturing.")
print("Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read a camera frame.")
        break

    frame_number += 1

    if recording and frame_number % CAPTURE_EVERY_N_FRAMES == 0:
        filename = SAVE_FOLDER / f"bottle_{saved_images:04d}.png"

        cv2.imwrite(str(filename), frame)
        saved_images += 1

    status = "CAPTURING" if recording else "READY"

    cv2.putText(
        frame,
        f"{status} | Saved: {saved_images}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0) if recording else (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "S: start/stop   Q: quit",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow("Bottle Data Capture", frame)

    key = cv2.waitKey(1) & 0xFF

    if key in (ord("s"), ord("S")):
        recording = not recording

    elif key in (ord("q"), ord("Q"), 27):
        break

camera.release()
cv2.destroyAllWindows()

print(f"Saved {saved_images} images to:")
print(SAVE_FOLDER)
