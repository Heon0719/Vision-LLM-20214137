import cv2
import numpy as np
import mediapipe as mp
import subprocess
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


base_option = python.BaseOptions(
    model_asset_path="src/models/MediaPipe/hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_option,
    num_hands=1
)

hand_detector = vision.HandLandmarker.create_from_options(options)

connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

finger_tips = (4, 8, 12, 16, 20)

min_distance = 20
max_distance = 200

volume = 0
previous_volume = -1
last_update = 0

smoothed_distance = None
alpha = 0.15


deadband = 8
previous_distance = None

display_volume = 0
bar_alpha = 0.12

update_interval = 0.3

pipeline = (
    "nvarguscamerasrc sensor-id=0 sensor-mode=2 ! "
    "video/x-raw(memory:NVMM), width=1920, height=1080, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, width=1280, height=720, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

try:
    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 0)
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = hand_detector.detect(mp_image)

        if not result.hand_landmarks:
            smoothed_distance = None
            previous_distance = None

        for hand in result.hand_landmarks:

            points = [
                (int(p.x * w), int(p.y * h))
                for p in hand
            ]

            for c in connections:
                cv2.line(
                    frame,
                    points[c.start],
                    points[c.end],
                    (0, 255, 0),
                    2
                )

            for i, point in enumerate(points):
                color = (0, 0, 255) if i in finger_tips else (255, 0, 0)

                cv2.circle(
                    frame,
                    point,
                    6 if i in finger_tips else 4,
                    color,
                    -1
                )

            thumb = points[4]
            index = points[8]

            distance = np.linalg.norm(
                np.array(thumb) - np.array(index)
            )

            if smoothed_distance is None:
                smoothed_distance = distance

            else:
                smoothed_distance = (
                    (1 - alpha) * smoothed_distance
                    + alpha * distance
                )

            cv2.line(frame, thumb, index, (255, 0, 255), 3)
            cv2.circle(frame, thumb, 10, (255, 0, 255), -1)
            cv2.circle(frame, index, 10, (255, 0, 255), -1)

            center = (
                (thumb[0] + index[0]) // 2,
                (thumb[1] + index[1]) // 2
            )

            cv2.circle(frame, center, 8, (0, 255, 255), -1)

            if (
                previous_distance is None
                or abs(smoothed_distance - previous_distance)
                >= deadband
            ):
                previous_distance = smoothed_distance

            target_volume = np.interp(
                previous_distance,
                [min_distance, max_distance],
                [0, 100]
            )

            target_volume = int(round(target_volume / 5) * 5)

            if (
                target_volume != previous_volume
                and time.monotonic() - last_update >= update_interval
            ):

                command_result = subprocess.run(
                    ["pactl", "set-sink-volume",
                     "@DEFAULT_SINK@", f"{target_volume}%"]
                )

                if command_result.returncode == 0:
                    volume = target_volume
                    previous_volume = volume

                last_update = time.monotonic()

            cv2.putText(
                frame,
                f"Distance: {int(smoothed_distance)} px",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

        display_volume = (
            (1 - bar_alpha) * display_volume
            + bar_alpha * volume
        )
        if abs(display_volume - volume) < 0.1:
            display_volume = volume

        volume_bar = int(np.interp(
            display_volume,
            [0, 100],
            [400, 150]
        ))

        cv2.rectangle(
            frame,
            (50, 150),
            (85, 400),
            (255, 255, 255),
            3
        )

        if display_volume > 0:
            cv2.rectangle(
                frame,
                (50, volume_bar),
                (85, 400),
                (0, 255, 0),
                -1
            )

        cv2.putText(
            frame,
            f"Volume: {volume}%",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.imshow("Hand Gesture Volume Control", frame)
        cv2.waitKey(1)

except KeyboardInterrupt:
    pass

finally:
    hand_detector.close()
    cap.release()
    cv2.destroyAllWindows()