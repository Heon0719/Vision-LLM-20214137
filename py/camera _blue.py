# TODO: 배운 기술(이미지 전처리, 특징 추출)을 활용하여 실시간으로 객체를 검출
import cv2
import numpy as np

# 파랑 LAB lower/upper range
blue_lower = np.array([20, 120, 0], dtype=np.uint8)
blue_upper = np.array([230, 210, 115], dtype=np.uint8)

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

    # TODO: 카메라 180도 전환
    frame = cv2.rotate(frame, cv2.ROTATE_180)

    # 카메라 영상 좌우 반전
    frame = cv2.flip(frame, 1)

    # TODO: 각 프레임 이미지를 전처리
    frame_blur = cv2.GaussianBlur(frame, (7, 7), 0)
    frame_lab = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2LAB)

    # TODO: Color Segmentation으로 Binary Mask 생성
    mask = cv2.inRange(frame_lab, blue_lower, blue_upper)

    # TODO: Morphological Operation을 적용하여 객체 영역 추출
    mask_opened = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel, iterations=2
    )

    mask_closed = cv2.morphologyEx(
        mask_opened, cv2.MORPH_CLOSE, kernel, iterations=3
    )

    contours, _ = cv2.findContours(
        mask_closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # TODO: 객체의 중심과 반지름을 구해 프레임 위에 overlay
    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)

        (x, y), radius = cv2.minEnclosingCircle(largest_contour)

        center = (int(x), int(y))
        radius = int(radius)

        if radius > 10:
            # 초록색 외곽선
            cv2.drawContours(
                frame, [largest_contour], -1, (0, 255, 0), 2
            )

            # 초록색 최소 외접원
            cv2.circle(frame, center, radius, (0, 255, 0), 2)

            # 빨간색 중심점
            cv2.circle(frame, center, 5, (0, 0, 255), -1)

    cv2.imshow("Real-time Object Detection", frame)
    cv2.imshow("Binary Mask", mask_closed)

    # q를 누르면 종료
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()