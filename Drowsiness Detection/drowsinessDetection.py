import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math

# Eye landmark indices for both eyes from MediaPipe's Face Mesh
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


# Helper function to find midpoint
def midpoint(x1, y1, x2, y2):
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


# Function to calculate blinking ratio
def get_blinking_ratio(eye_points, landmarks, image_w, image_h):
    p1 = landmarks[eye_points[0]]
    p2 = landmarks[eye_points[3]]
    p3 = landmarks[eye_points[1]]
    p4 = landmarks[eye_points[2]]
    p5 = landmarks[eye_points[5]]
    p6 = landmarks[eye_points[4]]

    left_point = int(p1.x * image_w), int(p1.y * image_h)
    right_point = int(p2.x * image_w), int(p2.y * image_h)
    top_center = midpoint(int(p3.x * image_w), int(p3.y * image_h), int(p4.x * image_w), int(p4.y * image_h))
    bottom_center = midpoint(int(p5.x * image_w), int(p5.y * image_h), int(p6.x * image_w), int(p6.y * image_h))

    hor_line_length = math.hypot(right_point[0] - left_point[0], right_point[1] - left_point[1])
    ver_line_length = math.hypot(top_center[0] - bottom_center[0], top_center[1] - bottom_center[1])

    ratio = hor_line_length / ver_line_length if ver_line_length != 0 else 0
    return ratio


# Configure Modern MediaPipe Tasks Framework for Face Landmarker
base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.FaceLandmarker.create_from_options(options)

# Video capture initialization
cap = cv2.VideoCapture(0)
MAX_THRESH = 20
count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera frame not readable. Skipping...")
        continue

    h, w, _ = frame.shape

    # Format frame configuration for standard Tasks intake structures
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    # Calculate required video parsing execution timestamps
    timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
    if timestamp_ms == 0:
        timestamp_ms = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)

    # Process frame through the updated engine
    detection_result = detector.detect_for_video(mp_image, timestamp_ms)

    if detection_result.face_landmarks:
        for face_landmarks in detection_result.face_landmarks:

            # Draw tiny circles over the eye mesh coordinates for visual confirmation
            for idx in LEFT_EYE + RIGHT_EYE:
                lm = face_landmarks[idx]
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 2, (255, 255, 0), cv2.FILLED)

            # Analyze structural blink metrics
            left_eye_ratio = get_blinking_ratio(LEFT_EYE, face_landmarks, w, h)
            right_eye_ratio = get_blinking_ratio(RIGHT_EYE, face_landmarks, w, h)
            blinking_ratio = (left_eye_ratio + right_eye_ratio) / 2

            # Evaluate state threshold calculations
            if blinking_ratio > 5.0:
                cv2.putText(frame, "Blinking", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                count += 1
                if count >= MAX_THRESH:
                    cv2.putText(frame, "Drowsiness Detected", (30, 450), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            else:
                count = 0

    cv2.imshow("Blink & Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()