
import cv2
import numpy as np
import mediapipe as mp
import winsound
import threading
import time

# ==========================================
# 1. INITIALIZE MEDIAPIPE
# ==========================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


# ==========================================
# 2. PROJECT SETTINGS
# ==========================================

EAR_THRESHOLD = 0.20

EAR_SMOOTHING_FRAMES = 5

FRAME_LIMIT = 15
DROWSINESS_FRAMES = 45

CALIBRATION_SECONDS = 10

closed_frames = 0
alert_triggered = False

ear_history = []

# Calibration variables
calibration_start = time.time()
calibration_complete = False

open_eye_readings = []
calibrated_open_ear = None

# Sound alert variables
alert_lock = threading.Lock()
alert_playing = False


# ==========================================
# 3. CALCULATE EAR
# ==========================================

def calculate_ear(eye_points):

    A = np.linalg.norm(
        eye_points[1] - eye_points[5]
    )

    B = np.linalg.norm(
        eye_points[2] - eye_points[4]
    )

    C = np.linalg.norm(
        eye_points[0] - eye_points[3]
    )

    if C == 0:
        return 0.0

    return (A + B) / (2.0 * C)


# ==========================================
# 4. SOUND ALERT
# ==========================================

def play_alert():

    global alert_playing

    with alert_lock:

        if alert_playing:
            return

        alert_playing = True

    try:

        winsound.Beep(1000, 500)

    finally:

        with alert_lock:
            alert_playing = False


# ==========================================
# 5. OPEN WEBCAM
# ==========================================

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():

    print("Camera could not be opened!")

    face_mesh.close()

    raise SystemExit


WINDOW_NAME = "DRIVER DROWSINESS DETECTION"

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    WINDOW_NAME,
    1000,
    650
)


# ==========================================
# 6. MAIN PROGRAM
# ==========================================

try:

    while True:

        success, frame = camera.read()

        if not success:

            print("Camera error!")
            break

        height, width, _ = frame.shape

        # Dashboard header
        cv2.rectangle(
            frame,
            (0, 0),
            (width, 60),
            (35, 35, 35),
            -1
        )

        cv2.putText(
            frame,
            "DRIVER DROWSINESS DETECTION SYSTEM",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Detect face landmarks
        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:

            face_landmarks = results.multi_face_landmarks[0]

            # ==================================
            # 7. GET EYE COORDINATES
            # ==================================

            left_points = np.array([
                [
                    face_landmarks.landmark[i].x * width,
                    face_landmarks.landmark[i].y * height
                ]
                for i in LEFT_EYE
            ])

            right_points = np.array([
                [
                    face_landmarks.landmark[i].x * width,
                    face_landmarks.landmark[i].y * height
                ]
                for i in RIGHT_EYE
            ])

            # ==================================
            # 8. CALCULATE EAR
            # ==================================

            left_ear = calculate_ear(left_points)

            right_ear = calculate_ear(right_points)

            average_ear = (
                left_ear + right_ear
            ) / 2.0

            # ==================================
            # 9. EAR SMOOTHING
            # ==================================

            ear_history.append(average_ear)

            if len(ear_history) > EAR_SMOOTHING_FRAMES:

                ear_history.pop(0)

            smooth_ear = sum(ear_history) / len(ear_history)

            # ==================================
            # 10. CALIBRATION
            # ==================================

            elapsed = time.time() - calibration_start

            if not calibration_complete:

                # Collect observations above the
                # current threshold.

                if smooth_ear >= EAR_THRESHOLD:

                    open_eye_readings.append(smooth_ear)

                remaining = max(
                    0,
                    CALIBRATION_SECONDS - int(elapsed)
                )

                if elapsed >= CALIBRATION_SECONDS:

                    calibration_complete = True

                    if open_eye_readings:

                        calibrated_open_ear = float(
                            np.mean(open_eye_readings)
                        )

            else:

                remaining = 0

            # ==================================
            # 11. EYE STATUS DETECTION
            # ==================================

            if smooth_ear < EAR_THRESHOLD:

                closed_frames += 1

            else:

                closed_frames = 0
                alert_triggered = False

            if closed_frames >= DROWSINESS_FRAMES:

                eye_status = "LOW EAR ALERT"

                status_color = (0, 0, 255)

                if not alert_triggered:

                    alert_triggered = True

                    threading.Thread(
                        target=play_alert,
                        daemon=True
                    ).start()

            elif closed_frames >= FRAME_LIMIT:

                eye_status = "LOW EAR DETECTED"

                status_color = (0, 165, 255)

            else:

                eye_status = "EYES OPEN"

                status_color = (0, 255, 0)

            # ==================================
            # 12. DISPLAY EAR INFORMATION
            # ==================================

            cv2.putText(
                frame,
                f"Left EAR: {left_ear:.3f}",
                (30, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Right EAR: {right_ear:.3f}",
                (30, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                f"Average EAR: {smooth_ear:.3f}",
                (30, 185),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Current EAR: {average_ear:.3f}",
                (30, 225),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Threshold: {EAR_THRESHOLD:.3f}",
                (30, 265),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Low EAR Frames: {closed_frames}",
                (30, 305),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # ==================================
            # 13. DISPLAY STATUS
            # ==================================

            cv2.putText(
                frame,
                eye_status,
                (30, 360),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                status_color,
                2
            )

            # ==================================
            # 14. CALIBRATION DISPLAY
            # ==================================

            if not calibration_complete:

                cv2.putText(
                    frame,
                    f"Calibration: {remaining}s remaining",
                    (30, 415),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Samples: {len(open_eye_readings)}",
                    (30, 455),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "CALIBRATION COMPLETE",
                    (30, 415),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                if calibrated_open_ear is not None:

                    cv2.putText(
                        frame,
                        f"Observed Open EAR: {calibrated_open_ear:.3f}",
                        (30, 455),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2
                    )

                else:

                    cv2.putText(
                        frame,
                        "No calibration samples collected",
                        (30, 455),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 165, 255),
                        2
                    )

            # ==================================
            # 15. DRAW EYE LANDMARKS
            # ==================================

            for point in left_points:

                cv2.circle(
                    frame,
                    (int(point[0]), int(point[1])),
                    2,
                    (0, 255, 0),
                    -1
                )

            for point in right_points:

                cv2.circle(
                    frame,
                    (int(point[0]), int(point[1])),
                    2,
                    (0, 0, 255),
                    -1
                )

        else:

            # Reset temporary detection values
            closed_frames = 0
            alert_triggered = False

            ear_history.clear()

            cv2.putText(
                frame,
                "FACE NOT DETECTED",
                (30, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 165, 255),
                2
            )

        # ==================================
        # 16. DISPLAY WEBCAM
        # ==================================

        cv2.imshow(
            WINDOW_NAME,
            frame
        )

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):

            break

finally:

    camera.release()

    face_mesh.close()

    cv2.destroyAllWindows()

    print("Driver Drowsiness Detection stopped.")
