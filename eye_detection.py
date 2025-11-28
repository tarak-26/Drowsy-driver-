import cv2
import dlib
from scipy.spatial import distance

# Load dlib face detector and face landmark model
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Function to calculate Eye Aspect Ratio (EAR)
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# Thresholds
EYE_AR_THRESH = 0.25
EYE_AR_CONSEC_FRAMES = 20

COUNTER = 0

def detect_drowsiness(frame):
    global COUNTER

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    alert = False

    for face in faces:
        landmarks = predictor(gray, face)

        left_eye = []
        right_eye = []

        # Left eye points
        for i in range(36, 42):
            x = landmarks.part(i).x
            y = landmarks.part(i).y
            left_eye.append((x, y))

        # Right eye points
        for i in range(42, 48):
            x = landmarks.part(i).x
            y = landmarks.part(i).y
            right_eye.append((x, y))

        # EAR calculations
        leftEAR = eye_aspect_ratio(left_eye)
        rightEAR = eye_aspect_ratio(right_eye)
        ear = (leftEAR + rightEAR) / 2.0

        # Check drowsiness
        if ear < EYE_AR_THRESH:
            COUNTER += 1
        else:
            COUNTER = 0

        if COUNTER >= EYE_AR_CONSEC_FRAMES:
            alert = True
            cv2.putText(frame, "DROWSINESS ALERT!", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    return frame, alert
