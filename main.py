import cv2
from eye_detection import detect_drowsiness

def main():
    cap = cv2.VideoCapture(0)

    print("Starting Drowsy Driver Detection...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame, alert = detect_drowsiness(frame)

        cv2.imshow("Smart Specs - Drowsy Driver Detection", frame)

        if alert:
            print("⚠ DROWSINESS ALERT TRIGGERED!")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
