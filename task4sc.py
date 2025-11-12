import cv2
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Helper: euclidean distance between two normalized landmarks
def dist(lm1, lm2):
    return math.hypot(lm1.x - lm2.x, lm1.y - lm2.y)

# Determine which fingers are up
# landmarks: list of 21 normalized landmarks (MediaPipe)
# hand_label: 'Left' or 'Right' (for thumb direction)
def fingers_up(landmarks, hand_label):
    tips_ids = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky
    fingers = []

    # Thumb: compare x coordinates (depends on left/right hand)
    # For right hand, thumb is to the right when extended (x tip > x ip)
    if hand_label == "Right":
        fingers.append(landmarks[4].x > landmarks[3].x)
    else:
        fingers.append(landmarks[4].x < landmarks[3].x)

    # Other fingers: tip above (y smaller) than pip joint means finger is up
    for tip_id in tips_ids[1:]:
        pip_id = tip_id - 2
        fingers.append(landmarks[tip_id].y < landmarks[pip_id].y)

    return fingers  # list of 5 booleans: [thumb, index, middle, ring, pinky]

# Map simple patterns to gesture names
def classify_gesture(landmarks, hand_label):
    f = fingers_up(landmarks, hand_label)
    thumb, index, middle, ring, pinky = f

    # Check OK: thumb & index tips are close
    ok_dist = dist(landmarks[4], landmarks[8])
    # threshold is heuristic; adjust as needed
    if ok_dist < 0.05:
        return "OK"

    if all([index, middle, ring, pinky, thumb]):
        return "PALM"
    if not any(f):
        return "FIST"
    if thumb and not any([index, middle, ring, pinky]):
        return "THUMB_UP"
    if index and middle and not any([thumb, ring, pinky]):
        return "PEACE"

    # default: show which fingers are up
    names = []
    names_map = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
    for i, on in enumerate(f):
        if on:
            names.append(names_map[i])
    return " + ".join(names) if names else "Unknown"

def main():
    cap = cv2.VideoCapture(0)  # 0 = default webcam
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5
    ) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Flip horizontally for nicer selfie view
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Convert BGR -> RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks, hand_handedness in zip(results.multi_hand_landmarks,
                                                            results.multi_handedness):
                    # MediaPipe returns 'Left'/'Right' label
                    hand_label = hand_handedness.classification[0].label

                    # Classify using our simple rules
                    gesture = classify_gesture(hand_landmarks.landmark, hand_label)

                    # Draw landmarks + bounding box
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    # Compute bounding box for label placement
                    xs = [lm.x for lm in hand_landmarks.landmark]
                    ys = [lm.y for lm in hand_landmarks.landmark]
                    x_min, x_max = int(min(xs) * w), int(max(xs) * w)
                    y_min, y_max = int(min(ys) * h), int(max(ys) * h)

                    # Draw label background
                    cv2.rectangle(frame, (x_min - 10, y_min - 30), (x_max + 10, y_min), (0, 0, 0), -1)
                    # Put gesture text
                    cv2.putText(frame, gesture, (x_min - 8, y_min - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # Show the frame
            cv2.imshow("Simple Hand Gesture Recognizer", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):  # ESC or 'q' to quit
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()