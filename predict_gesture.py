import cv2
import pickle
import numpy as np
from cvzone.HandTrackingModule import HandDetector

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

while True:
    success, img = cap.read()
    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        lmList = hand['lmList']

        landmarks = []
        for lm in lmList:
            landmarks.append(lm[0])
            landmarks.append(lm[1])

        # Convert to numpy array
        data = np.array(landmarks).reshape(1, -1)

        # Predict gesture
        prediction = model.predict(data)

        # Display result
        cv2.putText(img, prediction[0], (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

    cv2.imshow("Gesture Recognition", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()