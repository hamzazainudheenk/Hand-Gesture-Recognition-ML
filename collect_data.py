import cv2
import pandas as pd
from cvzone.HandTrackingModule import HandDetector

cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

data = []

label = input("Enter gesture name: ")
print("Collecting data... Press 'q' to stop.")

while True:
    success, img = cap.read()
    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        lmList = hand['lmList']

        landmarks = []
        for lm in lmList:
            landmarks.append(lm[0])  # x
            landmarks.append(lm[1])  # y

        landmarks.append(label)
        data.append(landmarks)

    cv2.imshow("Data Collection", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

df = pd.DataFrame(data)
df.to_csv(label + ".csv", index=False)

print("Data saved as", label + ".csv")