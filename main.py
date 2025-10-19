import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math

 
# Setup
 
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)
detector = HandDetector(detectionCon=0.8)

 
# Drag Image Class
 
class DragImage:
    def __init__(self, path, posCenter, size=180):
        self.img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if self.img is None:
            raise FileNotFoundError(f"Image not found: {path}")

        self.h, self.w = self.img.shape[:2]
        scale = size / self.w
        self.img = cv2.resize(self.img, (size, int(self.h * scale)), interpolation=cv2.INTER_AREA)
        self.h, self.w = self.img.shape[:2]
        self.posCenter = np.array(posCenter, dtype=float)
        self.targetPos = np.array(posCenter, dtype=float)
        self.dragging = False

    def update(self, cursor, pinch):
        if pinch:
            if not self.dragging and self.isInside(cursor):
                self.dragging = True
            if self.dragging:
                self.targetPos = np.array(cursor, dtype=float)
        else:
            self.dragging = False

        # Smooth transition
        self.posCenter += (self.targetPos - self.posCenter) * 0.25

    def isInside(self, cursor):
        cx, cy = self.posCenter
        return (cx - self.w / 2 < cursor[0] < cx + self.w / 2) and (cy - self.h / 2 < cursor[1] < cy + self.h / 2)

    def repel(self, other):
        """ Prevent overlapping with another DragImage """
        if self is other:
            return
        dx, dy = self.posCenter - other.posCenter
        distance = math.hypot(dx, dy)
        min_dist = (self.w + other.w) / 2.2  # Minimum distance before they push apart

        if distance < min_dist and distance > 0:
            overlap = (min_dist - distance) / 2
            push_dir = np.array([dx, dy]) / distance
            self.posCenter += push_dir * overlap
            other.posCenter -= push_dir * overlap

    def draw(self, frame):
        cx, cy = int(self.posCenter[0]), int(self.posCenter[1])
        x1, y1 = cx - self.w // 2, cy - self.h // 2
        x2, y2 = x1 + self.w, y1 + self.h

        # Clamp boundaries
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        w, h = x2 - x1, y2 - y1

        if w > 0 and h > 0:
            imgResized = cv2.resize(self.img, (w, h))
            if imgResized.shape[2] == 4:
                alpha = imgResized[:, :, 3] / 255.0
                for c in range(3):
                    frame[y1:y2, x1:x2, c] = (alpha * imgResized[:, :, c] +
                                              (1 - alpha) * frame[y1:y2, x1:x2, c])
            else:
                frame[y1:y2, x1:x2] = imgResized

        # ✨ Draw border only when dragging
        if self.dragging:
            cv2.circle(frame, (cx, cy), int(self.w / 2.2), (0, 255, 0), 3)

 
# Load images
 
imageList = [
    DragImage("image3.jpg",  [200, 200], 180),
    DragImage("image5.jpg",  [500, 250], 180),
    DragImage("image8.jpg",  [800, 300], 180),
    DragImage("image10.jpg", [1100, 350], 180),
    DragImage("image11.jpg", [350, 450], 180),
    DragImage("image12.jpg", [950, 500], 180)
]

 
# Main Loop
 
while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

    hands, frame = detector.findHands(frame, flipType=False)
    pinch = False
    cursor = [0, 0]

    if hands:
        lmList = hands[0]["lmList"]
        x1, y1 = lmList[8][:2]   # index
        x2, y2 = lmList[12][:2]  # middle
        cursor = [x1, y1]
        length = math.dist([x1, y1], [x2, y2])
        pinch = length < 30

    # Update and repel logic
    for i, imgObj in enumerate(imageList):
        imgObj.update(cursor, pinch)
        for j in range(i + 1, len(imageList)):
            imgObj.repel(imageList[j])

    # Draw
    for imgObj in imageList:
        imgObj.draw(frame)

    cv2.imshow("✨ Virtual Drag & Drop — Non-Merging Edition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()