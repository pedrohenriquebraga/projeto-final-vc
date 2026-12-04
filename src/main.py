import cv2
import numpy as np

frame = cv2.imread("dados/exemplo.jpg")
if frame is None:
    raise FileNotFoundError("Imagem não encontrada em dados/exemplo.jpg")

blurred = cv2.GaussianBlur(frame, (5, 5), 0)
hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

lower_hsv = np.array([35, 80, 80])
upper_hsv = np.array([85, 255, 255])
mask = cv2.inRange(hsv, lower_hsv, upper_hsv)

kernel = np.ones((5, 5), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
output = frame.copy()

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > 800:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            output,
            f"Area: {int(area)}",
            (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

cv2.imshow("Original com Deteccao", output)
cv2.imshow("Mascara HSV", mask)
cv2.waitKey(0)
cv2.destroyAllWindows()