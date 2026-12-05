import cv2
import numpy as np
from utils import center_shape, mask_hsv

frame = cv2.imread("dados/exemplo_2.jpg")
if frame is None:
    raise FileNotFoundError("Imagem não encontrada em dados/exemplo_2.jpg")

blurred = cv2.GaussianBlur(frame, (5, 5), 0)
hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

lower_hsv = np.array([35, 80, 80], dtype=np.uint8)
upper_hsv = np.array([85, 255, 255], dtype=np.uint8)
mask = mask_hsv(hsv, lower_hsv, upper_hsv)

contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
output = frame.copy()

min_area = 400

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > min_area:
        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = center_shape(cnt)
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(output, (cx, cy), 5, (0, 0, 255), -1)
        cv2.putText(
            output,
            f"Area: {int(area)} | Centro: ({cx}, {cy})",
            (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

cv2.imshow("Original com Deteccao", output)
# cv2.imshow("Mascara HSV Manual", mask)
cv2.waitKey(0)
cv2.destroyAllWindows()