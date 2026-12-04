import cv2
import numpy as np
from utils import center_shape, mask_hsv

# Exemplo com imagem (para vídeo, use cv2.VideoCapture("dados/video.mp4") em loop)
frame = cv2.imread("dados/exemplo_2.jpg")
if frame is None:
    raise FileNotFoundError("Imagem não encontrada em dados/exemplo.jpg")

# 1. Pré-processamento e conversão para HSV
blurred = cv2.GaussianBlur(frame, (5, 5), 0)
hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

# 2. Máscara HSV manual (ajuste conforme a cor do objeto e iluminação)
lower_hsv = np.array([35, 80, 80], dtype=np.uint8)
upper_hsv = np.array([85, 255, 255], dtype=np.uint8)
mask = mask_hsv(hsv, lower_hsv, upper_hsv)

# 3. Operações morfológicas para reduzir ruído
kernel = np.ones((5, 5), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

# 4. Contornos, análise geométrica e detecção de bordas na ROI
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
output = frame.copy()
edges_canvas = np.zeros(frame.shape[:2], dtype=np.uint8)

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > 800:
        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = center_shape(cnt)

        # Detecção de bordas (Canny) apenas dentro da região do objeto (ROI)
        roi_gray = cv2.cvtColor(blurred[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
        roi_edges = cv2.Canny(roi_gray, threshold1=50, threshold2=150)
        edges_canvas[y : y + h, x : x + w] = roi_edges

        # Destaca as bordas detectadas em amarelo sobre o frame de saída
        roi_out = output[y : y + h, x : x + w]
        roi_out[roi_edges > 0] = (0, 255, 255)

        # Desenha bounding box, centroide e informações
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

cv2.imshow("Original com Deteccao e Bordas", output)
cv2.imshow("Mascara HSV Manual", mask)
cv2.imshow("Bordas Canny (ROI)", edges_canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()