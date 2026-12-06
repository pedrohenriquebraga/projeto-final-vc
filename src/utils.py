import cv2
import numpy as np
 
# cria a mascara binaria: 255 onde o pixel esta dentro da faixa HSV, 0 fora
def mask_hsv(hsv, lower_hsv, upper_hsv):
    # separa os canais H, S e V
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
 
    cond = (
        (h >= lower_hsv[0]) & (h <= upper_hsv[0]) &
        (s >= lower_hsv[1]) & (s <= upper_hsv[1]) &
        (v >= lower_hsv[2]) & (v <= upper_hsv[2])
    )
    # pixel branco (255) se passou nos 3 limites, preto (0) se nao
    return np.where(cond, 255, 0).astype(np.uint8)
 
# calcula o centroide do contorno usando momentos
def center_shape(cnt):
    m = cv2.moments(cnt)
    # se a area (m00) for zero nao da pra dividir, entao usa a media dos pontos
    if m["m00"] == 0:
        pts = cnt.reshape(-1, 2)
        return int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))
    cx = int(m["m10"] / m["m00"])
    cy = int(m["m01"] / m["m00"])
    return cx, cy
 
