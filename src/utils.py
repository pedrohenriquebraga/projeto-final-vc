import numpy as np

def mask_hsv(hsv, lower_hsv, upper_hsv):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    cond = (
        (h >= lower_hsv[0]) & (h <= upper_hsv[0]) &
        (s >= lower_hsv[1]) & (s <= upper_hsv[1]) &
        (v >= lower_hsv[2]) & (v <= upper_hsv[2])
    )
    return np.where(cond, 255, 0).astype(np.uint8)

def center_shape(cnt):
    pts = cnt.reshape(-1, 2)
    cx = int(np.mean(pts[:, 0]))
    cy = int(np.mean(pts[:, 1]))
    return cx, cy