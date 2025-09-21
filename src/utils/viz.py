import numpy as np
import cv2


def overlay_mask(img, mask, alpha=0.4):
    c = (0,255,0)
    color = np.zeros_like(img)
    color[:,:,1] = (mask.squeeze()>0.5).astype(np.uint8)*255
    out = cv2.addWeighted(img, 1.0, color, alpha, 0)
    return out


def normals_to_rgb(normals):
    # [-1,1] -> [0,255]
    n = (normals + 1.0) * 0.5
    n = (n*255).clip(0,255).astype(np.uint8)
    return n