import os
import cv2
import numpy as np


def imread(path):
    x = cv2.imread(path, cv2.IMREAD_COLOR)
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


def imwrite(path, img_rgb):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))