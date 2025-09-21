"""Placeholder: plug in your monocular depth model and compute normals from depth.
This stores normals as RGB png in data/normals/{train,val}.
"""
import os, glob, numpy as np, cv2
from pathlib import Path


IN_DIR = 'data/train/images'
OUT_DIR = 'data/normals/train'
os.makedirs(OUT_DIR, exist_ok=True)


for p in sorted(glob.glob(os.path.join(IN_DIR, '*'))):
    img = cv2.imread(p)
    # TODO: run depth model -> depth
    # For now, write dummy fronto-parallel normals (0,0,1)
    n = np.zeros((*img.shape[:2],3), np.float32)
    n[...,2] = 1.0
    n = ((n+1)*127.5).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT_DIR, Path(p).stem+'.png'), n)