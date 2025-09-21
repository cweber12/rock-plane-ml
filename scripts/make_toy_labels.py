"""Quick script to draw rough polygon masks for starter labels.
Left-click to add polygon points, right-click to close polygon and save mask (same filename).
"""
import os, glob, cv2, numpy as np


IMG_DIR = 'data/train/images'
MASK_DIR = 'data/train/masks'
os.makedirs(MASK_DIR, exist_ok=True)


for p in sorted(glob.glob(os.path.join(IMG_DIR, '*'))):
    img = cv2.imread(p)
    clone = img.copy()
    pts = []
    win = 'annot'
    def cb(event,x,y,flags,param):
        nonlocal pts, img
        if event==cv2.EVENT_LBUTTONDOWN:
            pts.append((x,y))
            cv2.circle(img,(x,y),3,(0,255,0),-1)
        elif event==cv2.EVENT_RBUTTONDOWN and len(pts)>=3:
            mask = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(mask,[np.array(pts,np.int32)],255)
            mpath = os.path.join(MASK_DIR, os.path.basename(p).rsplit('.',1)[0]+'.png')
            cv2.imwrite(mpath, mask)
            print('Saved', mpath)
            cv2.destroyWindow(win)
        cv2.namedWindow(win)
        cv2.setMouseCallback(win, cb)
        while True:
            cv2.imshow(win, img)
            if cv2.waitKey(1)&0xFF==27: break
        cv2.destroyAllWindows()