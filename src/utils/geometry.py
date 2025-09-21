import numpy as np
from skimage.measure import ransac
from skimage.measure import LineModelND, PlaneModel


# If you have depth and intrinsics, back-project pixels to xyz, then RANSAC fit a plane.


def fit_plane_ransac(points_xyz, min_samples=3, residual_threshold=0.01, max_trials=1000):
    model_robust, inliers = ransac(points_xyz, PlaneModel, min_samples=min_samples,
    residual_threshold=residual_threshold, max_trials=max_trials)

    # model: plane params (normal, point)
    normal = model_robust.params[0] / np.linalg.norm(model_robust.params[0])
    point = model_robust.params[1]
    d = -np.dot(normal, point)
    return normal, d, inliers




def dominant_normal_from_mask(normals, mask):
    # normals: HxWx3 in [-1,1], mask: HxWx1 in {0,1}
    m = mask.squeeze()>0.5
    v = normals[m]
    if v.size == 0:
        return np.array([0,0,1], dtype=np.float32)
    n = v.mean(axis=0)
    n /= np.linalg.norm(n) + 1e-8
    return n