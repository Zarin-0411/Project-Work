import numpy as np
import cv2

def compute_homography(img_pts, robot_pts):
    """
    img_pts: Nx2 (u,v)
    robot_pts: Nx2 (X,Y)
    Returns 3x3 homography H s.t. [X Y 1]^T ~ H [u v 1]^T
    """
    img_pts = np.asarray(img_pts, dtype=np.float32)
    robot_pts = np.asarray(robot_pts, dtype=np.float32)
    assert img_pts.shape == robot_pts.shape and img_pts.shape[0] >= 4
    H, mask = cv2.findHomography(img_pts, robot_pts, method=cv2.RANSAC)
    return H

def uv_to_XY(H, uv):
    uv1 = np.array([uv[0], uv[1], 1.0], dtype=float)
    XY1 = H @ uv1
    return (XY1[0]/XY1[2], XY1[1]/XY1[2])