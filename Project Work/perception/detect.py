# perception/detect.py
from __future__ import annotations
import os
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np

# =========================
# CONFIG (tune as needed)
# =========================

# Minimum contour area in pixels to consider (set for your tile size)
# If you get small blobs: raise this. If you miss real tiles: lower it.
MIN_AREA = 900                # try 700..1500 depending on image scale

# De-duplication distance in pixels
DEDUP_MIN_DIST = 20

# Debug: save per-color masks
SAVE_DEBUG_MASKS = True
DEBUG_MASK_DIR = "data/outputs/masks"

# -------- OPTIONAL: Restrict detections to your table ROI (image pixels) --------
# Put the four table corners in IMAGE coordinates (u,v) (clockwise or CCW).
# You can read them from your overlay (click with an image tool) or reuse the
# same intersections you clicked for calibration (image-side points).
TABLE_ROI: Optional[List[Tuple[int,int]]] = None
# Example:
# TABLE_ROI = [(140,70), (1210,60), (1210,700), (130,710)]

# =========================
# Color constraints
# =========================
# OpenCV HSV: H∈[0,180], S/V∈[0,255]
# We'll use (1) a hue box (like before), plus (2) per-color S/V gates to suppress glare/desaturation.
# For GREEN: raise S/V minimums → eliminates background greenish tints on paper
# For BLUE: cap V to remove specular highlights; keep S moderately high to avoid desaturated lines

COLOR_H_RANGES = {
    "red":    [(0,   80,  40), (10, 255, 255)],
    "red2":   [(170, 80,  40), (180,255, 255)],
    "yellow": [(18,  70,  70), (40, 255, 255)],
    "orange": [(10,  70,  70), (18, 255, 255)],
    "green":  [(35,  50,  50), (90, 255, 255)],     # base hue box; refined by S/V gates below
    "blue":   [(95,  40,  40), (130,255, 255)],     # modest range; refined by S/V/Vmax gates below
    "purple": [(130, 40,  40), (165,255, 255)],
}

# Per-color saturation/value gates
# These combine with the hue masks to eliminate background and glare:
COLOR_SV_GATES = {
    # S_min, V_min, V_max (None means no cap)
    "red":    (60,  50,  None),
    "yellow": (70,  70,  None),
    "orange": (70,  70,  None),

    # GREEN: raise S/V mins → suppress greenish paper/tints
    "green":  (70,  60,  245),

    # BLUE: keep S high; cap V to remove bright glare blobs
    "blue":   (70,  50,  230),

    "purple": (50,  40,  None),
}

# =========================
# Utilities
# =========================

def _base_h_mask(hsv_img: np.ndarray, cname: str) -> np.ndarray:
    """Hue-range mask (handles red split)."""
    if cname == "red":
        lo1, hi1 = COLOR_H_RANGES["red"]
        lo2, hi2 = COLOR_H_RANGES["red2"]
        m1 = cv2.inRange(hsv_img, np.array(lo1), np.array(hi1))
        m2 = cv2.inRange(hsv_img, np.array(lo2), np.array(hi2))
        return cv2.bitwise_or(m1, m2)
    lo, hi = COLOR_H_RANGES[cname]
    return cv2.inRange(hsv_img, np.array(lo), np.array(hi))

def _sv_gate_mask(hsv_img: np.ndarray, cname: str) -> np.ndarray:
    """S/V gating per color to suppress desaturation (paper) and glare."""
    Smin, Vmin, Vmax = COLOR_SV_GATES[cname]
    s = hsv_img[:,:,1]
    v = hsv_img[:,:,2]
    mS = cv2.inRange(s, Smin, 255)
    mVlow = cv2.inRange(v, Vmin, 255)
    if Vmax is not None:
        mVcap = cv2.inRange(v, 0, Vmax)
        return cv2.bitwise_and(mS, cv2.bitwise_and(mVlow, mVcap))
    else:
        return cv2.bitwise_and(mS, mVlow)

def _cleanup_mask(mask: np.ndarray) -> np.ndarray:
    """Aggressive cleanup to remove speckles and fill tile interiors."""
    m = cv2.medianBlur(mask, 5)      # try 7 if still speckly
    k_open  = np.ones((5,5), np.uint8)
    k_close = np.ones((7,7), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  k_open)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close)
    return m

def _dedup_by_distance(dets: List[Dict], min_dist: int = DEDUP_MIN_DIST) -> List[Dict]:
    kept: List[Dict] = []
    for d in dets:
        u, v = d["uv"]
        if all((u-k["uv"][0])**2 + (v-k["uv"][1])**2 > min_dist**2 for k in kept):
            kept.append(d)
    return kept

def _circularity(cnt: np.ndarray) -> float:
    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True)
    if peri <= 1e-6:
        return 0.0
    return float(4.0 * np.pi * area / (peri * peri + 1e-6))

def _approx_and_square_score(cnt: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return (poly_approx, square_score). Higher score for squarish shapes."""
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
    x, y, w, h = cv2.boundingRect(cnt)
    area = cv2.contourArea(cnt)
    hull = cv2.convexHull(cnt)
    solidity = area / float(cv2.contourArea(hull) + 1e-6)
    extent = area / float(w*h + 1e-6)
    aspect = max(w, h) / float(min(w, h) + 1e-6)

    score = 0.0
    if 4 <= len(approx) <= 6: score += 1.0
    if solidity >= 0.80:      score += 1.0     # a bit relaxed (0.8..0.9)
    if extent   >= 0.40:      score += 1.0     # relaxed to keep real tiles under glare
    if aspect   <= 1.8:       score += 1.0
    return approx, score

def _table_roi_ok(pt: Tuple[int,int]) -> bool:
    if TABLE_ROI is None:
        return True
    poly = np.array(TABLE_ROI, dtype=np.int32)
    return cv2.pointPolygonTest(poly, pt, False) >= 0

# =========================
# Detection
# =========================

def detect_colored_objects(bgr_img: np.ndarray, color: Optional[str] = None,
                           return_masks: bool = False) -> List[Dict]:
    """
    Returns a list of detections with color-wise S/V gating, glare suppression for blue,
    morphology cleanup, table-ROI filtering, and tile-like geometric constraints.
    Each detection dict has: 'uv','color','area','cnt','shape','bbox','extent','solidity','circularity','approx_vertices'
    """
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    detections: List[Dict] = []

    all_colors = ["red", "yellow", "orange", "green", "blue", "purple"]
    colors = [color.lower()] if color else all_colors

    if return_masks and SAVE_DEBUG_MASKS:
        os.makedirs(DEBUG_MASK_DIR, exist_ok=True)

    for c in colors:
        if c not in all_colors:
            continue

        # Base hue mask
        mH = _base_h_mask(hsv, c)
        # S/V gating per color (removes desaturated paper & glare)
        mSV = _sv_gate_mask(hsv, c)
        # Combine and clean up
        mask = cv2.bitwise_and(mH, mSV)
        mask = _cleanup_mask(mask)

        if return_masks and SAVE_DEBUG_MASKS:
            cv2.imwrite(os.path.join(DEBUG_MASK_DIR, f"mask_{c}.png"), mask)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < MIN_AREA:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            if w < 15 or h < 15:                   # keep real tiles; reject tiny blobs
                continue
            aspect = max(w, h) / float(min(w, h) + 1e-6)
            if aspect > 2.0:                       # very elongated → likely not a tile
                continue

            extent = area / float(w*h + 1e-6)
            if extent < 0.40:                      # too sparse → background strokes
                continue

            hull = cv2.convexHull(cnt)
            solidity = area / float(cv2.contourArea(hull) + 1e-6)
            if solidity < 0.80:                    # frayed/concave → not a tile
                continue

            approx, square_score = _approx_and_square_score(cnt)
            circ = _circularity(cnt)

            # Classify shape for UI (prefer squares)
            shape = "square" if square_score >= 3.0 else ("circle" if circ > 0.75 else "other")
            # If you ONLY want squares, uncomment the next two lines:
            # if shape != "square":
            #     continue

            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            u = int(M["m10"] / M["m00"])
            v = int(M["m01"] / M["m00"])

            # ROI filtering (ignore anything outside table)
            if not _table_roi_ok((u, v)):
                continue

            detections.append({
                "uv": (u, v),
                "color": c,
                "area": float(area),
                "cnt": cnt,
                "shape": shape,
                "bbox": (x, y, w, h),
                "extent": float(extent),
                "solidity": float(solidity),
                "circularity": float(circ),
                "approx_vertices": int(len(approx)),
            })

    detections = _dedup_by_distance(detections, min_dist=DEDUP_MIN_DIST)
    return detections

# =========================
# Visualization
# =========================

def annotate(bgr_img: np.ndarray, detections: List[Dict],
             H: Optional[np.ndarray] = None,
             uv_to_XY: Optional[callable] = None) -> np.ndarray:
    vis = bgr_img.copy()
    for d in detections:
        u, v = d["uv"]
        cv2.drawMarker(vis, (u, v), (0, 255, 0), cv2.MARKER_CROSS, 22, 2)

        label = d.get("color", "obj")
        if d.get("shape"):
            label += f" {d['shape']}"
        if H is not None and uv_to_XY is not None:
            try:
                X, Y = uv_to_XY(H, (u, v))
                label += f" | X={X:.1f} Y={Y:.1f}"
            except Exception:
                pass

        cv2.putText(vis, label, (u, v - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

        cnt = d.get("cnt")
        if cnt is not None and len(cnt) > 0:
            cv2.drawContours(vis, [cnt], -1, (255, 0, 0), 2)
    return vis