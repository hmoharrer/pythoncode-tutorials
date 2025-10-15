from __future__ import annotations

import cv2
import numpy as np
from typing import List, Tuple, Dict, Any


BoundingBox = Tuple[int, int, int, int]


def _init_hog_detector() -> cv2.HOGDescriptor:
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return hog


_HOG = _init_hog_detector()


def detect_people_bboxes(image_bgr: np.ndarray) -> List[BoundingBox]:
    """
    Detect person bounding boxes using OpenCV's built-in HOG detector.
    Returns list of (x, y, w, h) in pixel coordinates.
    """
    # Faster on resized image, then scale bboxes back
    original_h, original_w = image_bgr.shape[:2]
    scale = 800.0 / max(original_h, original_w)
    if scale < 1.0:
        resized = cv2.resize(image_bgr, (int(original_w * scale), int(original_h * scale)))
    else:
        resized = image_bgr.copy()
        scale = 1.0

    rects, weights = _HOG.detectMultiScale(
        resized,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05,
        hitThreshold=0.0,
    )

    bboxes: List[BoundingBox] = []
    inv = 1.0 / scale
    for (x, y, w, h) in rects:
        # scale back to original image size
        x0 = int(round(x * inv))
        y0 = int(round(y * inv))
        w0 = int(round(w * inv))
        h0 = int(round(h * inv))
        # clamp
        x0 = max(0, min(x0, original_w - 1))
        y0 = max(0, min(y0, original_h - 1))
        w0 = max(2, min(w0, original_w - x0))
        h0 = max(2, min(h0, original_h - y0))
        bboxes.append((x0, y0, w0, h0))

    # Non-maximum suppression to merge overlapping detections
    if len(bboxes) > 0:
        bboxes = _nms_bboxes(bboxes, overlap_thresh=0.45)

    return bboxes


def _nms_bboxes(bboxes: List[BoundingBox], overlap_thresh: float = 0.45) -> List[BoundingBox]:
    if not bboxes:
        return []
    boxes = np.array([[x, y, x + w, y + h] for (x, y, w, h) in bboxes], dtype=np.float32)
    pick: List[int] = []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(y2)

    while len(idxs) > 0:
        last = idxs[-1]
        pick.append(int(last))
        suppress = [len(idxs) - 1]
        for pos in range(len(idxs) - 1):
            i = idxs[pos]
            xx1 = max(x1[last], x1[i])
            yy1 = max(y1[last], y1[i])
            xx2 = min(x2[last], x2[i])
            yy2 = min(y2[last], y2[i])
            w = max(0.0, xx2 - xx1 + 1)
            h = max(0.0, yy2 - yy1 + 1)
            overlap = (w * h) / areas[i]
            if overlap > overlap_thresh:
                suppress.append(pos)
        idxs = np.delete(idxs, suppress)

    picked_boxes = []
    for i in pick:
        x1i, y1i, x2i, y2i = boxes[i]
        picked_boxes.append((int(x1i), int(y1i), int(x2i - x1i), int(y2i - y1i)))
    return picked_boxes


def _extract_clothing_region(image_bgr: np.ndarray, bbox: BoundingBox) -> np.ndarray:
    x, y, w, h = bbox
    x2, y2 = x + w, y + h
    roi = image_bgr[y:y2, x:x2]
    if roi.size == 0:
        return roi
    # Focus on central torso: ignore head (top ~35%), use central 60% width, lower 60% height
    rh, rw = roi.shape[:2]
    y_start = int(0.35 * rh)
    y_end = int(min(rh, y_start + int(0.60 * rh)))
    x_start = int(0.20 * rw)
    x_end = int(min(rw, x_start + int(0.60 * rw)))
    torso = roi[y_start:y_end, x_start:x_end]
    return torso if torso.size > 0 else roi


def _classify_color_name(roi_bgr: np.ndarray) -> str:
    if roi_bgr.size == 0:
        return "unknown"

    # Smooth and convert to HSV
    blur = cv2.GaussianBlur(roi_bgr, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.float32)  # 0..179
    s = hsv[:, :, 1].astype(np.float32) / 255.0  # 0..1
    v = hsv[:, :, 2].astype(np.float32) / 255.0  # 0..1

    # Compute achromatic ratio
    low_sat_mask = s < 0.18
    achromatic_ratio = float(np.count_nonzero(low_sat_mask)) / float(s.size)
    median_s = float(np.median(s))
    median_v = float(np.median(v))

    # If mostly achromatic, report light/dark per requirement
    if achromatic_ratio > 0.65 or median_s < 0.15:
        return "light" if median_v >= 0.55 else "dark"

    # Consider only moderately saturated pixels for hue histogram
    sat_mask = s >= 0.18
    if np.count_nonzero(sat_mask) < 50:
        # Not enough chromatic pixels, fallback to light/dark
        return "light" if median_v >= 0.55 else "dark"

    hue = h[sat_mask]
    val = v[sat_mask]
    sat = s[sat_mask]

    # Weight histogram by saturation and value to emphasize vivid regions
    weights = (sat * 0.6 + val * 0.4).clip(0.01, 1.0)

    # Build hue histogram in OpenCV hue space 0..179
    bins = 36  # 5-degree bins
    hist, edges = np.histogram(hue, bins=bins, range=(0, 180), weights=weights)
    if hist.sum() <= 0:
        return "light" if median_v >= 0.55 else "dark"

    dominant_bin = int(np.argmax(hist))
    # Representative hue at bin center
    h_center = (edges[dominant_bin] + edges[dominant_bin + 1]) * 0.5

    # Map hue/value to named color (OpenCV hue degrees ~0..179)
    # Special-case brown: dark orange region with lower brightness
    if 10 <= h_center < 25 and np.median(val) < 0.55:
        return "brown"

    if h_center < 10 or h_center >= 170:
        return "red"
    if 10 <= h_center < 20:
        return "orange"
    if 20 <= h_center < 35:
        return "yellow"
    if 35 <= h_center < 85:
        return "green"
    if 85 <= h_center < 100:
        return "cyan"
    if 100 <= h_center < 130:
        return "blue"
    if 130 <= h_center < 150:
        return "purple"
    if 150 <= h_center < 170:
        return "pink"

    return "unknown"


def analyze_image_array(image_bgr: np.ndarray) -> List[Dict[str, Any]]:
    """
    Analyze an image (BGR) and return a list of per-person results:
    [{ 'id': int, 'bbox': (x,y,w,h), 'clothing': str }]
    Clothing is a simple label: a color name, or 'light'/'dark' for grayscale clothes.
    """
    bboxes = detect_people_bboxes(image_bgr)
    results: List[Dict[str, Any]] = []
    for idx, bbox in enumerate(bboxes, start=1):
        roi = _extract_clothing_region(image_bgr, bbox)
        label = _classify_color_name(roi)
        results.append({
            "id": idx,
            "bbox": bbox,
            "clothing": label,
        })
    return results


def analyze_image(image_path: str) -> List[Dict[str, Any]]:
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return analyze_image_array(image_bgr)


def draw_annotations(image_bgr: np.ndarray, results: List[Dict[str, Any]]) -> np.ndarray:
    annotated = image_bgr.copy()
    for res in results:
        x, y, w, h = res["bbox"]
        label = f"Person {res['id']}: {res['clothing']}"
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # Put label background
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x, y - th - baseline - 4), (x + tw + 4, y), (0, 255, 0), -1)
        cv2.putText(annotated, label, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return annotated
